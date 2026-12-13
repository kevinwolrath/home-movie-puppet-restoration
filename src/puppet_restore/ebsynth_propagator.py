"""Genuine source-performance-driven EbSynth-style multi-scale guided PatchMatch propagator.

Implements Jamriska et al. (SIGGRAPH 2019) style example-based video synthesis on CPU:
- Every original workprint frame T(t) directly drives pixel-level correspondence via
  multi-channel guides (denoised CIELAB appearance + Sobel structural edges + local
  sequential motion prior + temporal style coherence).
- Vectorized PyTorch-CPU multi-scale guided PatchMatch (jump-flood neighbor propagation
  + hysteresis-gated multi-radius random search + exact batched multi-tap 5x5 patch cost
  evaluation) with crisp overlapping 3x3 error-weighted patch voting synthesis.
- Sub-pixel keyframe registration against workprint, smooth boundary-envelope bidirectional
  patch-error fusion (eliminating keyframe pops), camera-tracked static-architecture plate
  stabilization (excluding all moving puppets, shadows, and live flames), and occlusion-aware
  workprint-flow-guided temporal consistency filtering.

Runs strictly on CPU (never invokes CUDA) and preserves all source media and prior outputs.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from puppet_restore.hybrid_reconstruct_30s import _match_lab_global, _warp_array


@dataclass(frozen=True)
class EbSynthConfig:
    """Configuration for multi-scale CPU guided PatchMatch propagation."""

    work_width: int = 640
    pyramid_scales: tuple[float, ...] = (0.25, 0.5, 1.0)
    patch_size: int = 5
    pm_iters: int = 4
    w_luma: float = 1.2
    w_raw_luma: float = 2.4
    w_chroma: float = 0.9
    w_edge: float = 3.2
    w_temp: float = 1.6
    w_pos: float = 0.010
    pos_radius_px: float = 22.0
    random_search_hysteresis: float = 0.94
    vote_temperature: float = 0.022
    err_fusion_alpha: float = 2.8
    time_fusion_alpha: float = 1.8
    boundary_ramp_frac: float = 0.14
    bilateral_d: int = 5
    bilateral_sigma_color: float = 16.0
    bilateral_sigma_space: float = 3.0
    grain_diff_low: float = 0.6
    grain_diff_high: float = 1.6
    grain_mag_low: float = 0.06
    grain_mag_high: float = 0.22
    lab_harmonize_strength: float = 0.60
    align_keyframes_subpixel: bool = True
    stabilize_static_architecture: bool = False
    preserve_workprint_flames: bool = True
    temporal_consistency_strength: float = 0.30
    temporal_photo_sigma: float = 14.0
    seed: int = 2026


def _denoise_guide_frame(frame_bgr: np.ndarray, cfg: EbSynthConfig) -> np.ndarray:
    """Apply light edge-preserving bilateral denoise to suppress VHS grain while preserving silhouettes and flames."""
    if cfg.bilateral_d <= 0:
        return frame_bgr
    return np.asarray(
        cv2.bilateralFilter(
            frame_bgr,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        ),
        dtype=np.uint8,
    )


def _align_keyframe_subpixel(kf_bgr: np.ndarray, wp_bgr: np.ndarray, *, max_shift_px: float = 6.0) -> np.ndarray:
    """Register keyframe to exact sub-pixel alignment with its corresponding workprint frame."""
    h, w = kf_bgr.shape[:2]
    aw = min(w, 640)
    ah = max(32, round(aw * h / float(w)))
    g_kf = cv2.cvtColor(cv2.resize(kf_bgr, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_wp = cv2.cvtColor(cv2.resize(wp_bgr, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    hann = cv2.createHanningWindow((aw, ah), cv2.CV_32F)
    (dx_s, dy_s), resp = cv2.phaseCorrelate(g_kf, g_wp, hann)
    if resp < 0.20:
        return kf_bgr
    dx = float(dx_s) * (w / float(aw))
    dy = float(dy_s) * (h / float(ah))
    if abs(dx) > max_shift_px or abs(dy) > max_shift_px or (abs(dx) < 0.08 and abs(dy) < 0.08):
        return kf_bgr
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return np.asarray(
        cv2.warpAffine(kf_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
        dtype=np.uint8,
    )


def _extract_guide_tensor(frame_bgr: np.ndarray, target_hw: tuple[int, int], cfg: EbSynthConfig) -> torch.Tensor:
    """Extract 6-channel guide tensor [1, 6, H, W]: [L_clahe, a, b, sobel_x, sobel_y, L_raw] on CPU."""
    th, tw = target_hw
    h, w = frame_bgr.shape[:2]
    if (h, w) != (th, tw):
        interp = cv2.INTER_AREA if tw < w else cv2.INTER_CUBIC
        resized = cv2.resize(frame_bgr, (tw, th), interpolation=interp)
    else:
        resized = frame_bgr

    clean = _denoise_guide_frame(resized, cfg)
    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_raw = lab[:, :, 0].astype(np.float32) / 255.0
    l_eq = clahe.apply(lab[:, :, 0]).astype(np.float32) / 255.0
    a_ch = (lab[:, :, 1].astype(np.float32) - 128.0) / 128.0
    b_ch = (lab[:, :, 2].astype(np.float32) - 128.0) / 128.0

    gx = cv2.Sobel(l_eq, cv2.CV_32F, 1, 0, ksize=3) * 0.5
    gy = cv2.Sobel(l_eq, cv2.CV_32F, 0, 1, ksize=3) * 0.5

    stacked = np.stack([l_eq, a_ch, b_ch, gx, gy, l_raw], axis=0).astype(np.float32)
    return torch.from_numpy(stacked).unsqueeze(0)


def _bgr_to_style_tensor(frame_bgr: np.ndarray, target_hw: tuple[int, int]) -> torch.Tensor:
    """Convert BGR uint8 image to float32 [1, 3, H, W] in [0, 1] on CPU."""
    th, tw = target_hw
    h, w = frame_bgr.shape[:2]
    if (h, w) != (th, tw):
        interp = cv2.INTER_AREA if tw < w else cv2.INTER_CUBIC
        resized = cv2.resize(frame_bgr, (tw, th), interpolation=interp)
    else:
        resized = frame_bgr
    arr = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def _compute_gated_source_flow(
    dst_bgr: np.ndarray,
    src_bgr: np.ndarray,
    dis: Any,
    cfg: EbSynthConfig,
    *,
    apply_grain_gate: bool = True,
) -> np.ndarray:
    """Compute backward optical flow (dst -> src) from denoised workprint frames with VHS-grain deadzone."""
    h, w = dst_bgr.shape[:2]
    dst_clean = _denoise_guide_frame(dst_bgr, cfg)
    src_clean = _denoise_guide_frame(src_bgr, cfg)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    dst_g = clahe.apply(cv2.cvtColor(dst_clean, cv2.COLOR_BGR2GRAY))
    src_g = clahe.apply(cv2.cvtColor(src_clean, cv2.COLOR_BGR2GRAY))

    flow = np.asarray(dis.calc(dst_g, src_g, np.zeros((h, w, 2), dtype=np.float32)), dtype=np.float32)
    flow = np.asarray(cv2.GaussianBlur(flow, (0, 0), 0.9), dtype=np.float32)

    if apply_grain_gate:
        dst_lab = cv2.cvtColor(dst_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_lab = cv2.cvtColor(src_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = np.mean(np.abs(dst_lab - src_lab), axis=2)
        diff = np.asarray(cv2.GaussianBlur(diff, (5, 5), 1.2), dtype=np.float32)
        mag = np.linalg.norm(flow, axis=2)

        gate_diff = np.clip(
            (diff - cfg.grain_diff_low) / max(1e-3, cfg.grain_diff_high - cfg.grain_diff_low),
            0.0,
            1.0,
        )
        gate_mag = np.clip(
            (mag - cfg.grain_mag_low) / max(1e-3, cfg.grain_mag_high - cfg.grain_mag_low),
            0.0,
            1.0,
        )
        keep = np.maximum(gate_diff, gate_mag).astype(np.float32)
        keep = np.asarray(cv2.GaussianBlur(keep, (5, 5), 1.0), dtype=np.float32)
        flow = (flow * keep[:, :, None]).astype(np.float32)

    return flow


def _nnf_to_norm_grid(nnf_xy: torch.Tensor, h: int, w: int) -> torch.Tensor:
    gx = (nnf_xy[..., 0] / max(1.0, float(w - 1))) * 2.0 - 1.0
    gy = (nnf_xy[..., 1] / max(1.0, float(h - 1))) * 2.0 - 1.0
    return torch.stack([gx, gy], dim=-1)


def _clamp_nnf(nnf_xy: torch.Tensor, h: int, w: int) -> torch.Tensor:
    out = nnf_xy.clone()
    out[..., 0].clamp_(0.0, float(w - 1))
    out[..., 1].clamp_(0.0, float(h - 1))
    return out


def _make_identity_grid(h: int, w: int) -> torch.Tensor:
    ys = torch.arange(h, dtype=torch.float32)
    xs = torch.arange(w, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).unsqueeze(0)


def _precompute_shifted_target_batch(
    tensor: torch.Tensor,
    offsets: list[tuple[int, int]],
) -> torch.Tensor:
    _, _, h, w = tensor.shape
    pad = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
    if pad == 0:
        return tensor.expand(len(offsets), -1, -1, -1).contiguous()
    padded = F.pad(tensor, (pad, pad, pad, pad), mode="replicate")
    slices = []
    for dx, dy in offsets:
        y0 = pad + dy
        x0 = pad + dx
        slices.append(padded[:, :, y0 : y0 + h, x0 : x0 + w])
    return torch.cat(slices, dim=0).contiguous()


@torch.no_grad()
def _eval_patch_cost_batched(
    nnf_xy: torch.Tensor,
    *,
    feat_k_rep: torch.Tensor,
    feat_t_taps: torch.Tensor,
    chan_weights: torch.Tensor,
    offsets_xy: torch.Tensor,
    prior_xy: torch.Tensor,
    w_pos: float,
    pos_scale_sq: float,
) -> torch.Tensor:
    _, h, w, _ = nnf_xy.shape
    shifted = nnf_xy + offsets_xy
    shifted[..., 0].clamp_(0.0, float(w - 1))
    shifted[..., 1].clamp_(0.0, float(h - 1))

    grid = _nnf_to_norm_grid(shifted, h, w)
    sampled = F.grid_sample(feat_k_rep, grid, mode="bilinear", padding_mode="border", align_corners=True)
    diff = sampled - feat_t_taps
    total_cost = torch.mean(torch.sum(chan_weights * (diff * diff), dim=1), dim=0, keepdim=True)

    if w_pos > 0.0:
        dxy = nnf_xy - prior_xy
        pos_err = (dxy[..., 0] * dxy[..., 0] + dxy[..., 1] * dxy[..., 1]) / max(1.0, pos_scale_sq)
        total_cost.add_(pos_err, alpha=w_pos)

    return total_cost


@torch.no_grad()
def _guided_patchmatch_level(
    *,
    guide_t: torch.Tensor,
    guide_k: torch.Tensor,
    style_k: torch.Tensor,
    style_adv: torch.Tensor | None,
    init_candidates: list[torch.Tensor],
    prior_xy: torch.Tensor,
    cfg: EbSynthConfig,
    scale_factor: float,
    is_finest_scale: bool,
    rng_seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, h, w = guide_t.shape
    radius = max(1, cfg.patch_size // 2)
    if is_finest_scale and w >= 320:
        offsets = [(0, 0), (-radius, 0), (radius, 0), (0, -radius), (0, radius)]
        level_iters = max(2, cfg.pm_iters - 2)
    else:
        offsets = [
            (-radius, -radius),
            (0, -radius),
            (radius, -radius),
            (-radius, 0),
            (0, 0),
            (radius, 0),
            (-radius, radius),
            (0, radius),
            (radius, radius),
        ]
        level_iters = cfg.pm_iters

    k_taps = len(offsets)
    offsets_xy = torch.tensor(offsets, dtype=torch.float32).view(k_taps, 1, 1, 2)

    if style_adv is not None and cfg.w_temp > 0.0:
        feat_k = torch.cat([guide_k, style_k], dim=1)
        feat_t = torch.cat([guide_t, style_adv], dim=1)
        w_s = cfg.w_temp / 3.0
        chan_weights = torch.tensor(
            [cfg.w_luma, cfg.w_chroma, cfg.w_chroma, cfg.w_edge, cfg.w_edge, cfg.w_raw_luma, w_s, w_s, w_s],
            dtype=torch.float32,
        ).view(1, 9, 1, 1)
    else:
        feat_k = guide_k
        feat_t = guide_t
        chan_weights = torch.tensor(
            [cfg.w_luma, cfg.w_chroma, cfg.w_chroma, cfg.w_edge, cfg.w_edge, cfg.w_raw_luma],
            dtype=torch.float32,
        ).view(1, 6, 1, 1)

    feat_k_rep = feat_k.expand(k_taps, -1, -1, -1)
    feat_t_taps = _precompute_shifted_target_batch(feat_t, offsets)
    pos_scale_sq = float(max(4.0, (cfg.pos_radius_px * scale_factor) ** 2))

    best_nnf = _clamp_nnf(init_candidates[0], h, w)
    best_cost = _eval_patch_cost_batched(
        best_nnf,
        feat_k_rep=feat_k_rep,
        feat_t_taps=feat_t_taps,
        chan_weights=chan_weights,
        offsets_xy=offsets_xy,
        prior_xy=prior_xy,
        w_pos=cfg.w_pos,
        pos_scale_sq=pos_scale_sq,
    )

    for cand in init_candidates[1:]:
        c_nnf = _clamp_nnf(cand, h, w)
        c_cost = _eval_patch_cost_batched(
            c_nnf,
            feat_k_rep=feat_k_rep,
            feat_t_taps=feat_t_taps,
            chan_weights=chan_weights,
            offsets_xy=offsets_xy,
            prior_xy=prior_xy,
            w_pos=cfg.w_pos,
            pos_scale_sq=pos_scale_sq,
        )
        better = c_cost < best_cost
        best_cost = torch.where(better, c_cost, best_cost)
        best_nnf = torch.where(better.unsqueeze(-1), c_nnf, best_nnf)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(rng_seed)

    max_search_r = max(2.0, min(14.0, cfg.pos_radius_px * scale_factor * 0.65))
    radii: list[float] = []
    r_cur = max_search_r
    while r_cur >= 0.75:
        radii.append(r_cur)
        r_cur *= 0.5
    radii.append(0.5)

    hyst = float(np.clip(cfg.random_search_hysteresis, 0.80, 1.0))

    for it in range(level_iters):
        steps = [4, 2, 1] if (it == 0 and not is_finest_scale) else [2, 1]
        for step in steps:
            if step >= min(h, w):
                continue
            for dy, dx in ((0, -step), (0, step), (-step, 0), (step, 0)):
                cand = torch.roll(best_nnf, shifts=(-dy, -dx), dims=(1, 2)).clone()
                cand[..., 0] = cand[..., 0] - float(dx)
                cand[..., 1] = cand[..., 1] - float(dy)
                cand = _clamp_nnf(cand, h, w)
                c_cost = _eval_patch_cost_batched(
                    cand,
                    feat_k_rep=feat_k_rep,
                    feat_t_taps=feat_t_taps,
                    chan_weights=chan_weights,
                    offsets_xy=offsets_xy,
                    prior_xy=prior_xy,
                    w_pos=cfg.w_pos,
                    pos_scale_sq=pos_scale_sq,
                )
                better = c_cost < (best_cost * 0.99)
                best_cost = torch.where(better, c_cost, best_cost)
                best_nnf = torch.where(better.unsqueeze(-1), cand, best_nnf)

        iter_radii = radii if it < 2 else radii[-3:]
        if is_finest_scale and w >= 320:
            iter_radii = [3.0, 1.5, 0.5] if it == 0 else [1.0, 0.5]
        for rad in iter_radii:
            delta = (torch.rand((1, h, w, 2), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * float(rad)
            cand = _clamp_nnf(best_nnf + delta, h, w)
            c_cost = _eval_patch_cost_batched(
                cand,
                feat_k_rep=feat_k_rep,
                feat_t_taps=feat_t_taps,
                chan_weights=chan_weights,
                offsets_xy=offsets_xy,
                prior_xy=prior_xy,
                w_pos=cfg.w_pos,
                pos_scale_sq=pos_scale_sq,
            )
            # Hysteresis gate: reject tiny grain-driven micro-jitter while accepting all genuine motion improvements
            better = c_cost < (best_cost * hyst)
            best_cost = torch.where(better, c_cost, best_cost)
            best_nnf = torch.where(better.unsqueeze(-1), cand, best_nnf)

    return best_nnf, best_cost


@torch.no_grad()
def _vote_style_from_nnf(
    style_k: torch.Tensor,
    nnf_xy: torch.Tensor,
    cost_map: torch.Tensor,
    *,
    temperature: float = 0.022,
    sample_mode: str = "bilinear",
) -> torch.Tensor:
    """Synthesize target frame via overlapping 3x3 error-weighted EbSynth patch voting."""
    _, _, h, w = style_k.shape
    cost_min = -F.max_pool2d(-cost_map.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    rel_cost = (cost_map - cost_min).clamp_(0.0, 20.0)
    base_weight = torch.exp(-rel_cost / max(1e-4, temperature))

    offsets = [
        (-1, -1, 0.4),
        (0, -1, 0.7),
        (1, -1, 0.4),
        (-1, 0, 0.7),
        (0, 0, 1.0),
        (1, 0, 0.7),
        (-1, 1, 0.4),
        (0, 1, 0.7),
        (1, 1, 0.4),
    ]

    accum = torch.zeros_like(style_k)
    w_sum = torch.zeros((1, 1, h, w), dtype=torch.float32)

    for dx, dy, spatial_w in offsets:
        if dx == 0 and dy == 0:
            n_xy = nnf_xy
            n_w = base_weight * spatial_w
        else:
            n_xy = torch.roll(nnf_xy, shifts=(dy, dx), dims=(1, 2)).clone()
            n_xy[..., 0] = (n_xy[..., 0] + float(dx)).clamp_(0.0, float(w - 1))
            n_xy[..., 1] = (n_xy[..., 1] + float(dy)).clamp_(0.0, float(h - 1))
            n_w = torch.roll(base_weight, shifts=(dy, dx), dims=(1, 2)) * spatial_w

        grid = _nnf_to_norm_grid(n_xy, h, w)
        samp = F.grid_sample(style_k, grid, mode=sample_mode, padding_mode="border", align_corners=True)
        w_4d = n_w.unsqueeze(1)
        accum.add_(samp * w_4d)
        w_sum.add_(w_4d)

    return (accum / w_sum.clamp_(min=1e-6)).clamp_(0.0, 1.0)


def _upscale_nnf_tensor(nnf_xy: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    _, hs, ws, _ = nnf_xy.shape
    ht, wt = target_hw
    if (hs, ws) == (ht, wt):
        return nnf_xy
    nnf_chw = nnf_xy.permute(0, 3, 1, 2)
    up_chw = F.interpolate(nnf_chw, size=(ht, wt), mode="bilinear", align_corners=True)
    up_xy = up_chw.permute(0, 2, 3, 1).clone()
    up_xy[..., 0] *= float(wt - 1) / max(1.0, float(ws - 1))
    up_xy[..., 1] *= float(ht - 1) / max(1.0, float(hs - 1))
    return _clamp_nnf(up_xy, ht, wt)


def _upscale_cost_tensor(cost_map: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    _, hs, ws = cost_map.shape
    ht, wt = target_hw
    if (hs, ws) == (ht, wt):
        return cost_map
    return F.interpolate(cost_map.unsqueeze(1), size=(ht, wt), mode="bilinear", align_corners=True).squeeze(1)


def _flow_np_to_nnf_tensor(flow_np: np.ndarray, target_hw: tuple[int, int]) -> torch.Tensor:
    ht, wt = target_hw
    hs, ws = flow_np.shape[:2]
    if (hs, ws) != (ht, wt):
        sx = float(wt) / float(ws)
        sy = float(ht) / float(hs)
        f_res = np.asarray(cv2.resize(flow_np, (wt, ht), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        f_res[:, :, 0] *= sx
        f_res[:, :, 1] *= sy
    else:
        f_res = flow_np
    ident = _make_identity_grid(ht, wt)
    return _clamp_nnf(ident + torch.from_numpy(f_res).unsqueeze(0), ht, wt)


def _advect_nnf_by_flow(prev_nnf_xy: torch.Tensor, step_flow_np: np.ndarray) -> torch.Tensor:
    _, h, w, _ = prev_nnf_xy.shape
    warp_xy = _flow_np_to_nnf_tensor(step_flow_np, (h, w))
    grid = _nnf_to_norm_grid(warp_xy, h, w)
    prev_chw = prev_nnf_xy.permute(0, 3, 1, 2)
    adv_chw = F.grid_sample(prev_chw, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return _clamp_nnf(adv_chw.permute(0, 2, 3, 1), h, w)


def _advect_style_by_flow(prev_style: torch.Tensor, step_flow_np: np.ndarray) -> torch.Tensor:
    _, _, h, w = prev_style.shape
    warp_xy = _flow_np_to_nnf_tensor(step_flow_np, (h, w))
    grid = _nnf_to_norm_grid(warp_xy, h, w)
    return F.grid_sample(prev_style, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _synthesize_full_res_from_nnf(
    kf_full_bgr: np.ndarray,
    nnf_work_xy: torch.Tensor,
    cost_work: torch.Tensor,
    *,
    temperature: float,
) -> np.ndarray:
    """Transfer full-resolution keyframe texture using bicubic 3x3 error-weighted patch voting (crisp, zero sharpness pop)."""
    th, tw = kf_full_bgr.shape[:2]
    style_full = _bgr_to_style_tensor(kf_full_bgr, (th, tw))
    nnf_full = _upscale_nnf_tensor(nnf_work_xy, (th, tw))
    cost_full = _upscale_cost_tensor(cost_work, (th, tw))
    voted = _vote_style_from_nnf(
        style_full,
        nnf_full,
        cost_full,
        temperature=temperature,
        sample_mode="bicubic",
    )
    arr = np.transpose(voted.squeeze(0).numpy(), (1, 2, 0))
    return np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _build_camera_tracked_static_plate(
    *,
    workprint_work: list[np.ndarray],
    kfs_norm: dict[int, np.ndarray],
    anchor_idx: int,
    cfg: EbSynthConfig,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Build canonical static-architecture plate & dynamic exclusion mask while preserving flames & real camera motion.

    Returns:
        (static_plate_full_bgr, dynamic_mask_full_float32, per_frame_cam_shift_full_px)
        where dynamic_mask_full == 1.0 on ALL moving puppets, cast shadows, disoccluded objects, and bright flames,
        and 0.0 ONLY on genuinely static stonework (e.g., upper chamber arches & foreground stone rim).
    """
    th, tw = kfs_norm[anchor_idx].shape[:2]
    wh, ww = workprint_work[0].shape[:2]
    sx_full = tw / float(ww)
    sy_full = th / float(wh)

    # 1. Measure real per-frame subtle camera shift relative to anchor using static top & bottom stone strips
    clean_grays = [cv2.cvtColor(_denoise_guide_frame(f, cfg), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in workprint_work]
    top_h = max(16, int(wh * 0.24))
    hann = cv2.createHanningWindow((ww, top_h), cv2.CV_32F)
    anchor_top = clean_grays[anchor_idx][:top_h, :]

    raw_dx: list[float] = []
    raw_dy: list[float] = []
    for g in clean_grays:
        (dx, dy), resp = cv2.phaseCorrelate(anchor_top, g[:top_h, :], hann)
        if resp < 0.20:
            raw_dx.append(0.0)
            raw_dy.append(0.0)
        else:
            raw_dx.append(float(np.clip(dx, -6.0, 6.0)))
            raw_dy.append(float(np.clip(dy, -6.0, 6.0)))

    # Smooth 7-tap Gaussian camera trajectory with soft deadzone (zero step jumps at keyframe boundaries!)
    dx_arr = np.asarray(raw_dx, dtype=np.float32)
    dy_arr = np.asarray(raw_dy, dtype=np.float32)
    kernel = np.array([0.04, 0.11, 0.21, 0.28, 0.21, 0.11, 0.04], dtype=np.float32)
    if len(dx_arr) >= 7:
        dx_s = np.convolve(np.pad(dx_arr, 3, mode="edge"), kernel, mode="valid")
        dy_s = np.convolve(np.pad(dy_arr, 3, mode="edge"), kernel, mode="valid")
    else:
        dx_s, dy_s = dx_arr, dy_arr

    cam_shifts_work: list[tuple[float, float]] = []
    for dx_raw, dy_raw in zip(dx_s, dy_s, strict=True):
        # Smooth soft-shrinkage deadzone (no discontinuous jump at threshold!)
        dx_val = float(dx_raw)
        dy_val = float(dy_raw)
        dx_f = float(np.sign(dx_val) * max(0.0, abs(dx_val) - 0.15))
        dy_f = float(np.sign(dy_val) * max(0.0, abs(dy_val) - 0.15))
        cam_shifts_work.append((dx_f, dy_f))

    # 2. Align workprint frames back to anchor frame to detect EVERY dynamic region (puppets, shadows, flames!)
    aligned_labs: list[np.ndarray] = []
    bright_flame_union = np.zeros((wh, ww), dtype=np.float32)
    for f, (dx_f, dy_f) in zip(workprint_work, cam_shifts_work, strict=True):
        clean = _denoise_guide_frame(f, cfg)
        if abs(dx_f) > 1e-3 or abs(dy_f) > 1e-3:
            mat = np.array([[1.0, 0.0, -dx_f], [0.0, 1.0, -dy_f]], dtype=np.float32)
            clean = np.asarray(cv2.warpAffine(clean, mat, (ww, wh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), dtype=np.uint8)
        lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
        aligned_labs.append(lab)
        # Explicit bright flame & warm torch halo protection (high L + warm red/yellow hue!)
        hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
        flame = ((hsv[:, :, 2] > 140) & (hsv[:, :, 1] > 45)) | (hsv[:, :, 2] > 195)
        bright_flame_union = np.maximum(bright_flame_union, flame.astype(np.float32))

    lab_stack = np.stack(aligned_labs, axis=0)  # [N, wh, ww, 3]
    lab_med = np.median(lab_stack, axis=0)
    # Subtract low-frequency (31x31) ambient firelight/VHS illumination drift so static stone walls
    # and curved balustrades are NEVER misclassified as moving puppets!
    hp_devs: list[np.ndarray] = []
    for frame_lab in aligned_labs:
        raw_diff = frame_lab - lab_med
        low_freq = cv2.GaussianBlur(raw_diff, (31, 31), 10.0)
        hp_diff = raw_diff - low_freq
        hp_devs.append(np.linalg.norm(hp_diff, axis=2))
    p96_dev = np.percentile(np.stack(hp_devs, axis=0), 96.0, axis=0).astype(np.float32)

    # Dynamic mask strictly from genuine structural motion (puppets, shadows, disoccluded pedestals) + live flames
    dyn_wp = np.clip((p96_dev - 6.8) / 8.5, 0.0, 1.0)
    # Protect bright flames generously so live practical fire & halation stay 100% dynamic
    k_flame = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    flame_mask = np.asarray(cv2.dilate(bright_flame_union, k_flame, iterations=1), dtype=np.float32)

    dyn = np.maximum(dyn_wp, flame_mask).astype(np.float32)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dyn = np.asarray(cv2.dilate(dyn, k_dil, iterations=1), dtype=np.float32)
    dyn = np.asarray(cv2.GaussianBlur(dyn, (17, 17), 5.0), dtype=np.float32)
    dyn_full = np.asarray(cv2.resize(dyn, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    dyn_full = np.clip(dyn_full, 0.0, 1.0)

    # 3. Canonical static plate: anchor keyframe blended with median of aligned keyframes for maximum sharpness & stability
    kf_list = [kfs_norm[k] for k in sorted(kfs_norm.keys())]
    if len(kf_list) >= 3:
        plate_med = np.median(np.stack(kf_list, axis=0), axis=0).astype(np.float32)
        static_plate = np.clip(0.55 * kfs_norm[anchor_idx].astype(np.float32) + 0.45 * plate_med, 0, 255).astype(np.uint8)
    else:
        static_plate = kfs_norm[anchor_idx].copy()

    cam_shifts_full = [(dx_v * sx_full, dy_v * sy_full) for dx_v, dy_v in cam_shifts_work]
    return static_plate, dyn_full, cam_shifts_full


def _preserve_live_workprint_flames(
    *,
    cand_bgr: np.ndarray,
    wp_full_bgr: np.ndarray,
) -> np.ndarray:
    """Prevent dark-wall black holes or upper-plume dropouts inside roaring practical flames using workprint fire luminance."""
    h, w = cand_bgr.shape[:2]
    wp = wp_full_bgr if wp_full_bgr.shape[:2] == (h, w) else cv2.resize(wp_full_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    wp_f = wp.astype(np.float32)
    cand_f = cand_bgr.astype(np.float32)

    # Identify genuine warm luminous practical flames INCLUDING semi-transparent outer wisps & enclosed smoke pockets
    b, g, r = wp_f[:, :, 0], wp_f[:, :, 1], wp_f[:, :, 2]
    wp_max = np.maximum(np.maximum(r, g), b)
    warmth = np.minimum(r - b, g - b + 12.0)
    fire_core = np.clip((wp_max - 102.0) / 68.0, 0.0, 1.0) * np.clip((warmth - 20.0) / 28.0, 0.0, 1.0)
    hot_core = np.clip((wp_max - 210.0) / 25.0, 0.0, 1.0) * np.clip((r - b - 5.0) / 18.0, 0.0, 1.0)
    raw_fire = np.maximum(fire_core, hot_core).astype(np.float32)
    if float(raw_fire.max()) < 0.05:
        return cand_bgr

    # Morphological closing + generous Gaussian veil smoothly bridges enclosed smoke pockets (e.g., f=329)
    # without creating sharp wire-like filament rings around the smoke!
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    fire_closed = np.asarray(cv2.morphologyEx(raw_fire, cv2.MORPH_CLOSE, k_close), dtype=np.float32)
    fire_mask = np.asarray(cv2.GaussianBlur(np.maximum(raw_fire, fire_closed * 0.92), (17, 17), 5.0), dtype=np.float32)

    # Detect where candidate erroneously blackened/cut out OR injected harsh dark edges inside the real fire plume
    wp_luma = 0.114 * b + 0.587 * g + 0.299 * r
    cand_luma = 0.114 * cand_f[:, :, 0] + 0.587 * cand_f[:, :, 1] + 0.299 * cand_f[:, :, 2]
    deficit = np.clip((wp_luma - cand_luma - 2.0) / 38.0, 0.0, 1.0)
    deficit = np.asarray(cv2.GaussianBlur(deficit, (11, 11), 3.0), dtype=np.float32)

    # Smooth, soft 1982 35mm tungsten-amber practical fire & translucent smoke restoration (zero sharp ringing)
    fire_r = np.clip(wp_max * 1.08, 0.0, 255.0)
    fire_g = np.clip(g * 0.99 + np.maximum(0.0, wp_max - 190.0) * 0.65, 0.0, 255.0)
    fire_b = np.clip(b * 0.68 + np.maximum(0.0, wp_max - 218.0) * 1.55, 0.0, 255.0)
    fire_layer = np.stack([fire_b, fire_g, fire_r], axis=2)
    fire_layer = np.asarray(cv2.GaussianBlur(fire_layer, (9, 9), 2.4), dtype=np.float32)

    # Soften harsh artificial dark filament ringing right on outer fire edges
    cand_soft_fire = np.asarray(cv2.GaussianBlur(cand_f, (7, 7), 1.8), dtype=np.float32)
    edge_ring = np.clip(fire_mask * (1.0 - raw_fire) * 1.6, 0.0, 0.70)[:, :, None]
    cand_clean = cand_f * (1.0 - edge_ring) + np.maximum(cand_soft_fire, fire_layer * 0.95) * edge_ring

    alpha = np.clip(fire_mask * deficit * 1.35, 0.0, 0.96)[:, :, None]
    out = cand_clean * (1.0 - alpha) + np.maximum(cand_clean, fire_layer) * alpha

    # Natural 35mm optical halation around restored flame glow
    halo_src = (fire_layer * (fire_mask[:, :, None] * np.maximum(deficit, 0.20)[:, :, None])).astype(np.float32)
    halo = np.asarray(cv2.GaussianBlur(halo_src, (29, 29), 8.5), dtype=np.float32)
    out = out + halo * 0.14
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def apply_multiframe_flow_detail_stabilizer(
    *,
    cand_frames: list[np.ndarray],
    workprint_frames: list[np.ndarray],
    flow_width: int = 640,
    w1: float = 0.48,
    w2: float = 0.22,
    photo_sigma: float = 24.0,
    preserve_flames: bool = True,
    film_highlight_rolloff: float = 0.14,
) -> list[np.ndarray]:
    """5-frame occlusion-aware optical-flow-warped temporal detail stabilizer + 35mm highlight roll-off.

    Eliminates high-frequency metallic/costume specular boiling along true motion trajectories without
    damping puppet articulation, blurring silhouettes, or corrupting live roaring flames.
    """
    n = len(cand_frames)
    if n < 5 or len(workprint_frames) != n:
        return [f.copy() for f in cand_frames]

    th, tw = cand_frames[0].shape[:2]
    fw = min(tw, max(64, flow_width))
    fh = max(32, round(fw * th / float(tw)))
    sx = tw / float(fw)
    sy = th / float(fh)

    # First ensure warm live flame tips are clean before temporal stabilization,
    # PLUS suppress any 1-frame dark-charcoal dropouts inside roaring flames (e.g., open U-shaped smoke pockets like f=329)
    base_frames = [
        _preserve_live_workprint_flames(cand_bgr=c, wp_full_bgr=w) if preserve_flames else c.copy()
        for c, w in zip(cand_frames, workprint_frames, strict=True)
    ]
    if preserve_flames and n >= 3:
        fixed_flames = [base_frames[0].copy()]
        for t in range(1, n - 1):
            cur_f = base_frames[t].astype(np.float32)
            prev_f = base_frames[t - 1].astype(np.float32)
            next_f = base_frames[t + 1].astype(np.float32)
            wp_cur = cv2.resize(workprint_frames[t], (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32)

            # Warm luminous fire zone in workprint (including soft translucent amber tips > 90)
            b_w, g_w, r_w = wp_cur[:, :, 0], wp_cur[:, :, 1], wp_cur[:, :, 2]
            wp_luma = 0.114 * b_w + 0.587 * g_w + 0.299 * r_w
            warm_zone = np.clip((r_w - b_w - 14.0) / 24.0, 0.0, 1.0) * np.clip((wp_luma - 82.0) / 55.0, 0.0, 1.0)
            warm_zone = np.asarray(cv2.GaussianBlur(warm_zone, (13, 13), 4.0), dtype=np.float32)

            cur_luma = 0.114 * cur_f[:, :, 0] + 0.587 * cur_f[:, :, 1] + 0.299 * cur_f[:, :, 2]
            nb_avg = 0.5 * (prev_f + next_f)
            nb_luma = 0.114 * nb_avg[:, :, 0] + 0.587 * nb_avg[:, :, 1] + 0.299 * nb_avg[:, :, 2]

            # Detect dark cutout/charcoal spot inside warm fire where BOTH orig[t] AND neighbors are much brighter
            dark_pop = np.clip((np.minimum(nb_luma, wp_luma * 1.15) - cur_luma - 18.0) / 45.0, 0.0, 1.0)
            fix_m = np.clip(warm_zone * dark_pop * 1.4, 0.0, 0.95)
            fix_m = np.asarray(cv2.GaussianBlur(fix_m, (11, 11), 3.0), dtype=np.float32)[:, :, None]

            # Smooth warm flame fill blending neighbor fire & luminous workprint amber glow
            wp_amber = np.stack(
                [
                    np.clip(b_w * 0.72, 0, 255),
                    np.clip(g_w * 1.02, 0, 255),
                    np.clip(r_w * 1.12, 0, 255),
                ],
                axis=2,
            )
            fill = cv2.GaussianBlur(0.55 * nb_avg + 0.45 * wp_amber, (7, 7), 2.0)
            repaired = cur_f * (1.0 - fix_m) + np.maximum(cur_f, fill) * fix_m
            fixed_flames.append(np.clip(repaired + 0.5, 0.0, 255.0).astype(np.uint8))
        fixed_flames.append(base_frames[-1].copy())
        base_frames = fixed_flames

    # Compute dense adjacent candidate+workprint hybrid flows at flow_width for razor-sharp edge tracking
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    grays = [
        clahe.apply(cv2.cvtColor(cv2.resize(f, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        for f in base_frames
    ]
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    # Adjacent flows: f_back[t]: t -> t-1, f_fwd[t]: t -> t+1
    f_to_prev: dict[int, np.ndarray] = {}
    f_to_next: dict[int, np.ndarray] = {}
    for t in range(1, n):
        f_to_prev[t] = np.asarray(dis.calc(grays[t], grays[t - 1], np.zeros((fh, fw, 2), dtype=np.float32)), dtype=np.float32)
    for t in range(n - 1):
        f_to_next[t] = np.asarray(dis.calc(grays[t], grays[t + 1], np.zeros((fh, fw, 2), dtype=np.float32)), dtype=np.float32)

    def _up_flow(fl: np.ndarray) -> np.ndarray:
        up = np.asarray(cv2.resize(fl, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        up[:, :, 0] *= sx
        up[:, :, 1] *= sy
        return up

    def _compose_flow(f_a2b: np.ndarray, f_b2c: np.ndarray) -> np.ndarray:
        return np.asarray(f_a2b + _warp_array(f_b2c, f_a2b, interp=cv2.INTER_LINEAR), dtype=np.float32)

    sig = max(6.0, float(photo_sigma))
    out: list[np.ndarray] = []

    for t in range(n):
        cur = base_frames[t].astype(np.float32)
        cur_low = np.asarray(cv2.GaussianBlur(cur, (5, 5), 1.2), dtype=np.float32)
        cur_hf = cur - cur_low
        accum_low = cur_low.copy()
        w_sum_low = np.ones((th, tw, 1), dtype=np.float32)
        accum_hf = cur_hf.copy()
        w_sum_hf = np.ones((th, tw, 1), dtype=np.float32)

        # Protect live blazing flames from temporal averaging so fire stays crisp at 24fps
        wp_f = cv2.resize(workprint_frames[t], (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        wp_max = np.max(wp_f, axis=2)
        warm = np.minimum(wp_f[:, :, 2] - wp_f[:, :, 0], wp_f[:, :, 1] - wp_f[:, :, 0] + 12.0)
        flame_m = np.clip((wp_max - 135.0) / 60.0, 0.0, 1.0) * np.clip((warm - 20.0) / 28.0, 0.0, 1.0)
        non_flame = (1.0 - np.clip(cv2.GaussianBlur(flame_m, (9, 9), 2.5), 0.0, 0.92))[:, :, None].astype(np.float32)

        neighbors: list[tuple[int, float, np.ndarray, np.ndarray]] = []
        if t - 1 >= 0:
            fb = f_to_prev[t]
            inv = f_to_next[t - 1]
            neighbors.append((t - 1, w1, fb, inv))
        if t + 1 < n:
            fb = f_to_next[t]
            inv = f_to_prev[t + 1]
            neighbors.append((t + 1, w1, fb, inv))
        if t - 2 >= 0:
            fb2 = _compose_flow(f_to_prev[t], f_to_prev[t - 1])
            inv2 = _compose_flow(f_to_next[t - 2], f_to_next[t - 1])
            neighbors.append((t - 2, w2, fb2, inv2))
        if t + 2 < n:
            fb2 = _compose_flow(f_to_next[t], f_to_next[t + 1])
            inv2 = _compose_flow(f_to_prev[t + 2], f_to_prev[t + 1])
            neighbors.append((t + 2, w2, fb2, inv2))

        # Pre-warp immediate t-1 / t+1 neighbors so we can detect 1-frame dips/flickers (e.g. VHS dip or metallic pump)
        # where t-1 and t+1 agree closely on a tracked non-occluded surface while cur deviates!
        warped_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for nb_idx, _bw, fl_small, inv_small in neighbors:
            fb_err = np.linalg.norm(fl_small + _warp_array(inv_small, fl_small, interp=cv2.INTER_LINEAR), axis=2)
            occ = cv2.resize(
                np.exp(-np.maximum(0.0, fb_err - 1.1) / 1.5).astype(np.float32),
                (tw, th),
                interpolation=cv2.INTER_LINEAR,
            )
            nb_w = _warp_array(base_frames[nb_idx], _up_flow(fl_small), interp=cv2.INTER_LINEAR).astype(np.float32)
            warped_cache[nb_idx] = (nb_w, occ)

        pair_agree: np.ndarray | None = None
        pair_occ: np.ndarray | None = None
        if (t - 1) in warped_cache and (t + 1) in warped_cache:
            nb_p, occ_p = warped_cache[t - 1]
            nb_n, occ_n = warped_cache[t + 1]
            pair_agree = np.mean(np.abs(nb_p - nb_n), axis=2)
            pair_occ = np.minimum(occ_p, occ_n)

        for nb_idx, base_w, _fl_small, _inv_small in neighbors:
            nb_w, occ = warped_cache[nb_idx]
            nb_low = np.asarray(cv2.GaussianBlur(nb_w, (5, 5), 1.2), dtype=np.float32)
            nb_hf = nb_w - nb_low

            diff = np.mean(np.abs(cur - nb_w), axis=2)
            # If t-1 and t+1 strongly agree on a tracked surface, trust them to heal 1-frame VHS dips & specular pumps!
            boost: float | np.ndarray = 1.0
            if pair_agree is not None and pair_occ is not None and abs(nb_idx - t) == 1:
                trusted = np.clip((pair_occ - 0.55) / 0.30, 0.0, 1.0) * np.clip((18.0 - pair_agree) / 12.0, 0.0, 1.0)
                eff_diff = diff * (1.0 - trusted * 0.75) + (pair_agree * 1.15) * (trusted * 0.75)
                boost = 1.0 + trusted * 1.15
            else:
                eff_diff = diff

            w_low = (np.exp(-((eff_diff / sig) ** 2)) * occ * base_w * boost).astype(np.float32)[:, :, None] * non_flame
            # Stronger high-frequency stabilization eliminates 1-2px metallic specular fizz without blurring macro edges
            w_hf = (np.exp(-((eff_diff / (sig * 1.45)) ** 2)) * occ * (base_w * 1.55) * boost).astype(np.float32)[:, :, None] * non_flame
            accum_low += w_low * nb_low
            w_sum_low += w_low
            accum_hf += w_hf * nb_hf
            w_sum_hf += w_hf

        stab = (accum_low / w_sum_low) + (accum_hf / w_sum_hf)

        # Subtle 1982 35mm optical highlight roll-off on harsh metallic specular peaks (reduces HDR metallic crunch)
        if film_highlight_rolloff > 0.0:
            bright = np.clip((stab - 185.0) / 70.0, 0.0, 1.0)
            bloom = np.asarray(cv2.GaussianBlur(stab * bright, (11, 11), 2.8), dtype=np.float32)
            soft = np.asarray(cv2.GaussianBlur(stab, (3, 3), 0.65), dtype=np.float32)
            hi_mask = np.clip((np.max(stab, axis=2, keepdims=True) - 175.0) / 65.0, 0.0, 1.0) * non_flame
            stab = stab * (1.0 - hi_mask * film_highlight_rolloff) + soft * (hi_mask * film_highlight_rolloff)
            stab = stab + bloom * (film_highlight_rolloff * 0.25)

        out.append(np.clip(stab + 0.5, 0.0, 255.0).astype(np.uint8))

    return out


def _apply_flow_guided_temporal_consistency(
    *,
    frames_full: list[np.ndarray],
    workprint_work: list[np.ndarray],
    fwd_step_flows: dict[int, np.ndarray],
    bwd_step_flows: dict[int, np.ndarray],
    ordered_indices: list[int],
    strength: float,
    photo_sigma: float = 14.0,
) -> list[np.ndarray]:
    """Occlusion-aware bidirectional workprint-flow temporal filter that removes texture boil without damping motion."""
    if strength <= 0.0 or len(frames_full) < 3:
        return frames_full

    n = len(frames_full)
    th, tw = frames_full[0].shape[:2]
    wh, ww = workprint_work[0].shape[:2]
    sx = tw / float(ww)
    sy = th / float(wh)

    def _upscale_flow(fl: np.ndarray) -> np.ndarray:
        up = np.asarray(cv2.resize(fl, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
        up[:, :, 0] *= sx
        up[:, :, 1] *= sy
        return up

    out = [frames_full[0].copy()]
    sig = max(4.0, float(photo_sigma))
    for i in range(1, n - 1):
        idx_cur = ordered_indices[i]
        idx_prev = ordered_indices[i - 1]
        idx_next = ordered_indices[i + 1]
        if idx_prev != idx_cur - 1 or idx_next != idx_cur + 1:
            out.append(frames_full[i].copy())
            continue

        cur = frames_full[i].astype(np.float32)
        f_to_prev_s = fwd_step_flows[idx_cur]
        f_to_next_s = bwd_step_flows[idx_cur]

        # Forward-backward flow occlusion confidence at working resolution (protects moving silhouette edges!)
        fb_prev_err = np.linalg.norm(f_to_prev_s + _warp_array(bwd_step_flows[idx_prev], f_to_prev_s, interp=cv2.INTER_LINEAR), axis=2)
        fb_next_err = np.linalg.norm(f_to_next_s + _warp_array(fwd_step_flows[idx_next], f_to_next_s, interp=cv2.INTER_LINEAR), axis=2)
        occ_p = cv2.resize(np.exp(-np.maximum(0.0, fb_prev_err - 1.2) / 1.8).astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        occ_n = cv2.resize(np.exp(-np.maximum(0.0, fb_next_err - 1.2) / 1.8).astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)

        f_to_prev = _upscale_flow(f_to_prev_s)
        f_to_next = _upscale_flow(f_to_next_s)

        prev_w = _warp_array(frames_full[i - 1], f_to_prev, interp=cv2.INTER_LINEAR).astype(np.float32)
        next_w = _warp_array(frames_full[i + 1], f_to_next, interp=cv2.INTER_LINEAR).astype(np.float32)

        diff_p = np.mean(np.abs(cur - prev_w), axis=2)
        diff_n = np.mean(np.abs(cur - next_w), axis=2)
        wp = (np.exp(-((diff_p / sig) ** 2)) * occ_p * strength).astype(np.float32)[:, :, None]
        wn = (np.exp(-((diff_n / sig) ** 2)) * occ_n * strength).astype(np.float32)[:, :, None]

        # Extra protection for bright flickering flames so flame tips stay crisp
        luma = np.max(cur, axis=2)
        flame_keep = np.clip((215.0 - luma) / 45.0, 0.0, 1.0).astype(np.float32)[:, :, None]
        wp *= flame_keep
        wn *= flame_keep

        blended = (cur + wp * prev_w + wn * next_w) / (1.0 + wp + wn)
        out.append(np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8))

    out.append(frames_full[-1].copy())
    return out


@torch.no_grad()
def _propagate_unidirectional_pass(
    *,
    workprint_work: list[np.ndarray],
    kf_idx: int,
    kf_full_bgr: np.ndarray,
    target_indices: list[int],
    step_flows: dict[int, np.ndarray],
    dis: Any,
    cfg: EbSynthConfig,
    pass_seed_offset: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Run sequential source-guided PatchMatch starting from kf_idx along target_indices."""
    wh, ww = workprint_work[0].shape[:2]

    scales = tuple(sorted(set(cfg.pyramid_scales)))
    scale_hws: list[tuple[int, int]] = []
    for sc in scales:
        sw = max(32, round(ww * sc))
        sh = max(16, round(wh * sc))
        scale_hws.append((sh, sw))

    kf_guides = [_extract_guide_tensor(workprint_work[kf_idx], hw, cfg) for hw in scale_hws]
    kf_styles = [_bgr_to_style_tensor(kf_full_bgr, hw) for hw in scale_hws]

    out_frames: dict[int, np.ndarray] = {kf_idx: kf_full_bgr.copy()}
    out_costs: dict[int, np.ndarray] = {kf_idx: np.zeros((wh, ww), dtype=np.float32)}

    prev_nnf_finest = _make_identity_grid(scale_hws[-1][0], scale_hws[-1][1])
    prev_style_scales = [s.clone() for s in kf_styles]

    for step_ord, t in enumerate(target_indices):
        if t == kf_idx:
            continue
        step_flow = step_flows[t]
        direct_flow = _compute_gated_source_flow(
            workprint_work[t],
            workprint_work[kf_idx],
            dis,
            cfg,
            apply_grain_gate=False,
        )

        coarse_nnf: torch.Tensor | None = None
        best_nnf = prev_nnf_finest
        best_cost = torch.zeros((1, scale_hws[-1][0], scale_hws[-1][1]), dtype=torch.float32)

        for lvl, (sc, hw) in enumerate(zip(scales, scale_hws, strict=True)):
            sh, sw = hw
            guide_t = _extract_guide_tensor(workprint_work[t], hw, cfg)
            style_adv = _advect_style_by_flow(prev_style_scales[lvl], step_flow)

            nnf_adv_lvl = _advect_nnf_by_flow(_upscale_nnf_tensor(prev_nnf_finest, hw), step_flow)
            nnf_dir_lvl = _flow_np_to_nnf_tensor(direct_flow, hw)
            nnf_id_lvl = _make_identity_grid(sh, sw)

            candidates = [nnf_adv_lvl, nnf_dir_lvl, nnf_id_lvl]
            if coarse_nnf is not None:
                candidates.insert(0, _upscale_nnf_tensor(coarse_nnf, hw))

            # Anchor positional prior halfway toward drift-free direct flow so long spans don't lag
            prior_xy = 0.65 * nnf_adv_lvl + 0.35 * nnf_dir_lvl

            best_nnf, best_cost = _guided_patchmatch_level(
                guide_t=guide_t,
                guide_k=kf_guides[lvl],
                style_k=kf_styles[lvl],
                style_adv=style_adv,
                init_candidates=candidates,
                prior_xy=prior_xy,
                cfg=cfg,
                scale_factor=sc,
                is_finest_scale=(lvl == len(scales) - 1),
                rng_seed=cfg.seed + pass_seed_offset + t * 31 + lvl * 7 + step_ord,
            )
            coarse_nnf = best_nnf

        next_styles: list[torch.Tensor] = []
        for lvl, hw in enumerate(scale_hws):
            nnf_l = _upscale_nnf_tensor(best_nnf, hw)
            cost_l = _upscale_cost_tensor(best_cost, hw)
            next_styles.append(_vote_style_from_nnf(kf_styles[lvl], nnf_l, cost_l, temperature=cfg.vote_temperature))

        prev_nnf_finest = best_nnf
        prev_style_scales = next_styles

        out_frames[t] = _synthesize_full_res_from_nnf(
            kf_full_bgr=kf_full_bgr,
            nnf_work_xy=best_nnf,
            cost_work=best_cost,
            temperature=cfg.vote_temperature,
        )
        cost_np = _upscale_cost_tensor(best_cost, (wh, ww)).squeeze(0).numpy().astype(np.float32)
        out_costs[t] = cost_np

    return out_frames, out_costs


def propagate_ebsynth_sequence(
    *,
    workprint_frames: list[np.ndarray],
    keyframes: dict[int, np.ndarray],
    config: EbSynthConfig | None = None,
    anchor_idx: int | None = None,
    output_indices: list[int] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Propagate stylized keyframes across a workprint sequence using genuine EbSynth-style guided PatchMatch."""
    if not workprint_frames:
        raise ValueError("workprint_frames must be non-empty")
    if not keyframes:
        raise ValueError("keyframes must be non-empty")

    cfg = config or EbSynthConfig()
    n = len(workprint_frames)
    kf_sorted = sorted(keyframes.keys())
    if anchor_idx is None or anchor_idx not in keyframes:
        anchor_idx = kf_sorted[len(kf_sorted) // 2]

    first_kf = keyframes[anchor_idx]
    th, tw = first_kf.shape[:2]

    # Sub-pixel register keyframes to their workprint frames & harmonize CIELAB grade to anchor
    kfs_norm: dict[int, np.ndarray] = {}
    anchor_bgr = cv2.resize(first_kf, (tw, th), interpolation=cv2.INTER_CUBIC)
    if cfg.align_keyframes_subpixel:
        wp_anchor = cv2.resize(workprint_frames[anchor_idx], (tw, th), interpolation=cv2.INTER_CUBIC)
        anchor_bgr = _align_keyframe_subpixel(anchor_bgr, wp_anchor)

    for k in kf_sorted:
        kf = keyframes[k]
        if kf.shape[:2] != (th, tw):
            kf = cv2.resize(kf, (tw, th), interpolation=cv2.INTER_CUBIC)
        if cfg.align_keyframes_subpixel:
            wp_k = cv2.resize(workprint_frames[k], (tw, th), interpolation=cv2.INTER_CUBIC)
            kf = _align_keyframe_subpixel(kf, wp_k)
        if k == anchor_idx or cfg.lab_harmonize_strength <= 0.0:
            kfs_norm[k] = kf.copy()
        else:
            kfs_norm[k] = _match_lab_global(kf, anchor_bgr, strength=cfg.lab_harmonize_strength)

    ww = min(tw, max(64, cfg.work_width))
    wh = max(32, round(ww * th / float(tw)))
    workprint_work = [
        cv2.resize(f, (ww, wh), interpolation=cv2.INTER_AREA if f.shape[1] >= ww else cv2.INTER_CUBIC)
        for f in workprint_frames
    ]

    # Optional static-architecture plate stabilization (keeps moving puppets, shadows, flames, & real camera shift 100% live!)
    static_plate: np.ndarray | None = None
    dyn_mask_full: np.ndarray | None = None
    cam_shifts_full: list[tuple[float, float]] | None = None
    if cfg.stabilize_static_architecture:
        static_plate, dyn_mask_full, cam_shifts_full = _build_camera_tracked_static_plate(
            workprint_work=workprint_work,
            kfs_norm=kfs_norm,
            anchor_idx=anchor_idx,
            cfg=cfg,
        )
        # Harmonize keyframe static stonework onto the shared plate so keyframe boundaries never pop on stone walls
        dm3 = dyn_mask_full[:, :, None]
        for k in kf_sorted:
            dx_k, dy_k = cam_shifts_full[k]
            if abs(dx_k) > 1e-3 or abs(dy_k) > 1e-3:
                mat = np.array([[1.0, 0.0, dx_k], [0.0, 1.0, dy_k]], dtype=np.float32)
                plate_k = np.asarray(
                    cv2.warpAffine(static_plate, mat, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                    dtype=np.float32,
                )
            else:
                plate_k = static_plate.astype(np.float32)
            kfs_norm[k] = np.clip(kfs_norm[k].astype(np.float32) * dm3 + plate_k * (1.0 - dm3) + 0.5, 0, 255).astype(np.uint8)

    wanted_set = set(range(n)) if output_indices is None else set(output_indices)
    # Include 1-frame padding around wanted indices when temporal consistency filter is enabled
    compute_set = set(wanted_set)
    if cfg.temporal_consistency_strength > 0.0:
        for idx in list(wanted_set):
            if idx - 1 >= 0:
                compute_set.add(idx - 1)
            if idx + 1 < n:
                compute_set.add(idx + 1)

    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    fwd_step_flows: dict[int, np.ndarray] = {}
    bwd_step_flows: dict[int, np.ndarray] = {}
    for t in range(1, n):
        fwd_step_flows[t] = _compute_gated_source_flow(workprint_work[t], workprint_work[t - 1], dis, cfg)
    for t in range(n - 1):
        bwd_step_flows[t] = _compute_gated_source_flow(workprint_work[t], workprint_work[t + 1], dis, cfg)

    results_by_idx: dict[int, np.ndarray] = {}
    interval_stats: list[dict[str, Any]] = []

    k_first = kf_sorted[0]
    if k_first > 0 and any(t < k_first for t in compute_set):
        min_lead = min(t for t in compute_set if t < k_first)
        lead_targets = list(range(k_first - 1, min_lead - 1, -1))
        bwd_out, _ = _propagate_unidirectional_pass(
            workprint_work=workprint_work,
            kf_idx=k_first,
            kf_full_bgr=kfs_norm[k_first],
            target_indices=lead_targets,
            step_flows=bwd_step_flows,
            dis=dis,
            cfg=cfg,
            pass_seed_offset=1000,
        )
        for t, img in bwd_out.items():
            if t in compute_set:
                results_by_idx[t] = img

    for seg_i in range(len(kf_sorted) - 1):
        k0, k1 = kf_sorted[seg_i], kf_sorted[seg_i + 1]
        if not any(k0 <= t <= k1 for t in compute_set):
            continue

        span = k1 - k0
        seg_wanted = [t for t in compute_set if k0 < t < k1]
        if seg_wanted:
            max_fwd = max(seg_wanted)
            min_bwd = min(seg_wanted)
            fwd_targets = list(range(k0 + 1, max_fwd + 1))
            bwd_targets = list(range(k1 - 1, min_bwd - 1, -1))
        else:
            fwd_targets = []
            bwd_targets = []

        fwd_out, fwd_costs = _propagate_unidirectional_pass(
            workprint_work=workprint_work,
            kf_idx=k0,
            kf_full_bgr=kfs_norm[k0],
            target_indices=fwd_targets,
            step_flows=fwd_step_flows,
            dis=dis,
            cfg=cfg,
            pass_seed_offset=2000 + seg_i * 500,
        )
        bwd_out, bwd_costs = _propagate_unidirectional_pass(
            workprint_work=workprint_work,
            kf_idx=k1,
            kf_full_bgr=kfs_norm[k1],
            target_indices=bwd_targets,
            step_flows=bwd_step_flows,
            dis=dis,
            cfg=cfg,
            pass_seed_offset=9000 + seg_i * 500,
        )

        if k0 in compute_set:
            results_by_idx[k0] = kfs_norm[k0].copy()
        if k1 in compute_set:
            results_by_idx[k1] = kfs_norm[k1].copy()

        seg_err_fwd_vals: list[float] = []
        seg_err_bwd_vals: list[float] = []

        for t in range(k0 + 1, k1):
            if t not in compute_set:
                continue
            u = float(t - k0) / float(span)

            ef = np.asarray(cv2.GaussianBlur(fwd_costs[t], (0, 0), 3.0), dtype=np.float32)
            eb = np.asarray(cv2.GaussianBlur(bwd_costs[t], (0, 0), 3.0), dtype=np.float32)
            seg_err_fwd_vals.append(float(ef.mean()))
            seg_err_bwd_vals.append(float(eb.mean()))

            scale = float(np.median(ef + eb)) * 0.35 + 1e-4
            err_diff = np.clip((ef - eb) / scale, -4.0, 4.0)

            # Smooth boundary envelope: tapers error-weight smoothly to 0 near endpoints so keyframes never pop!
            ramp = max(0.02, cfg.boundary_ramp_frac)
            env_left = min(1.0, u / ramp)
            env_right = min(1.0, (1.0 - u) / ramp)
            interior_env = float(min(env_left, env_right))
            interior_env = interior_env * interior_env * (3.0 - 2.0 * interior_env)

            edge_bias = np.arctanh(np.clip(2.0 * u - 1.0, -0.999, 0.999))
            logits = (cfg.err_fusion_alpha * interior_env) * err_diff + cfg.time_fusion_alpha * edge_bias
            w_bwd_small = (1.0 / (1.0 + np.exp(-np.clip(logits, -14.0, 14.0)))).astype(np.float32)
            w_bwd = np.asarray(cv2.resize(w_bwd_small, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
            w_bwd = np.clip(w_bwd, 0.0, 1.0)[:, :, None]

            blended = fwd_out[t].astype(np.float32) * (1.0 - w_bwd) + bwd_out[t].astype(np.float32) * w_bwd
            results_by_idx[t] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)

        interval_stats.append(
            {
                "k0": k0,
                "k1": k1,
                "mean_fwd_patch_cost": round(float(np.mean(seg_err_fwd_vals)) if seg_err_fwd_vals else 0.0, 5),
                "mean_bwd_patch_cost": round(float(np.mean(seg_err_bwd_vals)) if seg_err_bwd_vals else 0.0, 5),
            }
        )

    k_last = kf_sorted[-1]
    if k_last < n - 1 and any(t > k_last for t in compute_set):
        max_trail = max(t for t in compute_set if t > k_last)
        trail_targets = list(range(k_last + 1, max_trail + 1))
        fwd_out, _ = _propagate_unidirectional_pass(
            workprint_work=workprint_work,
            kf_idx=k_last,
            kf_full_bgr=kfs_norm[k_last],
            target_indices=trail_targets,
            step_flows=fwd_step_flows,
            dis=dis,
            cfg=cfg,
            pass_seed_offset=16000,
        )
        for t, img in fwd_out.items():
            if t in compute_set:
                results_by_idx[t] = img
    elif k_last in compute_set and k_last not in results_by_idx:
        results_by_idx[k_last] = kfs_norm[k_last].copy()

    # Composite camera-tracked canonical static-architecture plate on low-motion non-flame regions
    if static_plate is not None and dyn_mask_full is not None and cam_shifts_full is not None:
        dm3 = dyn_mask_full[:, :, None]
        for t in sorted(results_by_idx.keys()):
            dx_t, dy_t = cam_shifts_full[t]
            if abs(dx_t) > 1e-3 or abs(dy_t) > 1e-3:
                mat = np.array([[1.0, 0.0, dx_t], [0.0, 1.0, dy_t]], dtype=np.float32)
                plate_t = np.asarray(
                    cv2.warpAffine(static_plate, mat, (tw, th), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
                    dtype=np.float32,
                )
            else:
                plate_t = static_plate.astype(np.float32)
            cur = results_by_idx[t].astype(np.float32)
            results_by_idx[t] = np.clip(cur * dm3 + plate_t * (1.0 - dm3) + 0.5, 0, 255).astype(np.uint8)

    # Preserve live 35mm practical flames from workprint wherever PatchMatch darkened/corrupted stochastic fire
    if cfg.preserve_workprint_flames:
        for idx in sorted(results_by_idx.keys()):
            results_by_idx[idx] = _preserve_live_workprint_flames(
                cand_bgr=results_by_idx[idx],
                wp_full_bgr=workprint_frames[idx],
            )

    # Apply occlusion-aware bidirectional flow-guided temporal consistency filter (removes costume/pedestal boil)
    computed_sorted = sorted(results_by_idx.keys())
    if cfg.temporal_consistency_strength > 0.0 and len(computed_sorted) >= 3:
        filtered = _apply_flow_guided_temporal_consistency(
            frames_full=[results_by_idx[i] for i in computed_sorted],
            workprint_work=workprint_work,
            fwd_step_flows=fwd_step_flows,
            bwd_step_flows=bwd_step_flows,
            ordered_indices=computed_sorted,
            strength=cfg.temporal_consistency_strength,
            photo_sigma=cfg.temporal_photo_sigma,
        )
        for idx, img in zip(computed_sorted, filtered, strict=True):
            results_by_idx[idx] = img

    ordered_indices = list(range(n)) if output_indices is None else list(output_indices)
    ordered_frames = [results_by_idx[idx] for idx in ordered_indices]

    diagnostics = {
        "method": "ebsynth_guided_patchmatch",
        "device": "cpu",
        "work_resolution": [ww, wh],
        "output_resolution": [tw, th],
        "pyramid_scales": list(cfg.pyramid_scales),
        "patch_size": cfg.patch_size,
        "pm_iters": cfg.pm_iters,
        "stabilize_static_architecture": cfg.stabilize_static_architecture,
        "temporal_consistency_strength": cfg.temporal_consistency_strength,
        "keyframe_indices": kf_sorted,
        "anchor_idx": anchor_idx,
        "output_frame_count": len(ordered_frames),
        "intervals": interval_stats,
    }
    return ordered_frames, diagnostics


def evaluate_motion_fidelity_rois(
    *,
    orig_frames: list[np.ndarray],
    cand_frames: list[np.ndarray],
    rois: dict[str, tuple[int, int, int, int]],
    eval_width: int = 640,
    frame_indices: list[int] | None = None,
    fps: int = 24,
) -> dict[str, Any]:
    """Compute per-ROI frame-by-frame optical-flow motion fidelity comparing candidate against original workprint."""
    if len(orig_frames) != len(cand_frames) or len(orig_frames) < 2:
        raise ValueError("orig_frames and cand_frames must have identical length >= 2")

    n = len(orig_frames)
    src_h, src_w = orig_frames[0].shape[:2]
    ew = min(src_w, max(64, eval_width))
    eh = max(32, round(ew * src_h / float(src_w)))
    sx = ew / float(src_w)
    sy = eh / float(src_h)

    scaled_rois = {
        name: (
            max(0, round(x0 * sx)),
            max(0, round(y0 * sy)),
            min(ew, max(round(x0 * sx) + 2, round(x1 * sx))),
            min(eh, max(round(y0 * sy) + 2, round(y1 * sy))),
        )
        for name, (x0, y0, x1, y1) in rois.items()
    }

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def to_gray_eval(img: np.ndarray) -> np.ndarray:
        res = cv2.resize(img, (ew, eh), interpolation=cv2.INTER_AREA if img.shape[1] >= ew else cv2.INTER_CUBIC)
        return clahe.apply(cv2.cvtColor(res, cv2.COLOR_BGR2GRAY))

    orig_grays = [to_gray_eval(f) for f in orig_frames]
    cand_grays = [to_gray_eval(f) for f in cand_frames]

    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    per_frame: list[dict[str, Any]] = []
    roi_orig_sp: dict[str, list[float]] = {k: [] for k in rois}
    roi_cand_sp: dict[str, list[float]] = {k: [] for k in rois}
    roi_cos: dict[str, list[float]] = {k: [] for k in rois}

    for i in range(n - 1):
        fo = np.asarray(dis.calc(orig_grays[i], orig_grays[i + 1], np.zeros((eh, ew, 2), dtype=np.float32)), dtype=np.float32)
        fc = np.asarray(dis.calc(cand_grays[i], cand_grays[i + 1], np.zeros((eh, ew, 2), dtype=np.float32)), dtype=np.float32)

        f_idx = frame_indices[i] if frame_indices is not None else i
        rec: dict[str, Any] = {"frame": int(f_idx), "sec": round(f_idx / float(fps), 3)}
        for name, (x0, y0, x1, y1) in scaled_rois.items():
            o_sub = fo[y0:y1, x0:x1]
            c_sub = fc[y0:y1, x0:x1]
            o_mag = np.linalg.norm(o_sub, axis=2)
            c_mag = np.linalg.norm(c_sub, axis=2)
            sp_o = float(np.mean(o_mag))
            sp_c = float(np.mean(c_mag))

            dot = float(np.sum(o_sub * c_sub))
            denom = float(np.sqrt(np.sum(o_sub * o_sub) * np.sum(c_sub * c_sub))) + 1e-6
            cos = float(np.clip(dot / denom, -1.0, 1.0))

            roi_orig_sp[name].append(sp_o)
            roi_cand_sp[name].append(sp_c)
            roi_cos[name].append(cos)
            rec[f"{name}_orig_sp"] = round(sp_o, 4)
            rec[f"{name}_cand_sp"] = round(sp_c, 4)
            rec[f"{name}_cos"] = round(cos, 4)
        per_frame.append(rec)

    summary: dict[str, Any] = {}
    for name in rois:
        o_arr = np.asarray(roi_orig_sp[name], dtype=np.float32)
        c_arr = np.asarray(roi_cand_sp[name], dtype=np.float32)
        cos_arr = np.asarray(roi_cos[name], dtype=np.float32)
        o_mean = float(np.mean(o_arr))
        c_mean = float(np.mean(c_arr))
        ratio = c_mean / max(1e-6, o_mean)
        if float(np.std(o_arr)) > 1e-6 and float(np.std(c_arr)) > 1e-6:
            corr = float(np.corrcoef(o_arr, c_arr)[0, 1])
        else:
            corr = 0.0
        summary[name] = {
            "orig_mean_speed_px": round(o_mean, 4),
            "cand_mean_speed_px": round(c_mean, 4),
            "speed_ratio_cand_over_orig": round(ratio, 4),
            "temporal_speed_corr": round(corr, 4),
            "mean_flow_cosine_sim": round(float(np.mean(cos_arr)), 4),
        }

    return {"eval_resolution": [ew, eh], "summary": summary, "per_frame": per_frame}


def build_three_panel_comparison_video(
    *,
    orig_frames: list[np.ndarray],
    current_frames: list[np.ndarray],
    new_frames: list[np.ndarray],
    output_path: Path,
    fps: int = 24,
    panel_width: int = 640,
    labels: tuple[str, str, str] = (
        "1. ORIGINAL WORKPRINT",
        "2. CURRENT v2 RECONSTRUCTION",
        "3. NEW SOURCE-DRIVEN EBSYNTH",
    ),
    zoom_roi: tuple[int, int, int, int] | None = None,
    start_frame_index: int = 0,
    audio_source_path: Path | None = None,
    audio_start_sec: float = 0.0,
    audio_duration_sec: float | None = None,
) -> dict[str, Any]:
    """Assemble a crisp 3-panel playable MP4 comparison video with optional synced zoomed row and original audio."""
    n = len(orig_frames)
    if len(current_frames) != n or len(new_frames) != n or n == 0:
        raise ValueError("All three frame lists must be non-empty and have identical lengths")

    src_h, src_w = orig_frames[0].shape[:2]
    pw = int(panel_width)
    ph = max(2, round(pw * src_h / float(src_w)))
    ph += ph % 2

    header_h = 34
    subbar_h = 26 if zoom_roi is not None else 0
    zoom_h = 0
    if zoom_roi is not None:
        zx0, zy0, zx1, zy1 = zoom_roi
        zw = max(2, zx1 - zx0)
        zh = max(2, zy1 - zy0)
        zoom_h = max(2, round(pw * zh / float(zw)))
        zoom_h += zoom_h % 2

    gap = 4
    total_w = pw * 3 + gap * 2
    total_w += total_w % 2
    total_h = header_h + ph + subbar_h + zoom_h
    total_h += total_h % 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = output_path.with_suffix(".tmp_noaudio.mp4")

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{total_w}x{total_h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_video),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    accent_colors = [(220, 210, 120), (80, 165, 255), (110, 235, 140)]

    for i in range(n):
        canvas = np.full((total_h, total_w, 3), 18, dtype=np.uint8)
        f_num = start_frame_index + i
        sec = f_num / float(fps)
        t_str = f"t={sec:05.2f}s  f={f_num:04d}"

        triple = (orig_frames[i], current_frames[i], new_frames[i])
        for col, (img, label, color) in enumerate(zip(triple, labels, accent_colors, strict=True)):
            x0 = col * (pw + gap)
            if img.shape[:2] != (src_h, src_w):
                img_aligned = cv2.resize(img, (src_w, src_h), interpolation=cv2.INTER_CUBIC)
            else:
                img_aligned = img
            full_tile = cv2.resize(img_aligned, (pw, ph), interpolation=cv2.INTER_AREA if src_w >= pw else cv2.INTER_CUBIC)
            canvas[header_h : header_h + ph, x0 : x0 + pw] = full_tile

            cv2.putText(
                canvas,
                label,
                (x0 + 10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                color,
                2,
                cv2.LINE_AA,
            )
            if col == 2:
                cv2.putText(
                    canvas,
                    t_str,
                    (x0 + pw - 195, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (235, 235, 235),
                    1,
                    cv2.LINE_AA,
                )

            if zoom_roi is not None:
                zx0, zy0, zx1, zy1 = zoom_roi
                bx0 = x0 + round(zx0 * pw / float(src_w))
                by0 = header_h + round(zy0 * ph / float(src_h))
                bx1 = x0 + round(zx1 * pw / float(src_w))
                by1 = header_h + round(zy1 * ph / float(src_h))
                cv2.rectangle(canvas, (bx0, by0), (bx1, by1), color, 1, cv2.LINE_AA)

                crop = img_aligned[zy0:zy1, zx0:zx1]
                zoom_tile = cv2.resize(crop, (pw, zoom_h), interpolation=cv2.INTER_CUBIC)
                zy_dst = header_h + ph + subbar_h
                canvas[zy_dst : zy_dst + zoom_h, x0 : x0 + pw] = zoom_tile
                cv2.putText(
                    canvas,
                    f"ZOOM DETAIL (puppets + brazier) - {t_str}",
                    (x0 + 10, header_h + ph + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (195, 195, 195),
                    1,
                    cv2.LINE_AA,
                )

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg encoding failed ({ret}): {stderr_bytes.decode('utf-8', errors='replace')}")

    if audio_source_path is not None:
        dur = audio_duration_sec if audio_duration_sec is not None else (n / float(fps))
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(tmp_video),
            "-ss",
            f"{audio_start_sec:.6f}",
            "-t",
            f"{dur:.6f}",
            "-i",
            str(audio_source_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        res = subprocess.run(mux_cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr}")
        tmp_video.unlink(missing_ok=True)
    else:
        if output_path.exists():
            output_path.unlink()
        tmp_video.replace(output_path)

    return {
        "output_path": str(output_path),
        "frame_count": n,
        "fps": fps,
        "width": total_w,
        "height": total_h,
        "has_audio": audio_source_path is not None,
    }


def reconstruct_practical_35mm_fire_zone(
    *,
    cand_frames: list[np.ndarray],
    workprint_frames: list[np.ndarray],
    fade_envelope: list[float] | None = None,
    frame_weights: list[float] | None = None,
    max_seed_y_frac: float = 1.0,
) -> list[np.ndarray]:
    """Reconstruct roaring practical brazier flames directly from workprint luminance via a 1982 35mm tungsten LUT.

    - Calibrated directly to approved Cloud Exp 01/02 (f=360/f=384) photographic golden-white 1982 tungsten fire
      (avoiding hyper-saturated neon-orange shifts and intra-shot colour jumps).
    - Normalizes dim fade-in frames by `fade_envelope` before core detection & LUT evaluation (re-applying exact
      fade gain afterward) so fading flames never drop out or fall back to raw PatchMatch edges.
    - Uses connected-component hysteresis growing from incandescent fire cores into the full upper smoky plume so
      translucent wisps (e.g. f=290, f=297, f=329) never expose synthetic 1px wireframe contours or dark cutouts.
    - Detects and repairs thin dark horizontal VHS tape-splice dropouts inside bright fire (e.g. f=320-321) using
      vertical + temporal continuity before LUT mapping.
    """
    n = len(cand_frames)
    if n == 0 or len(workprint_frames) != n:
        return [f.copy() for f in cand_frames]

    th, tw = cand_frames[0].shape[:2]
    rng = np.random.default_rng(1982)

    # Empirically calibrated 1982 35mm golden-amber tungsten-fire knots with smooth highlight shoulder
    xp = np.array([0.0, 0.12, 0.28, 0.48, 0.68, 0.85, 0.96, 1.0], dtype=np.float32)
    lut_b = np.array([0.0, 8.0, 24.0, 54.0, 98.0, 148.0, 202.0, 234.0], dtype=np.float32)
    lut_g = np.array([0.0, 18.0, 54.0, 114.0, 170.0, 212.0, 239.0, 250.0], dtype=np.float32)
    lut_r = np.array([0.0, 38.0, 106.0, 184.0, 230.0, 247.0, 253.0, 255.0], dtype=np.float32)

    # Use 1/4-resolution morphological masks for large frames (6x faster, identical after Gaussian feathering!)
    ds = 4 if tw >= 960 else 1
    dw, dh = max(32, tw // ds), max(16, th // ds)
    k_conn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, (35 // ds) | 1), max(3, (35 // ds) | 1)))
    k_plume = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, (33 // ds) | 1), max(3, (39 // ds) | 1)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, (75 // ds) | 1), max(5, (75 // ds) | 1)))
    min_core_area = max(60, 1200 // (ds * ds))
    k_vert_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))

    # Pre-compute normalized uint8 workprint luma per frame (tiny RAM footprint: ~1.5 MB/frame vs 18 MB float32 RGB!)
    wp_luma_u8: list[np.ndarray] = []
    gains: list[float] = []
    for idx, wp_raw in enumerate(workprint_frames):
        wp = wp_raw if wp_raw.shape[:2] == (th, tw) else cv2.resize(wp_raw, (tw, th), interpolation=cv2.INTER_CUBIC)
        g_fade = float(fade_envelope[idx]) if fade_envelope is not None and idx < len(fade_envelope) else 1.0
        g_fade = max(0.0, min(1.0, g_fade))
        gains.append(g_fade)
        wp_f = wp.astype(np.float32)
        if 0.08 <= g_fade < 0.99:
            wp_f = np.clip(wp_f / g_fade, 0.0, 255.0)
        luma = 0.114 * wp_f[:, :, 0] + 0.587 * wp_f[:, :, 1] + 0.299 * wp_f[:, :, 2]
        wp_luma_u8.append(np.clip(cv2.GaussianBlur(luma, (3, 3), 0.8) + 0.5, 0.0, 255.0).astype(np.uint8))

    out: list[np.ndarray] = []
    for idx, c_bgr in enumerate(cand_frames):
        fw = float(frame_weights[idx]) if frame_weights is not None and idx < len(frame_weights) else 1.0
        g_fade = gains[idx]
        if fw <= 0.001 or g_fade < 0.08:
            out.append(c_bgr.copy())
            continue

        wp_raw = workprint_frames[idx]
        wp = wp_raw if wp_raw.shape[:2] == (th, tw) else cv2.resize(wp_raw, (tw, th), interpolation=cv2.INTER_CUBIC)
        wp_eval = wp.astype(np.float32)
        if g_fade < 0.99:
            wp_eval = np.clip(wp_eval / g_fade, 0.0, 255.0)
        wp_clean = np.asarray(cv2.GaussianBlur(wp_eval, (3, 3), 0.8), dtype=np.float32)
        b, g, r = wp_clean[:, :, 0], wp_clean[:, :, 1], wp_clean[:, :, 2]
        wp_max = np.maximum(np.maximum(r, g), b)
        wp_luma = wp_luma_u8[idx].astype(np.float32)

        # 1. Incandescent roaring fire core seeds at 1/ds resolution (strictly high-luma white-hot fire in upper zone
        #    so metallic gold costumes in the lower half never false-trigger fire halation!)
        hot_seed = (
            ((wp_max > 212.0) & (r >= b - 8.0) & (g > 165.0))
            | ((wp_luma > 200.0) & (r >= b - 10.0) & (g > 165.0))
        ).astype(np.uint8)
        if 0.0 < max_seed_y_frac < 1.0:
            hot_seed[int(th * max_seed_y_frac) :, :] = 0
        hot_s = cv2.resize(hot_seed, (dw, dh), interpolation=cv2.INTER_AREA) if ds > 1 else hot_seed
        hot_s = (hot_s > 0).astype(np.uint8)
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(hot_s, k_conn, iterations=1), connectivity=8)
        core_cc_s = np.zeros((dh, dw), dtype=np.uint8)
        for lbl in range(1, num_lbl):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_core_area:
                core_cc_s[labels == lbl] = 255

        if not np.any(core_cc_s):
            out.append(c_bgr.copy())
            continue

        # 2. Hysteresis region-growing from core_cc into the ENTIRE connected flame + upper translucent smoke plume
        plume_cand = ((wp_luma > 26.0) & (r >= b - 8.0)).astype(np.uint8)
        plume_s = (cv2.resize(plume_cand, (dw, dh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) if ds > 1 else plume_cand
        plume_s = ((plume_s > 0) | (core_cc_s > 0)).astype(np.uint8)
        plume_conn = cv2.dilate(plume_s, k_plume, iterations=1)
        _p_num, p_labels, _, _ = cv2.connectedComponentsWithStats(plume_conn, connectivity=8)
        flame_cc_s = core_cc_s.copy()
        seed_plume_labels = {int(x) for x in np.unique(p_labels[core_cc_s > 0]) if int(x) > 0}
        for lbl in seed_plume_labels:
            flame_cc_s[p_labels == lbl] = 255

        # Generous feathered fire-zone mask covering full plume, outer wisps, and enclosed V-notches
        zone_dil_s = cv2.dilate(flame_cc_s, k_dil, iterations=1).astype(np.float32) / 255.0
        zone_mask_s = np.asarray(cv2.GaussianBlur(zone_dil_s, (max(5, (51 // ds) | 1), max(5, (51 // ds) | 1)), 16.0 / ds), dtype=np.float32)
        zone_dil = cv2.resize(zone_dil_s, (tw, th), interpolation=cv2.INTER_LINEAR) if ds > 1 else zone_dil_s
        zone_mask = cv2.resize(zone_mask_s, (tw, th), interpolation=cv2.INTER_LINEAR) if ds > 1 else zone_mask_s
        core_cc = cv2.resize(core_cc_s, (tw, th), interpolation=cv2.INTER_NEAREST) if ds > 1 else core_cc_s

        # 3. Physics-based horizontal VHS tape-splice / dropout suppressor inside fire zone (fixes consecutive f=320-321!)
        #    Stage A: 2D vertical closing (1x25) + horizontal line continuity (35x1) + 5-frame temporal support.
        #    Stage B: Row-profile splice-band inpainting across the fire bounding box — catches thicker 5-8px horizontal
        #             splice cuts (f=320 upper bar) by vertically interpolating intact rows directly above & below!
        v_ref = cv2.morphologyEx(wp_luma, cv2.MORPH_CLOSE, k_vert_close)
        drop = np.maximum(0.0, v_ref - wp_luma)
        horiz_drop = np.asarray(cv2.boxFilter(drop, ddepth=-1, ksize=(35, 1)), dtype=np.float32)
        splice_strength = np.clip((drop - 3.0) / 9.0, 0.0, 1.0) * np.clip((horiz_drop - 1.5) / 5.0, 0.0, 1.0)
        nb_candidates = [wp_luma_u8[k].astype(np.float32) for k in (idx - 2, idx - 1, idx + 1, idx + 2) if 0 <= k < n]
        if nb_candidates:
            stacked_nb = np.sort(np.stack(nb_candidates, axis=0), axis=0)
            nb_clean = stacked_nb[max(0, len(nb_candidates) - 2)].astype(np.float32)
            temp_drop = np.clip((nb_clean - wp_luma - 3.5) / 10.0, 0.0, 1.0)
            splice_mask = np.clip(np.maximum(splice_strength, temp_drop * np.clip(horiz_drop / 3.5, 0.0, 1.0)), 0.0, 1.0)
            rep_luma = np.maximum(v_ref, 0.65 * v_ref + 0.35 * nb_clean)
        else:
            splice_mask = splice_strength
            rep_luma = v_ref

        # Stage B: Row-wise horizontal splice-bar detector inside the flame bounding box (eliminates thick horizontal cuts!)
        f_ys, f_xs = np.where(core_cc > 0)
        if len(f_ys) > 0:
            fy0 = max(0, int(f_ys.min()) - 40)
            fy1 = min(th, int(f_ys.max()) + 10)
            fx0 = max(0, int(f_xs.min()) - 40)
            fx1 = min(tw, int(f_xs.max()) + 40)
            row_prof = wp_luma[fy0:fy1, fx0:fx1].mean(axis=1)
            if len(row_prof) >= 15:
                # Compare each row against vertical 25-row morphological closing of the row profile
                prof_2d = row_prof.reshape(-1, 1).astype(np.float32)
                prof_closed = cv2.morphologyEx(prof_2d, cv2.MORPH_CLOSE, np.ones((25, 1), dtype=np.uint8)).ravel()
                row_dip = prof_closed - row_prof
                # A true horizontal splice bar creates a sharp local row dip (>6.0 luma) spanning the fire width
                bad_rows = row_dip > 5.5
                if np.any(bad_rows):
                    # Expand bad_rows by +-3 px vertically to cover soft VHS ringing edges around the splice
                    bad_exp = cv2.dilate(bad_rows.astype(np.uint8).reshape(-1, 1), np.ones((7, 1), dtype=np.uint8)).ravel() > 0
                    good_idx = np.where(~bad_exp)[0]
                    if len(good_idx) >= 4:
                        bad_idx = np.where(bad_exp)[0]
                        for bi in bad_idx:
                            # Linearly interpolate luma vertically across the horizontal splice gap from nearest intact rows!
                            above_i = good_idx[good_idx < bi]
                            below_i = good_idx[good_idx > bi]
                            if len(above_i) > 0 and len(below_i) > 0:
                                y_a, y_b = int(above_i[-1]), int(below_i[0])
                                alpha_y = (bi - y_a) / float(y_b - y_a)
                                interp_row = (1.0 - alpha_y) * wp_luma[fy0 + y_a, fx0:fx1] + alpha_y * wp_luma[fy0 + y_b, fx0:fx1]
                                rep_luma[fy0 + bi, fx0:fx1] = np.maximum(rep_luma[fy0 + bi, fx0:fx1], interp_row)
                                splice_mask[fy0 + bi, fx0:fx1] = 1.0

        splice_mask = cv2.dilate(splice_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)), iterations=1)
        splice_mask = np.asarray(cv2.GaussianBlur(splice_mask * (zone_dil > 0.05).astype(np.float32), (5, 5), 1.2), dtype=np.float32)
        wp_luma = wp_luma * (1.0 - splice_mask) + rep_luma * splice_mask
        r_rep = np.maximum(r, wp_luma + 16.0)
        r = r * (1.0 - splice_mask) + r_rep * splice_mask

        # 4. Estimate clean dark stone corridor background directly beneath the flame zone
        non_flame_rock = (zone_dil < 0.1) & (wp_luma < 75.0)
        cand_f = c_bgr.astype(np.float32)
        if np.any(non_flame_rock):
            rock_b = float(np.percentile(cand_f[:, :, 0][non_flame_rock], 35.0))
            rock_g = float(np.percentile(cand_f[:, :, 1][non_flame_rock], 35.0))
            rock_r = float(np.percentile(cand_f[:, :, 2][non_flame_rock], 35.0))
        else:
            rock_b, rock_g, rock_r = 14.0, 19.0, 24.0
        dark_rock = np.empty_like(cand_f)
        dark_rock[:, :, 0] = rock_b
        dark_rock[:, :, 1] = rock_g
        dark_rock[:, :, 2] = rock_r
        cand_low = np.asarray(cv2.GaussianBlur(cand_f, (31, 31), 10.0), dtype=np.float32)
        clean_bg = np.minimum(cand_low, dark_rock * 1.45)

        # 5. Continuous photographic fire + silky volumetric smoke falloff (eliminates flat posterized smoke at f=328-329!):
        #    Dissolve flat 8x8 VHS MPEG macroblocks ONLY in the dim translucent smoke band (v_base < 0.48) via wide
        #    volumetric Gaussian diffusion + temporal neighbor smoke smoothing while keeping bright fire cores crisp!
        warm_gate = np.maximum(
            np.clip((r - b - 6.0) / 28.0, 0.0, 1.0),
            np.clip((wp_luma - 120.0) / 48.0, 0.0, 1.0),
        )
        v_base = np.clip((wp_luma - 44.0) / 196.0, 0.0, 1.0)
        v_blur = np.asarray(cv2.GaussianBlur(v_base, (9, 9), 2.4), dtype=np.float32)
        v_crisp = np.clip(v_base + 0.30 * (v_base - v_blur), 0.0, 1.0)
        v_emit = v_crisp * (0.04 + 0.96 * np.power(warm_gate, 0.90))

        # Volumetric smoke diffusion on mid-dark smoky fringes (fixes 8x8 flat matte-brown blocks on f=328-329!)
        smoke_band = np.clip((0.48 - v_base) / 0.24, 0.0, 1.0)
        v_smoke_soft = np.asarray(cv2.GaussianBlur(v_emit, (25, 25), 7.0), dtype=np.float32)
        if 0 < idx < n - 1:
            nb_smoke_luma = 0.5 * (wp_luma_u8[idx - 1].astype(np.float32) + wp_luma_u8[idx + 1].astype(np.float32))
            v_nb_smoke = np.clip((nb_smoke_luma - 44.0) / 196.0, 0.0, 1.0) * (0.04 + 0.96 * np.power(warm_gate, 0.90))
            v_nb_soft = np.asarray(cv2.GaussianBlur(v_nb_smoke, (25, 25), 7.0), dtype=np.float32)
            v_smoke_soft = 0.62 * v_smoke_soft + 0.38 * v_nb_soft
        # Gently attenuate low-chroma dim smoke so dark olive-grey soot fades transparently into dark stone
        v_smoke_soft *= (0.45 + 0.55 * warm_gate)
        v_combined = v_emit * (1.0 - smoke_band) + v_smoke_soft * smoke_band
        v_smooth = np.asarray(cv2.GaussianBlur(v_combined, (5, 5), 1.1), dtype=np.float32)
        v_norm = np.clip(np.power(v_smooth, 1.24), 0.0, 1.0)

        # Evaluate empirically calibrated 1982 photographic golden-amber tungsten LUT
        fb = np.interp(v_norm, xp, lut_b).astype(np.float32)
        fg = np.interp(v_norm, xp, lut_g).astype(np.float32)
        fr = np.interp(v_norm, xp, lut_r).astype(np.float32)
        fire_rgb = np.stack([fb, fg, fr], axis=2) * g_fade

        # Authentic 35mm optical halation (soft warm golden-amber bloom around bright fire tongues)
        halation = np.asarray(cv2.GaussianBlur(fire_rgb, (37, 37), 12.0), dtype=np.float32)
        fire_glow = np.clip(fire_rgb + halation * 0.22, 0.0, 255.0)

        # Screen-blend photographic fire over clean deep rock background + organic 35mm grain
        bg_n = clean_bg / 255.0
        fg_n = fire_glow / 255.0
        screened = (1.0 - (1.0 - bg_n) * (1.0 - fg_n)) * 255.0
        # Subtle multi-scale organic 35mm film grain inside fire & smoke so dark smoke never looks flat/cel-shaded
        grain_fine = rng.normal(0.0, 2.2, size=(th, tw, 1)).astype(np.float32)
        grain_soft = np.asarray(cv2.GaussianBlur(rng.normal(0.0, 3.0, size=(th, tw, 1)).astype(np.float32), (5, 5), 1.1), dtype=np.float32)[:, :, None]
        screened = np.clip(screened + grain_fine + grain_soft, 0.0, 255.0)

        # Protect the solid foreground iron brazier bowl below the flame base (y below core seed bottom)
        seed_ys = np.where(core_cc > 0)[0]
        bowl_protect = np.ones((th, tw), dtype=np.float32)
        if len(seed_ys) > 0:
            y_base = int(np.percentile(seed_ys, 97.0))
            yy = np.arange(th, dtype=np.float32)[:, None]
            bowl_protect = np.clip((float(y_base + 14) - yy) / 28.0, 0.0, 1.0) * np.ones((1, tw), dtype=np.float32)

        # Cover both bright flame AND smoky wisps + any stray wireframe outline in candidate inside the plume zone
        cand_max = np.max(cand_f, axis=2)
        active_fire = np.clip(np.maximum(v_smooth * 3.2, (cand_max - 22.0) / 38.0), 0.0, 1.0)
        active_fire = np.asarray(cv2.GaussianBlur(active_fire, (17, 17), 4.5), dtype=np.float32)

        blend = (zone_mask * active_fire * bowl_protect * fw)[:, :, None]
        merged = cand_f * (1.0 - blend) + screened * blend
        out.append(np.clip(merged + 0.5, 0.0, 255.0).astype(np.uint8))

    return out


__all__ = [
    "EbSynthConfig",
    "apply_multiframe_flow_detail_stabilizer",
    "build_three_panel_comparison_video",
    "evaluate_motion_fidelity_rois",
    "propagate_ebsynth_sequence",
    "reconstruct_practical_35mm_fire_zone",
]
