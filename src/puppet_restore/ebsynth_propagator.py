"""Genuine source-performance-driven EbSynth-style multi-scale guided PatchMatch propagator.

Implements Jamriska et al. (SIGGRAPH 2019) style example-based video synthesis on CPU:
- Every original workprint frame T(t) directly drives pixel-level correspondence via
  multi-channel guides (denoised CIELAB appearance + Sobel structural edges + local
  sequential motion prior + temporal style coherence).
- Vectorized PyTorch-CPU multi-scale guided PatchMatch (jump-flood neighbor propagation
  + multi-radius random search + exact batched multi-tap 5x5 patch cost evaluation)
  with overlapping 3x3 error-weighted patch voting synthesis.
- Bidirectional propagation (forward from k_prev, backward from k_next) fused pixel-wise
  by actual patch matching error rather than endpoint-to-endpoint morphing or global u(t).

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

from puppet_restore.hybrid_reconstruct_30s import _match_lab_global


@dataclass(frozen=True)
class EbSynthConfig:
    """Configuration for multi-scale CPU guided PatchMatch propagation."""

    work_width: int = 640
    pyramid_scales: tuple[float, ...] = (0.25, 0.5, 1.0)
    patch_size: int = 5
    pm_iters: int = 4
    w_luma: float = 1.4
    w_chroma: float = 0.9
    w_edge: float = 2.6
    w_temp: float = 1.1
    w_pos: float = 0.015
    pos_radius_px: float = 18.0
    vote_temperature: float = 0.04
    err_fusion_alpha: float = 2.8
    time_fusion_alpha: float = 1.6
    bilateral_d: int = 5
    bilateral_sigma_color: float = 16.0
    bilateral_sigma_space: float = 3.0
    grain_diff_low: float = 1.1
    grain_diff_high: float = 3.0
    grain_mag_low: float = 0.28
    grain_mag_high: float = 0.75
    lab_harmonize_strength: float = 0.50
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


def _extract_guide_tensor(frame_bgr: np.ndarray, target_hw: tuple[int, int], cfg: EbSynthConfig) -> torch.Tensor:
    """Extract 5-channel guide tensor [1, 5, H, W]: [L_clahe, a, b, sobel_x, sobel_y] on CPU."""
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
    l_eq = clahe.apply(lab[:, :, 0]).astype(np.float32) / 255.0
    a_ch = (lab[:, :, 1].astype(np.float32) - 128.0) / 128.0
    b_ch = (lab[:, :, 2].astype(np.float32) - 128.0) / 128.0

    gx = cv2.Sobel(l_eq, cv2.CV_32F, 1, 0, ksize=3) * 0.5
    gy = cv2.Sobel(l_eq, cv2.CV_32F, 0, 1, ksize=3) * 0.5

    stacked = np.stack([l_eq, a_ch, b_ch, gx, gy], axis=0).astype(np.float32)
    return torch.from_numpy(stacked).unsqueeze(0)  # [1, 5, H, W] on CPU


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
    """Convert pixel-space NNF [B, H, W, 2] (sx, sy) to grid_sample normalized coords in [-1, 1]."""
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
    return torch.stack([xx, yy], dim=-1).unsqueeze(0)  # [1, H, W, 2]


def _precompute_shifted_target_batch(
    tensor: torch.Tensor,
    offsets: list[tuple[int, int]],
) -> torch.Tensor:
    """Pre-shift target tensor [1, C, H, W] for all K (dx, dy) patch taps -> [K, C, H, W]."""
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
    return torch.cat(slices, dim=0).contiguous()  # [K, C, H, W]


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
    """Evaluate exact per-pixel K-tap patch matching energy [1, H, W] in ONE batched grid_sample call."""
    _, h, w, _ = nnf_xy.shape
    # nnf_xy: [1, H, W, 2], offsets_xy: [K, 1, 1, 2] -> [K, H, W, 2]
    shifted = nnf_xy + offsets_xy
    shifted[..., 0].clamp_(0.0, float(w - 1))
    shifted[..., 1].clamp_(0.0, float(h - 1))

    grid = _nnf_to_norm_grid(shifted, h, w)  # [K, H, W, 2]
    sampled = F.grid_sample(feat_k_rep, grid, mode="bilinear", padding_mode="border", align_corners=True)
    diff = sampled - feat_t_taps  # [K, C, H, W]
    # Weighted mean across K taps and sum across channels -> [1, H, W]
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
    """Run vectorized jump-flood + multi-radius random-search guided PatchMatch at one pyramid scale."""
    _, _, h, w = guide_t.shape
    radius = max(1, cfg.patch_size // 2)
    if is_finest_scale and w >= 320:
        # 5-tap 5x5 cross stencil at finest high-res scale (already initialized from 0.5x NNF)
        offsets = [(0, 0), (-radius, 0), (radius, 0), (0, -radius), (0, radius)]
        level_iters = max(2, cfg.pm_iters - 2)
    else:
        # Full 9-tap 5x5 patch footprint on coarse/mid scales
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

    # Concatenate guide [5ch] + optional temporal style [3ch] into a single batched tensor
    if style_adv is not None and cfg.w_temp > 0.0:
        feat_k = torch.cat([guide_k, style_k], dim=1)  # [1, 8, H, W]
        feat_t = torch.cat([guide_t, style_adv], dim=1)
        w_s = cfg.w_temp / 3.0
        chan_weights = torch.tensor(
            [cfg.w_luma, cfg.w_chroma, cfg.w_chroma, cfg.w_edge, cfg.w_edge, w_s, w_s, w_s],
            dtype=torch.float32,
        ).view(1, 8, 1, 1)
    else:
        feat_k = guide_k
        feat_t = guide_t
        chan_weights = torch.tensor(
            [cfg.w_luma, cfg.w_chroma, cfg.w_chroma, cfg.w_edge, cfg.w_edge],
            dtype=torch.float32,
        ).view(1, 5, 1, 1)

    feat_k_rep = feat_k.expand(k_taps, -1, -1, -1)
    feat_t_taps = _precompute_shifted_target_batch(feat_t, offsets)
    pos_scale_sq = float(max(4.0, (cfg.pos_radius_px * scale_factor) ** 2))

    # Pick pixel-wise best across all initial candidates (coarse NNF, advected, direct flow, identity)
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

    for it in range(level_iters):
        # 1. Vectorized shifted-neighbor propagation (jump-flood)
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
                better = c_cost < best_cost
                best_cost = torch.where(better, c_cost, best_cost)
                best_nnf = torch.where(better.unsqueeze(-1), cand, best_nnf)

        # 2. Multi-radius random search (tracks independent puppet articulation & brazier flames)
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
            better = c_cost < best_cost
            best_cost = torch.where(better, c_cost, best_cost)
            best_nnf = torch.where(better.unsqueeze(-1), cand, best_nnf)

    return best_nnf, best_cost


@torch.no_grad()
def _vote_style_from_nnf(
    style_k: torch.Tensor,
    nnf_xy: torch.Tensor,
    cost_map: torch.Tensor,
    *,
    temperature: float = 0.04,
) -> torch.Tensor:
    """Synthesize target frame via overlapping 3x3 error-weighted EbSynth patch voting.

    On coherent moving regions where NNF(p - d) + d == NNF(p), all 9 votes sample the exact
    same sub-pixel coordinate in style_k (zero blur). On disocclusion seams, low-error patches
    dominate cleanly without rubber-sheet stretching.
    """
    _, _, h, w = style_k.shape
    cost_min = -F.max_pool2d(-cost_map.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    rel_cost = (cost_map - cost_min).clamp_(0.0, 20.0)
    base_weight = torch.exp(-rel_cost / max(1e-4, temperature))  # [1, H, W]

    offsets = [
        (-1, -1, 0.5),
        (0, -1, 0.75),
        (1, -1, 0.5),
        (-1, 0, 0.75),
        (0, 0, 1.0),
        (1, 0, 0.75),
        (-1, 1, 0.5),
        (0, 1, 0.75),
        (1, 1, 0.5),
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
        samp = F.grid_sample(style_k, grid, mode="bilinear", padding_mode="border", align_corners=True)
        w_4d = n_w.unsqueeze(1)
        accum.add_(samp * w_4d)
        w_sum.add_(w_4d)

    return (accum / w_sum.clamp_(min=1e-6)).clamp_(0.0, 1.0)


def _upscale_nnf_tensor(nnf_xy: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Upscale pixel-space NNF [1, Hs, Ws, 2] to [1, Ht, Wt, 2] scaling coordinates accurately."""
    _, hs, ws, _ = nnf_xy.shape
    ht, wt = target_hw
    if (hs, ws) == (ht, wt):
        return nnf_xy
    nnf_chw = nnf_xy.permute(0, 3, 1, 2)  # [1, 2, Hs, Ws]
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
    """Convert backward optical flow (dst -> src) at arbitrary size into pixel-space NNF [1, Ht, Wt, 2]."""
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
    """Advect previous frame's NNF along frame-to-frame workprint flow T(t) -> T(t-1)."""
    _, h, w, _ = prev_nnf_xy.shape
    warp_xy = _flow_np_to_nnf_tensor(step_flow_np, (h, w))
    grid = _nnf_to_norm_grid(warp_xy, h, w)
    prev_chw = prev_nnf_xy.permute(0, 3, 1, 2)
    adv_chw = F.grid_sample(prev_chw, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return _clamp_nnf(adv_chw.permute(0, 2, 3, 1), h, w)


def _advect_style_by_flow(prev_style: torch.Tensor, step_flow_np: np.ndarray) -> torch.Tensor:
    """Advect previous synthesized style frame [1, 3, H, W] along workprint flow T(t) -> T(t-1)."""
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
    """Transfer full-resolution keyframe texture using upscaled NNF + 3x3 error-weighted patch voting."""
    th, tw = kf_full_bgr.shape[:2]
    style_full = _bgr_to_style_tensor(kf_full_bgr, (th, tw))
    nnf_full = _upscale_nnf_tensor(nnf_work_xy, (th, tw))
    cost_full = _upscale_cost_tensor(cost_work, (th, tw))
    voted = _vote_style_from_nnf(style_full, nnf_full, cost_full, temperature=temperature)
    arr = np.transpose(voted.squeeze(0).numpy(), (1, 2, 0))
    return np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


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

            best_nnf, best_cost = _guided_patchmatch_level(
                guide_t=guide_t,
                guide_k=kf_guides[lvl],
                style_k=kf_styles[lvl],
                style_adv=style_adv,
                init_candidates=candidates,
                prior_xy=nnf_adv_lvl,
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

    kfs_norm: dict[int, np.ndarray] = {}
    anchor_bgr = cv2.resize(first_kf, (tw, th), interpolation=cv2.INTER_CUBIC)
    for k in kf_sorted:
        kf = keyframes[k]
        if kf.shape[:2] != (th, tw):
            kf = cv2.resize(kf, (tw, th), interpolation=cv2.INTER_CUBIC)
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

    wanted_set = set(range(n)) if output_indices is None else set(output_indices)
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
    if k_first > 0 and any(t < k_first for t in wanted_set):
        lead_targets = list(range(k_first - 1, -1, -1))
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
            if t in wanted_set:
                results_by_idx[t] = img

    for seg_i in range(len(kf_sorted) - 1):
        k0, k1 = kf_sorted[seg_i], kf_sorted[seg_i + 1]
        if not any(k0 <= t <= k1 for t in wanted_set):
            continue

        span = k1 - k0
        seg_wanted = [t for t in wanted_set if k0 < t < k1]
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

        if k0 in wanted_set:
            results_by_idx[k0] = kfs_norm[k0].copy()
        if k1 in wanted_set:
            results_by_idx[k1] = kfs_norm[k1].copy()

        seg_err_fwd_vals: list[float] = []
        seg_err_bwd_vals: list[float] = []

        for t in range(k0 + 1, k1):
            if t not in wanted_set:
                continue
            u = float(t - k0) / float(span)

            ef = np.asarray(cv2.GaussianBlur(fwd_costs[t], (0, 0), 3.0), dtype=np.float32)
            eb = np.asarray(cv2.GaussianBlur(bwd_costs[t], (0, 0), 3.0), dtype=np.float32)
            seg_err_fwd_vals.append(float(ef.mean()))
            seg_err_bwd_vals.append(float(eb.mean()))

            scale = float(np.median(ef + eb)) * 0.35 + 1e-4
            err_diff = np.clip((ef - eb) / scale, -4.0, 4.0)

            edge_bias = np.arctanh(np.clip(2.0 * u - 1.0, -0.985, 0.985))
            logits = cfg.err_fusion_alpha * err_diff + cfg.time_fusion_alpha * edge_bias
            w_bwd_small = (1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))).astype(np.float32)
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
    if k_last < n - 1 and any(t > k_last for t in wanted_set):
        trail_targets = list(range(k_last + 1, n))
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
            if t in wanted_set:
                results_by_idx[t] = img
    elif k_last in wanted_set and k_last not in results_by_idx:
        results_by_idx[k_last] = kfs_norm[k_last].copy()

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


__all__ = [
    "EbSynthConfig",
    "build_three_panel_comparison_video",
    "evaluate_motion_fidelity_rois",
    "propagate_ebsynth_sequence",
]
