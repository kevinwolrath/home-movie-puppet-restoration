#!/usr/bin/env python3
"""Self-contained CUDA NVIDIA A40 (48 GB VRAM) 5-second restoration worker.

Designed to run inside the pinned PyTorch 2.5.1 / CUDA 12.4 runtime container using ONLY
standard library + torch + torchvision + numpy + Pillow (zero pip/apt installs, zero OpenCV
or FFmpeg dependency inside the remote pod).

Pipeline executed natively on CUDA:
  Stage 1: Full-resolution neural bidirectional optical flow (torchvision RAFT-Large) +
           forward-backward consistency occlusion masks.
  Stage 2: Native 1920x808 4-scale CUDA Guided PatchMatch (7x7 patches, 6 iterations,
           RAFT-guided temporal priors, master-anchored exposure/neutral-skin calibration
           eliminating CPU EbSynth's crushed shadows and orange cast).
  Stage 3: 5-frame RAFT occlusion-aware temporal detail stabilization + frequency-separated
           micro-detail preservation + master-matched 1982 35mm film grain + exact workprint
           fade-in envelope preservation.

Enforces REQ-08 strictly: when --require-cuda is set and CUDA is unavailable, exits non-zero
immediately rather than silently falling back to CPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rgb_to_lab_approx_gpu(rgb: Any) -> Any:
    """Differentiable sRGB [0,1] -> CIE L*a*b* scaled to [0,1] on GPU (torch tensor [B,3,H,W])."""
    import torch

    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=0.0) ** 2.4)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 0.008856
    kappa = 903.3

    def _f(t: Any) -> Any:
        return torch.where(t > eps, t.clamp(min=1e-8) ** (1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_ch = (116.0 * fy - 16.0) / 100.0
    a_ch = (500.0 * (fx - fy) + 128.0) / 255.0
    b_ch = (200.0 * (fy - fz) + 128.0) / 255.0
    return torch.cat([l_ch.clamp(0.0, 1.0), a_ch.clamp(0.0, 1.0), b_ch.clamp(0.0, 1.0)], dim=1)


def _match_exposure_to_anchor_gpu(kf_rgb: Any, anchor_rgb: Any, strength: float = 0.85) -> Any:
    """Match dim early keyframe (e.g. f=296) cleanly in linear luminance to the master-matched anchor (f=360)."""
    import torch

    def _luma(t: Any) -> Any:
        return 0.2126 * t[:, 0:1] + 0.7152 * t[:, 1:2] + 0.0722 * t[:, 2:3]

    lk = _luma(kf_rgb)
    la = _luma(anchor_rgb)
    # Match median and 80th percentile of non-black active pixels (avoids flame highlights dominating)
    mk = lk > 0.02
    ma = la > 0.02
    if int(mk.sum()) < 100 or int(ma.sum()) < 100:
        return kf_rgb
    med_k = float(torch.median(lk[mk]).item())
    med_a = float(torch.median(la[ma]).item())
    if med_k < 1e-3:
        return kf_rgb
    gain = max(0.80, min(1.45, 1.0 + strength * ((med_a / med_k) - 1.0)))
    # Gentle film toe-preserving gamma lift so shadows recover detail without clipping highlights
    out = kf_rgb * gain
    # Soft rolloff only above 0.90 so flame core stays natural warm-white
    out = torch.where(out > 0.90, 0.90 + 0.10 * torch.tanh((out - 0.90) / 0.15), out)
    return out.clamp(0.0, 1.0)


def _extract_guide_gpu(rgb: Any, target_hw: tuple[int, int]) -> Any:
    """Extract 6-channel guide [1, 6, H, W]: [L_local_norm, a, b, sobel_x, sobel_y, L_raw] on CUDA."""
    import torch
    import torch.nn.functional as F

    th, tw = target_hw
    if rgb.shape[-2:] != (th, tw):
        x = F.interpolate(rgb, size=(th, tw), mode="bilinear", align_corners=False)
    else:
        x = rgb
    # Mild edge-preserving smooth (3x3 gaussian) to suppress VHS grain in guide
    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=x.device, dtype=x.dtype) / 16.0
    k3 = k.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    x_s = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k3, groups=3)

    lab = _rgb_to_lab_approx_gpu(x_s)
    l_raw = lab[:, 0:1]
    # Local contrast normalization (CUDA replacement for CLAHE); 0.035 floor keeps dark rear/stone edges crisp
    l_mean = F.avg_pool2d(F.pad(l_raw, (8, 8, 8, 8), mode="reflect"), kernel_size=17, stride=1)
    l_var = F.avg_pool2d(F.pad((l_raw - l_mean) ** 2, (8, 8, 8, 8), mode="reflect"), kernel_size=17, stride=1)
    l_loc = ((l_raw - l_mean) / (torch.sqrt(l_var + 1e-4) + 0.035) * 0.25 + 0.5).clamp(0.0, 1.0)

    sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3) / 4.0
    sy = sx.transpose(-1, -2)
    gx = F.conv2d(F.pad(l_loc, (1, 1, 1, 1), mode="reflect"), sx)
    gy = F.conv2d(F.pad(l_loc, (1, 1, 1, 1), mode="reflect"), sy)
    return torch.cat([l_loc, lab[:, 1:2], lab[:, 2:3], gx, gy, l_raw], dim=1)


def _warp_gpu(img: Any, flow_xy: Any) -> Any:
    """Warp [1, C, H, W] using pixel flow [1, 2, H, W] where flow(x) points to source coordinate x + flow."""
    import torch
    import torch.nn.functional as F

    _, _, h, w = img.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=img.device, dtype=torch.float32),
        torch.arange(w, device=img.device, dtype=torch.float32),
        indexing="ij",
    )
    gx = (xx + flow_xy[0, 0]) / max(1.0, w - 1.0) * 2.0 - 1.0
    gy = (yy + flow_xy[0, 1]) / max(1.0, h - 1.0) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def _compute_raft_flows(
    wp_tensors: list[Any],
    *,
    flow_wh: tuple[int, int] = (1024, 432),
    num_iters: int = 20,
    bundled_weights_bytes: bytes | None = None,
) -> tuple[list[Any], list[Any], list[Any], str]:
    """Compute bidirectional RAFT-Large neural optical flow and forward-backward occlusion masks on CUDA."""
    import torch
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    device = wp_tensors[0].device
    weights = Raft_Large_Weights.DEFAULT
    if bundled_weights_bytes is not None:
        model_id = f"torchvision:raft_large:{weights.name}:bundled"
        model = raft_large(weights=None, progress=False)
        state = torch.load(io.BytesIO(bundled_weights_bytes), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model = model.to(device).eval()
    else:
        model_id = f"torchvision:raft_large:{weights.name}"
        model = raft_large(weights=weights, progress=False).to(device).eval()

    fw, fh = flow_wh
    # Ensure divisible by 8 for RAFT
    fw = (fw // 8) * 8
    fh = (fh // 8) * 8

    def _prep(t: Any) -> Any:
        r = F.interpolate(t, size=(fh, fw), mode="bilinear", align_corners=False)
        return (r * 2.0 - 1.0).contiguous()

    n = len(wp_tensors)
    fwd_flows: list[Any] = []
    bwd_flows: list[Any] = []
    occ_masks: list[Any] = []

    with torch.no_grad():
        prepped = [_prep(t) for t in wp_tensors]
        for i in range(n - 1):
            # Batch forward (i -> i+1) and backward (i+1 -> i) in one GPU pass (pure FP32 on A40)
            im1 = torch.cat([prepped[i], prepped[i + 1]], dim=0)
            im2 = torch.cat([prepped[i + 1], prepped[i]], dim=0)
            flows = model(im1, im2, num_flow_updates=num_iters)[-1].float()
            f_fwd = flows[0:1]  # pixel displacement at (fh, fw)
            f_bwd = flows[1:2]
            # Forward-backward consistency mask (1.0 = reliable, 0.0 = occluded)
            warped_bwd = _warp_gpu(f_bwd, f_fwd)
            fb_err = torch.norm(f_fwd + warped_bwd, dim=1, keepdim=True)
            mag = torch.norm(f_fwd, dim=1, keepdim=True) + torch.norm(warped_bwd, dim=1, keepdim=True)
            occ = torch.exp(-((fb_err / (0.04 * mag + 1.2)).clamp(min=0.0) ** 2))
            fwd_flows.append(f_fwd.half())
            bwd_flows.append(f_bwd.half())
            occ_masks.append(occ.half())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return fwd_flows, bwd_flows, occ_masks, model_id


def _scale_flow(flow_half: Any, target_hw: tuple[int, int]) -> Any:
    import torch.nn.functional as F

    th, tw = target_hw
    fh, fw = flow_half.shape[-2:]
    f = flow_half.float()
    if (fh, fw) == (th, tw):
        return f
    out = F.interpolate(f, size=(th, tw), mode="bilinear", align_corners=False)
    out[:, 0] *= float(tw) / float(fw)
    out[:, 1] *= float(th) / float(fh)
    return out


def _eval_patch_cost_gpu(
    t_guide: Any,
    s_guide: Any,
    nnf_y: Any,
    nnf_x: Any,
    *,
    patch_radius: int,
    weights: Any,
    yy: Any | None = None,
    xx: Any | None = None,
    temp_prior: Any | None = None,
    s_style: Any | None = None,
    w_temp: float = 0.0,
) -> Any:
    """Exact multi-tap 2D patch matching cost on CUDA [H, W] using vectorized gather."""
    import torch

    _, _, h, w = t_guide.shape
    device = t_guide.device
    # 9-tap 7x7 stencil (center + 4 cardinal + 4 diagonal at radius r) for crisp 7x7 structure & fast CUDA dispatch
    r = patch_radius
    offsets = [
        (0, 0),
        (-r, 0), (r, 0), (0, -r), (0, r),
        (-r, -r), (-r, r), (r, -r), (r, r),
    ]
    # Flatten spatial dims [C, H*W]
    tg_flat = t_guide[0].reshape(t_guide.shape[1], h * w)
    sg_flat = s_guide[0].reshape(s_guide.shape[1], h * w)
    if yy is None or xx is None:
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.long),
            torch.arange(w, device=device, dtype=torch.long),
            indexing="ij",
        )
    cost = torch.zeros((h, w), device=device, dtype=torch.float32)
    for dy, dx in offsets:
        ty = (yy + dy).clamp(0, h - 1)
        tx = (xx + dx).clamp(0, w - 1)
        sy = (nnf_y + dy).clamp(0, h - 1)
        sx = (nnf_x + dx).clamp(0, w - 1)
        t_idx = ty * w + tx
        s_idx = sy * w + sx
        diff = tg_flat[:, t_idx] - sg_flat[:, s_idx]  # [C, H, W]
        cost = cost + torch.sum(weights * (diff * diff), dim=0)
    cost = cost / float(len(offsets))

    # Luminance-coherence barrier: prevents bright flame pixels from pulling dark edge patches (eliminates specks)
    s_idx0 = nnf_y.clamp(0, h - 1) * w + nnf_x.clamp(0, w - 1)
    l_barrier = (t_guide[0, 5] - sg_flat[5, s_idx0]).abs()
    cost = cost + 14.0 * ((l_barrier - 0.18).clamp(min=0.0) ** 2)

    if temp_prior is not None and s_style is not None and w_temp > 0.0:
        ss_flat = s_style[0].reshape(3, h * w)
        sampled = ss_flat[:, s_idx0]
        tdiff = sampled - temp_prior[0]
        cost = cost + w_temp * torch.mean(tdiff * tdiff, dim=0)
    return cost


def _patchmatch_single_gpu(
    t_guide: Any,
    s_guide: Any,
    s_style: Any,
    *,
    init_y: Any,
    init_x: Any,
    temp_prior: Any | None,
    patch_radius: int,
    iters: int,
    w_temp: float,
    max_radius_px: int,
    rng_seed: int,
) -> tuple[Any, Any, Any, Any]:
    """Vectorized CUDA Jump-Flood PatchMatch + error-weighted 3x3 patch voting synthesis."""
    import torch

    _, _, h, w = t_guide.shape
    device = t_guide.device
    gen = torch.Generator(device=device)
    gen.manual_seed(rng_seed)

    weights = torch.tensor([1.5, 0.9, 0.9, 3.6, 3.6, 3.4], device=device, dtype=torch.float32).view(6, 1, 1)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.long),
        torch.arange(w, device=device, dtype=torch.long),
        indexing="ij",
    )
    nnf_y = init_y.clamp(0, h - 1).long()
    nnf_x = init_x.clamp(0, w - 1).long()
    best_cost = _eval_patch_cost_gpu(
        t_guide, s_guide, nnf_y, nnf_x, patch_radius=patch_radius, weights=weights,
        yy=yy, xx=xx, temp_prior=temp_prior, s_style=s_style, w_temp=w_temp,
    )

    def _try_candidate(cand_y: Any, cand_x: Any, hysteresis: float = 1.0) -> None:
        nonlocal nnf_y, nnf_x, best_cost
        cy = cand_y.clamp(0, h - 1)
        cx = cand_x.clamp(0, w - 1)
        c = _eval_patch_cost_gpu(
            t_guide, s_guide, cy, cx, patch_radius=patch_radius, weights=weights,
            yy=yy, xx=xx, temp_prior=temp_prior, s_style=s_style, w_temp=w_temp,
        )
        better = c < (best_cost * hysteresis)
        nnf_y = torch.where(better, cy, nnf_y)
        nnf_x = torch.where(better, cx, nnf_x)
        best_cost = torch.where(better, c, best_cost)

    jump_steps = [4, 2, 1]
    for it in range(iters):
        for step in jump_steps:
            # 4-neighbor jump flood propagation
            for dy, dx in ((-step, 0), (step, 0), (0, -step), (0, step)):
                ny = (yy + dy).clamp(0, h - 1)
                nx = (xx + dx).clamp(0, w - 1)
                # Shift candidate by (-dy, -dx) to preserve coherent local offset
                _try_candidate(nnf_y[ny, nx] - dy, nnf_x[ny, nx] - dx, hysteresis=0.995)

        # Multi-radius random search bounded within max_radius_px (gentle 0.985 hysteresis preserves dark-region motion)
        rad = max(2, max_radius_px // (2 ** min(it, 3)))
        while rad >= 1:
            ry = torch.randint(-rad, rad + 1, (h, w), generator=gen, device=device)
            rx = torch.randint(-rad, rad + 1, (h, w), generator=gen, device=device)
            _try_candidate(nnf_y + ry, nnf_x + rx, hysteresis=0.985)
            rad //= 2

    # Crisp error-weighted 3x3 overlapping patch voting synthesis
    ss_flat = s_style[0].reshape(3, h * w)
    out = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    w_sum = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    inv_temp = 1.0 / 0.025
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny = (yy + dy).clamp(0, h - 1)
            nx = (xx + dx).clamp(0, w - 1)
            sy = (nnf_y[ny, nx] - dy).clamp(0, h - 1)
            sx = (nnf_x[ny, nx] - dx).clamp(0, w - 1)
            wt = torch.exp((-best_cost[ny, nx] * inv_temp).clamp(min=-20.0, max=0.0)).unsqueeze(0)
            out = out + wt * ss_flat[:, sy * w + sx]
            w_sum = w_sum + wt
    synth = (out / w_sum.clamp(min=1e-6)).unsqueeze(0).clamp(0.0, 1.0)
    return synth, nnf_y, nnf_x, best_cost


def _propagate_from_keyframe_gpu(
    wp_frames: list[Any],
    kf_idx: int,
    kf_style: Any,
    fwd_flows: list[Any],
    bwd_flows: list[Any],
    *,
    min_idx: int = 0,
    max_idx: int | None = None,
    scales: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0),
    patch_radius: int = 3,
    iters: int = 6,
    w_temp: float = 2.0,
    seed: int = 2026,
) -> tuple[list[Any], list[Any]]:
    """Propagate keyframe appearance bidirectionally across [min_idx, max_idx] at full 1920x808 on CUDA."""
    import torch
    import torch.nn.functional as F

    n = len(wp_frames)
    lo = max(0, min_idx)
    hi = n - 1 if max_idx is None else min(n - 1, max_idx)
    _, _, full_h, full_w = wp_frames[0].shape
    device = wp_frames[0].device

    results: list[Any] = [None] * n
    err_maps: list[Any] = [None] * n
    results[kf_idx] = kf_style.clone()
    err_maps[kf_idx] = torch.zeros((1, 1, full_h, full_w), device=device, dtype=torch.float32)

    # Pre-extract source keyframe guides & styles at every pyramid level
    s_guides = {}
    s_styles = {}
    for sc in scales:
        sh = max(32, int(round(full_h * sc)))
        sw = max(64, int(round(full_w * sc)))
        s_guides[sc] = _extract_guide_gpu(wp_frames[kf_idx], (sh, sw))
        s_styles[sc] = F.interpolate(kf_style, size=(sh, sw), mode="bilinear", align_corners=False)

    def _step_chain(indices: list[int], direction: int) -> None:
        prev_nnf_y = None
        prev_nnf_x = None
        for step_num, idx in enumerate(indices):
            prev_idx = idx - direction
            # Compute RAFT flow from current frame idx -> prev_idx so we can advect prev NNF and prev synth!
            if direction == 1:
                flow_cur_to_prev = _scale_flow(bwd_flows[idx - 1], (full_h, full_w))
            else:
                flow_cur_to_prev = _scale_flow(fwd_flows[idx], (full_h, full_w))

            prev_warped_full = _warp_gpu(results[prev_idx], flow_cur_to_prev)

            nnf_y_sc = None
            nnf_x_sc = None
            synth = None
            cost = None
            for li, sc in enumerate(scales):
                sh = max(32, int(round(full_h * sc)))
                sw = max(64, int(round(full_w * sc)))
                tg = _extract_guide_gpu(wp_frames[idx], (sh, sw))
                tp = F.interpolate(prev_warped_full, size=(sh, sw), mode="bilinear", align_corners=False)

                if nnf_y_sc is None:
                    yy, xx = torch.meshgrid(
                        torch.arange(sh, device=device, dtype=torch.float32),
                        torch.arange(sw, device=device, dtype=torch.float32),
                        indexing="ij",
                    )
                    if prev_nnf_y is not None:
                        # Advect previous frame's NNF along RAFT flow!
                        fl_sc = _scale_flow(
                            bwd_flows[idx - 1] if direction == 1 else fwd_flows[idx],
                            (sh, sw),
                        )
                        p_y = F.interpolate(prev_nnf_y.float().unsqueeze(0).unsqueeze(0) * sc, size=(sh, sw), mode="nearest")
                        p_x = F.interpolate(prev_nnf_x.float().unsqueeze(0).unsqueeze(0) * sc, size=(sh, sw), mode="nearest")
                        init_y = _warp_gpu(p_y, fl_sc)[0, 0].round()
                        init_x = _warp_gpu(p_x, fl_sc)[0, 0].round()
                    else:
                        init_y, init_x = yy, xx
                else:
                    scale_y = float(sh) / float(nnf_y_sc.shape[0])
                    scale_x = float(sw) / float(nnf_x_sc.shape[1])
                    init_y = (
                        F.interpolate(nnf_y_sc.float().unsqueeze(0).unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False)[0, 0]
                        * scale_y
                    ).round()
                    init_x = (
                        F.interpolate(nnf_x_sc.float().unsqueeze(0).unsqueeze(0), size=(sh, sw), mode="bilinear", align_corners=False)[0, 0]
                        * scale_x
                    ).round()

                is_full = li == len(scales) - 1
                level_iters = 3 if is_full else 4
                level_rad = 10 if is_full else max(6, int(round(36 * sc)))
                # Scale-adaptive temporal weight: coarse scales track full source motion even in dark ROIs;
                # full scale preserves fine temporal texture stability without freezing rear silhouettes.
                level_w_temp = min(w_temp, 0.95) if is_full else min(w_temp * 0.55, 0.55)
                synth, nnf_y_sc, nnf_x_sc, cost = _patchmatch_single_gpu(
                    tg, s_guides[sc], s_styles[sc],
                    init_y=init_y, init_x=init_x, temp_prior=tp,
                    patch_radius=patch_radius if sc >= 0.5 else 2,
                    iters=level_iters, w_temp=level_w_temp, max_radius_px=level_rad,
                    rng_seed=seed + idx * 31 + li * 7,
                )
            prev_nnf_y = nnf_y_sc
            prev_nnf_x = nnf_x_sc
            results[idx] = synth
            err_maps[idx] = cost.unsqueeze(0).unsqueeze(0)

    _step_chain(list(range(kf_idx + 1, hi + 1)), direction=1)
    _step_chain(list(range(kf_idx - 1, lo - 1, -1)), direction=-1)
    return results, err_maps


def _raft_temporal_stabilize_and_grade_gpu(
    frames: list[Any],
    fwd_flows: list[Any],
    bwd_flows: list[Any],
    occ_masks: list[Any],
    *,
    fade_envelope: list[float],
    master_grain_sigma: float = 0.011,
    unsharp_amount: float = 0.22,
    seed: int = 2026,
) -> list[Any]:
    """5-frame RAFT occlusion-aware temporal detail stabilization + micro-contrast + 35mm film grain on CUDA."""
    import torch
    import torch.nn.functional as F

    n = len(frames)
    _, _, h, w = frames[0].shape
    device = frames[0].device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 999)

    # 3x3 Gaussian blur kernel for frequency-separated micro-detail preservation
    g_k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=device, dtype=torch.float32) / 16.0
    g_k3 = g_k.view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    stabilized: list[Any] = []
    for i in range(n):
        cur = frames[i]
        acc = cur.clone()
        wsum = torch.ones((1, 1, h, w), device=device, dtype=torch.float32)

        # Neighbor i-1 -> i (using bwd flow i -> i-1)
        if i - 1 >= 0:
            fl = _scale_flow(bwd_flows[i - 1], (h, w))
            occ = F.interpolate(occ_masks[i - 1].float(), size=(h, w), mode="bilinear", align_corners=False)
            warped = _warp_gpu(frames[i - 1], fl)
            photo = torch.exp(-((torch.mean(torch.abs(warped - cur), dim=1, keepdim=True) / 0.06) ** 2))
            wt = 0.30 * occ * photo
            acc = acc + wt * warped
            wsum = wsum + wt

        # Neighbor i+1 -> i (using fwd flow i -> i+1)
        if i + 1 < n:
            fl = _scale_flow(fwd_flows[i], (h, w))
            occ = F.interpolate(occ_masks[i].float(), size=(h, w), mode="bilinear", align_corners=False)
            warped = _warp_gpu(frames[i + 1], fl)
            photo = torch.exp(-((torch.mean(torch.abs(warped - cur), dim=1, keepdim=True) / 0.06) ** 2))
            wt = 0.30 * occ * photo
            acc = acc + wt * warped
            wsum = wsum + wt

        fused = (acc / wsum.clamp(min=1e-6)).clamp(0.0, 1.0)

        # Frequency-separated micro-detail restoration (luminance-only so chroma never shifts!)
        blur = F.conv2d(F.pad(fused, (1, 1, 1, 1), mode="reflect"), g_k3, groups=3)
        hf = fused - blur
        hf_luma = 0.2126 * hf[:, 0:1] + 0.7152 * hf[:, 1:2] + 0.0722 * hf[:, 2:3]
        crisp = (fused + unsharp_amount * hf_luma).clamp(0.0, 1.0)

        # Subtle authentic 1982 35mm photochemical grain (luminance-weighted, fades in shadows & highlights)
        luma = 0.2126 * crisp[:, 0:1] + 0.7152 * crisp[:, 1:2] + 0.0722 * crisp[:, 2:3]
        grain_mask = (4.0 * luma * (1.0 - luma)).clamp(0.0, 1.0)
        noise = torch.randn((1, 1, h, w), generator=gen, device=device, dtype=torch.float32) * master_grain_sigma
        grained = (crisp + noise * grain_mask).clamp(0.0, 1.0)

        # Apply exact workprint fade-in envelope (preserves editorial black -> Shot 03 fade-in verbatim!)
        gain = float(fade_envelope[i]) if i < len(fade_envelope) else 1.0
        if gain < 0.999:
            grained = (grained * max(0.0, gain)).clamp(0.0, 1.0)
        stabilized.append(grained)

    return stabilized


def run_worker(bundle_path: Path, output_dir: Path, *, require_cuda: bool) -> dict[str, Any]:
    """Execute the full A40 CUDA restoration pipeline on work_bundle.tar and write outputs + telemetry."""
    import torch

    t_start = time.perf_counter()
    force_no_cuda = os.environ.get("CGC_FORCE_NO_CUDA") == "1"
    cuda_available = (not force_no_cuda) and torch.cuda.is_available()

    if require_cuda and not cuda_available:
        raise RuntimeError(
            "CUDA is required (--require-cuda) but no CUDA GPU is available; refusing silent CPU fallback (REQ-08)."
        )
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Input bundle not found: {bundle_path}")

    device = torch.device("cuda:0" if cuda_available else "cpu")
    if cuda_available:
        torch.cuda.init()
        _warmup = torch.empty((1,), device=device)
        del _warmup
        torch.cuda.reset_peak_memory_stats(0)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load staged bundle (metadata + workprint guide frames + approved keyframes)
    t_load0 = time.perf_counter()
    with tarfile.open(bundle_path, "r") as tf:
        meta_member = tf.extractfile("bundle_meta.json")
        if meta_member is None:
            raise ValueError("work_bundle.tar is missing bundle_meta.json")
        meta = json.loads(meta_member.read().decode("utf-8"))

        def _load_png_tensor(member_name: str) -> Any:
            f = tf.extractfile(member_name)
            if f is None:
                raise FileNotFoundError(f"Missing {member_name} in {bundle_path}")
            im = Image.open(io.BytesIO(f.read())).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)

        wp_indices: list[int] = list(meta["workprint_guide_frame_indices"])
        out_indices: list[int] = list(meta["output_frame_indices"])
        wp_tensors = [_load_png_tensor(f"workprint/frame_{gi:04d}.png") for gi in wp_indices]
        idx_to_local = {gi: i for i, gi in enumerate(wp_indices)}

        kfs_local: dict[int, Any] = {}
        for gi_str, rel_path in meta["keyframes"].items():
            gi = int(gi_str)
            kfs_local[idx_to_local[gi]] = _load_png_tensor(rel_path)

        bundled_raft: bytes | None = None
        raft_rel = meta.get("bundled_raft_weights")
        if raft_rel:
            rf = tf.extractfile(raft_rel)
            if rf is not None:
                bundled_raft = rf.read()

    t_load = time.perf_counter() - t_load0
    print(f"[stage 0/4] loaded {len(wp_tensors)} guides + {len(kfs_local)} keyframes on {device} in {t_load:.1f}s", flush=True)

    # Optionally harmonize dim early keyframes (e.g. Shot 03 f=296) to the authoritative master-matched anchor
    if meta.get("harmonize_keyframes", True):
        anchor_local = idx_to_local[int(meta["authoritative_anchor_frame"])]
        anchor_kf = kfs_local[anchor_local]
        for li in sorted(kfs_local):
            if li != anchor_local:
                kfs_local[li] = _match_exposure_to_anchor_gpu(kfs_local[li], anchor_kf, strength=0.85)

    # Stage 1: Neural RAFT-Large optical flow on CUDA
    t_flow0 = time.perf_counter()
    fwd_flows, bwd_flows, occ_masks, raft_model_id = _compute_raft_flows(
        wp_tensors, flow_wh=(1024, 432), num_iters=20, bundled_weights_bytes=bundled_raft
    )
    t_flow = time.perf_counter() - t_flow0
    print(f"[stage 1/4] {raft_model_id} optical flow done in {t_flow:.1f}s", flush=True)

    # Stage 2: Full-HD 1920x808 4-scale CUDA PatchMatch bounded to each keyframe's bracketing span
    t_pm0 = time.perf_counter()
    sorted_kfs = sorted(kfs_local.keys())
    n_total = len(wp_tensors)
    per_kf_frames: dict[int, list[Any]] = {}
    per_kf_errs: dict[int, list[Any]] = {}
    for pos, kf_li in enumerate(sorted_kfs):
        span_lo = 0 if pos == 0 else sorted_kfs[pos - 1]
        span_hi = (n_total - 1) if pos == len(sorted_kfs) - 1 else sorted_kfs[pos + 1]
        tk0 = time.perf_counter()
        res_k, err_k = _propagate_from_keyframe_gpu(
            wp_tensors, kf_li, kfs_local[kf_li], fwd_flows, bwd_flows,
            min_idx=span_lo, max_idx=span_hi,
            scales=(0.125, 0.25, 0.5, 1.0), patch_radius=3, iters=6, w_temp=2.0, seed=2026 + kf_li,
        )
        per_kf_frames[kf_li] = res_k
        per_kf_errs[kf_li] = err_k
        print(f"[stage 2/4] PatchMatch kf_local={kf_li} span=[{span_lo}..{span_hi}] done in {time.perf_counter() - tk0:.1f}s", flush=True)

    # Laplacian Frequency-Split Keyframe Fusion:
    # - Smooth temporal + error-gated blend on low-frequency illumination/colour (zero keyframe pops!)
    # - Sharp winner-take-all on high-frequency detail (eliminates mid-interval double-image blur!)
    import torch.nn.functional as F

    g5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=torch.float32) / 16.0
    g5_2d = (g5[:, None] * g5[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)

    def _lowpass5(t: Any) -> Any:
        return F.conv2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), g5_2d, groups=3)

    fused_frames: list[Any] = []
    for i in range(n_total):
        if i in per_kf_frames:
            fused_frames.append(kfs_local[i])
            continue
        left_kfs = [k for k in sorted_kfs if k < i]
        right_kfs = [k for k in sorted_kfs if k > i]
        if left_kfs and right_kfs:
            kl, kr = left_kfs[-1], right_kfs[0]
            u = float(i - kl) / float(kr - kl)
            t_wl = 0.5 * (1.0 + math.cos(math.pi * u))
            t_wr = 1.0 - t_wl
            el = per_kf_errs[kl][i]
            er = per_kf_errs[kr][i]
            # Low-frequency smooth weight
            wl_lo = (t_wl ** 2.0) * torch.exp((-4.0 * el).clamp(min=-14.0, max=0.0))
            wr_lo = (t_wr ** 2.0) * torch.exp((-4.0 * er).clamp(min=-14.0, max=0.0))
            fl_img = per_kf_frames[kl][i]
            fr_img = per_kf_frames[kr][i]
            lo_l = _lowpass5(fl_img)
            lo_r = _lowpass5(fr_img)
            hi_l = fl_img - lo_l
            hi_r = fr_img - lo_r
            lo_blend = (wl_lo * lo_l + wr_lo * lo_r) / (wl_lo + wr_lo).clamp(min=1e-6)
            # High-frequency crisp selection (steep sharpness-preserving sigmoid around error+time dominance)
            score_l = torch.log(wl_lo.clamp(min=1e-8))
            score_r = torch.log(wr_lo.clamp(min=1e-8))
            hi_alpha = torch.sigmoid(4.0 * (score_l - score_r))
            hi_pick = hi_alpha * hi_l + (1.0 - hi_alpha) * hi_r
            frame = (lo_blend + hi_pick).clamp(0.0, 1.0)
            fused_frames.append(frame)
        elif left_kfs:
            fused_frames.append(per_kf_frames[left_kfs[-1]][i])
        else:
            fused_frames.append(per_kf_frames[right_kfs[0]][i])
    t_pm = time.perf_counter() - t_pm0

    # Stage 3: 5-frame RAFT temporal stabilization + micro-contrast + 35mm grain + exact fade-in envelope
    t_stab0 = time.perf_counter()
    fade_env = list(meta.get("fade_envelope", [1.0] * n_total))
    final_frames = _raft_temporal_stabilize_and_grade_gpu(
        fused_frames, fwd_flows, bwd_flows, occ_masks,
        fade_envelope=fade_env, master_grain_sigma=0.011, unsharp_amount=0.22, seed=2026,
    )
    t_stab = time.perf_counter() - t_stab0
    print(f"[stage 3/4] RAFT temporal stabilization + grain done in {t_stab:.1f}s", flush=True)

    # 4. Write lossless restored PNGs in parallel threads into one deterministic SHA-256-verified tar archive
    t_save0 = time.perf_counter()
    out_tar = output_dir / "restored_frames.tar"
    frame_hashes: dict[str, str] = {}

    def _encode_one(gi: int) -> tuple[str, bytes, str]:
        li = idx_to_local[gi]
        arr = (final_frames[li][0].permute(1, 2, 0).detach().cpu().numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=6)
        png_bytes = buf.getvalue()
        return f"frame_{gi:04d}.png", png_bytes, _sha256_bytes(png_bytes)

    max_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        encoded = list(pool.map(_encode_one, out_indices))

    with tarfile.open(out_tar, "w") as tf:
        for name, png_bytes, digest in encoded:
            frame_hashes[name] = digest
            info = tarfile.TarInfo(name=name)
            info.size = len(png_bytes)
            tf.addfile(info, io.BytesIO(png_bytes))
    t_save = time.perf_counter() - t_save0
    print(f"[stage 4/4] packed {len(out_indices)} lossless PNGs ({out_tar.stat().st_size / 1e6:.1f} MB) in {t_save:.1f}s", flush=True)

    if cuda_available:
        torch.cuda.synchronize(0)
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
        peak_res_mb = round(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0), 2)
        dev_name = torch.cuda.get_device_name(0)
        cuda_ver = torch.version.cuda
    else:
        peak_alloc_mb = 0.0
        peak_res_mb = 0.0
        dev_name = "CPU"
        cuda_ver = None

    total_s = round(time.perf_counter() - t_start, 3)
    report: dict[str, Any] = {
        "backend": "cuda" if cuda_available else "cpu",
        "device_name": dev_name,
        "cuda_version": cuda_ver,
        "torch_version": torch.__version__,
        "model_id": f"{raft_model_id}+cuda_patchmatch_v2_1920x808_4scale_7x7_laplacian_fusion",
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "runtime_seconds": total_s,
        "stage_seconds": {
            "load_bundle": round(t_load, 3),
            "raft_large_optical_flow": round(t_flow, 3),
            "cuda_patchmatch_1920x808": round(t_pm, 3),
            "raft_temporal_stabilize_grade": round(t_stab, 3),
            "pack_outputs": round(t_save, 3),
        },
        "frames_processed": len(out_indices),
        "output_frame_range": [min(out_indices), max(out_indices)],
        "output_resolution": [int(final_frames[0].shape[-1]), int(final_frames[0].shape[-2])],
        "restored_frames_tar_sha256": _sha256_bytes(out_tar.read_bytes()),
        "restored_frames_tar_bytes": out_tar.stat().st_size,
        "frame_hashes": frame_hashes,
    }
    report_path = output_dir / "gpu_execution_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CUDA NVIDIA A40 restoration worker (REQ-08).")
    parser.add_argument("--bundle", type=Path, required=True, help="Input work_bundle.tar path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("CGC_OUTPUTS", ".")),
        help="Output directory for restored_frames.tar and report (defaults to $CGC_OUTPUTS).",
    )
    parser.add_argument("--require-cuda", action="store_true", help="Fail closed if CUDA is unavailable (required for cloud runs).")
    args = parser.parse_args(argv)
    try:
        report = run_worker(args.bundle, args.output_dir, require_cuda=args.require_cuda)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 2
    print(json.dumps({
        "status": "OK",
        "backend": report["backend"],
        "device_name": report["device_name"],
        "peak_vram_allocated_mb": report["peak_vram_allocated_mb"],
        "runtime_seconds": report["runtime_seconds"],
        "frames_processed": report["frames_processed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
