"""Reusable Initial & Final Temporal Film Restoration Washes.

Implements the empirically validated two-stage temporal restoration methodology:
  1. Initial Temporal Wash (pre-guide / pre-keyframe / pre-optical-flow):
     - Background-ROI sub-pixel high-pass gate-weave stabilization (preserves camera pans)
     - Background-gated rolling-median flash & flicker suppression (dissolve-safe, preserves lighting ramps)
     - Flow-gated 3-frame temporal outlier infill for 1-frame dirt, dust, film hair & VHS dropouts
     - Per-shot calibrated anisotropic FFT horizontal-bandwidth / banding correction
  2. Final Temporal Wash (post-propagation / post-assembly):
     - Pixel-identical preservation of untouched theatrical Master frames
     - Shot-boundary-isolated gentle residual luminance/chroma flicker stabilization
     - Flow-gated micro-shimmer suppression (strictly gated against fast motion & occlusions)
     - Restrained 1982 35mm fine film grain unification matched to the theatrical Master
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np


FlowFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class InitialTemporalWashConfig:
    """Parameters for the pre-restoration Initial Temporal Wash."""

    weave_roi: tuple[int, int, int, int] | None = None
    weave_smooth_window: int = 15
    weave_max_shift_px: float = 4.0
    deflicker_window: int = 9
    deflicker_gain_bounds: tuple[float, float] = (0.72, 1.35)
    dirt_outlier_thresh: float = 36.0
    dirt_neighbor_agree_tol: float = 11.0
    dirt_max_flow_px: float = 6.5
    dirt_min_area_pct: float = 0.015
    enable_anisotropic_fft: bool = True
    fft_att_strength: float = 0.70
    fft_vert_cutoff: float = 0.030
    fft_wiener_boost: float = 0.35
    fft_vert_blur_sigma: float = 1.10


@dataclass(frozen=True)
class FinalTemporalWashConfig:
    """Parameters for the post-propagation Final Temporal Wash."""

    deflicker_window: int = 7
    deflicker_gain_bounds: tuple[float, float] = (0.94, 1.06)
    chroma_stabilize_strength: float = 0.35
    enable_micro_shimmer_polish: bool = True
    shimmer_blend_alpha: float = 0.16
    shimmer_diff_thresh: float = 12.0
    shimmer_neighbor_tol: float = 8.0
    shimmer_max_flow_px: float = 4.5
    enable_film_grain: bool = True
    grain_sigma: float = 2.0
    grain_seed: int = 1982
    skip_deflicker_indices: set[int] = field(default_factory=set)
    untouched_master_indices: set[int] = field(default_factory=set)


def _to_gray_u8(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def measure_gate_weave(frames: list[np.ndarray], roi: tuple[int, int, int, int]) -> dict:
    """Measure sub-pixel horizontal/vertical gate jitter inside a background ROI."""
    x0, y0, x1, y1 = roi
    grays = [_to_gray_u8(fr) for fr in frames]
    ref = cv2.GaussianBlur(grays[len(grays) // 2][y0:y1, x0:x1].astype(np.float32), (5, 5), 0)
    dxs, dys = [], []
    for g in grays:
        cur = cv2.GaussianBlur(g[y0:y1, x0:x1].astype(np.float32), (5, 5), 0)
        w = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(
                ref,
                cur,
                w,
                cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-3),
            )
            dxs.append(float(w[0, 2]))
            dys.append(float(w[1, 2]))
        except cv2.error:
            dxs.append(0.0)
            dys.append(0.0)
    dxs_a, dys_a = np.array(dxs, dtype=np.float32), np.array(dys, dtype=np.float32)
    hf_x = np.diff(dxs_a) if len(dxs_a) > 1 else np.array([0.0], dtype=np.float32)
    hf_y = np.diff(dys_a) if len(dys_a) > 1 else np.array([0.0], dtype=np.float32)
    return {
        "dx_std_px": round(float(np.std(dxs_a)), 3),
        "dy_std_px": round(float(np.std(dys_a)), 3),
        "hf_jitter_x_rms": round(float(np.sqrt(np.mean(hf_x ** 2))), 3),
        "hf_jitter_y_rms": round(float(np.sqrt(np.mean(hf_y ** 2))), 3),
        "max_shift_px": round(float(np.max(np.hypot(dxs_a, dys_a))), 3),
        "shifts": list(zip(dxs, dys)),
    }


def stabilize_gate_weave_ecc(
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
    *,
    smooth_window: int = 15,
    max_shift_px: float = 4.0,
) -> list[np.ndarray]:
    """Remove high-frequency sub-pixel gate weave while preserving intentional camera motion."""
    if len(frames) < 3:
        return [fr.copy() for fr in frames]
    H, W = frames[0].shape[:2]
    meas = measure_gate_weave(frames, roi)
    shifts = np.array(meas["shifts"], dtype=np.float32)
    k = min(smooth_window, len(frames) | 1)
    smooth = cv2.blur(shifts, (1, k))
    jitter = np.clip(shifts - smooth, -max_shift_px, max_shift_px)
    out = []
    for fr, (dx, dy) in zip(frames, jitter):
        M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        out.append(cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out


def measure_flicker(frames: list[np.ndarray], bg_mask: np.ndarray | None = None) -> dict:
    """Measure second-order temporal luminance flicker (zero on linear lighting ramps/dissolves)."""
    means = []
    for fr in frames:
        g = _to_gray_u8(fr)
        m = float(g[bg_mask].mean()) if bg_mask is not None else float(g.mean())
        means.append(m)
    arr = np.array(means, dtype=np.float32)
    if len(arr) < 3:
        return {"flicker_rms": 0.0, "flicker_max_spike": 0.0, "mean_range": [round(float(arr.min()), 2), round(float(arr.max()), 2)]}
    res = arr[1:-1] - 0.5 * (arr[:-2] + arr[2:])
    return {
        "flicker_rms": round(float(np.sqrt(np.mean(res ** 2))), 3),
        "flicker_max_spike": round(float(np.max(np.abs(res))), 3),
        "mean_range": [round(float(arr.min()), 2), round(float(arr.max()), 2)],
    }


def deflicker_bg_gated(
    frames: list[np.ndarray],
    *,
    bg_mask: np.ndarray | None = None,
    window: int = 9,
    gain_bounds: tuple[float, float] = (0.72, 1.35),
    skip_indices: set[int] | None = None,
) -> list[np.ndarray]:
    """Suppress transient flashes and AGC flicker via rolling median while preserving smooth ramps & dissolves."""
    skip = skip_indices or set()
    grays = [_to_gray_u8(fr) for fr in frames]
    means = np.array(
        [float(g[bg_mask].mean()) if bg_mask is not None else float(g.mean()) for g in grays],
        dtype=np.float32,
    )
    half = window // 2
    lo_g, hi_g = gain_bounds
    out = []
    for i, fr in enumerate(frames):
        if i in skip:
            out.append(fr.copy())
            continue
        lo, hi = max(0, i - half), min(len(frames), i + half + 1)
        valid = [means[j] for j in range(lo, hi) if j not in skip]
        if not valid:
            out.append(fr.copy())
            continue
        med = float(np.median(valid))
        gain = float(np.clip(med / max(float(means[i]), 1.0), lo_g, hi_g))
        if fr.ndim == 2:
            out.append(np.clip(fr.astype(np.float32) * gain, 0, 255).astype(np.uint8))
        else:
            # Apply gain cleanly in YCrCb luminance so original colour hue stays locked
            ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            ycrcb[..., 0] = np.clip(ycrcb[..., 0] * gain, 0, 255)
            out.append(cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR))
    return out


def remove_1frame_dirt_and_scratches(
    frames: list[np.ndarray],
    flow_fn: FlowFn,
    *,
    outlier_thresh: float = 36.0,
    neighbor_agree_tol: float = 11.0,
    max_flow_px: float = 6.5,
    min_area_pct: float = 0.015,
) -> tuple[list[np.ndarray], list[dict]]:
    """Flow-gated 3-frame outlier infill that removes 1-frame dirt, dust, film hair and VHS dropouts
    without eroding rapid puppet articulation or water splashes."""
    n = len(frames)
    out = [fr.copy() for fr in frames]
    if n < 3:
        return out, []
    detections: list[dict] = []
    H, W = frames[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    grays = [_to_gray_u8(fr) for fr in frames]

    for i in range(1, n - 1):
        gp, gc, gn = grays[i - 1], grays[i], grays[i + 1]
        fl_pn = flow_fn(gp, gn)
        fl_np = flow_fn(gn, gp)
        map_px = gx - 0.5 * fl_pn[..., 0]
        map_py = gy - 0.5 * fl_pn[..., 1]
        map_nx = gx - 0.5 * fl_np[..., 0]
        map_ny = gy - 0.5 * fl_np[..., 1]

        pred_gp = cv2.remap(gp.astype(np.float32), map_px, map_py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pred_gn = cv2.remap(gn.astype(np.float32), map_nx, map_ny, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        clean_g = 0.5 * (pred_gp + pred_gn)
        nb_agree = np.abs(pred_gp - pred_gn)
        diff = np.abs(gc.astype(np.float32) - clean_g)
        flow_speed = 0.5 * np.linalg.norm(fl_pn, axis=-1)

        defect = ((diff > outlier_thresh) & (nb_agree < neighbor_agree_tol) & (flow_speed < max_flow_px)).astype(np.float32)
        pct = 100.0 * float(defect.mean())
        if pct > min_area_pct:
            mask = cv2.dilate(defect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            mask_soft = cv2.GaussianBlur(mask, (7, 7), 0)
            if frames[i].ndim == 2:
                out[i] = np.clip(frames[i].astype(np.float32) * (1.0 - mask_soft) + clean_g * mask_soft, 0, 255).astype(np.uint8)
            else:
                pred_fp = cv2.remap(frames[i - 1].astype(np.float32), map_px, map_py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                pred_fn = cv2.remap(frames[i + 1].astype(np.float32), map_nx, map_ny, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                clean_c = 0.5 * (pred_fp + pred_fn)
                ms3 = mask_soft[..., None]
                out[i] = np.clip(frames[i].astype(np.float32) * (1.0 - ms3) + clean_c * ms3, 0, 255).astype(np.uint8)
            detections.append(
                {
                    "local_idx": i,
                    "repaired_pct": round(pct, 3),
                    "max_diff": round(float(diff[defect > 0.5].max()), 1),
                }
            )
    return out, detections


def apply_anisotropic_fft_correction(
    gray_u8: np.ndarray,
    *,
    att_strength: float = 0.70,
    vert_cutoff: float = 0.030,
    wiener_boost: float = 0.35,
    vert_blur_sigma: float = 1.10,
) -> np.ndarray:
    """Suppress horizontal VHS stripe/banding artifacts & match vertical-to-horizontal bandwidth."""
    H, W = gray_u8.shape
    f = gray_u8.astype(np.float32) / 255.0
    F = np.fft.fftshift(np.fft.fft2(f))
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    ay, ax = np.abs(fy), np.abs(fx)

    stripe_mask = np.exp(-((ax / 0.012) ** 2)) * (1.0 - np.exp(-((ay / vert_cutoff) ** 2)))
    v_damp = np.exp(-0.5 * ((ay / 0.050) ** 2) * (vert_blur_sigma ** 2))
    h_boost = 1.0 + wiener_boost * np.exp(-(((ax - 0.032) / 0.022) ** 2)) * np.exp(-((ay / 0.035) ** 2))

    H_filt = (1.0 - att_strength * stripe_mask) * np.clip(v_damp + (1.0 - np.exp(-((ax / 0.025) ** 2))) * 0.40, 0.32, 1.0) * h_boost
    H_filt = np.clip(H_filt, 0.08, 1.45)
    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * H_filt)))
    out = cv2.bilateralFilter(np.clip(out * 255.0, 0, 255).astype(np.float32), d=5, sigmaColor=10.0, sigmaSpace=3.5)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_initial_temporal_wash(
    frames: list[np.ndarray],
    flow_fn: FlowFn | None,
    config: InitialTemporalWashConfig,
    *,
    bg_mask: np.ndarray | None = None,
    skip_deflicker_indices: set[int] | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Run the validated Initial Temporal Restoration Wash on a single continuous shot."""
    cur = [fr.copy() for fr in frames]
    stats: dict = {"num_frames": len(cur)}

    if config.weave_roi is not None:
        stats["weave_before"] = {k: v for k, v in measure_gate_weave(cur, config.weave_roi).items() if k != "shifts"}
        cur = stabilize_gate_weave_ecc(
            cur,
            config.weave_roi,
            smooth_window=config.weave_smooth_window,
            max_shift_px=config.weave_max_shift_px,
        )
        stats["weave_after"] = {k: v for k, v in measure_gate_weave(cur, config.weave_roi).items() if k != "shifts"}

    stats["flicker_before"] = measure_flicker(cur, bg_mask=bg_mask)
    cur = deflicker_bg_gated(
        cur,
        bg_mask=bg_mask,
        window=config.deflicker_window,
        gain_bounds=config.deflicker_gain_bounds,
        skip_indices=skip_deflicker_indices,
    )
    stats["flicker_after"] = measure_flicker(cur, bg_mask=bg_mask)

    if flow_fn is not None:
        cur, detections = remove_1frame_dirt_and_scratches(
            cur,
            flow_fn,
            outlier_thresh=config.dirt_outlier_thresh,
            neighbor_agree_tol=config.dirt_neighbor_agree_tol,
            max_flow_px=config.dirt_max_flow_px,
            min_area_pct=config.dirt_min_area_pct,
        )
        stats["dirt_repaired_frames"] = len(detections)
        stats["dirt_detections"] = detections

    if config.enable_anisotropic_fft:
        cur = [
            apply_anisotropic_fft_correction(
                _to_gray_u8(fr),
                att_strength=config.fft_att_strength,
                vert_cutoff=config.fft_vert_cutoff,
                wiener_boost=config.fft_wiener_boost,
                vert_blur_sigma=config.fft_vert_blur_sigma,
            )
            if fr.ndim == 2
            else fr
            for fr in cur
        ]
    return cur, stats


def _add_1982_film_grain(frame_bgr: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add restrained 35mm fine luminance film grain matching the theatrical Master."""
    H, W = frame_bgr.shape[:2]
    # Generate slightly band-limited optical 35mm grain (sigma ~0.7px optical MTF)
    raw_noise = rng.normal(0.0, sigma, size=(H, W)).astype(np.float32)
    grain = cv2.GaussianBlur(raw_noise, (3, 3), 0.65)
    # Shadow/highlight photographic rolloff (grain peaks in midtones, quiet in clipped blacks/whites)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y01 = ycrcb[..., 0] / 255.0
    mid_weight = np.clip(4.0 * y01 * (1.0 - y01), 0.15, 1.0)
    ycrcb[..., 0] = np.clip(ycrcb[..., 0] + grain * mid_weight, 0, 255)
    return cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def apply_final_temporal_wash(
    frames_bgr: list[np.ndarray],
    shot_ranges: list[tuple[int, int]],
    config: FinalTemporalWashConfig,
    *,
    flow_fn: FlowFn | None = None,
) -> tuple[list[np.ndarray], dict]:
    """Run the validated Final Temporal Restoration Wash across an assembled multi-shot sequence.

    Guarantees:
      - Frames in `config.untouched_master_indices` are copied pixel-identically (max_diff == 0).
      - No temporal filtering ever crosses shot boundaries (`shot_ranges`, inclusive `[start, end]`).
      - Intentional lighting ramps and dissolves in `config.skip_deflicker_indices` are preserved.
      - Fast puppet articulation and live water splashes are protected via flow-speed & agreement gating.
    """
    n = len(frames_bgr)
    out = [fr.copy() for fr in frames_bgr]
    rng = np.random.default_rng(config.grain_seed)
    shot_stats: list[dict] = []

    for s_start, s_end in shot_ranges:
        indices = [i for i in range(s_start, s_end + 1) if 0 <= i < n and i not in config.untouched_master_indices]
        if not indices:
            continue

        shot_frames = [out[i] for i in indices]
        local_skip = {k for k, g_idx in enumerate(indices) if g_idx in config.skip_deflicker_indices}

        fl_before = measure_flicker(shot_frames)
        # 1. Gentle dissolve-safe luminance deflicker using a temporally smoothed robust target curve
        #    (suppresses both 1-frame spikes AND alternating 2-frame shimmer while preserving ramps & dissolves)
        y_means = np.array([float(_to_gray_u8(fr).mean()) for fr in shot_frames], dtype=np.float32)
        half = config.deflicker_window // 2
        lo_g, hi_g = config.deflicker_gain_bounds
        # Build robust trimmed-mean target over local window (drops min & max outlier if len >= 5)
        targets = y_means.copy()
        for k in range(len(shot_frames)):
            if k in local_skip:
                continue
            lo, hi = max(0, k - half), min(len(shot_frames), k + half + 1)
            vals = sorted(float(y_means[j]) for j in range(lo, hi) if j not in local_skip)
            if len(vals) >= 5:
                targets[k] = float(np.mean(vals[1:-1]))
            elif vals:
                targets[k] = float(np.mean(vals))
        deflickered = []
        for k, fr in enumerate(shot_frames):
            if k in local_skip:
                deflickered.append(fr.copy())
                continue
            gain = float(np.clip(targets[k] / max(float(y_means[k]), 1.0), lo_g, hi_g))
            ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            ycrcb[..., 0] = np.clip(ycrcb[..., 0] * gain, 0, 255)
            deflickered.append(cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR))
        shot_frames = deflickered

        # 2. Gentle chroma-drift stabilization (prevents warm/cool cast pumping across keyframe spans)
        if config.chroma_stabilize_strength > 0.0 and len(shot_frames) >= 5:
            cr_means = np.array([cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)[..., 1].mean() for fr in shot_frames], dtype=np.float32)
            cb_means = np.array([cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)[..., 2].mean() for fr in shot_frames], dtype=np.float32)
            half = config.deflicker_window // 2
            stab_c = []
            for k, fr in enumerate(shot_frames):
                if k in local_skip:
                    stab_c.append(fr)
                    continue
                lo, hi = max(0, k - half), min(len(shot_frames), k + half + 1)
                d_cr = float(np.median(cr_means[lo:hi]) - cr_means[k]) * config.chroma_stabilize_strength
                d_cb = float(np.median(cb_means[lo:hi]) - cb_means[k]) * config.chroma_stabilize_strength
                d_cr = float(np.clip(d_cr, -2.5, 2.5))
                d_cb = float(np.clip(d_cb, -2.5, 2.5))
                ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
                ycrcb[..., 1] = np.clip(ycrcb[..., 1] + d_cr, 0, 255)
                ycrcb[..., 2] = np.clip(ycrcb[..., 2] + d_cb, 0, 255)
                stab_c.append(cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR))
            shot_frames = stab_c

        # 3. Flow-gated micro-shimmer temporal polish (only low-residual, non-occluded, slow pixels!)
        if config.enable_micro_shimmer_polish and flow_fn is not None and len(shot_frames) >= 3:
            H, W = shot_frames[0].shape[:2]
            gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            grays = [_to_gray_u8(fr) for fr in shot_frames]
            polished = [shot_frames[0].copy()]
            for k in range(1, len(shot_frames) - 1):
                fl_p = flow_fn(grays[k], grays[k - 1])
                fl_n = flow_fn(grays[k], grays[k + 1])
                wp = cv2.remap(shot_frames[k - 1].astype(np.float32), gx + fl_p[..., 0], gy + fl_p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                wn = cv2.remap(shot_frames[k + 1].astype(np.float32), gx + fl_n[..., 0], gy + fl_n[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                avg_nb = 0.5 * (wp + wn)
                cur_f = shot_frames[k].astype(np.float32)
                nb_agree = np.mean(np.abs(wp - wn), axis=-1)
                diff = np.mean(np.abs(cur_f - avg_nb), axis=-1)
                speed = 0.5 * (np.linalg.norm(fl_p, axis=-1) + np.linalg.norm(fl_n, axis=-1))

                # Gate strictly so moving water sparkles, puppet blinks, mouth & antennae stay crisp!
                gate = (
                    np.clip((config.shimmer_diff_thresh - diff) / max(config.shimmer_diff_thresh, 1.0), 0.0, 1.0)
                    * np.clip((config.shimmer_neighbor_tol - nb_agree) / max(config.shimmer_neighbor_tol, 1.0), 0.0, 1.0)
                    * (speed < config.shimmer_max_flow_px).astype(np.float32)
                )
                alpha = (config.shimmer_blend_alpha * gate)[..., None]
                blended = np.clip(cur_f * (1.0 - alpha) + avg_nb * alpha, 0, 255).astype(np.uint8)
                polished.append(blended)
            polished.append(shot_frames[-1].copy())
            shot_frames = polished

        # 4. Subtle 1982 35mm fine film grain unification (matched to theatrical Master)
        if config.enable_film_grain and config.grain_sigma > 0.0:
            shot_frames = [_add_1982_film_grain(fr, config.grain_sigma, rng) for fr in shot_frames]

        fl_after = measure_flicker(shot_frames)
        for g_idx, fr in zip(indices, shot_frames):
            out[g_idx] = fr
        shot_stats.append(
            {
                "shot_range": [s_start, s_end],
                "washed_frames": len(indices),
                "flicker_before": fl_before,
                "flicker_after": fl_after,
            }
        )

    # Hard guarantee: untouched master frames remain pixel-identical
    for m_idx in config.untouched_master_indices:
        if 0 <= m_idx < n:
            out[m_idx] = frames_bgr[m_idx].copy()

    return out, {"shots": shot_stats, "untouched_master_count": len(config.untouched_master_indices)}
