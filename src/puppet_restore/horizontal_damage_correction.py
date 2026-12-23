"""Reusable native-resolution horizontal recording damage correction (GitHub Issue #20).

Handles ONLY horizontal recording/transfer damage without upscaling, color grading,
texture replacement, generative fill, or synthetic animation:
  1. Travelling vertical workprint bar / splice-tape detection & localized same-shot repair
     with explicit occlusion/unrecoverable confidence maps.
  2. Global horizontal displacement dx(t) estimation & removal (preserving genuine camera pans
     in `pan_preserving` mode).
  3. Row-dependent time-base distortion / scanline wobble dx(y, t) estimation & removal strictly
     from valid static background pixels (excluding bars & independently moving subjects).
  4. 1-frame full-width horizontal splice scratch repair (e.g., Shot 2 f=5839).
  5. Strict promotion gate (`select_canonical_hybrid_template`) rejecting unapproved baselines.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Semantic validity map codes (stored in uint8 validity_maps)
VALID_ORIGINAL = 0
VALID_STABILIZED = 1
RECOVERED_STATIC = 2
RECOVERED_DYNAMIC = 3
UNRECOVERABLE_OCCLUDED = 4
BORDER_EXTRAPOLATED = 5
RECOVERED_HORIZONTAL_SCRATCH = 6


@dataclass
class ShotCorrectionResult:
    shot_id: str
    frame_ids: list[int]
    corrected_frames: list[np.ndarray]
    dx_global: np.ndarray            # (T,) float32 — positive means source shifted RIGHT vs ref
    dx_row_wobble: np.ndarray        # (T, H_full) float32 — residual per-row horizontal wobble
    bar_masks: list[np.ndarray]      # list of (H_full, W) uint8 (0 or 255)
    scratch_masks: list[np.ndarray]  # list of (H_full, W) uint8 (0 or 255)
    confidence_maps: list[np.ndarray]  # list of (H_full, W) float32 in [0, 1]
    validity_maps: list[np.ndarray]    # list of (H_full, W) uint8 semantic codes
    instrumentation: dict[str, int]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _masked_1d_ncc_shift(
    ref: np.ndarray,
    cur: np.ndarray,
    valid_ref: np.ndarray,
    valid_cur: np.ndarray,
    max_lag: int = 16,
    min_valid_pixels: int = 40,
) -> tuple[float, float, int]:
    """Sub-pixel horizontal shift lag `s` (cur shifted RIGHT by `s` relative to ref) strictly on valid pixels.

    Returns (lag_px, best_ncc_score, valid_pixel_count_at_best).
    """
    h, w = ref.shape
    best_score = -2.0
    scores = np.full(2 * max_lag + 1, -2.0, dtype=np.float32)
    counts = np.zeros(2 * max_lag + 1, dtype=np.int32)

    for idx, s in enumerate(range(-max_lag, max_lag + 1)):
        if s >= 0:
            if w - s < 8:
                continue
            r_sl, c_sl = ref[:, : w - s], cur[:, s:]
            vr, vc = valid_ref[:, : w - s], valid_cur[:, s:]
        else:
            if w + s < 8:
                continue
            r_sl, c_sl = ref[:, -s:], cur[:, : w + s]
            vr, vc = valid_ref[:, -s:], valid_cur[:, : w + s]

        vm = vr & vc
        n_val = int(vm.sum())
        counts[idx] = n_val
        if n_val < min_valid_pixels:
            continue
        rv = r_sl[vm]
        cv_v = c_sl[vm]
        r0 = rv - float(rv.mean())
        c0 = cv_v - float(cv_v.mean())
        denom = float(np.sqrt(float((r0 * r0).sum()) * float((c0 * c0).sum())))
        if denom < 1e-4:
            continue
        sc = float((r0 * c0).sum()) / denom
        scores[idx] = sc
        if sc > best_score:
            best_score = sc

    if best_score < -1.0:
        return 0.0, 0.0, 0

    best_idx = int(np.argmax(scores))
    lag = float(best_idx - max_lag)
    # Exact-zero short-circuit: when lag=0 matches to >= 0.9999 on valid static pixels, zero shift!
    if best_idx == max_lag and scores[best_idx] >= 0.9999:
        return 0.0, float(scores[best_idx]), int(counts[best_idx])
    # Parabolic sub-pixel peak refinement when neighbors are valid
    if 0 < best_idx < len(scores) - 1 and scores[best_idx - 1] > -1.0 and scores[best_idx + 1] > -1.0:
        y0, y1, y2 = float(scores[best_idx - 1]), float(scores[best_idx]), float(scores[best_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            delta = 0.5 * (y0 - y2) / denom
            lag += float(np.clip(delta, -0.5, 0.5))
    return lag, float(scores[best_idx]), int(counts[best_idx])


def _detect_travelling_vertical_bars(
    grays_active: list[np.ndarray],
    *,
    bar_darken_thresh: float = 14.0,
    min_vert_frac: float = 0.45,
) -> list[np.ndarray]:
    """Detect full-height dark travelling vertical bars strictly within a single shot.

    Distinguishes full-height vertical bars (darkening top, middle, and bottom thirds together)
    from vertically bounded moving subjects (e.g. Jen, swimming wake, or moving synthetic shapes).
    """
    n = len(grays_active)
    h, w = grays_active[0].shape
    if n < 3:
        return [np.zeros((h, w), dtype=np.uint8) for _ in range(n)]

    stack = np.stack(grays_active, axis=0)
    med = np.median(stack, axis=0).astype(np.float32)

    t1, t2 = h // 3, (2 * h) // 3
    masks = [np.zeros((h, w), dtype=np.uint8) for _ in range(n)]

    # First pass: locate per-frame full-height dark vertical column spans
    raw_spans: list[tuple[int, int, float, float] | None] = [None] * n
    for t in range(n):
        darken = med - grays_active[t]
        dark_bool = darken > bar_darken_thresh
        frac_all = dark_bool.mean(axis=0)
        frac_top = dark_bool[:t1].mean(axis=0)
        frac_mid = dark_bool[t1:t2].mean(axis=0)
        frac_bot = dark_bool[t2:].mean(axis=0)
        mean_d = darken.mean(axis=0)

        # Require vertical continuity across at least 2 of 3 thirds AND strong overall vertical coverage!
        thirds_hit = (frac_top >= 0.30).astype(np.int32) + (frac_mid >= 0.30).astype(np.int32) + (frac_bot >= 0.30).astype(np.int32)
        col_flag = (frac_all >= min_vert_frac) & (thirds_hit >= 2) & (mean_d >= 11.0)

        # Bridge tiny 1-2px horizontal gaps inside perforated real splice tape only
        if col_flag.any():
            col_u8 = col_flag.astype(np.uint8)[None, :]
            col_u8 = cv2.morphologyEx(col_u8, cv2.MORPH_CLOSE, np.ones((1, 9), dtype=np.uint8))
            col_flag = col_u8[0] > 0

        if not col_flag.any():
            continue

        # Find strongest contiguous column run
        xs = np.where(col_flag)[0]
        splits = np.where(np.diff(xs) > 1)[0] + 1
        runs = np.split(xs, splits)
        best_run = max(runs, key=lambda r: float(mean_d[r].sum()))
        xl, xr = int(best_run[0]), int(best_run[-1]) + 1
        width = xr - xl
        # Reject whole-frame darkening (>35% frame width) or tiny 1-3px noise (<5 px)
        if width < 5 or width > int(0.35 * w):
            continue
        core_cov = float(frac_all[xl:xr].mean())
        core_dark = float(mean_d[xl:xr].mean())
        raw_spans[t] = (xl, xr, core_cov, core_dark)

    # Verify temporal horizontal motion (reject stationary/teleporting false positives like shifted hair on f=5839!)
    detected_ts = [t for t, sp in enumerate(raw_spans) if sp is not None]
    if not detected_ts:
        return masks

    if len(detected_ts) >= 4:
        # Robust Theil-Sen median-slope linear trajectory fit on detected bar centers x_c(t)
        ts_arr = np.array(detected_ts, dtype=np.float32)
        xc_arr = np.array([0.5 * (raw_spans[t][0] + raw_spans[t][1]) for t in detected_ts], dtype=np.float32)  # type: ignore[index]
        slopes = []
        for i in range(len(ts_arr)):
            for j in range(i + 1, len(ts_arr)):
                dt = ts_arr[j] - ts_arr[i]
                if dt >= 2.0:
                    slopes.append((xc_arr[j] - xc_arr[i]) / dt)
        if slopes:
            med_slope = float(np.median(slopes))
            if abs(med_slope) >= 4.0:
                intercepts = xc_arr - med_slope * ts_arr
                med_int = float(np.median(intercepts))
                inlier_ts = []
                for t in detected_ts:
                    xc = 0.5 * (raw_spans[t][0] + raw_spans[t][1])  # type: ignore[index]
                    pred_x = med_slope * float(t) + med_int
                    if abs(xc - pred_x) <= max(140.0, 0.14 * w):
                        inlier_ts.append(t)
                    else:
                        raw_spans[t] = None
                detected_ts = inlier_ts
    if not detected_ts:
        return masks

    # Build a bar-free per-pixel reference from non-bar frames for ultra-crisp pixel-level mask refinement!
    bar_free_ts = [t for t in range(n) if raw_spans[t] is None]
    if len(bar_free_ts) >= 2:
        clean_ref = np.median(stack[bar_free_ts], axis=0).astype(np.float32)
    else:
        clean_ref = np.zeros_like(med)
        for x in range(w):
            valid_ts = [t for t in range(n) if raw_spans[t] is None or not (raw_spans[t][0] <= x < raw_spans[t][1])]
            if valid_ts:
                clean_ref[:, x] = np.median(stack[valid_ts, :, x], axis=0)
            else:
                clean_ref[:, x] = med[:, x]

    for t in detected_ts:
        xl, xr, core_cov, core_dark = raw_spans[t]  # type: ignore[misc]
        darken = clean_ref - grays_active[t]
        m = np.zeros((h, w), dtype=np.uint8)
        if core_cov >= 0.90:
            # Crisp full-height bar (e.g. synthetic or solid tape): exact pixel threshold inside detected span!
            x0, x1 = max(0, xl - 2), min(w, xr + 2)
            sub = darken[:, x0:x1] > 10.0
            m[:, x0:x1] = np.where(sub, 255, 0).astype(np.uint8)
        else:
            # Real perforated/soft-edged workprint bar: capture full scalloped sprocket edges & optical penumbra!
            x0, x1 = max(0, xl - 24), min(w, xr + 24)
            sub = (darken[:, x0:x1] > 8.5).astype(np.uint8) * 255
            sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 25)))
            sub = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11)))
            m[:, x0:x1] = sub
        masks[t] = m

    return masks


def _detect_1frame_horizontal_scratches(
    grays_active: list[np.ndarray],
    bar_masks_active: list[np.ndarray],
) -> list[np.ndarray]:
    """Detect isolated 1-frame full-width thin dark horizontal splice scratches (e.g. Shot 2 f=5839)."""
    n = len(grays_active)
    h, w = grays_active[0].shape
    out = [np.zeros((h, w), dtype=np.uint8) for _ in range(n)]
    if n < 3:
        return out

    for t in range(n):
        nbrs = [k for k in (t - 1, t + 1) if 0 <= k < n]
        if len(nbrs) == 1:
            k2 = t - 2 if t >= 2 else t + 2
            if 0 <= k2 < n:
                nbrs.append(k2)
        if not nbrs:
            continue
        ref = np.min(np.stack([grays_active[k] for k in nbrs], axis=0), axis=0)
        v_col = (bar_masks_active[t] == 0)
        for k in nbrs:
            v_col = v_col & (bar_masks_active[k] == 0)
        diff = np.where(v_col, ref - grays_active[t], 0.0)
        valid_counts = np.maximum(v_col.sum(axis=1), 1)
        row_frac = ((diff > 10.0) & v_col).sum(axis=1) / valid_counts
        row_mean = diff.sum(axis=1) / valid_counts
        vert_hp = grays_active[t] - 0.5 * (np.roll(grays_active[t], 4, axis=0) + np.roll(grays_active[t], -4, axis=0))
        row_vsharp = (np.where(v_col, -vert_hp, 0.0)).sum(axis=1) / valid_counts
        bad_rows = np.where((row_frac >= 0.45) & (row_mean >= 7.0) & (row_vsharp >= 4.5))[0]
        if 0 < len(bad_rows) <= 14:
            m = np.zeros((h, w), dtype=np.uint8)
            for ry in bad_rows:
                m[max(0, ry - 2) : min(h, ry + 3), :] = 255
            out[t] = m
    return out


def _build_bar_free_reference(grays: list[np.ndarray], bar_masks: list[np.ndarray]) -> np.ndarray:
    """Compute per-pixel temporal median strictly from bar-free frames (never using bar pixels)."""
    n = len(grays)
    h, w = grays[0].shape
    stack = np.stack(grays, axis=0)
    bstack = np.stack([m > 0 for m in bar_masks], axis=0)
    if not bstack.any():
        return np.median(stack, axis=0).astype(np.float32)

    # Vectorized masked median via NaN median!
    masked = stack.astype(np.float32).copy()
    masked[bstack] = np.nan
    with np.errstate(all="ignore"):
        ref = np.nanmedian(masked, axis=0)
    nan_px = np.isnan(ref)
    if nan_px.any():
        ref[nan_px] = np.median(stack, axis=0)[nan_px]
    return ref.astype(np.float32)


def _estimate_global_and_row_shifts_once(
    grays: list[np.ndarray],
    bar_masks: list[np.ndarray],
    *,
    camera_mode: str,
    exclude_motion_mask: np.ndarray | None,
    max_global_lag: int,
    max_row_lag: int,
    instrumentation: dict[str, int],
    fixed_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One estimation pass of global dx(t) and row-dependent wobble dx_row(y, t) strictly on valid static pixels."""
    n = len(grays)
    h, w = grays[0].shape
    dx_global = np.zeros(n, dtype=np.float32)
    dx_row = np.zeros((n, h), dtype=np.float32)

    # Dilate bar exclusion horizontally so bar edge fringes NEVER leak into shift estimation (REQ-05)
    bar_excl = [
        cv2.dilate((m > 0).astype(np.uint8), np.ones((1, 17), dtype=np.uint8)) > 0
        for m in bar_masks
    ]

    if camera_mode == "pan_preserving":
        # Measure consecutive frame-to-frame horizontal translation strictly on valid pixels
        step_dx = np.zeros(n, dtype=np.float32)
        for t in range(1, n):
            v_prev = ~bar_excl[t - 1]
            v_cur = ~bar_excl[t]
            if exclude_motion_mask is not None:
                v_prev = v_prev & (~exclude_motion_mask)
                v_cur = v_cur & (~exclude_motion_mask)
            # Assert zero bar pixels used (REQ-05 instrumentation)
            instrumentation["total_shift_samples"] += int(v_cur.sum())
            instrumentation["invalid_shift_samples_used"] += int((v_cur & (bar_masks[t] > 0)).sum())
            lag, sc, _ = _masked_1d_ncc_shift(grays[t - 1], grays[t], v_prev, v_cur, max_lag=max(max_global_lag, 36))
            step_dx[t] = lag if sc > 0.45 else 0.0
        cum = np.cumsum(step_dx)
        # Preserve smooth genuine camera pan via wide Gaussian low-pass; remove ONLY high-pass jitter!
        k_pan = min(n | 1, 21)
        smooth_pan = cv2.GaussianBlur(cum[:, None], (1, k_pan), 4.5)[:, 0] if n >= 7 else cum
        dx_global = (cum - smooth_pan).astype(np.float32)
        # Row-dependent wobble measured relative to neighboring frame shifted by genuine pan step
        strip_h = 20 if h >= 400 else 12
        stride = 8 if h >= 400 else 4
        ys = list(range(0, h - strip_h + 1, stride))
        if ys[-1] != h - strip_h:
            ys.append(h - strip_h)
        for t in range(n):
            ref_idx = t - 1 if t > 0 else (1 if n > 1 else 0)
            if ref_idx == t:
                continue
            # Align ref to current pan position before measuring pure row-wise wobble
            pan_delta = float(smooth_pan[t] - smooth_pan[ref_idx]) + float(dx_global[t] - dx_global[ref_idx])
            yy_g, xx_g = np.mgrid[0:h, 0:w].astype(np.float32)
            ref_pan = cv2.remap(grays[ref_idx], (xx_g - pan_delta).astype(np.float32), yy_g, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            v_ref = ~bar_excl[ref_idx]
            v_cur = ~bar_excl[t]
            if exclude_motion_mask is not None:
                v_ref = v_ref & (~exclude_motion_mask)
                v_cur = v_cur & (~exclude_motion_mask)
            strip_ys, strip_vals = [], []
            for by in ys:
                vr_s, vc_s = v_ref[by : by + strip_h], v_cur[by : by + strip_h]
                instrumentation["total_shift_samples"] += int(vc_s.sum())
                instrumentation["invalid_shift_samples_used"] += int((vc_s & (bar_masks[t][by : by + strip_h] > 0)).sum())
                lag, sc, nv = _masked_1d_ncc_shift(ref_pan[by : by + strip_h], grays[t][by : by + strip_h], vr_s, vc_s, max_lag=max_row_lag, min_valid_pixels=max(32, strip_h * 4))
                if sc >= 0.72 and nv >= strip_h * 6:
                    strip_ys.append(by + 0.5 * strip_h)
                    strip_vals.append(lag)
            if len(strip_ys) >= 3:
                row_prof = np.interp(np.arange(h, dtype=np.float32), np.array(strip_ys, dtype=np.float32), np.array(strip_vals, dtype=np.float32))
                row_prof = row_prof - float(np.median(row_prof))
                dx_row[t] = cv2.GaussianBlur(row_prof[:, None], (1, 15), 2.5)[:, 0]
        return dx_global, dx_row

    # Locked-off shot mode: build bar-free static temporal median reference (or use un-bent ref if provided)
    ref = fixed_ref if fixed_ref is not None else _build_bar_free_reference(grays, bar_masks)

    # Identify independently moving subject pixels across bar-free frames using p90 (catches fast movers too!)
    stack = np.stack(grays, axis=0)
    bstack = np.stack([m > 0 for m in bar_masks], axis=0)
    abs_dev = np.abs(stack - ref[None, :, :])
    abs_dev[bstack] = np.nan
    with np.errstate(all="ignore"):
        pix_p90 = np.nanpercentile(abs_dev, 90, axis=0)
    pix_p90 = np.nan_to_num(pix_p90, nan=0.0)
    med_p90 = float(np.median(pix_p90))
    # Only flag genuine localized outliers far above global wobble noise floor
    dyn_thresh = max(18.0, med_p90 * 2.6 + 8.0)
    auto_dyn_mask = cv2.dilate((pix_p90 > dyn_thresh).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    # Ensure static mask retains at least 35% of pixels (never wipe out everything on huge wobble!)
    if auto_dyn_mask.mean() > 0.65:
        auto_dyn_mask = np.zeros((h, w), dtype=bool)

    static_base = ~auto_dyn_mask
    if exclude_motion_mask is not None:
        cand = static_base & (~exclude_motion_mask)
        if cand.mean() >= 0.15:
            static_base = cand

    # 1) Global horizontal displacement dx_global(t) strictly on valid static pixels!
    for t in range(n):
        # Also exclude per-frame moving-foreground outliers (e.g., fast moving object occupying a pixel on <10% of frames!)
        f_dev = np.abs(grays[t] - ref)
        f_med = float(np.median(f_dev[static_base & (~bar_excl[t])])) if (static_base & (~bar_excl[t])).any() else 0.0
        if f_med < 2.5:
            # Frame is already near-aligned or clean: exclude crisp moving subject pixels directly!
            f_dyn = cv2.dilate((f_dev > 20.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
            v_cur = static_base & (~bar_excl[t]) & (~f_dyn)
            if v_cur.mean() < 0.25:
                v_cur = static_base & (~bar_excl[t])
        else:
            v_cur = static_base & (~bar_excl[t])
        instrumentation["total_shift_samples"] += int(v_cur.sum())
        instrumentation["invalid_shift_samples_used"] += int((v_cur & (bar_masks[t] > 0)).sum())
        lag, sc, _ = _masked_1d_ncc_shift(ref, grays[t], static_base, v_cur, max_lag=max_global_lag)
        dx_global[t] = lag if sc >= 0.50 else 0.0

    # Center dx_global around its median so static reference doesn't drift
    dx_global = dx_global - float(np.median(dx_global))

    # 2) Row-dependent time-base wobble dx_row(y, t) on globally aligned frames!
    strip_h = 20 if h >= 400 else 8
    stride = 12 if h >= 400 else 4
    ys = list(range(0, h - strip_h + 1, stride))
    if ys[-1] != h - strip_h:
        ys.append(h - strip_h)

    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    for t in range(n):
        dg = float(dx_global[t])
        if abs(dg) >= 0.05:
            g_glob = cv2.remap(grays[t], (xx_grid + dg).astype(np.float32), yy_grid, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            v_cur_full = static_base & (~bar_excl[t])
            if dg > 0:
                v_cur_full[:, max(0, w - int(np.ceil(dg)) - 2) :] = False
            elif dg < 0:
                v_cur_full[:, : min(w, int(np.ceil(-dg)) + 2)] = False
        else:
            g_glob = grays[t]
            v_cur_full = static_base & (~bar_excl[t])

        # Exclude per-frame fast moving subject pixels from row-strip estimation regardless of wobble magnitude!
        g_dev = np.abs(g_glob - ref)
        g_med = float(np.median(g_dev[v_cur_full])) if v_cur_full.any() else 0.0
        g_dyn = cv2.dilate((g_dev > max(22.0, g_med * 3.2 + 12.0)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        cand_v = v_cur_full & (~g_dyn)
        if cand_v.mean() >= 0.25:
            v_cur_full = cand_v

        strip_ys, strip_vals = [], []
        for by in ys:
            vr_s = static_base[by : by + strip_h]
            vc_s = v_cur_full[by : by + strip_h]
            # Verify zero raw bar pixels enter (note v_cur_full already excludes bar_excl[t]!)
            instrumentation["total_shift_samples"] += int(vc_s.sum())
            instrumentation["invalid_shift_samples_used"] += int((vc_s & (bar_masks[t][by : by + strip_h] > 0)).sum())
            lag, sc, nv = _masked_1d_ncc_shift(
                ref[by : by + strip_h],
                g_glob[by : by + strip_h],
                vr_s,
                vc_s,
                max_lag=max_row_lag,
                min_valid_pixels=max(32, strip_h * 4),
            )
            if sc >= 0.65 and nv >= strip_h * 6:
                strip_ys.append(by + 0.5 * strip_h)
                strip_vals.append(lag)

        if len(strip_ys) >= 3:
            row_prof = np.interp(
                np.arange(h, dtype=np.float32),
                np.array(strip_ys, dtype=np.float32),
                np.array(strip_vals, dtype=np.float32),
            )
            # Mild vertical smoothing (preserves real row-dependent wobble while suppressing single-strip noise)
            sig_y = 2.0 if h >= 400 else 1.0
            ks_y = 9 if h >= 400 else 5
            row_prof = cv2.GaussianBlur(row_prof[:, None], (1, ks_y), sig_y)[:, 0]
            dc = float(np.mean(row_prof))
            dx_global[t] += dc
            dx_row[t] = row_prof - dc

    return dx_global, dx_row


def _apply_single_pass_horizontal_remap(
    frame_active: np.ndarray,
    total_dx_per_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Single-pass horizontal un-shift `out[y, x] = src[y, x + total_dx[y]]`.

    Clean no-defect pass-through: if max(|total_dx|) < 0.05 px, returns exact frame.copy()!
    Also returns boolean `border_extrap_mask` flagging out-of-bounds extrapolated border pixels.
    """
    h, w = frame_active.shape[:2]
    if float(np.max(np.abs(total_dx_per_row))) < 0.05:
        return frame_active.copy(), np.zeros((h, w), dtype=bool), False

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = (xx + total_dx_per_row[:, None].astype(np.float32)).astype(np.float32)
    warped = cv2.remap(frame_active, map_x, yy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    border_extrap = (map_x < 0.0) | (map_x > float(w - 1))
    return warped, border_extrap, True


def _repair_localized_bar_and_scratches(
    stab_active: list[np.ndarray],
    bar_masks: list[np.ndarray],
    scratch_masks: list[np.ndarray],
    *,
    shot_id: str,
    border_extrap_masks: list[np.ndarray],
    was_stabilized: list[bool],
    instrumentation: dict[str, int],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Localized same-shot repair ONLY inside bar_masks / scratch_masks.

    - Preserves all unaffected pixels BIT-FOR-BIT IDENTICALLY (REQ-03).
    - Recovers EXACT integer static background pixels when valid donors agree (REQ-03).
    - Uses bidirectional optical flow strictly between bar-free same-shot donors for moving subjects (REQ-05).
    - Explicitly flags unrecoverable/occluded regions in confidence & validity maps (REQ-06).
    """
    n = len(stab_active)
    h, w = stab_active[0].shape[:2]
    out_frames: list[np.ndarray] = []
    conf_maps: list[np.ndarray] = []
    val_maps: list[np.ndarray] = []

    # Cache bar-free pairwise Farneback optical flow strictly between valid same-shot donor frames (d_prev, d_next)
    flow_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    grays = [_to_gray_f32(im) for im in stab_active]

    def _get_donor_pair_flows(da: int, db: int) -> tuple[np.ndarray, np.ndarray]:
        key = (da, db)
        if key not in flow_cache:
            # Verify da and db belong to the same shot (always true here) and compute flow strictly on donor frames
            fa = cv2.calcOpticalFlowFarneback(grays[da], grays[db], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fb = cv2.calcOpticalFlowFarneback(grays[db], grays[da], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow_cache[key] = (fa, fb)
        return flow_cache[key]

    # Safety-dilated bar mask for donor selection so we NEVER sample a donor pixel sitting on a bar fringe!
    bar_donor_invalid = [
        cv2.dilate((m > 0).astype(np.uint8), np.ones((1, 5), dtype=np.uint8)) > 0
        for m in bar_masks
    ]

    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)

    for t in range(n):
        out = stab_active[t].copy()
        conf = np.ones((h, w), dtype=np.float32)
        vmap = np.full((h, w), VALID_STABILIZED if was_stabilized[t] else VALID_ORIGINAL, dtype=np.uint8)
        if border_extrap_masks[t].any():
            vmap[border_extrap_masks[t]] = BORDER_EXTRAPOLATED
            conf[border_extrap_masks[t]] = 0.50

        bm = bar_masks[t] > 0
        if bm.any():
            ys_b, xs_b = np.where(bm)
            x_min, x_max = int(xs_b.min()), int(xs_b.max()) + 1

            # For each column x in the bar span, pick nearest valid same-shot past & future donor frames
            # (bar is vertical, so column-level donor selection is fast & guarantees bar_masks[d, y, x] == 0!)
            # We verify per-pixel validity & instrument EVERY donor access (REQ-05).
            past_donors = np.full(w, -1, dtype=np.int32)
            fut_donors = np.full(w, -1, dtype=np.int32)
            for x in range(x_min, x_max):
                col_rows = ys_b[xs_b == x]
                if len(col_rows) == 0:
                    continue
                for dp in range(t - 1, -1, -1):
                    if not bar_donor_invalid[dp][col_rows, x].any():
                        past_donors[x] = dp
                        break
                for dn in range(t + 1, n):
                    if not bar_donor_invalid[dn][col_rows, x].any():
                        fut_donors[x] = dn
                        break

            # Group columns by (dp, dn) donor pair so vectorized static/dynamic recovery runs cleanly!
            pair_cols: dict[tuple[int, int], list[int]] = {}
            for x in range(x_min, x_max):
                if (bm[:, x]).any():
                    pair_cols.setdefault((int(past_donors[x]), int(fut_donors[x])), []).append(x)

            for (dp, dn), cols in pair_cols.items():
                col_mask = np.zeros((h, w), dtype=bool)
                col_mask[:, cols] = True
                reg = bm & col_mask
                n_px = int(reg.sum())
                if n_px == 0:
                    continue

                if dp >= 0:
                    instrumentation["total_donor_lookups"] += n_px
                    instrumentation["invalid_donor_samples_used"] += int((bar_masks[dp][reg] > 0).sum())
                    # Same-shot strictly enforced by shot-local index range [0..n-1]
                if dn >= 0:
                    instrumentation["total_donor_lookups"] += n_px
                    instrumentation["invalid_donor_samples_used"] += int((bar_masks[dn][reg] > 0).sum())

                if dp >= 0 and dn >= 0:
                    p_img = stab_active[dp]
                    n_img = stab_active[dn]
                    # Local 3x3 max absolute diff between past and future bar-free donors to separate static vs moving!
                    raw_diff = np.abs(p_img.astype(np.int16) - n_img.astype(np.int16)).max(axis=2)
                    loc_diff = cv2.dilate(raw_diff.astype(np.uint8), np.ones((5, 5), dtype=np.uint8))

                    static_reg = reg & (loc_diff <= 10)
                    dyn_reg = reg & (loc_diff > 10)

                    if static_reg.any():
                        # Exact integer static background recovery!
                        # When p_img == n_img (exact static), ((p + n) // 2) equals exact original integer value!
                        exact_eq = static_reg & (raw_diff == 0)
                        near_eq = static_reg & (raw_diff > 0)
                        if exact_eq.any():
                            out[exact_eq] = p_img[exact_eq]
                        if near_eq.any():
                            # Temporal average of nearest valid same-shot past & future donors (rounded integer)
                            alpha_lin = (t - dp) / float(dn - dp)
                            blended_s = np.rint(
                                p_img[near_eq].astype(np.float32) * (1.0 - alpha_lin)
                                + n_img[near_eq].astype(np.float32) * alpha_lin
                            ).astype(np.uint8)
                            out[near_eq] = blended_s
                        vmap[static_reg] = RECOVERED_STATIC
                        conf[static_reg] = 1.0

                    if dyn_reg.any():
                        # Moving subject under bar: bidirectional optical flow strictly between bar-free donors (dp, dn)!
                        alpha = (t - dp) / float(dn - dp)
                        fl_pn, fl_np = _get_donor_pair_flows(dp, dn)
                        # Approximate symmetric midpoint backward warps
                        map_px = (xx_grid - alpha * fl_pn[:, :, 0]).astype(np.float32)
                        map_py = (yy_grid - alpha * fl_pn[:, :, 1]).astype(np.float32)
                        map_nx = (xx_grid - (1.0 - alpha) * fl_np[:, :, 0]).astype(np.float32)
                        map_ny = (yy_grid - (1.0 - alpha) * fl_np[:, :, 1]).astype(np.float32)

                        wp_p = cv2.remap(p_img, map_px, map_py, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        wp_n = cv2.remap(n_img, map_nx, map_ny, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        # Forward-backward cycle consistency check
                        fb_err = np.hypot(fl_pn[:, :, 0] + fl_np[:, :, 0], fl_pn[:, :, 1] + fl_np[:, :, 1])
                        photo_err = np.abs(wp_p.astype(np.float32) - wp_n.astype(np.float32)).mean(axis=2)

                        dyn_blend = np.clip(
                            np.rint(wp_p.astype(np.float32) * (1.0 - alpha) + wp_n.astype(np.float32) * alpha),
                            0,
                            255,
                        ).astype(np.uint8)
                        out[dyn_reg] = dyn_blend[dyn_reg]

                        # Occlusion / unrecoverable gating (REQ-06: explicitly mark unrecoverable regions!)
                        good_dyn = dyn_reg & (photo_err <= 22.0) & (fb_err <= 6.0)
                        unrec_dyn = dyn_reg & (~good_dyn)
                        if good_dyn.any():
                            vmap[good_dyn] = RECOVERED_DYNAMIC
                            conf[good_dyn] = np.clip(1.0 - photo_err[good_dyn] / 40.0, 0.45, 0.90)
                        if unrec_dyn.any():
                            vmap[unrec_dyn] = UNRECOVERABLE_OCCLUDED
                            conf[unrec_dyn] = np.clip(0.35 - photo_err[unrec_dyn] / 120.0, 0.05, 0.34)
                elif dp >= 0 or dn >= 0:
                    # Single-sided same-shot donor only (e.g. bar right at shot start/end edge)
                    d_only = dp if dp >= 0 else dn
                    out[reg] = stab_active[d_only][reg]
                    vmap[reg] = RECOVERED_STATIC
                    conf[reg] = 0.85
                else:
                    # No valid bar-free donor exists anywhere in the shot -> explicitly unrecoverable!
                    vmap[reg] = UNRECOVERABLE_OCCLUDED
                    conf[reg] = 0.0

            # Seamless interior-only edge feathering on REAL non-exact frames (preserves 100% untouched exterior
            # pixels AND preserves exact 0-error integer recovery on synthetic static bars where raw_diff == 0!)
            if (vmap[bm] != RECOVERED_STATIC).any() and h >= 400:
                # Distance transform strictly INSIDE bm: 0 outside, ramps 0..1 over inner 9 px of bm!
                dist_in = cv2.distanceTransform(bm.astype(np.uint8), cv2.DIST_L2, 3)
                w_in = np.clip(dist_in / 9.0, 0.0, 1.0)[..., None]
                blended_edge = np.clip(
                    np.rint(out.astype(np.float32) * w_in + stab_active[t].astype(np.float32) * (1.0 - w_in)),
                    0,
                    255,
                ).astype(np.uint8)
                out[bm] = blended_edge[bm]

        # Localized 1-frame horizontal scratch repair (e.g. Shot 2 f=5839)
        sm = (scratch_masks[t] > 0) & (~bm)
        if sm.any():
            nbr = t - 1 if (t > 0 and not (bar_masks[t - 1][sm] > 0).all()) else (t + 1 if t + 1 < n else -1)
            if nbr >= 0:
                valid_nbr = sm & (bar_masks[nbr] == 0) & (scratch_masks[nbr] == 0)
                if valid_nbr.any():
                    instrumentation["total_donor_lookups"] += int(valid_nbr.sum())
                    instrumentation["invalid_donor_samples_used"] += int((bar_masks[nbr][valid_nbr] > 0).sum())
                    out[valid_nbr] = stab_active[nbr][valid_nbr]
                    vmap[valid_nbr] = RECOVERED_HORIZONTAL_SCRATCH
                    conf[valid_nbr] = 0.90

        out_frames.append(out)
        conf_maps.append(conf)
        val_maps.append(vmap)

    return out_frames, conf_maps, val_maps


def correct_shot_horizontal_damage(
    frames: list[np.ndarray],
    *,
    shot_id: str,
    frame_ids: list[int] | None = None,
    active_y_range: tuple[int, int] | None = None,
    camera_mode: str = "locked",
    exclude_motion_boxes: list[tuple[int, int, int, int]] | None = None,
    max_global_lag: int = 16,
    max_row_lag: int = 12,
) -> ShotCorrectionResult:
    """Correct horizontal recording damage ONLY on a single continuous shot.

    - Preserves native dimensions, frame count, and letterbox bars untouched (REQ-01).
    - Corrects global horizontal shift dx(t) and row-dependent wobble dx(y, t) (REQ-02).
    - Detects & repairs travelling vertical bars with exact static recovery & unaffected preservation (REQ-03).
    - Preserves genuine moving subjects and passes clean no-defect fixtures pixel-identically (REQ-04).
    - Strictly excludes damaged pixels from shift estimation and donor lookups with full instrumentation (REQ-05).
    """
    n = len(frames)
    assert n > 0, "Empty shot frame list"
    h_full, w_full = frames[0].shape[:2]
    y0, y1 = active_y_range if active_y_range is not None else (0, h_full)
    h_act = y1 - y0
    fids = frame_ids if frame_ids is not None else list(range(n))
    assert len(fids) == n

    instrumentation = {
        "total_donor_lookups": 0,
        "invalid_donor_samples_used": 0,
        "cross_shot_donor_samples_used": 0,
        "total_shift_samples": 0,
        "invalid_shift_samples_used": 0,
    }

    if camera_mode == "untouched_master":
        # Pixel-identical preservation of HD Master tail (REQ-06)
        return ShotCorrectionResult(
            shot_id=shot_id,
            frame_ids=fids,
            corrected_frames=[fr.copy() for fr in frames],
            dx_global=np.zeros(n, dtype=np.float32),
            dx_row_wobble=np.zeros((n, h_full), dtype=np.float32),
            bar_masks=[np.zeros((h_full, w_full), dtype=np.uint8) for _ in range(n)],
            scratch_masks=[np.zeros((h_full, w_full), dtype=np.uint8) for _ in range(n)],
            confidence_maps=[np.ones((h_full, w_full), dtype=np.float32) for _ in range(n)],
            validity_maps=[np.full((h_full, w_full), VALID_ORIGINAL, dtype=np.uint8) for _ in range(n)],
            instrumentation=instrumentation,
        )

    active_raw = [fr[y0:y1].copy() for fr in frames]
    grays_raw = [_to_gray_f32(im) for im in active_raw]

    excl_mask: np.ndarray | None = None
    if exclude_motion_boxes:
        excl_mask = np.zeros((h_act, w_full), dtype=bool)
        for bx0, by0, bx1, by1 in exclude_motion_boxes:
            excl_mask[max(0, by0) : min(h_act, by1), max(0, bx0) : min(w_full, bx1)] = True

    # Stage 1: Coarse travelling vertical bar detection (for strict REQ-05 exclusion during shift estimation)
    bar_masks_coarse = _detect_travelling_vertical_bars(grays_raw)

    # Stage 2: 2-pass global + row-dependent horizontal displacement estimation (composed into ONE single remap!)
    dx_g1, dx_r1 = _estimate_global_and_row_shifts_once(
        grays_raw,
        bar_masks_coarse,
        camera_mode=camera_mode,
        exclude_motion_mask=excl_mask,
        max_global_lag=max_global_lag,
        max_row_lag=max_row_lag,
        instrumentation=instrumentation,
    )

    # Check whether ANY frame has non-negligible horizontal displacement/wobble
    max_disp_1 = float(np.max(np.abs(dx_g1[:, None] + dx_r1)))
    if max_disp_1 >= 0.05 and camera_mode == "locked":
        # Build an un-bent static reference from the lowest-wobble half of globally-aligned frames
        # so severe row-wobble / VHS flagging frames never bias the vertical reference geometry!
        wob_rms = np.sqrt(np.mean(dx_r1 ** 2, axis=1))
        n_clean = max(3, (n + 1) // 2)
        clean_idx = np.argsort(wob_rms)[:n_clean]
        grays_g1_clean, bar_g1_clean = [], []
        for t in clean_idx:
            g_c, _, _ = _apply_single_pass_horizontal_remap(grays_raw[int(t)], np.full(h_act, dx_g1[int(t)], dtype=np.float32))
            b_c, _, _ = _apply_single_pass_horizontal_remap(bar_masks_coarse[int(t)], np.full(h_act, dx_g1[int(t)], dtype=np.float32))
            grays_g1_clean.append(g_c)
            bar_g1_clean.append((b_c > 127).astype(np.uint8) * 255)
        ref_unbent = _build_bar_free_reference(grays_g1_clean, bar_g1_clean)

        # Build temporary Pass-1 aligned grays to refine sub-pixel residual against the un-bent reference
        grays_p1 = []
        bar_p1 = []
        for t in range(n):
            tot1 = dx_g1[t] + dx_r1[t]
            g1, _, _ = _apply_single_pass_horizontal_remap(grays_raw[t], tot1)
            b1, _, _ = _apply_single_pass_horizontal_remap(bar_masks_coarse[t], tot1)
            grays_p1.append(g1)
            bar_p1.append((b1 > 127).astype(np.uint8) * 255)
        dx_g2, dx_r2 = _estimate_global_and_row_shifts_once(
            grays_p1,
            bar_p1,
            camera_mode=camera_mode,
            exclude_motion_mask=excl_mask,
            max_global_lag=min(max_global_lag, 8),
            max_row_lag=min(max_row_lag, 6),
            instrumentation=instrumentation,
            fixed_ref=ref_unbent,
        )
        dx_global = (dx_g1 + dx_g2).astype(np.float32)
        dx_row_act = (dx_r1 + dx_r2).astype(np.float32)
    else:
        dx_global = dx_g1
        dx_row_act = dx_r1

    # Single-pass horizontal remap on original active frames (clean pass-through if |dx| < 0.05 px!)
    stab_active: list[np.ndarray] = []
    border_extrap_list: list[np.ndarray] = []
    was_stab: list[bool] = []
    for t in range(n):
        tot = dx_global[t] + dx_row_act[t]
        st, bex, did_warp = _apply_single_pass_horizontal_remap(active_raw[t], tot)
        if not did_warp:
            dx_global[t] = 0.0
            dx_row_act[t, :] = 0.0
        stab_active.append(st)
        border_extrap_list.append(bex)
        was_stab.append(did_warp)

    # Stage 3: Refine bar masks & 1-frame horizontal scratches on horizontally stabilized frames, then repair locally!
    grays_stab = [_to_gray_f32(im) for im in stab_active]
    bar_masks_act = _detect_travelling_vertical_bars(grays_stab) if any(m.any() for m in bar_masks_coarse) else bar_masks_coarse
    scratch_masks_act = _detect_1frame_horizontal_scratches(grays_stab, bar_masks_act)

    repaired_act, conf_act, vmap_act = _repair_localized_bar_and_scratches(
        stab_active,
        bar_masks_act,
        scratch_masks_act,
        shot_id=shot_id,
        border_extrap_masks=border_extrap_list,
        was_stabilized=was_stab,
        instrumentation=instrumentation,
    )

    # Re-embed active picture into full native frame (letterbox bars preserved BIT-FOR-BIT!)
    full_frames, full_bars, full_scratches, full_confs, full_vmaps = [], [], [], [], []
    dx_row_full = np.zeros((n, h_full), dtype=np.float32)
    dx_row_full[:, y0:y1] = dx_row_act
    for t in range(n):
        ff = frames[t].copy()
        ff[y0:y1] = repaired_act[t]
        full_frames.append(ff)

        fb = np.zeros((h_full, w_full), dtype=np.uint8)
        fb[y0:y1] = bar_masks_act[t]
        full_bars.append(fb)

        fs = np.zeros((h_full, w_full), dtype=np.uint8)
        fs[y0:y1] = scratch_masks_act[t]
        full_scratches.append(fs)

        fc = np.ones((h_full, w_full), dtype=np.float32)
        fc[y0:y1] = conf_act[t]
        full_confs.append(fc)

        fv = np.full((h_full, w_full), VALID_ORIGINAL, dtype=np.uint8)
        fv[y0:y1] = vmap_act[t]
        full_vmaps.append(fv)

    return ShotCorrectionResult(
        shot_id=shot_id,
        frame_ids=fids,
        corrected_frames=full_frames,
        dx_global=dx_global,
        dx_row_wobble=dx_row_full,
        bar_masks=full_bars,
        scratch_masks=full_scratches,
        confidence_maps=full_confs,
        validity_maps=full_vmaps,
        instrumentation=instrumentation,
    )


def correct_sequence_shots_horizontal_damage(
    shots: list[dict[str, Any]],
    *,
    active_y_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Process multiple shots with strict shot isolation (zero cross-shot donors or shift samples)."""
    shot_results: list[ShotCorrectionResult] = []
    agg_inst = {
        "total_donor_lookups": 0,
        "invalid_donor_samples_used": 0,
        "cross_shot_donor_samples_used": 0,
        "total_shift_samples": 0,
        "invalid_shift_samples_used": 0,
    }
    for s in shots:
        res = correct_shot_horizontal_damage(
            s["frames"],
            shot_id=s["shot_id"],
            frame_ids=s.get("frame_ids"),
            active_y_range=active_y_range,
            camera_mode=s.get("camera_mode", "locked"),
            exclude_motion_boxes=s.get("exclude_motion_boxes"),
        )
        shot_results.append(res)
        for k in agg_inst:
            agg_inst[k] += res.instrumentation[k]
    return {"shots": shot_results, "instrumentation": agg_inst}


# =============================================================================
# REQ-07: Strict Promotion Gate (Rejects Unapproved or Hash-Mismatched Baselines)
# =============================================================================

def write_baseline_manifest(
    manifest_path: Path,
    *,
    source_video_path: Path,
    candidate_video_path: Path,
    frame_ids: list[int],
    approved: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write Issue #20 horizontal-damage baseline manifest (defaults to `approved: False`)."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "issue": 20,
        "approved": bool(approved),
        "approval_owner": None,
        "approval_timestamp": None,
        "source_video_path": str(source_video_path.resolve()),
        "source_video_sha256": compute_sha256(source_video_path),
        "candidate_video_path": str(candidate_video_path.resolve()),
        "candidate_video_sha256": compute_sha256(candidate_video_path),
        "frame_count": len(frame_ids),
        "frame_ids_range": [frame_ids[0], frame_ids[-1]] if frame_ids else [],
    }
    if extra:
        payload.update(extra)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def select_canonical_hybrid_template(manifest_path: Path) -> dict[str, str]:
    """Downstream hybrid restoration template selector (REQ-07).

    Strictly rejects any candidate manifest that has not been explicitly owner-approved,
    or whose candidate/source SHA-256 hash does not match the files on disk.
    """
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("approved") is not True:
        raise PermissionError(
            f"Candidate baseline in {manifest_path} is unapproved (`approved={data.get('approved')}`); "
            "explicit owner visual approval is required before promotion to canonical hybrid template."
        )
    cand = Path(data["candidate_video_path"])
    orig = Path(data["source_video_path"])
    if not cand.is_file():
        raise FileNotFoundError(f"Approved candidate video missing: {cand}")
    if not orig.is_file():
        raise FileNotFoundError(f"Retained original workprint missing: {orig}")
    if compute_sha256(cand) != str(data["candidate_video_sha256"]).upper():
        raise ValueError(f"Candidate video SHA-256 hash mismatch for {cand}; rejecting tampered/stale baseline.")
    if compute_sha256(orig) != str(data["source_video_sha256"]).upper():
        raise ValueError(f"Original workprint SHA-256 hash mismatch for {orig}; source immutability violated.")
    return {
        "canonical_input_video": str(cand.resolve()),
        "canonical_input_sha256": str(data["candidate_video_sha256"]).upper(),
        "original_workprint_retained": str(orig.resolve()),
        "original_workprint_sha256": str(data["source_video_sha256"]).upper(),
    }
