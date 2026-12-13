"""Calibrated automated video quality-control (QC) engine and multimodal diagnostic sheet renderer.

Measures all 9 mandatory reconstruction fidelity dimensions against the original workprint:
  1. Localized motion magnitude, flow cosine alignment, and temporal speed correlation.
  2. Stationary-frame runs where the original moves (freezing before sudden movement).
  3. Individual character/prop landmark trajectories (cumulative displacement lag & RMSE).
  4. Motion acceleration discontinuities (sudden jolts / unnatural acceleration).
  5. Foreground/background motion separation & rigid-gliding detection (internal articulation).
  6. Optical-flow Jacobian foldovers & shear/divergence deformation (rubber-sheet / tearing).
  7. Character silhouette alignment (dilated edge F1) & CIELAB identity/colour stability.
  8. Temporal texture consistency (flow-warped photometric error & static-background shimmer).
  9. Keyframe boundary discontinuities (abrupt snap/pop at keyframe handoffs).

Supports empirical calibration against known-good master footage and rejected baselines,
and renders blind-review-ready consecutive frame strips & red/cyan alignment/flicker sheets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.hybrid_reconstruct_30s import _warp_array


def _scale_rois(
    rois: dict[str, tuple[int, int, int, int]],
    src_hw: tuple[int, int],
    eval_hw: tuple[int, int],
) -> dict[str, tuple[int, int, int, int]]:
    sh, sw = src_hw
    eh, ew = eval_hw
    sx = ew / float(sw)
    sy = eh / float(sh)
    out: dict[str, tuple[int, int, int, int]] = {}
    for name, (x0, y0, x1, y1) in rois.items():
        rx0 = max(0, min(ew - 2, round(x0 * sx)))
        ry0 = max(0, min(eh - 2, round(y0 * sy)))
        rx1 = max(rx0 + 2, min(ew, round(x1 * sx)))
        ry1 = max(ry0 + 2, min(eh, round(y1 * sy)))
        out[name] = (rx0, ry0, rx1, ry1)
    return out


def _default_grid_rois(width: int, height: int) -> tuple[dict[str, tuple[int, int, int, int]], dict[str, tuple[int, int, int, int]]]:
    """Fallback foreground/background ROIs when caller omits explicit ROIs."""
    fg = {
        "mid_left": (int(width * 0.10), int(height * 0.25), int(width * 0.45), int(height * 0.90)),
        "mid_center": (int(width * 0.35), int(height * 0.25), int(width * 0.70), int(height * 0.90)),
        "mid_right": (int(width * 0.60), int(height * 0.25), int(width * 0.92), int(height * 0.90)),
    }
    bg = {
        "upper_bg": (int(width * 0.15), int(height * 0.04), int(width * 0.85), int(height * 0.24)),
    }
    return fg, bg


def _edge_f1(gray_a: np.ndarray, gray_b: np.ndarray, *, dilate_px: int = 3) -> float:
    """Compute dilated Canny edge F1 score in [0, 1] measuring silhouette alignment without exact-pixel brittleness."""
    ea = cv2.Canny(gray_a, 35, 105) > 0
    eb = cv2.Canny(gray_b, 35, 105) > 0
    na = int(ea.sum())
    nb = int(eb.sum())
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
    ea_dil = cv2.dilate(ea.astype(np.uint8), k) > 0
    eb_dil = cv2.dilate(eb.astype(np.uint8), k) > 0
    recall = float(np.logical_and(ea, eb_dil).sum()) / float(na)
    precision = float(np.logical_and(eb, ea_dil).sum()) / float(nb)
    if precision + recall < 1e-6:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def _flow_deformation_stats(flow: np.ndarray) -> tuple[float, float]:
    """Return (foldover_pixel_pct, mean_shear_div_energy) for a dense flow field."""
    du_dx = np.gradient(flow[:, :, 0], axis=1)
    du_dy = np.gradient(flow[:, :, 0], axis=0)
    dv_dx = np.gradient(flow[:, :, 1], axis=1)
    dv_dy = np.gradient(flow[:, :, 1], axis=0)
    det = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx
    fold_pct = float(np.mean(det < 0.25) * 100.0)
    div = np.abs(du_dx + dv_dy)
    curl = np.abs(dv_dx - du_dy)
    deform = float(np.mean(div + curl))
    return fold_pct, deform


def run_video_qc(
    *,
    orig_frames: list[np.ndarray],
    cand_frames: list[np.ndarray],
    foreground_rois: dict[str, tuple[int, int, int, int]] | None = None,
    background_rois: dict[str, tuple[int, int, int, int]] | None = None,
    keyframe_indices: list[int] | None = None,
    eval_width: int = 640,
    start_frame_index: int = 0,
    fps: int = 24,
) -> dict[str, Any]:
    """Run all 9 automated video quality-control measurements comparing cand_frames against orig_frames."""
    n = len(orig_frames)
    if len(cand_frames) != n or n < 3:
        raise ValueError("orig_frames and cand_frames must have equal length >= 3")

    src_h, src_w = orig_frames[0].shape[:2]
    ew = min(src_w, max(64, eval_width))
    eh = max(32, round(ew * src_h / float(src_w)))

    if foreground_rois is None and background_rois is None:
        fg_src, bg_src = _default_grid_rois(src_w, src_h)
    else:
        fg_src = dict(foreground_rois or {})
        bg_src = dict(background_rois or {})

    fg_rois = _scale_rois(fg_src, (src_h, src_w), (eh, ew))
    bg_rois = _scale_rois(bg_src, (src_h, src_w), (eh, ew))
    all_rois = {**fg_rois, **bg_rois}

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    orig_res = [
        cv2.resize(f, (ew, eh), interpolation=cv2.INTER_AREA if f.shape[1] >= ew else cv2.INTER_CUBIC)
        for f in orig_frames
    ]
    cand_res = [
        cv2.resize(f, (ew, eh), interpolation=cv2.INTER_AREA if f.shape[1] >= ew else cv2.INTER_CUBIC)
        for f in cand_frames
    ]
    orig_grays = [clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in orig_res]
    cand_grays = [clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in cand_res]
    cand_labs = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) for f in cand_res]

    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    # Storage across t = 0..n-2 (pairs t -> t+1)
    orig_sp_by_roi: dict[str, list[float]] = {k: [] for k in all_rois}
    cand_sp_by_roi: dict[str, list[float]] = {k: [] for k in all_rois}
    cos_by_roi: dict[str, list[float]] = {k: [] for k in all_rois}
    orig_mean_vec: dict[str, list[tuple[float, float]]] = {k: [] for k in all_rois}
    cand_mean_vec: dict[str, list[tuple[float, float]]] = {k: [] for k in all_rois}

    orig_nonrigid_vals: list[float] = []
    cand_nonrigid_vals: list[float] = []
    orig_fg_bg_diff_vals: list[float] = []
    cand_fg_bg_diff_vals: list[float] = []

    foldover_pcts: list[float] = []
    deform_ratios: list[float] = []
    warp_photo_errs: list[float] = []
    frame_d1_all: list[float] = []
    static_bg_d1: list[float] = []
    static_bg_d2: list[float] = []
    temp_d2_all: list[float] = []

    edge_f1_by_roi: dict[str, list[float]] = {k: [] for k in fg_rois}
    lab_drift_by_roi: dict[str, list[float]] = {k: [] for k in fg_rois}
    lab_anchor_means: dict[str, np.ndarray] = {}
    for name, (x0, y0, x1, y1) in fg_rois.items():
        lab_anchor_means[name] = np.mean(cand_labs[0][y0:y1, x0:x1], axis=(0, 1))

    per_frame_diag: list[dict[str, Any]] = []

    for i in range(n):
        for name, (x0, y0, x1, y1) in fg_rois.items():
            f1 = _edge_f1(orig_grays[i][y0:y1, x0:x1], cand_grays[i][y0:y1, x0:x1], dilate_px=3)
            edge_f1_by_roi[name].append(f1)
            cur_mean = np.mean(cand_labs[i][y0:y1, x0:x1], axis=(0, 1))
            lab_drift_by_roi[name].append(float(np.linalg.norm(cur_mean - lab_anchor_means[name])))

        if 1 <= i <= n - 2:
            d2 = np.abs(
                cand_res[i + 1].astype(np.float32)
                - 2.0 * cand_res[i].astype(np.float32)
                + cand_res[i - 1].astype(np.float32)
            )
            temp_d2_all.append(float(np.mean(d2)))
            if bg_rois:
                bg_d2_vals = [float(np.mean(d2[y0:y1, x0:x1])) for (x0, y0, x1, y1) in bg_rois.values()]
                static_bg_d2.append(float(np.mean(bg_d2_vals)))

    for i in range(n - 1):
        fo = np.asarray(dis.calc(orig_grays[i], orig_grays[i + 1], np.zeros((eh, ew, 2), dtype=np.float32)), dtype=np.float32)
        fc = np.asarray(dis.calc(cand_grays[i], cand_grays[i + 1], np.zeros((eh, ew, 2), dtype=np.float32)), dtype=np.float32)
        # Backward flow i+1 -> i for flow-warped temporal texture consistency
        fc_bwd = np.asarray(dis.calc(cand_grays[i + 1], cand_grays[i], np.zeros((eh, ew, 2), dtype=np.float32)), dtype=np.float32)
        warped_prev = _warp_array(cand_res[i], fc_bwd, interp=cv2.INTER_LINEAR)
        photo_err = float(np.mean(np.abs(cand_res[i + 1].astype(np.float32) - warped_prev.astype(np.float32))))
        warp_photo_errs.append(photo_err)

        d1_img = np.abs(cand_res[i + 1].astype(np.float32) - cand_res[i].astype(np.float32))
        frame_d1_all.append(float(np.mean(d1_img)))
        if bg_rois:
            bg_d1_vals = [float(np.mean(d1_img[y0:y1, x0:x1])) for (x0, y0, x1, y1) in bg_rois.values()]
            static_bg_d1.append(float(np.mean(bg_d1_vals)))

        # Optical-flow deformation (Jacobian foldovers & shear/div ratio)
        _, o_def = _flow_deformation_stats(fo)
        c_fold, c_def = _flow_deformation_stats(fc)
        foldover_pcts.append(c_fold)
        deform_ratios.append(c_def / max(0.02, o_def))

        # Per-ROI motion metrics
        fg_o_vecs: list[np.ndarray] = []
        fg_c_vecs: list[np.ndarray] = []
        bg_o_vecs: list[np.ndarray] = []
        bg_c_vecs: list[np.ndarray] = []

        step_fg_nonrigid_o: list[float] = []
        step_fg_nonrigid_c: list[float] = []

        for name, (x0, y0, x1, y1) in all_rois.items():
            osub = fo[y0:y1, x0:x1]
            csub = fc[y0:y1, x0:x1]
            o_mag = np.linalg.norm(osub, axis=2)
            c_mag = np.linalg.norm(csub, axis=2)
            sp_o = float(np.mean(o_mag))
            sp_c = float(np.mean(c_mag))
            dot = float(np.sum(osub * csub))
            denom = float(np.sqrt(np.sum(osub * osub) * np.sum(csub * csub))) + 1e-6
            cos = float(np.clip(dot / denom, -1.0, 1.0))

            orig_sp_by_roi[name].append(sp_o)
            cand_sp_by_roi[name].append(sp_c)
            cos_by_roi[name].append(cos)

            # Active-subject displacement vector (top-20% moving pixels in ROI so static box padding does not dilute puppet trajectory)
            if name in fg_rois and float(np.max(o_mag)) >= 0.15:
                active = o_mag >= float(np.percentile(o_mag, 80.0))
                mv_o = np.mean(osub[active], axis=0)
                mv_c = np.mean(csub[active], axis=0)
            else:
                mv_o = np.mean(osub, axis=(0, 1))
                mv_c = np.mean(csub, axis=(0, 1))
            orig_mean_vec[name].append((float(mv_o[0]), float(mv_o[1])))
            cand_mean_vec[name].append((float(mv_c[0]), float(mv_c[1])))

            if name in fg_rois:
                fg_o_vecs.append(mv_o)
                fg_c_vecs.append(mv_c)
                # Internal non-rigid articulation = std of flow around the ROI's rigid mean shift
                step_fg_nonrigid_o.append(float(np.mean(np.linalg.norm(osub - mv_o[None, None, :], axis=2))))
                step_fg_nonrigid_c.append(float(np.mean(np.linalg.norm(csub - mv_c[None, None, :], axis=2))))
            else:
                bg_o_vecs.append(mv_o)
                bg_c_vecs.append(mv_c)

        if step_fg_nonrigid_o:
            orig_nonrigid_vals.append(float(np.mean(step_fg_nonrigid_o)))
            cand_nonrigid_vals.append(float(np.mean(step_fg_nonrigid_c)))
        if fg_o_vecs and bg_o_vecs:
            fg_mo = np.mean(np.stack(fg_o_vecs, axis=0), axis=0)
            fg_mc = np.mean(np.stack(fg_c_vecs, axis=0), axis=0)
            bg_mo = np.mean(np.stack(bg_o_vecs, axis=0), axis=0)
            bg_mc = np.mean(np.stack(bg_c_vecs, axis=0), axis=0)
            orig_fg_bg_diff_vals.append(float(np.linalg.norm(fg_mo - bg_mo)))
            cand_fg_bg_diff_vals.append(float(np.linalg.norm(fg_mc - bg_mc)))

        fg_sp_o_step = float(np.mean([orig_sp_by_roi[k][-1] for k in fg_rois])) if fg_rois else 0.0
        fg_sp_c_step = float(np.mean([cand_sp_by_roi[k][-1] for k in fg_rois])) if fg_rois else 0.0
        fg_cos_step = float(np.mean([cos_by_roi[k][-1] for k in fg_rois])) if fg_rois else 0.0
        per_frame_diag.append(
            {
                "local_idx": i,
                "frame": start_frame_index + i,
                "sec": round((start_frame_index + i) / float(fps), 3),
                "fg_orig_speed": round(fg_sp_o_step, 4),
                "fg_cand_speed": round(fg_sp_c_step, 4),
                "fg_flow_cosine": round(fg_cos_step, 4),
                "flow_warped_photo_err": round(photo_err, 4),
                "frame_d1": round(frame_d1_all[-1], 4),
                "foldover_pct": round(c_fold, 4),
            }
        )

    # 1. Localized motion summary
    roi_summary: dict[str, Any] = {}
    for name in all_rois:
        oa = np.asarray(orig_sp_by_roi[name], dtype=np.float32)
        ca = np.asarray(cand_sp_by_roi[name], dtype=np.float32)
        cosa = np.asarray(cos_by_roi[name], dtype=np.float32)
        om = float(np.mean(oa))
        cm = float(np.mean(ca))
        corr = float(np.corrcoef(oa, ca)[0, 1]) if float(np.std(oa)) > 1e-6 and float(np.std(ca)) > 1e-6 else 0.0
        roi_summary[name] = {
            "role": "foreground" if name in fg_rois else "background",
            "orig_mean_speed_px": round(om, 4),
            "cand_mean_speed_px": round(cm, 4),
            "speed_ratio": round(cm / max(1e-6, om), 4),
            "temporal_speed_corr": round(corr, 4),
            "mean_flow_cosine": round(float(np.mean(cosa)), 4),
        }

    fg_names = list(fg_rois.keys())
    fg_mean_ratio = float(np.mean([roi_summary[k]["speed_ratio"] for k in fg_names])) if fg_names else 0.0
    fg_mean_cos = float(np.mean([roi_summary[k]["mean_flow_cosine"] for k in fg_names])) if fg_names else 0.0
    fg_mean_corr = float(np.mean([roi_summary[k]["temporal_speed_corr"] for k in fg_names])) if fg_names else 0.0

    # 2. Stationary-frame runs where original contains movement
    stationary_runs_by_roi: dict[str, list[list[int]]] = {}
    max_run = 0
    total_stat_frames = 0
    for name in fg_names:
        oa = np.asarray(orig_sp_by_roi[name], dtype=np.float32)
        ca = np.asarray(cand_sp_by_roi[name], dtype=np.float32)
        active_thresh = max(0.18, float(np.percentile(oa, 35.0)) * 0.65)
        is_frozen = (oa >= active_thresh) & (ca < 0.35 * oa)
        runs: list[list[int]] = []
        run_start: int | None = None
        for idx, flag in enumerate(is_frozen):
            if bool(flag):
                if run_start is None:
                    run_start = idx
            elif run_start is not None:
                if idx - run_start >= 3:
                    runs.append([start_frame_index + run_start, start_frame_index + idx - 1])
                run_start = None
        if run_start is not None and (len(is_frozen) - run_start) >= 3:
            runs.append([start_frame_index + run_start, start_frame_index + len(is_frozen) - 1])
        stationary_runs_by_roi[name] = runs
        for r0, r1 in runs:
            rlen = r1 - r0 + 1
            max_run = max(max_run, rlen)
            total_stat_frames += rlen

    # 3. Individual character/landmark trajectories (cumulative displacement anchored at frame 0)
    trajectory_summary: dict[str, Any] = {}
    max_lag_overall = 0.0
    worst_lag_local_idx = 0
    for name in fg_names:
        ov = np.asarray(orig_mean_vec[name], dtype=np.float32)  # [N-1, 2]
        cv_arr = np.asarray(cand_mean_vec[name], dtype=np.float32)
        op = np.vstack([np.zeros((1, 2), dtype=np.float32), np.cumsum(ov, axis=0)])
        cp = np.vstack([np.zeros((1, 2), dtype=np.float32), np.cumsum(cv_arr, axis=0)])
        lag = np.linalg.norm(cp - op, axis=1)
        rmse = float(np.sqrt(np.mean(lag * lag)))
        mlag = float(np.max(lag))
        w_idx = int(np.argmax(lag))
        if mlag > max_lag_overall:
            max_lag_overall = mlag
            worst_lag_local_idx = w_idx
        cx = float(np.corrcoef(op[:, 0], cp[:, 0])[0, 1]) if float(np.std(op[:, 0])) > 1e-4 and float(np.std(cp[:, 0])) > 1e-4 else 1.0
        cy = float(np.corrcoef(op[:, 1], cp[:, 1])[0, 1]) if float(np.std(op[:, 1])) > 1e-4 and float(np.std(cp[:, 1])) > 1e-4 else 1.0
        trajectory_summary[name] = {
            "rmse_px": round(rmse, 4),
            "max_lag_px": round(mlag, 4),
            "worst_lag_frame": start_frame_index + w_idx,
            "corr_x": round(cx, 4),
            "corr_y": round(cy, 4),
        }

    # 4. Motion acceleration discontinuities
    accel_diffs_all: list[float] = []
    excess_spike_frames: list[int] = []
    if fg_names and n >= 4:
        fg_o_series = np.mean(np.stack([orig_sp_by_roi[k] for k in fg_names], axis=0), axis=0)
        fg_c_series = np.mean(np.stack([cand_sp_by_roi[k] for k in fg_names], axis=0), axis=0)
        ao = np.diff(fg_o_series)
        ac = np.diff(fg_c_series)
        adiff = np.abs(ac - ao)
        accel_diffs_all = [float(x) for x in adiff]
        med_ao = max(0.08, float(np.median(np.abs(ao))))
        for idx, val in enumerate(adiff):
            if float(val) > max(0.25, 2.5 * med_ao):
                excess_spike_frames.append(start_frame_index + idx + 1)
        p95_accel_ratio = float(np.percentile(np.abs(ac), 95.0)) / max(0.05, float(np.percentile(np.abs(ao), 95.0)))
    else:
        p95_accel_ratio = 1.0

    # 5. Foreground/background separation & rigid gliding detector
    orig_nr_mean = float(np.mean(orig_nonrigid_vals)) if orig_nonrigid_vals else 0.0
    cand_nr_mean = float(np.mean(cand_nonrigid_vals)) if cand_nonrigid_vals else 0.0
    non_rigid_ratio = cand_nr_mean / max(1e-5, orig_nr_mean) if orig_nr_mean > 0.04 else 1.0

    orig_fgbg_mean = float(np.mean(orig_fg_bg_diff_vals)) if orig_fg_bg_diff_vals else 0.0
    cand_fgbg_mean = float(np.mean(cand_fg_bg_diff_vals)) if cand_fg_bg_diff_vals else 0.0
    parallax_ratio = cand_fgbg_mean / max(1e-5, orig_fgbg_mean) if orig_fgbg_mean > 0.05 else 1.0

    rigid_gliding_suspected = bool(
        (orig_nr_mean > 0.06 and non_rigid_ratio < 0.55)
        or (orig_fgbg_mean > 0.08 and parallax_ratio < 0.45)
    )

    # 6. Silhouette & identity stability
    silhouette_summary: dict[str, Any] = {}
    for name in fg_names:
        silhouette_summary[name] = {
            "mean_edge_f1": round(float(np.mean(edge_f1_by_roi[name])), 4),
            "min_edge_f1": round(float(np.min(edge_f1_by_roi[name])), 4),
            "mean_lab_drift": round(float(np.mean(lab_drift_by_roi[name])), 4),
            "max_lab_drift": round(float(np.max(lab_drift_by_roi[name])), 4),
        }
    fg_mean_edge_f1 = float(np.mean([silhouette_summary[k]["mean_edge_f1"] for k in fg_names])) if fg_names else 1.0

    # 7. Keyframe boundary discontinuities
    kf_jumps: list[dict[str, Any]] = []
    max_kf_jump_ratio = 1.0
    worst_kf_idx: int | None = None
    if keyframe_indices:
        d1_arr = np.asarray(frame_d1_all, dtype=np.float32)
        for kf in sorted(set(keyframe_indices)):
            # Accept either local indices [0..n-1] or global indices [start..start+n-1]
            lk = kf - start_frame_index if (start_frame_index > 0 and kf >= start_frame_index) else kf
            if not (2 <= lk <= n - 3):
                continue
            step_before = float(d1_arr[lk - 1])
            step_after = float(d1_arr[lk])
            boundary_step = max(step_before, step_after)
            lo = max(0, lk - 5)
            hi = min(len(d1_arr), lk + 6)
            neighbors = [float(d1_arr[j]) for j in range(lo, hi) if j not in (lk - 1, lk)]
            med_nb = max(0.35, float(np.median(neighbors)) if neighbors else 0.5)
            ratio = boundary_step / med_nb
            kf_jumps.append(
                {
                    "keyframe": start_frame_index + lk,
                    "local_idx": lk,
                    "step_before": round(step_before, 4),
                    "step_after": round(step_after, 4),
                    "neighbor_median": round(med_nb, 4),
                    "jump_ratio": round(ratio, 4),
                }
            )
            if ratio > max_kf_jump_ratio:
                max_kf_jump_ratio = ratio
                worst_kf_idx = start_frame_index + lk

    # Aggregate headline scalar vector for empirical calibration
    headline = {
        "fg_mean_speed_ratio": round(fg_mean_ratio, 4),
        "fg_mean_flow_cosine": round(fg_mean_cos, 4),
        "fg_mean_speed_corr": round(fg_mean_corr, 4),
        "stationary_max_run_frames": int(max_run),
        "trajectory_max_lag_px": round(max_lag_overall, 4),
        "accel_excess_spike_count": len(excess_spike_frames),
        "non_rigid_articulation_ratio": round(non_rigid_ratio, 4),
        "parallax_ratio": round(parallax_ratio, 4),
        "mean_foldover_pct": round(float(np.mean(foldover_pcts)), 4),
        "mean_deformation_ratio": round(float(np.mean(deform_ratios)), 4),
        "fg_mean_edge_f1": round(fg_mean_edge_f1, 4),
        "flow_warped_photometric_err": round(float(np.mean(warp_photo_errs)), 4),
        "static_bg_mean_d1": round(float(np.mean(static_bg_d1)) if static_bg_d1 else 0.0, 4),
        "temp_2nd_deriv": round(float(np.mean(temp_d2_all)) if temp_d2_all else 0.0, 4),
        "max_kf_jump_ratio": round(max_kf_jump_ratio, 4),
    }

    return {
        "frame_count": n,
        "start_frame_index": start_frame_index,
        "fps": fps,
        "eval_resolution": [ew, eh],
        "headline": headline,
        "localized_motion": roi_summary,
        "stationary_runs": {
            "max_run_frames": int(max_run),
            "total_stationary_frames": int(total_stat_frames),
            "by_roi": stationary_runs_by_roi,
        },
        "trajectory": trajectory_summary,
        "acceleration": {
            "excess_spike_count": len(excess_spike_frames),
            "excess_spike_frames": excess_spike_frames[:20],
            "max_accel_diff_px": round(float(max(accel_diffs_all)) if accel_diffs_all else 0.0, 4),
            "p95_accel_ratio": round(p95_accel_ratio, 4),
        },
        "fg_bg_separation": {
            "orig_non_rigid_mean": round(orig_nr_mean, 4),
            "cand_non_rigid_mean": round(cand_nr_mean, 4),
            "non_rigid_articulation_ratio": round(non_rigid_ratio, 4),
            "orig_fg_bg_diff_mean": round(orig_fgbg_mean, 4),
            "cand_fg_bg_diff_mean": round(cand_fgbg_mean, 4),
            "parallax_ratio": round(parallax_ratio, 4),
            "rigid_gliding_suspected": rigid_gliding_suspected,
        },
        "deformation": {
            "mean_foldover_pct": round(float(np.mean(foldover_pcts)), 4),
            "max_foldover_pct": round(float(np.max(foldover_pcts)), 4),
            "mean_deformation_ratio": round(float(np.mean(deform_ratios)), 4),
        },
        "silhouette_stability": silhouette_summary,
        "temporal_texture": {
            "flow_warped_photometric_err": round(float(np.mean(warp_photo_errs)), 4),
            "max_flow_warped_photo_err": round(float(np.max(warp_photo_errs)), 4),
            "temp_2nd_deriv": round(float(np.mean(temp_d2_all)) if temp_d2_all else 0.0, 4),
            "static_bg_mean_d1": round(float(np.mean(static_bg_d1)) if static_bg_d1 else 0.0, 4),
            "static_bg_mean_d2": round(float(np.mean(static_bg_d2)) if static_bg_d2 else 0.0, 4),
        },
        "keyframe_discontinuity": {
            "max_jump_ratio": round(max_kf_jump_ratio, 4),
            "worst_keyframe": worst_kf_idx,
            "boundaries": kf_jumps,
        },
        "worst_local_indices": {
            "worst_lag_local_idx": int(worst_lag_local_idx),
            "worst_photo_err_local_idx": int(np.argmax(warp_photo_errs)),
            "worst_foldover_local_idx": int(np.argmax(foldover_pcts)),
        },
        "per_frame": per_frame_diag,
    }


# Direction: True = higher is better, False = lower is better
_METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "fg_mean_speed_ratio": True,
    "fg_mean_flow_cosine": True,
    "fg_mean_speed_corr": True,
    "stationary_max_run_frames": False,
    "trajectory_max_lag_px": False,
    "accel_excess_spike_count": False,
    "non_rigid_articulation_ratio": True,
    "parallax_ratio": True,
    "mean_foldover_pct": False,
    "fg_mean_edge_f1": True,
    "flow_warped_photometric_err": False,
    "static_bg_mean_d1": False,
    "temp_2nd_deriv": False,
    "max_kf_jump_ratio": False,
}


def calibrate_qc_baselines(
    *,
    good_reports: dict[str, dict[str, Any]],
    rejected_reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Calibrate QC reference bands directly from known-good master footage and previously rejected baselines."""
    if not good_reports or not rejected_reports:
        raise ValueError("Both good_reports and rejected_reports must be non-empty")

    metrics: dict[str, Any] = {}
    for key, higher_better in _METRIC_HIGHER_IS_BETTER.items():
        g_vals = [float(r["headline"][key]) for r in good_reports.values() if key in r.get("headline", {})]
        r_vals = [float(r["headline"][key]) for r in rejected_reports.values() if key in r.get("headline", {})]
        if not g_vals or not r_vals:
            continue
        g_mean = float(np.mean(g_vals))
        r_mean = float(np.mean(r_vals))
        g_best = float(max(g_vals) if higher_better else min(g_vals))
        r_worst = float(min(r_vals) if higher_better else max(r_vals))
        midpoint = 0.5 * (g_mean + r_mean)
        metrics[key] = {
            "higher_is_better": higher_better,
            "good_mean": round(g_mean, 4),
            "good_best": round(g_best, 4),
            "rejected_mean": round(r_mean, 4),
            "rejected_worst": round(r_worst, 4),
            "calibrated_midpoint": round(midpoint, 4),
        }

    return {
        "good_baselines": list(good_reports.keys()),
        "rejected_baselines": list(rejected_reports.keys()),
        "metrics": metrics,
    }


def score_against_calibration(qc_report: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    """Compare a candidate QC report against empirically calibrated good vs rejected baselines."""
    comparisons: dict[str, Any] = {}
    closer_to_good = 0
    closer_to_rejected = 0
    for key, band in calibration.get("metrics", {}).items():
        if key not in qc_report.get("headline", {}):
            continue
        val = float(qc_report["headline"][key])
        g_m = float(band["good_mean"])
        r_m = float(band["rejected_mean"])
        higher = bool(band["higher_is_better"])
        mid = float(band["calibrated_midpoint"])

        if abs(g_m - r_m) < 1e-5:
            status = "neutral"
        elif (val >= mid and higher) or (val <= mid and not higher):
            status = "closer_to_good"
            closer_to_good += 1
        else:
            status = "closer_to_rejected"
            closer_to_rejected += 1
        comparisons[key] = {
            "value": round(val, 4),
            "good_mean": g_m,
            "rejected_mean": r_m,
            "status": status,
        }
    return {
        "closer_to_good_count": closer_to_good,
        "closer_to_rejected_count": closer_to_rejected,
        "metrics": comparisons,
    }


def render_qc_diagnostic_sheets(
    *,
    orig_frames: list[np.ndarray],
    cand_frames: list[np.ndarray],
    qc_report: dict[str, Any],
    output_dir: Path,
    candidate_label: str = "Candidate",
    zoom_roi: tuple[int, int, int, int] | None = None,
    keyframe_indices: list[int] | None = None,
) -> dict[str, str]:
    """Render blind-review-ready consecutive frame strips & red/cyan alignment + temporal flicker diagnostic sheets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(orig_frames)
    src_h, src_w = orig_frames[0].shape[:2]
    start_f = int(qc_report.get("start_frame_index", 0))
    fps = int(qc_report.get("fps", 24))

    if zoom_roi is None:
        zx0, zy0, zx1, zy1 = int(src_w * 0.12), int(src_h * 0.22), int(src_w * 0.88), int(src_h * 0.92)
    else:
        zx0, zy0, zx1, zy1 = zoom_roi
    zx0 = max(0, min(src_w - 4, zx0))
    zy0 = max(0, min(src_h - 4, zy0))
    zx1 = max(zx0 + 4, min(src_w, zx1))
    zy1 = max(zy0 + 4, min(src_h, zy1))

    # Pick 6 consecutive frames centered around worst lag / motion defect window
    worst_lag = int(qc_report["worst_local_indices"]["worst_lag_local_idx"])
    w_start = max(0, min(n - 6, worst_lag - 2)) if n >= 6 else 0
    strip_indices = list(range(w_start, min(n, w_start + 6)))

    # Optional second consecutive strip around worst keyframe boundary (or worst photo err if no interior KF)
    worst_kf_global = qc_report["keyframe_discontinuity"].get("worst_keyframe")
    if worst_kf_global is not None:
        kf_local = int(worst_kf_global) - start_f
    elif keyframe_indices:
        interior = [k - start_f if k >= start_f else k for k in keyframe_indices if 2 <= (k - start_f if k >= start_f else k) <= n - 3]
        kf_local = interior[0] if interior else int(qc_report["worst_local_indices"]["worst_photo_err_local_idx"])
    else:
        kf_local = int(qc_report["worst_local_indices"]["worst_photo_err_local_idx"])
    k_start = max(0, min(n - 6, kf_local - 2)) if n >= 6 else 0
    kf_strip_indices = list(range(k_start, min(n, k_start + 6)))

    tile_w = 320
    tile_h = max(64, round(tile_w * (zy1 - zy0) / float(zx1 - zx0)))
    gap = 4

    def _build_pair_strip(indices: list[int], title: str) -> np.ndarray:
        cols = len(indices)
        hdr = 28
        row_h = tile_h + 22
        canvas = np.full((hdr + row_h * 2 + gap, cols * tile_w + (cols - 1) * gap, 3), 18, dtype=np.uint8)
        cv2.putText(canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 240), 1, cv2.LINE_AA)
        for ci, li in enumerate(indices):
            x0 = ci * (tile_w + gap)
            gf = start_f + li
            sec = gf / float(fps)
            o_crop = cv2.resize(orig_frames[li][zy0:zy1, zx0:zx1], (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            c_crop = cv2.resize(cand_frames[li][zy0:zy1, zx0:zx1], (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)

            y_r1 = hdr
            canvas[y_r1 + 22 : y_r1 + 22 + tile_h, x0 : x0 + tile_w] = o_crop
            cv2.putText(canvas, f"ORIG f={gf} ({sec:.2f}s)", (x0 + 6, y_r1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 220, 80), 1, cv2.LINE_AA)

            y_r2 = hdr + row_h + gap
            canvas[y_r2 + 22 : y_r2 + 22 + tile_h, x0 : x0 + tile_w] = c_crop
            cv2.putText(canvas, f"{candidate_label} f={gf}", (x0 + 6, y_r2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 235, 160), 1, cv2.LINE_AA)
        return canvas

    strip_a = _build_pair_strip(strip_indices, f"CONSECUTIVE STRIP A (Peak Motion/Lag Window) - {candidate_label}")
    strip_b = _build_pair_strip(kf_strip_indices, f"CONSECUTIVE STRIP B (Keyframe / Temporal Boundary) - {candidate_label}")
    sep = np.full((10, strip_a.shape[1], 3), 12, dtype=np.uint8)
    filmstrip = np.vstack([strip_a, sep, strip_b])
    filmstrip_path = output_dir / "qc_consecutive_filmstrip.png"
    cv2.imwrite(str(filmstrip_path), filmstrip)

    # Sheet B: Red/Cyan edge alignment + TRUE flow-warped temporal flicker/boiling heatmap at 3 key timestamps
    pick_indices = sorted({max(1, n // 4), max(1, min(n - 2, worst_lag)), max(1, (3 * n) // 4)})
    aw, ah = 480, max(96, round(480 * src_h / float(src_w)))
    dis_vis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rows_b: list[np.ndarray] = []
    for li in pick_indices:
        gf = start_f + li
        o_r = cv2.resize(orig_frames[li], (aw, ah), interpolation=cv2.INTER_AREA if src_w >= aw else cv2.INTER_CUBIC)
        c_r = cv2.resize(cand_frames[li], (aw, ah), interpolation=cv2.INTER_AREA if src_w >= aw else cv2.INTER_CUBIC)
        c_prev = cv2.resize(cand_frames[max(0, li - 1)], (aw, ah), interpolation=cv2.INTER_AREA if src_w >= aw else cv2.INTER_CUBIC)
        c_next = cv2.resize(cand_frames[min(n - 1, li + 1)], (aw, ah), interpolation=cv2.INTER_AREA if src_w >= aw else cv2.INTER_CUBIC)

        # Panel 1: Red/Cyan anaglyph (Cyan=Orig, Red=Cand -> exact match = neutral grey; offset = bright red/cyan fringe)
        og = cv2.cvtColor(o_r, cv2.COLOR_BGR2GRAY)
        cg = cv2.cvtColor(c_r, cv2.COLOR_BGR2GRAY)
        anaglyph = np.stack([og, og, cg], axis=2)

        # Panel 2: Motion-compensated (flow-warped) temporal flicker/boiling heatmap (x6)
        # Warps c_prev and c_next onto c_r along candidate optical flow so genuine panning edges do not false-alarm
        gp = cv2.cvtColor(c_prev, cv2.COLOR_BGR2GRAY)
        gn = cv2.cvtColor(c_next, cv2.COLOR_BGR2GRAY)
        f_prev = np.asarray(dis_vis.calc(cg, gp, np.zeros((ah, aw, 2), dtype=np.float32)), dtype=np.float32)
        f_next = np.asarray(dis_vis.calc(cg, gn, np.zeros((ah, aw, 2), dtype=np.float32)), dtype=np.float32)
        prev_w = _warp_array(c_prev, f_prev, interp=cv2.INTER_LINEAR)
        next_w = _warp_array(c_next, f_next, interp=cv2.INTER_LINEAR)
        d2_map = np.mean(
            np.abs(next_w.astype(np.float32) - 2.0 * c_r.astype(np.float32) + prev_w.astype(np.float32)),
            axis=2,
        )
        d2_u8 = np.clip(d2_map * 6.0, 0.0, 255.0).astype(np.uint8)
        heat = cv2.applyColorMap(d2_u8, cv2.COLORMAP_INFERNO)

        # Panel 3: Candidate actual frame
        row = np.full((ah + 26, aw * 3 + gap * 2, 3), 18, dtype=np.uint8)
        row[26 : 26 + ah, 0:aw] = anaglyph
        row[26 : 26 + ah, aw + gap : aw * 2 + gap] = heat
        row[26 : 26 + ah, (aw + gap) * 2 : aw * 3 + gap * 2] = c_r
        cv2.putText(row, f"f={gf} ({gf/fps:.2f}s) ALIGN (Cyan=Orig, Red=Cand)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 225), 1, cv2.LINE_AA)
        cv2.putText(row, "FLOW-WARPED FLICKER HEATMAP (x6)", (aw + gap + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(row, f"{candidate_label} FRAME", ((aw + gap) * 2 + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 235, 160), 1, cv2.LINE_AA)
        rows_b.append(row)

    align_path = output_dir / "qc_alignment_and_flicker.png"
    cv2.imwrite(str(align_path), np.vstack(rows_b))

    return {
        "consecutive_filmstrip_png": str(filmstrip_path),
        "alignment_and_flicker_png": str(align_path),
    }


__all__ = [
    "calibrate_qc_baselines",
    "render_qc_diagnostic_sheets",
    "run_video_qc",
    "score_against_calibration",
]
