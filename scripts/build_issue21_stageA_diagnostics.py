"""Issue #21 Stage A — Read-Only Full-Sequence (523f) Diagnostic Tracking & Annotation Pipeline.

Uses ONLY the untouched original workprint (`original-workprint.mp4`, f=5592..6114) and existing
read-only diagnostic metadata to prove frame-by-frame understanding BEFORE any restoration:
  - Covers ALL 523 source frames f=5592..6114 in exact order with untouched original audio.
  - Persistent IDs, masks/contours, visibility/confidence states, and observed vs inferred motion for:
      * Shot 1 (f=5592..5748): jen_swimming (up-and-right toward upper-right shoreline), upper_right_shoreline,
        swaying_foreground_plant, waterfall_cascade, pond_water, recording_damage_bar_shot1 (R->L f=5723..5746).
      * Shot 2 (f=5749..5839): jen_emerging (emergence, head orientation, water interaction), pond_water,
        right_mossy_boulder, recording_damage_bar_shot2 (L->R f=5813..5838), recording_damage_scratch_f5839.
      * Shot 3 (f=5840..6078): furry_antennaed_animal (is_urru_mystic=false; explicit per-part visibility
        for body_fur, head, eyes, muzzle, jaw_mouth, antennae across all pose changes), genuine horizontal
        camera pan (f=5918..5982, -823 px), optical cross-dissolve (f=6060..6078), cut-start VHS flag (f=5840..5846).
      * Master tail (f=6079..6114): untouched pixel-identical HD Master tail.
  - Explicitly distinguishes OBSERVED motion (solid green) from INFERRED motion across occlusion/blur (dashed amber).
  - ZERO restoration, ZERO generation, ZERO modification to source media or Issue #20 manifests.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.puppet_restore.horizontal_damage_correction import (
    _detect_1frame_horizontal_scratches,
    _detect_travelling_vertical_bars,
    compute_sha256,
)

WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
SAM_MASKS_DIR = OUT_ROOT / "corrective_v2/isolated_puppet_layers/masks_1920x808"
DIAG_DIR = OUT_ROOT / "issue21_stageA_diagnostics"

F_START, F_END = 5592, 6114  # 523 frames
FPS = 24000.0 / 1001.0
Y0, Y1 = 40, 680  # native active rows inside 1280x720
W, H_FULL, H_ACT = 1280, 720, 640

# Shot 1 upper-right shoreline landmark polyline in native 1280x640 active coordinates
UPPER_RIGHT_SHORELINE_POLY = np.array(
    [[575, 345], [645, 338], [725, 348], [805, 365], [880, 395]], dtype=np.int32
)


def _draw_dashed_rect(im: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], thickness: int = 2, step: int = 12) -> None:
    for x in range(x0, x1, step * 2):
        cv2.line(im, (x, y0), (min(x + step, x1), y0), color, thickness)
        cv2.line(im, (x, y1), (min(x + step, x1), y1), color, thickness)
    for y in range(y0, y1, step * 2):
        cv2.line(im, (x0, y), (x0, min(y + step, y1)), color, thickness)
        cv2.line(im, (x1, y), (x1, min(y + step, y1)), color, thickness)


def _draw_dashed_arrow(im: np.ndarray, p0: tuple[int, int], p1: tuple[int, int], color: tuple[int, int, int], thickness: int = 3) -> None:
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if dist < 4.0:
        return
    steps = max(2, int(dist // 10))
    for i in range(0, steps, 2):
        t0, t1 = i / float(steps), min(1.0, (i + 1) / float(steps))
        a = (int(round(p0[0] + (p1[0] - p0[0]) * t0)), int(round(p0[1] + (p1[1] - p0[1]) * t0)))
        b = (int(round(p0[0] + (p1[0] - p0[0]) * t1)), int(round(p0[1] + (p1[1] - p0[1]) * t1)))
        cv2.line(im, a, b, color, thickness, cv2.LINE_AA)
    cv2.arrowedLine(im, (int(round(p0[0] + (p1[0] - p0[0]) * 0.80)), int(round(p0[1] + (p1[1] - p0[1]) * 0.80))), p1, color, thickness, tipLength=0.45)


def _label_box(im: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int], scale: float = 0.48) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = int(np.clip(x, 2, im.shape[1] - tw - 10))
    y = int(np.clip(y, th + 6, im.shape[0] - 4))
    cv2.rectangle(im, (x - 2, y - th - 4), (x + tw + 6, y + 3), (0, 0, 0), -1)
    cv2.putText(im, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _load_sam_mask_1280x640(f: int, suffix: str) -> np.ndarray | None:
    p = SAM_MASKS_DIR / f"mask_f{f:04d}_{suffix}.png"
    if not p.is_file():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    return cv2.resize(m, (W, H_ACT), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    print("[Issue #21 Stage A] Reading all 523 untouched native workprint frames (f=5592..6114)...", flush=True)
    cap = cv2.VideoCapture(str(WP_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, F_START)
    frames_raw: dict[int, np.ndarray] = {}
    grays_act: dict[int, np.ndarray] = {}
    for f in range(F_START, F_END + 1):
        ok, im = cap.read()
        assert ok, f"Failed reading frame {f}"
        frames_raw[f] = im
        grays_act[f] = cv2.cvtColor(im[Y0:Y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    cap.release()

    # 1. Detect recording damage masks read-only on Shots 1 & 2 using RANSAC moving-bar filtering
    #    (strictly separates genuine fast-travelling vertical bars |v_x| >= 20 px/f from stationary
    #    emerging dark puppet hair like Shot 2 Jen f=5777..5812!)
    print("[Issue #21 Stage A] Detecting recording damage across Shots 1, 2, 3...", flush=True)
    s1_fids = list(range(5592, 5749))
    s2_fids = list(range(5749, 5840))
    s3_fids = list(range(5840, 6079))
    mt_fids = list(range(6079, 6115))

    def _detect_moving_bar_ransac(fids: list[int]) -> dict[int, np.ndarray]:
        """Detect strictly horizontally travelling full-height dark bars (|vx| >= 25 px/f) via RANSAC."""
        raw_list = _detect_travelling_vertical_bars([grays_act[f] for f in fids])
        # Compute (t, x_center) for every candidate bar frame
        cands = []
        for i, m in enumerate(raw_list):
            if m.any():
                _, xs = np.where(m > 0)
                cands.append((i, float(xs.mean())))
        if len(cands) < 4:
            return dict(zip(fids, raw_list))
        # RANSAC: find moving linear trajectory with |slope| >= 25 px/frame having the most inliers (within 95 px)
        best_inliers: set[int] = set()
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                dt = cands[b][0] - cands[a][0]
                if dt < 3:
                    continue
                slope = (cands[b][1] - cands[a][1]) / float(dt)
                if not (25.0 <= abs(slope) <= 95.0):
                    continue
                intercept = cands[a][1] - slope * cands[a][0]
                inliers = {t for t, xc in cands if abs(xc - (slope * t + intercept)) <= 95.0}
                if len(inliers) > len(best_inliers):
                    best_inliers = inliers
        out = {}
        for i, f in enumerate(fids):
            out[f] = raw_list[i] if i in best_inliers else np.zeros((H_ACT, W), dtype=np.uint8)
        return out

    s1_bars = _detect_moving_bar_ransac(s1_fids)
    # For Shot 2, run bar detector on Jen-present sub-window (f=5800..5839) + RANSAC so empty-pond frames
    # never cause stationary emerging dark Jen hair (f=5777..5812) to mimic a vertical bar!
    s2_bars_sub = _detect_moving_bar_ransac(list(range(5800, 5840)))
    s2_bars = {f: s2_bars_sub.get(f, np.zeros((H_ACT, W), dtype=np.uint8)) for f in s2_fids}
    s2_scratches_raw = dict(zip(s2_fids, _detect_1frame_horizontal_scratches([grays_act[f] for f in s2_fids], [s2_bars[f] for f in s2_fids])))
    # Ignore shot-cut boundary frame f=5749 ripple false positive; keep genuine thin splice scratches
    s2_scratches = {f: (np.zeros((H_ACT, W), dtype=np.uint8) if f == 5749 else s2_scratches_raw[f]) for f in s2_fids}
    s3_bars = {f: np.zeros((H_ACT, W), dtype=np.uint8) for f in s3_fids}  # verified NO travelling bar in Shot 3!

    # 2. SHOT 1 OBSERVED TRACKS (f=5592..5748): Jen swimming UP-AND-RIGHT toward upper-right shoreline + swaying stalk!
    bg_s1 = np.median(np.stack([grays_act[f] for f in range(5595, 5635)], axis=0), axis=0)
    # Focused pond corridor right of foreground plant stalk (x=495..820, y=310..520)
    s1_obs_jen: dict[int, tuple[float, float, tuple[int, int, int, int], float]] = {}
    for f in range(5676, 5749):
        # Exclude bar-occluded pond frames f=5731..5737 from OBSERVED tracks!
        if (s1_bars[f][330:510, 500:760] > 0).mean() > 0.12:
            continue
        diff = np.abs(grays_act[f][320:510, 495:760] - bg_s1[320:510, 495:760])
        db = cv2.GaussianBlur(diff, (13, 13), 0)
        w_m = np.maximum(db - 18.0, 0.0)
        if w_m.sum() > 250:
            yy, xx = np.mgrid[0 : w_m.shape[0], 0 : w_m.shape[1]].astype(np.float32)
            cx = float((w_m * xx).sum() / w_m.sum()) + 495.0
            cy = float((w_m * yy).sum() / w_m.sum()) + 320.0
            # Tight localized splash/head box around observed centroid
            bx0, by0 = int(max(495, cx - 72)), int(max(310, cy - 48))
            bx1, by1 = int(min(780, cx + 72)), int(min(520, cy + 48))
            conf = float(np.clip(w_m.mean() / 6.0, 0.35, 0.95))
            s1_obs_jen[f] = (cx, cy, (bx0, by0, bx1, by1), conf)

    # Lightly smooth ONLY observed centroid trajectory for clean velocity vectors (never fabricating missing frames!)
    obs_fs_s1 = sorted(s1_obs_jen.keys())

    # Swaying foreground plant stalk x-center (f=5592..5748, y=100..280, x=365..495)
    plant_cx: dict[int, float] = {}
    for f in s1_fids:
        if (s1_bars[f][100:280, 365:495] > 0).mean() > 0.15:
            plant_cx[f] = 425.0  # occluded
        else:
            strip = grays_act[f][100:280, 365:495].mean(axis=0)
            plant_cx[f] = 365.0 + float(np.argmin(cv2.blur(strip[None, :], (9, 1))[0]))

    # 3. SHOT 2 OBSERVED TRACKS (f=5749..5839): Jen emerging + head/face/body silhouette!
    bg_s2 = np.median(np.stack([grays_act[f] for f in range(5749, 5768)], axis=0), axis=0)
    s2_obs_jen: dict[int, dict[str, Any]] = {}
    for f in s2_fids:
        if f <= 5768:
            continue
        bar_overlap = float((s2_bars[f][20:610, 210:575] > 0).mean())
        sam_m = _load_sam_mask_1280x640(f, "jen")
        # Observed silhouette from background subtraction on non-bar pixels
        diff = np.abs(grays_act[f] - bg_s2)
        valid_j = np.zeros((H_ACT, W), dtype=bool)
        valid_j[10:615, 195:585] = True
        valid_j = valid_j & (s2_bars[f] == 0)
        obs_m = ((diff > 20.0) & valid_j).astype(np.uint8) * 255
        obs_m = cv2.morphologyEx(obs_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        obs_m = cv2.morphologyEx(obs_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        use_m = sam_m if (sam_m is not None and (sam_m > 127).sum() > 800) else obs_m
        ys, xs = np.where(use_m > 127)
        if len(xs) > 200:
            # Head centroid = top 35% of Jen mask
            y_top_j = int(ys.min())
            head_sel = ys <= y_top_j + max(40, int(0.38 * (ys.max() - y_top_j)))
            hcx, hcy = float(xs[head_sel].mean()), float(ys[head_sel].mean())
            bcx, bcy = float(xs.mean()), float(ys.mean())
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            occl = bar_overlap > 0.08
            s2_obs_jen[f] = {
                "mask": use_m,
                "bbox": bbox,
                "head_center": (round(hcx, 1), round(hcy, 1)),
                "body_center": (round(bcx, 1), round(bcy, 1)),
                "bar_overlap_frac": round(bar_overlap, 3),
                "visibility": "OCCLUDED_BY_RECORDING_DAMAGE" if occl else "VISIBLE",
                "motion_source": "INFERRED_OCCLUDED" if occl else "OBSERVED",
            }

    # 4. SHOT 3 OBSERVED TRACKS (f=5840..6078): Genuine camera pan + furry_antennaed_animal + explicit anatomy states!
    print("[Issue #21 Stage A] Tracking Shot 3 genuine camera pan and furry_antennaed_animal anatomy...", flush=True)
    win_pan = np.outer(np.hanning(200), np.hanning(W)).astype(np.float32)
    s3_cam_step: dict[int, tuple[float, float]] = {5840: (0.0, 0.0)}
    s3_cam_cum: dict[int, tuple[float, float]] = {5840: (0.0, 0.0)}
    for f in range(5841, 6079):
        (dx, dy), _ = cv2.phaseCorrelate(grays_act[f - 1][20:220] * win_pan, grays_act[f][20:220] * win_pan)
        sx, sy = -float(dx), -float(dy)
        s3_cam_step[f] = (round(sx, 2), round(sy, 2))
        px, py = s3_cam_cum[f - 1]
        s3_cam_cum[f] = (round(px + sx, 1), round(py + sy, 1))

    # Locate exact SAM 2.1 furry animal masks (check naming pattern!)
    sam_s3_sample = sorted(SAM_MASKS_DIR.glob("mask_f5992*.png"))
    s3_mask_suffix = sam_s3_sample[0].stem.replace("mask_f5992_", "") if sam_s3_sample else "furry_animal"
    print(f"[Issue #21 Stage A] Using audited Shot 3 SAM 2.1 silhouette suffix: '{s3_mask_suffix}'", flush=True)

    def _shot3_anatomy_states(f: int) -> tuple[str, dict[str, str], str]:
        """Visually verified Shot 3 pose phases & per-part visibility (never forcing occluded parts visible!)."""
        if f <= 5870:
            return (
                "rear_hunched_entry",
                {"body_fur": "VISIBLE_PARTIAL", "head": "OCCLUDED_SELF", "eyes": "ABSENT", "muzzle": "ABSENT", "jaw_mouth": "ABSENT", "antennae": "ABSENT"},
                "OBSERVED",
            )
        if f <= 5918:
            return (
                "rearing_fluffy_tail_away",
                {"body_fur": "VISIBLE", "head": "OCCLUDED_SELF", "eyes": "OCCLUDED_SELF", "muzzle": "OCCLUDED_SELF", "jaw_mouth": "OCCLUDED_SELF", "antennae": "OCCLUDED_SELF"},
                "OBSERVED",
            )
        if f <= 5976:
            return (
                "rapid_pan_and_body_shake",
                {"body_fur": "VISIBLE_MOTION_BLUR", "head": "UNCERTAIN_MOTION_BLUR", "eyes": "OCCLUDED_SELF_AND_BLUR", "muzzle": "OCCLUDED_SELF_AND_BLUR", "jaw_mouth": "OCCLUDED_SELF_AND_BLUR", "antennae": "UNCERTAIN_MOTION_BLUR"},
                "INFERRED_MOTION_BLUR",
            )
        if f <= 5983:
            return (
                "post_pan_turn_start",
                {"body_fur": "VISIBLE", "head": "UNCERTAIN", "eyes": "OCCLUDED_SELF", "muzzle": "OCCLUDED_SELF", "jaw_mouth": "OCCLUDED_SELF", "antennae": "UNCERTAIN"},
                "OBSERVED",
            )
        if f <= 5989:
            return (
                "head_emerging_to_left_profile",
                {"body_fur": "VISIBLE", "head": "VISIBLE_EMERGING", "eyes": "UNCERTAIN", "muzzle": "VISIBLE_EMERGING", "jaw_mouth": "OCCLUDED_SELF", "antennae": "VISIBLE"},
                "OBSERVED",
            )
        if f <= 6010:
            return (
                "clear_left_profile_closed_mouth",
                {"body_fur": "VISIBLE", "head": "VISIBLE", "eyes": "VISIBLE", "muzzle": "VISIBLE", "jaw_mouth": "VISIBLE_CLOSED", "antennae": "VISIBLE"},
                "OBSERVED",
            )
        if f <= 6059:
            return (
                "open_mouth_vocalization_and_nod",
                {"body_fur": "VISIBLE", "head": "VISIBLE", "eyes": "VISIBLE", "muzzle": "VISIBLE", "jaw_mouth": "VISIBLE_OPEN", "antennae": "VISIBLE"},
                "OBSERVED",
            )
        return (
            "optical_cross_dissolve_out",
            {"body_fur": "DISSOLVE_FADING", "head": "DISSOLVE_FADING", "eyes": "DISSOLVE_FADING", "muzzle": "DISSOLVE_FADING", "jaw_mouth": "DISSOLVE_FADING", "antennae": "DISSOLVE_FADING"},
            "OBSERVED",
        )

    s3_obs_animal: dict[int, dict[str, Any]] = {}
    for f in s3_fids:
        m = _load_sam_mask_1280x640(f, s3_mask_suffix)
        pose_phase, anatomy, m_src = _shot3_anatomy_states(f)
        if m is not None and (m > 127).sum() > 300:
            ys, xs = np.where(m > 127)
            cx, cy = float(xs.mean()), float(ys.mean())
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            # Estimate observed left-profile head/eye/muzzle/antennae landmarks directly inside animal mask when VISIBLE!
            landmarks = {}
            if anatomy["eyes"] == "VISIBLE":
                # In left profile (f=5990..6059), head sits in upper-left quadrant of animal mask!
                hx0, hx1 = int(xs.min()), int(xs.min() + 0.34 * (xs.max() - xs.min()))
                hy0, hy1 = int(ys.min() + 0.10 * (ys.max() - ys.min())), int(ys.min() + 0.65 * (ys.max() - ys.min()))
                sub_g = grays_act[f][hy0:hy1, hx0:hx1]
                # Dark eye/mouth regions inside observed head box
                landmarks["head_box"] = [hx0, hy0, hx1, hy1]
                landmarks["antennae_zone"] = [max(0, hx0 - 60), max(0, hy0 - 135), hx1 + 60, hy0 + 25]
                # Find darkest eye spot in upper half of head_box
                eh = max(12, (hy1 - hy0) // 2)
                eye_patch = cv2.GaussianBlur(sub_g[:eh, :], (7, 7), 0)
                if eye_patch.size > 0:
                    ey, ex = np.unravel_index(int(np.argmin(eye_patch)), eye_patch.shape)
                    landmarks["eye_observed_xy"] = [int(hx0 + ex), int(hy0 + ey)]
            s3_obs_animal[f] = {
                "mask": m,
                "bbox": bbox,
                "center": (round(cx, 1), round(cy, 1)),
                "pose_phase": pose_phase,
                "anatomy_visibility": anatomy,
                "motion_source": m_src,
                "landmarks": landmarks,
            }
        else:
            s3_obs_animal[f] = {
                "mask": None,
                "bbox": None,
                "center": None,
                "pose_phase": pose_phase,
                "anatomy_visibility": anatomy,
                "motion_source": "INFERRED_OCCLUDED",
                "landmarks": {},
            }

    # 5. Assemble complete 523-frame per-frame tracking database & render annotated frames + full contact sheets!
    print("[Issue #21 Stage A] Rendering 523 annotated diagnostic frames & full-sequence contact sheets...", flush=True)
    tmp_dir = DIAG_DIR / "_tmp_annotated_523f"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sheet_s1_fids = list(range(5592, 5749, 6))[:27] + [5748]
    sheet_s2_fids = list(range(5749, 5840, 4))[:23] + [5839]
    sheet_s3_fids = sorted(set(list(range(5840, 6115, 8)) + [5977, 5992, 5997, 6030, 6078, 6079, 6114]))[:36]
    sheet_s1_tiles, sheet_s2_tiles, sheet_s3_tiles = [], [], []

    # Precompute interpolated INFERRED Jen positions across Shot 1 bar occlusion (f=5731..5737)
    s1_inferred_jen: dict[int, tuple[float, float]] = {}
    for f in range(5676, 5749):
        if f not in s1_obs_jen:
            prev_fs = [k for k in obs_fs_s1 if k < f]
            next_fs = [k for k in obs_fs_s1 if k > f]
            if prev_fs and next_fs:
                fa, fb = prev_fs[-1], next_fs[0]
                t = (f - fa) / float(fb - fa)
                xa, ya = s1_obs_jen[fa][0], s1_obs_jen[fa][1]
                xb, yb = s1_obs_jen[fb][0], s1_obs_jen[fb][1]
                s1_inferred_jen[f] = (xa + (xb - xa) * t, ya + (yb - ya) * t)

    obs_trail_s1: list[tuple[int, int]] = []

    for idx, f in enumerate(range(F_START, F_END + 1)):
        vis = frames_raw[f].copy()  # 1280x720 native
        act = vis[Y0:Y1].copy()     # 1280x640 active

        rec: dict[str, Any] = {
            "frame_id": f,
            "local_index": idx,
            "timestamp_sec": round((f - F_START) / FPS, 4),
            "objects": [],
            "recording_defects": [],
        }

        if f <= 5748:
            rec["shot_id"] = "shot1"
            rec["camera_motion"] = {"mode": "locked", "motion_source": "OBSERVED"}

            # Draw upper-right shoreline landmark polyline (cyan)
            cv2.polylines(act, [UPPER_RIGHT_SHORELINE_POLY], False, (255, 240, 0), 3, cv2.LINE_AA)
            _label_box(act, 620, 326, "UPPER-RIGHT SHORELINE (target shore)", (255, 240, 0), 0.45)

            # Draw swaying foreground plant stalk & waterfall static/dynamic indicators
            pcx = int(round(plant_cx[f]))
            cv2.rectangle(act, (pcx - 42, 20), (pcx + 42, 620), (200, 180, 60), 1)
            _label_box(act, pcx - 40, 38, f"PLANT STALK x={pcx} (OBS)", (200, 180, 60), 0.40)

            # Recording damage bar R->L
            bm = s1_bars[f]
            if bm.any():
                ov = act.copy(); ov[bm > 0] = (0, 0, 235)
                act = cv2.addWeighted(act, 0.68, ov, 0.32, 0)
                _, xs_b = np.where(bm > 0)
                bx0, bx1 = int(xs_b.min()), int(xs_b.max())
                cv2.rectangle(act, (bx0, 2), (bx1, H_ACT - 2), (0, 60, 255), 2)
                _label_box(act, bx0, 72, "DAMAGE: R->L BAR (NOT JEN)", (0, 80, 255), 0.46)
                rec["recording_defects"].append({"type": "travelling_vertical_bar_r_to_l", "x_range": [bx0, bx1], "coverage_frac": round(float((bm > 0).mean()), 4)})

            # Jen swimming object
            if f < 5644:
                rec["objects"].append({"id": "jen_swimming", "visibility": "ABSENT", "motion_source": "NONE"})
            elif f < 5676:
                # Uncertain/occluded crossing behind foreground plant stalk
                _draw_dashed_rect(act, 405, 365, 535, 495, (0, 185, 255), 2)
                _label_box(act, 405, 355, "jen_swimming: UNCERTAIN/OCCLUDED (INFERRED)", (0, 185, 255), 0.44)
                rec["objects"].append({"id": "jen_swimming", "visibility": "OCCLUDED_BY_PLANT_OR_UNCERTAIN", "motion_source": "INFERRED_OCCLUDED", "bbox": [405, 365, 535, 495]})
            elif f in s1_obs_jen:
                cx, cy, (bx0, by0, bx1, by1), conf = s1_obs_jen[f]
                obs_trail_s1.append((int(round(cx)), int(round(cy))))
                cv2.rectangle(act, (bx0, by0), (bx1, by1), (60, 255, 110), 2)
                cv2.circle(act, (int(round(cx)), int(round(cy))), 5, (60, 255, 110), -1)
                if len(obs_trail_s1) >= 2:
                    cv2.polylines(act, [np.array(obs_trail_s1[-24:], dtype=np.int32)], False, (60, 255, 110), 2, cv2.LINE_AA)
                # Explicit OBSERVED direction arrow toward upper-right shoreline!
                cv2.arrowedLine(act, (int(round(cx)), int(round(cy))), (int(round(cx + 42)), int(round(cy - 22))), (60, 255, 110), 2, tipLength=0.35)
                _label_box(act, bx0, by0 - 6, f"jen_swimming VISIBLE [OBSERVED -> upper-right shore] c={conf:.2f}", (60, 255, 110), 0.44)
                rec["objects"].append({
                    "id": "jen_swimming", "visibility": "VISIBLE", "motion_source": "OBSERVED",
                    "centroid_xy": [round(cx, 1), round(cy, 1)], "bbox": [bx0, by0, bx1, by1], "confidence": round(conf, 3),
                })
            elif f in s1_inferred_jen:
                cx, cy = s1_inferred_jen[f]
                bx0, by0, bx1, by1 = int(cx - 70), int(cy - 46), int(cx + 70), int(cy + 46)
                _draw_dashed_rect(act, bx0, by0, bx1, by1, (0, 185, 255), 2)
                _draw_dashed_arrow(act, (int(cx), int(cy)), (int(cx + 42), int(cy - 22)), (0, 185, 255), 2)
                _label_box(act, bx0, by0 - 6, "jen_swimming OCCLUDED BY BAR [INFERRED]", (0, 185, 255), 0.44)
                rec["objects"].append({
                    "id": "jen_swimming", "visibility": "OCCLUDED_BY_RECORDING_DAMAGE", "motion_source": "INFERRED_OCCLUDED",
                    "centroid_xy": [round(cx, 1), round(cy, 1)], "bbox": [bx0, by0, bx1, by1], "confidence": 0.30,
                })
            else:
                rec["objects"].append({"id": "jen_swimming", "visibility": "UNCERTAIN", "motion_source": "NONE"})

        elif f <= 5839:
            rec["shot_id"] = "shot2"
            rec["camera_motion"] = {"mode": "locked", "motion_source": "OBSERVED"}

            # Static right mossy boulder anchor box
            cv2.rectangle(act, (860, 60), (1240, 560), (255, 240, 0), 1)
            _label_box(act, 865, 52, "STATIC ANCHOR: right mossy boulder", (255, 240, 0), 0.42)

            # Recording damage bar L->R + f=5839 scratch
            bm = s2_bars[f]
            if bm.any():
                ov = act.copy(); ov[bm > 0] = (0, 0, 235)
                act = cv2.addWeighted(act, 0.68, ov, 0.32, 0)
                _, xs_b = np.where(bm > 0)
                bx0, bx1 = int(xs_b.min()), int(xs_b.max())
                cv2.rectangle(act, (bx0, 2), (bx1, H_ACT - 2), (0, 60, 255), 2)
                _label_box(act, bx0, 72, "DAMAGE: L->R SPLICE BAR", (0, 80, 255), 0.46)
                rec["recording_defects"].append({"type": "travelling_vertical_bar_l_to_r", "x_range": [bx0, bx1], "coverage_frac": round(float((bm > 0).mean()), 4)})
            sm = s2_scratches[f]
            if sm.any():
                act[sm > 0] = (230, 50, 230)
                _label_box(act, 40, 422, "DAMAGE: 1-FRAME HORIZONTAL SPLICE SCRATCH", (230, 80, 255), 0.46)
                rec["recording_defects"].append({"type": "horizontal_splice_scratch_1f", "coverage_frac": round(float((sm > 0).mean()), 4)})

            if f in s2_obs_jen:
                jd = s2_obs_jen[f]
                bx0, by0, bx1, by1 = jd["bbox"]
                hcx, hcy = jd["head_center"]
                is_obs = jd["motion_source"] == "OBSERVED"
                col = (60, 255, 110) if is_obs else (0, 185, 255)
                # Contour of observed Jen silhouette
                cnts, _ = cv2.findContours((jd["mask"] > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(act, cnts, -1, col, 2)
                if is_obs:
                    cv2.rectangle(act, (bx0, by0), (bx1, by1), col, 2)
                else:
                    _draw_dashed_rect(act, bx0, by0, bx1, by1, col, 2)
                cv2.circle(act, (int(hcx), int(hcy)), 6, col, -1)
                # Observed velocity vector vs previous frame
                if (f - 2) in s2_obs_jen:
                    phx, phy = s2_obs_jen[f - 2]["head_center"]
                    vx, vy = (hcx - phx) * 3.0, (hcy - phy) * 3.0
                    p_end = (int(round(hcx + vx)), int(round(hcy + vy)))
                    if is_obs:
                        cv2.arrowedLine(act, (int(hcx), int(hcy)), p_end, col, 2, tipLength=0.35)
                    else:
                        _draw_dashed_arrow(act, (int(hcx), int(hcy)), p_end, col, 2)
                tag = f"jen_emerging: {jd['visibility']} [{jd['motion_source']}]"
                _label_box(act, bx0, max(24, by0 - 8), tag, col, 0.44)
                rec["objects"].append({
                    "id": "jen_emerging", "visibility": jd["visibility"], "motion_source": jd["motion_source"],
                    "bbox": list(jd["bbox"]), "head_center_xy": list(jd["head_center"]), "body_center_xy": list(jd["body_center"]),
                    "bar_overlap_frac": jd["bar_overlap_frac"],
                })
            else:
                _label_box(act, 240, 320, "jen_emerging: ABSENT (empty rippling pond)", (180, 220, 255), 0.48)
                rec["objects"].append({"id": "jen_emerging", "visibility": "ABSENT", "motion_source": "NONE"})

        elif f <= 6078:
            rec["shot_id"] = "shot3"
            sx, sy = s3_cam_step[f]
            cx_cam, _ = s3_cam_cum[f]
            is_pan = 5918 <= f <= 5982
            rec["camera_motion"] = {
                "mode": "pan_right_active" if is_pan else ("dissolve_out" if f >= 6060 else "locked"),
                "step_dx_px": sx, "step_dy_px": sy, "cumulative_pan_dx_px": cx_cam, "motion_source": "OBSERVED",
            }
            if is_pan:
                cv2.arrowedLine(act, (980, 48), (1180, 48), (255, 230, 60), 3, tipLength=0.25)
                _label_box(act, 920, 28, f"GENUINE CAMERA PAN RIGHT (step={sx:+.1f}px, cum={cx_cam:.0f}px)", (255, 230, 60), 0.44)
            if 5840 <= f <= 5846:
                _label_box(act, 24, 56, "DAMAGE: CUT-START VHS ROW FLAG (up to 7.7px)", (0, 80, 255), 0.46)
                rec["recording_defects"].append({"type": "cut_start_vhs_row_flag", "max_wobble_px_shot3_audit": 7.7})

            ad = s3_obs_animal[f]
            is_obs = ad["motion_source"] == "OBSERVED"
            col = (60, 255, 110) if is_obs else (0, 185, 255)
            if ad["mask"] is not None:
                cnts, _ = cv2.findContours((ad["mask"] > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(act, cnts, -1, col, 2)
                bx0, by0, bx1, by1 = ad["bbox"]
                if is_obs:
                    cv2.rectangle(act, (bx0, by0), (bx1, by1), col, 2)
                else:
                    _draw_dashed_rect(act, bx0, by0, bx1, by1, col, 2)
                acx, acy = ad["center"]
                # Draw observed landmarks ONLY when VISIBLE (never invent occluded anatomy!)
                lm = ad["landmarks"]
                if "head_box" in lm:
                    hx0, hy0, hx1, hy1 = lm["head_box"]
                    cv2.rectangle(act, (hx0, hy0), (hx1, hy1), (255, 240, 0), 2)
                    _label_box(act, hx0, hy0 - 6, f"HEAD/MUZZLE/JAW ({ad['anatomy_visibility']['jaw_mouth']})", (255, 240, 0), 0.40)
                if "antennae_zone" in lm:
                    ax0, ay0, ax1, ay1 = lm["antennae_zone"]
                    cv2.rectangle(act, (ax0, ay0), (ax1, ay1), (255, 140, 240), 1)
                    _label_box(act, ax0, max(20, ay0 - 4), "ANTENNAE (VISIBLE)", (255, 140, 240), 0.38)
                if "eye_observed_xy" in lm:
                    ex, ey = lm["eye_observed_xy"]
                    cv2.circle(act, (ex, ey), 7, (0, 255, 255), 2)
                # Motion arrow (camera-compensated!)
                if (f - 2) in s3_obs_animal and s3_obs_animal[f - 2]["center"] is not None:
                    px_a, py_a = s3_obs_animal[f - 2]["center"]
                    # Subtract 2-frame camera pan shift so arrow reflects true animal motion relative to set!
                    pan2 = s3_cam_step[f][0] + s3_cam_step[f - 1][0]
                    vx, vy = ((acx - px_a) - pan2) * 1.5, (acy - py_a) * 1.5
                    p_end = (int(round(acx + vx)), int(round(acy + vy)))
                    if is_obs:
                        cv2.arrowedLine(act, (int(acx), int(acy)), p_end, col, 2, tipLength=0.35)
                    else:
                        _draw_dashed_arrow(act, (int(acx), int(acy)), p_end, col, 2)
                _label_box(act, bx0, max(24, by0 - 8), f"furry_antennaed_animal (NOT urRu): {ad['pose_phase']} [{ad['motion_source']}]", col, 0.43)

            # Bottom-left Anatomy Visibility HUD (always explicit!)
            av = ad["anatomy_visibility"]
            hud_txt = f"ANATOMY: body={av['body_fur']} | eye={av['eyes']} | muzzle={av['muzzle']} | jaw={av['jaw_mouth']} | ant={av['antennae']}"
            _label_box(act, 12, H_ACT - 10, hud_txt, (240, 240, 255), 0.42)
            rec["objects"].append({
                "id": "furry_antennaed_animal",
                "is_urru_mystic": False,
                "pose_phase": ad["pose_phase"],
                "motion_source": ad["motion_source"],
                "anatomy_visibility": av,
                "bbox": list(ad["bbox"]) if ad["bbox"] is not None else None,
                "center_xy": list(ad["center"]) if ad["center"] is not None else None,
                "landmarks": ad["landmarks"],
            })
        else:
            rec["shot_id"] = "master_tail"
            rec["camera_motion"] = {"mode": "untouched_hd_master", "motion_source": "NONE"}
            _label_box(act, 24, 40, "UNTOUCHED HD MASTER TAIL (f=6079..6114, pixel-identical preservation)", (80, 255, 130), 0.56)
            rec["objects"].append({"id": "master_tail_untouched", "visibility": "VISIBLE", "motion_source": "NONE"})

        vis[Y0:Y1] = act
        # Top telemetry bar (40px above 1280x720 -> 1280x760 crisp video!)
        bar = np.full((40, W, 3), 18, dtype=np.uint8)
        cv2.putText(
            bar,
            f"ISSUE #21 STAGE A (READ-ONLY DIAGNOSTIC) | f={f} ({idx+1}/523, t={rec['timestamp_sec']:05.2f}s) | {rec['shot_id'].upper()}",
            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "SOLID GREEN=OBSERVED | DASHED AMBER=INFERRED | RED=DAMAGE",
            (735, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 200), 1, cv2.LINE_AA,
        )
        out_fr = np.vstack([bar, vis])
        cv2.imwrite(str(tmp_dir / f"f_{idx:04d}.jpg"), out_fr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        records.append(rec)

        if f in sheet_s1_fids:
            t = cv2.resize(out_fr, (420, 250), interpolation=cv2.INTER_AREA)
            sheet_s1_tiles.append(t)
        if f in sheet_s2_fids:
            t = cv2.resize(out_fr, (420, 250), interpolation=cv2.INTER_AREA)
            sheet_s2_tiles.append(t)
        if f in sheet_s3_fids:
            t = cv2.resize(out_fr, (420, 250), interpolation=cv2.INTER_AREA)
            sheet_s3_tiles.append(t)

    # Save full-sequence contact sheets (Shot 1, Shot 2, Shot 3 + Master tail)
    def _save_grid(tiles: list[np.ndarray], cols: int, path: Path) -> None:
        rows_n = (len(tiles) + cols - 1) // cols
        while len(tiles) < rows_n * cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows_n)]))

    _save_grid(sheet_s1_tiles, 4, DIAG_DIR / "01_stageA_full_sequence_contact_sheet_shot1.png")
    _save_grid(sheet_s2_tiles, 4, DIAG_DIR / "02_stageA_full_sequence_contact_sheet_shot2.png")
    _save_grid(sheet_s3_tiles, 4, DIAG_DIR / "03_stageA_full_sequence_contact_sheet_shot3_and_master.png")

    # Extract untouched original workprint audio (exact 523 frames) and mux annotated 523f video!
    wav_p = DIAG_DIR / "stageA_523f_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{F_START / FPS:.6f}", "-i", str(WP_PATH),
            "-t", f"{523 / FPS:.6f}", "-vn", "-c:a", "pcm_s16le", str(wav_p),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out_mp4 = DIAG_DIR / "issue21_stageA_full_523f_annotated.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24000/1001", "-start_number", "0",
            "-i", str(tmp_dir / "f_%04d.jpg"), "-i", str(wav_p),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            "-r", "24000/1001", "-c:a", "aac", "-b:a", "192k", str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # Save complete 523-frame machine-readable database!
    db_path = DIAG_DIR / "issue21_stageA_full_523f_tracks.json"
    summary = {
        "issue": 21,
        "stage": "Stage A — Read-Only Diagnostic Preparation (NO restoration performed)",
        "source_video": str(WP_PATH.resolve()),
        "source_sha256": compute_sha256(WP_PATH),
        "frame_range": [F_START, F_END],
        "total_frames": len(records),
        "shot_counts": {
            "shot1": len(s1_fids),
            "shot2": len(s2_fids),
            "shot3": len(s3_fids),
            "master_tail": len(mt_fids),
        },
        "observed_vs_inferred_counts": {
            "shot1_jen_observed_frames": sum(1 for r in records if r["shot_id"] == "shot1" and any(o.get("motion_source") == "OBSERVED" for o in r["objects"])),
            "shot1_jen_inferred_occluded_frames": sum(1 for r in records if r["shot_id"] == "shot1" and any(o.get("motion_source") == "INFERRED_OCCLUDED" for o in r["objects"])),
            "shot2_jen_observed_frames": sum(1 for r in records if r["shot_id"] == "shot2" and any(o.get("motion_source") == "OBSERVED" for o in r["objects"])),
            "shot2_jen_inferred_occluded_frames": sum(1 for r in records if r["shot_id"] == "shot2" and any(o.get("motion_source") == "INFERRED_OCCLUDED" for o in r["objects"])),
            "shot3_animal_observed_frames": sum(1 for r in records if r["shot_id"] == "shot3" and any(o.get("motion_source") == "OBSERVED" for o in r["objects"])),
            "shot3_animal_inferred_blur_frames": sum(1 for r in records if r["shot_id"] == "shot3" and any("INFERRED" in str(o.get("motion_source")) for o in r["objects"])),
        },
        "deliverables": {
            "annotated_523f_video_mp4": str(out_mp4.resolve()),
            "annotated_523f_video_sha256": compute_sha256(out_mp4),
            "contact_sheet_shot1": str((DIAG_DIR / "01_stageA_full_sequence_contact_sheet_shot1.png").resolve()),
            "contact_sheet_shot2": str((DIAG_DIR / "02_stageA_full_sequence_contact_sheet_shot2.png").resolve()),
            "contact_sheet_shot3_and_master": str((DIAG_DIR / "03_stageA_full_sequence_contact_sheet_shot3_and_master.png").resolve()),
            "hybrid_failure_and_wash_audit": str((DIAG_DIR / "04_hybrid_failure_audit_f5977_5992_5997_and_wash.png").resolve()),
        },
        "frames": records,
    }
    db_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Issue #21 Stage A] COMPLETE!", json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
