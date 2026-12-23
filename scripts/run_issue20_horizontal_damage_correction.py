"""Run Issue #20 horizontal recording damage correction (pilot or full Mystic Valley sequence).

Focuses EXCLUSIVELY on horizontal recording damage removal at native 1280x720 resolution:
  - Global horizontal displacement dx(t) (preserving Shot 3's genuine camera pan)
  - Row-dependent time-base distortion / scanline wobble dx(y, t)
  - Travelling vertical workprint bars (Shot 1 R->L f=5723..5746, Shot 2 L->R f=5813..5838)
  - 1-frame full-width horizontal splice scratch (Shot 2 f=5839)
  - Pixel-identical preservation of HD master tail (f=6079..6114) in full mode
  - Zero upscaling, zero color grading, zero texture replacement, zero generative fill, zero paid GPU.

Usage:
  python scripts/run_issue20_horizontal_damage_correction.py --mode pilot
  python scripts/run_issue20_horizontal_damage_correction.py --mode full   # ONLY after pilot owner approval!
"""
from __future__ import annotations

import argparse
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
    BORDER_EXTRAPOLATED,
    RECOVERED_DYNAMIC,
    RECOVERED_HORIZONTAL_SCRATCH,
    RECOVERED_STATIC,
    UNRECOVERABLE_OCCLUDED,
    VALID_ORIGINAL,
    VALID_STABILIZED,
    ShotCorrectionResult,
    compute_sha256,
    correct_shot_horizontal_damage,
    write_baseline_manifest,
)

CONTRACT_PATH = ROOT / "docs/issue20-horizontal-damage-frozen-acceptance.json"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"

# Genuine moving-region exclusion boxes in native 1280x640 active coordinates (from Gate 1 audit)
SHOT_EXCLUDE_MOTION_BOXES: dict[str, list[tuple[int, int, int, int]]] = {
    "shot1": [
        (100, 90, 225, 490),   # waterfall stream
        (360, 0, 505, 640),    # swaying foreground plant stalk
        (490, 290, 860, 580),  # pond water & Jen swimming up-and-right toward upper-right shoreline
    ],
    "shot2": [
        (190, 0, 855, 640),    # Jen puppet & rippling pond water (leaves static left bank + right mossy boulder!)
    ],
    "shot3": [
        (360, 160, 1220, 640), # furry antennaed animal region (leaves left rocks/upper forest!)
    ],
}

# Static verification anchors (same anchors audited in Gate 1) for before-vs-after measurement
SHOT_VERIFY_ANCHORS: dict[str, tuple[int, int, int, int]] = {
    "shot1": (740, 20, 1140, 340),   # far rocky shelf
    "shot2": (860, 60, 1240, 560),   # right foreground mossy boulder
    "shot3": (40, 40, 310, 460),     # left rocks
}


def _read_frames(video_path: Path, f_start: int, f_end: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    out: list[np.ndarray] = []
    for f in range(f_start, f_end + 1):
        ok, im = cap.read()
        assert ok, f"Failed reading frame {f} from {video_path}"
        out.append(im)
    cap.release()
    return out


def _measure_static_stability(
    frames: list[np.ndarray],
    active_y: tuple[int, int],
    roi: tuple[int, int, int, int],
    bar_masks: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Measure global dx std/HF-RMS and row-wobble RMS/max on a bar-free static anchor ROI."""
    y0, y1 = active_y
    x0, ry0, x1, ry1 = roi
    # Keep only frames where the verification ROI itself has zero bar pixels
    valid_idxs = []
    for i, fr in enumerate(frames):
        if bar_masks is not None and (bar_masks[i][y0 + ry0 : y0 + ry1, x0:x1] > 0).any():
            continue
        valid_idxs.append(i)
    if len(valid_idxs) < 4:
        return {"n_clean_roi_frames": len(valid_idxs), "global_dx_std_px": 0.0, "row_wobble_rms_px": 0.0, "row_wobble_max_px": 0.0}

    grays = [cv2.cvtColor(frames[i][y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32) for i in valid_idxs]
    med = np.median(np.stack(grays, axis=0), axis=0)

    def _ncc(a: np.ndarray, b: np.ndarray, ml: int = 12) -> tuple[float, float]:
        a0 = a - a.mean(axis=1, keepdims=True)
        b0 = b - b.mean(axis=1, keepdims=True)
        w = a0.shape[1]
        sc = []
        for s in range(-ml, ml + 1):
            ra, ca = (a0[:, : w - s], b0[:, s:]) if s >= 0 else (a0[:, -s:], b0[:, : w + s])
            sc.append(float((ra * ca).sum()) / (float(np.sqrt((ra * ra).sum() * (ca * ca).sum())) + 1e-6))
        sc_a = np.array(sc, dtype=np.float32)
        k = int(np.argmax(sc_a))
        lag = float(k - ml)
        if 0 < k < len(sc_a) - 1:
            d = sc_a[k - 1] - 2.0 * sc_a[k] + sc_a[k + 1]
            if abs(d) > 1e-6:
                lag += float(np.clip(0.5 * (sc_a[k - 1] - sc_a[k + 1]) / d, -0.5, 0.5))
        return lag, float(sc_a[k])

    dxs = np.array([_ncc(med[ry0:ry1, x0:x1], g[ry0:ry1, x0:x1])[0] for g in grays], dtype=np.float32)
    wobs = []
    for ti, g in enumerate(grays):
        for yy in range(ry0, ry1 - 24, 16):
            lg, c = _ncc(med[yy : yy + 24, x0:x1], g[yy : yy + 24, x0:x1])
            if c > 0.85:
                wobs.append(lg - float(dxs[ti]))
    w_arr = np.array(wobs, dtype=np.float32) if wobs else np.zeros(1, dtype=np.float32)
    return {
        "n_clean_roi_frames": len(valid_idxs),
        "global_dx_std_px": round(float(dxs.std()), 4),
        "global_dx_hf_rms_px": round(float(np.sqrt(np.mean(np.diff(dxs) ** 2))), 4) if len(dxs) > 1 else 0.0,
        "row_wobble_rms_px": round(float(np.sqrt(np.mean(w_arr ** 2))), 4),
        "row_wobble_p95_px": round(float(np.percentile(np.abs(w_arr), 95)), 4),
        "row_wobble_max_px": round(float(np.max(np.abs(w_arr))), 4),
    }


def _encode_lossless_and_comparison(
    orig_frames: list[np.ndarray],
    corr_frames: list[np.ndarray],
    frame_ids: list[int],
    dx_global: np.ndarray,
    dx_row_wobble: np.ndarray,
    bar_masks: list[np.ndarray],
    source_video: Path,
    out_dir: Path,
    prefix: str,
    r_fps_str: str = "24000/1001",
) -> dict[str, Any]:
    """Write lossless FFV1 MKV with bit-exact PCM audio + synchronized side-by-side H.264 MP4 comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 24000.0 / 1001.0
    n = len(orig_frames)
    f0 = frame_ids[0]

    # 1. Extract exact source slice uncompressed PCM WAV
    src_wav = out_dir / f"{prefix}_source_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{f0 / fps:.6f}",
            "-i", str(source_video),
            "-t", f"{n / fps:.6f}",
            "-vn", "-c:a", "pcm_s16le", str(src_wav),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    src_pcm_hash = compute_sha256(src_wav)

    # 2. Write lossless PNG sequence -> FFV1 lossless MKV with exact copied PCM audio (REQ-01, REQ-06)
    d_loss = out_dir / f"_tmp_{prefix}_lossless"
    d_comp = out_dir / f"_tmp_{prefix}_comp"
    d_loss.mkdir(parents=True, exist_ok=True)
    d_comp.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        cv2.imwrite(str(d_loss / f"f_{i:05d}.png"), corr_frames[i])
        # Synchronized 2-panel side-by-side comparison (1920x580 -> two 960x540 panels + 40px header)
        p_l = cv2.resize(orig_frames[i], (960, 540), interpolation=cv2.INTER_AREA)
        p_r = cv2.resize(corr_frames[i], (960, 540), interpolation=cv2.INTER_AREA)
        bar_pct = 100.0 * float((bar_masks[i] > 0).mean())
        w_rms = float(np.sqrt(np.mean(dx_row_wobble[i] ** 2)))
        hdr = np.full((40, 1920, 3), 18, dtype=np.uint8)
        cv2.putText(hdr, f"ORIGINAL WORKPRINT (1280x720) | f={frame_ids[i]}", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            hdr,
            f"CORRECTED (HORIZ DAMAGE ONLY) | dx={dx_global[i]:+.2f}px wob={w_rms:.2f}px bar={bar_pct:.1f}%",
            (974, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (80, 255, 130),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(d_comp / f"f_{i:05d}.jpg"), np.vstack([hdr, np.hstack([p_l, p_r])]), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    lossless_mkv = out_dir / f"{prefix}_corrected_lossless_1280x720.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", r_fps_str, "-start_number", "0",
            "-i", str(d_loss / "f_%05d.png"),
            "-i", str(src_wav),
            "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0",
            "-r", r_fps_str,
            "-c:a", "copy",
            str(lossless_mkv),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # Verify decoded audio from lossless MKV matches source slice WAV BIT-FOR-BIT (REQ-01)
    chk_wav = out_dir / f"{prefix}_verify_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(lossless_mkv), "-vn", "-c:a", "pcm_s16le", str(chk_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    audio_equal = compute_sha256(chk_wav) == src_pcm_hash

    # 3. Encode playable synchronized before-vs-after H.264 comparison MP4
    comp_mp4 = out_dir / f"{prefix}_comparison_orig_vs_corr.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", r_fps_str, "-start_number", "0",
            "-i", str(d_comp / "f_%05d.jpg"),
            "-i", str(src_wav),
            "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
            "-r", r_fps_str,
            "-c:a", "aac", "-b:a", "192k",
            str(comp_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    return {
        "lossless_candidate_mkv": str(lossless_mkv.resolve()),
        "lossless_candidate_sha256": compute_sha256(lossless_mkv),
        "comparison_orig_vs_corr_mp4": str(comp_mp4.resolve()),
        "source_audio_pcm_sha256": src_pcm_hash,
        "audio_pcm_sha256_equal_to_source_slice": bool(audio_equal),
    }


def _colorize_validity(vmap: np.ndarray) -> np.ndarray:
    """Color-coded validity & confidence visualization:
    gray=original/stabilized, green=static recovered, cyan=dynamic tracked, red=UNRECOVERABLE_OCCLUDED, yellow=border, magenta=scratch."""
    h, w = vmap.shape
    vis = np.full((h, w, 3), (40, 40, 40), dtype=np.uint8)
    vis[vmap == VALID_STABILIZED] = (55, 55, 65)
    vis[vmap == RECOVERED_STATIC] = (40, 220, 80)
    vis[vmap == RECOVERED_DYNAMIC] = (230, 200, 40)
    vis[vmap == UNRECOVERABLE_OCCLUDED] = (30, 30, 250)
    vis[vmap == BORDER_EXTRAPOLATED] = (0, 210, 255)
    vis[vmap == RECOVERED_HORIZONTAL_SCRATCH] = (230, 60, 230)
    return vis


def _build_pilot_crop_sheet(
    orig_frames: list[np.ndarray],
    res: ShotCorrectionResult,
    sample_fids: list[int],
    crop_box: tuple[int, int, int, int],
    out_path: Path,
    title: str,
) -> None:
    """Build before-vs-after full-frame + zoomed crop + damage/validity overlay sheet for visual inspection."""
    fid_to_i = {fid: i for i, fid in enumerate(res.frame_ids)}
    cx0, cy0, cx1, cy1 = crop_box
    rows = []
    for fid in sample_fids:
        i = fid_to_i[fid]
        o_full = orig_frames[i][40:680]
        c_full = res.corrected_frames[i][40:680]
        v_full = _colorize_validity(res.validity_maps[i][40:680])
        v_blend = cv2.addWeighted(o_full, 0.55, v_full, 0.45, 0)

        # Zoomed crop of moving subject/bar interaction
        o_crop = o_full[cy0:cy1, cx0:cx1]
        c_crop = c_full[cy0:cy1, cx0:cx1]

        t1 = cv2.resize(o_full, (440, 220), interpolation=cv2.INTER_AREA)
        t2 = cv2.resize(c_full, (440, 220), interpolation=cv2.INTER_AREA)
        t3 = cv2.resize(v_blend, (440, 220), interpolation=cv2.INTER_AREA)
        t4 = cv2.resize(o_crop, (260, 220), interpolation=cv2.INTER_CUBIC)
        t5 = cv2.resize(c_crop, (260, 220), interpolation=cv2.INTER_CUBIC)

        unrec_pct = 100.0 * float((res.validity_maps[i][40:680] == UNRECOVERABLE_OCCLUDED).mean())
        for img_t, lbl, col in [
            (t1, f"ORIG f={fid}", (0, 255, 255)),
            (t2, f"CORRECTED f={fid} (dx={res.dx_global[i]:+.2f})", (80, 255, 130)),
            (t3, f"VALIDITY (G=static C=dyn R=unrec {unrec_pct:.2f}%)", (255, 220, 120)),
            (t4, "ORIG CROP", (0, 255, 255)),
            (t5, "CORR CROP", (80, 255, 130)),
        ]:
            cv2.rectangle(img_t, (0, 0), (img_t.shape[1], 22), (0, 0, 0), -1)
            cv2.putText(img_t, lbl, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        rows.append(np.hstack([t1, t2, t3, t4, t5]))

    banner = np.full((34, rows[0].shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(banner, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), np.vstack([banner] + rows))


def run_pilot(contract: dict[str, Any]) -> None:
    wp_path = ROOT / contract["source_media"]["workprint_path"]
    pilot_dir = OUT_ROOT / "issue20_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    y0, y1 = contract["source_media"]["active_y_start"], contract["source_media"]["active_y_end"]

    clips_summary: dict[str, Any] = {}
    all_orig_comb, all_corr_comb, all_fids_comb = [], [], []
    all_dxg_comb, all_dxr_comb, all_bars_comb = [], [], []

    for key in ("shot1_pilot", "shot2_pilot"):
        spec = contract["pilot_intervals"][key]
        sid = spec["shot_id"]
        f0, f1 = spec["start_frame"], spec["end_frame"]
        fids = list(range(f0, f1 + 1))
        print(f"[Issue #20 Pilot] Processing {key} ({sid}: f={f0}..{f1}, {len(fids)}f)...", flush=True)

        orig = _read_frames(wp_path, f0, f1)
        res = correct_shot_horizontal_damage(
            orig,
            shot_id=sid,
            frame_ids=fids,
            active_y_range=(y0, y1),
            camera_mode="locked",
            exclude_motion_boxes=SHOT_EXCLUDE_MOTION_BOXES[sid],
            max_global_lag=10,
            max_row_lag=8,
        )

        # Save REQ-06 per-frame damage masks, displacement estimates, and confidence/validity maps
        masks_npz = pilot_dir / f"{key}_damage_masks.npz"
        np.savez_compressed(
            masks_npz,
            frame_ids=np.array(fids, dtype=np.int32),
            bar_masks=np.stack(res.bar_masks, axis=0),
            scratch_masks=np.stack(res.scratch_masks, axis=0),
        )
        conf_npz = pilot_dir / f"{key}_confidence_maps.npz"
        np.savez_compressed(
            conf_npz,
            frame_ids=np.array(fids, dtype=np.int32),
            confidence_maps=np.stack(res.confidence_maps, axis=0),
            validity_maps=np.stack(res.validity_maps, axis=0),
        )
        wob_npy = pilot_dir / f"{key}_dx_row_wobble.npy"
        np.save(wob_npy, res.dx_row_wobble)

        # Measure before-vs-after stability on Gate 1 static anchor ROI
        roi = SHOT_VERIFY_ANCHORS[sid]
        stab_before = _measure_static_stability(orig, (y0, y1), roi, res.bar_masks)
        stab_after = _measure_static_stability(res.corrected_frames, (y0, y1), roi, res.bar_masks)

        unrec_counts = [int((vm[y0:y1] == UNRECOVERABLE_OCCLUDED).sum()) for vm in res.validity_maps]
        bar_frames_det = [fids[i] for i, m in enumerate(res.bar_masks) if m.any()]
        scratch_frames_det = [fids[i] for i, m in enumerate(res.scratch_masks) if m.any()]

        shifts_json = pilot_dir / f"{key}_displacements.json"
        shifts_payload = {
            "clip_key": key,
            "shot_id": sid,
            "frame_ids": fids,
            "dx_global_px": [round(float(x), 4) for x in res.dx_global],
            "dx_row_wobble_rms_per_frame_px": [round(float(np.sqrt(np.mean(res.dx_row_wobble[i, y0:y1] ** 2))), 4) for i in range(len(fids))],
            "dx_row_wobble_max_per_frame_px": [round(float(np.max(np.abs(res.dx_row_wobble[i, y0:y1]))), 4) for i in range(len(fids))],
            "dx_row_wobble_npy": str(wob_npy.resolve()),
            "detected_bar_frames": bar_frames_det,
            "detected_scratch_frames": scratch_frames_det,
            "unrecoverable_pixel_counts": dict(zip(fids, unrec_counts)),
            "static_anchor_before": stab_before,
            "static_anchor_after": stab_after,
            "instrumentation": res.instrumentation,
        }
        shifts_json.write_text(json.dumps(shifts_payload, indent=2), encoding="utf-8")

        enc = _encode_lossless_and_comparison(
            orig, res.corrected_frames, fids,
            res.dx_global, res.dx_row_wobble[:, y0:y1], res.bar_masks,
            wp_path, pilot_dir, key, contract["source_media"]["r_frame_rate"],
        )

        # Visual before/after frame crop inspection sheet
        if sid == "shot1":
            crop_sheet = pilot_dir / "pilot_crops_before_after_shot1.png"
            _build_pilot_crop_sheet(
                orig, res, [5726, 5730, 5734, 5738, 5742, 5746],
                (480, 290, 860, 570), crop_sheet,
                "ISSUE #20 PILOT SHOT 1 (f=5710..5748): R->L Bar Removal + Jen Swimming Up-Right & Wobble Correction",
            )
        else:
            crop_sheet = pilot_dir / "pilot_crops_before_after_shot2.png"
            _build_pilot_crop_sheet(
                orig, res, [5814, 5817, 5820, 5822, 5826, 5830, 5836, 5839],
                (190, 20, 590, 580), crop_sheet,
                "ISSUE #20 PILOT SHOT 2 (f=5800..5839): L->R Sprocket Bar + f=5839 Scratch Removal + Jen Face Preservation",
            )

        clips_summary[key] = {
            **enc,
            "damage_masks_npz": str(masks_npz.resolve()),
            "confidence_maps_npz": str(conf_npz.resolve()),
            "displacements_json": str(shifts_json.resolve()),
            "crop_inspection_sheet_png": str(crop_sheet.resolve()),
            "detected_bar_frames": bar_frames_det,
            "detected_scratch_frames": scratch_frames_det,
            "static_anchor_before": stab_before,
            "static_anchor_after": stab_after,
            "instrumentation": res.instrumentation,
            "total_unrecoverable_pixels": sum(unrec_counts),
        }

        all_orig_comb.extend(orig)
        all_corr_comb.extend(res.corrected_frames)
        all_fids_comb.extend(fids)
        all_dxg_comb.append(res.dx_global)
        all_dxr_comb.append(res.dx_row_wobble[:, y0:y1])
        all_bars_comb.extend(res.bar_masks)

    # Write strict REQ-07 UNAPPROVED pilot baseline manifest!
    # Point candidate_video_path at shot2_pilot lossless MKV as representative pilot manifest + full clips dict
    manifest_path = pilot_dir / "issue20_pilot_baseline_manifest.json"
    write_baseline_manifest(
        manifest_path,
        source_video_path=wp_path,
        candidate_video_path=Path(clips_summary["shot2_pilot"]["lossless_candidate_mkv"]),
        frame_ids=all_fids_comb,
        approved=False,
        extra={"mode": "pilot", "clips": clips_summary},
    )
    print(f"[Issue #20 Pilot] COMPLETE! Manifest (approved=False) -> {manifest_path}")
    print(json.dumps(clips_summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = parser.parse_args()
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if args.mode == "pilot":
        run_pilot(contract)
    else:
        raise RuntimeError(
            "Full 523-frame execution is intentionally gated pending explicit owner visual approval of the pilot!"
        )


if __name__ == "__main__":
    main()
