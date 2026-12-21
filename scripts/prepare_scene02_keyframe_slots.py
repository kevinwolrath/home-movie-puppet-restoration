"""Prepare 3-slot 16:9 letterboxed defect-corrected guides & ingest/QC Nano Banana keyframes."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from puppet_restore.source_defect_qc import measure_source_defect_metrics

OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
PREP_DIR = OUT_ROOT / "complete_523f_prep"
GUIDES_DIR = PREP_DIR / "guides_1920x808"
SLOTS_DIR = PREP_DIR / "keyframe_slots_16x9"
KF_DIR = PREP_DIR / "verified_keyframes_1920x808"
QC_DIR = PREP_DIR / "keyframe_qc_strips"

OUT_W, OUT_H = 1920, 808
PAD_TOP = 136  # (1080 - 808) // 2 = 136 -> active region y=136..944 inside 1920x1080


def letterbox_16x9(img_1920x808: np.ndarray) -> np.ndarray:
    if img_1920x808.ndim == 2:
        img_1920x808 = cv2.cvtColor(img_1920x808, cv2.COLOR_GRAY2BGR)
    if img_1920x808.shape[:2] != (OUT_H, OUT_W):
        img_1920x808 = cv2.resize(img_1920x808, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas[PAD_TOP : PAD_TOP + OUT_H, :] = img_1920x808
    return canvas


def unletterbox_16x9(img_16x9: np.ndarray) -> np.ndarray:
    """Crop generated 16:9 image back to native 1920x808 using exact proportional letterbox crop."""
    H, W = img_16x9.shape[:2]
    # Resize to 1920x1080 first if generator returned different 16:9 resolution (e.g. 1376x768 or 2752x1536)
    if (W, H) != (1920, 1080):
        img_1920 = cv2.resize(img_16x9, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
    else:
        img_1920 = img_16x9
    # Auto-detect slight letterbox shift (within +-24px of PAD_TOP=136) so zero black border leaks in!
    row_means = img_1920.mean(axis=(1, 2))
    top = PAD_TOP
    for y in range(max(0, PAD_TOP - 24), min(250, PAD_TOP + 40)):
        if row_means[y] > 6.0:
            top = y
            break
    bot = PAD_TOP + OUT_H
    for y in range(min(1079, PAD_TOP + OUT_H + 24), max(830, PAD_TOP + OUT_H - 40), -1):
        if row_means[y] > 6.0:
            bot = y + 1
            break
    # Keep exact 1920x808 if detected box is within 10px of expected, else resize cleanly
    if abs(top - PAD_TOP) <= 10 and abs(bot - (PAD_TOP + OUT_H)) <= 10:
        crop = img_1920[PAD_TOP : PAD_TOP + OUT_H, :]
    else:
        crop = cv2.resize(img_1920[top:bot, :], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return crop


def prepare_all_slots() -> None:
    SLOTS_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Seed the 3 visually verified & defect-audited primary anchor keyframes
    anchors = {
        5718: OUT_ROOT / "surgical_hybrid_poc/checkpoints_shot1_single_camera_v3/shot1_f5718_single_camera_restored_1920x808.png",
        5808: OUT_ROOT / "surgical_hybrid_poc/refined_v2/shot2_v2_refined_1920x808.png",
        6030: OUT_ROOT / "surgical_hybrid_poc/refined_v2/shot3_v2_refined_1920x808.png",
    }
    for f, src in anchors.items():
        assert src.exists(), f"Missing verified anchor {src}"
        shutil.copy2(src, KF_DIR / f"kf_f{f:04d}.png")
        im = cv2.imread(str(src))
        cv2.imwrite(str(SLOTS_DIR / f"slot2_anchor_f{f:04d}_16x9.png"), letterbox_16x9(im))

    # 2. Letterbox every scheduled target keyframe from the defect-corrected guides
    sched = json.loads((PREP_DIR / "scene02_complete_523f_keyframe_schedule.json").read_text(encoding="utf-8"))
    prepared = []
    for shot_name, info in sched["shots"].items():
        for kf in info["new_keyframes_to_generate"]:
            g = cv2.imread(str(GUIDES_DIR / f"guide_f{kf:04d}.png"), cv2.IMREAD_GRAYSCALE)
            assert g is not None, f"Missing guide f={kf}"
            out_p = SLOTS_DIR / f"slot1_guide_f{kf:04d}_16x9.png"
            cv2.imwrite(str(out_p), letterbox_16x9(g))
            prepared.append({"shot": shot_name, "frame": kf, "slot1_path": str(out_p)})
    print(json.dumps({"seeded_anchors": sorted(anchors.keys()), "prepared_new_slots": prepared}, indent=2))


def ingest_keyframe(gen_path: Path, frame_idx: int) -> None:
    KF_DIR.mkdir(parents=True, exist_ok=True)
    QC_DIR.mkdir(parents=True, exist_ok=True)
    gen = cv2.imread(str(gen_path))
    assert gen is not None, f"Cannot read {gen_path}"
    cropped = unletterbox_16x9(gen)

    gd = cv2.imread(str(GUIDES_DIR / f"guide_f{frame_idx:04d}.png"), cv2.IMREAD_GRAYSCALE)
    assert gd is not None, f"Missing guide f={frame_idx}"

    # Measure ECC registration shift & sub-pixel align if small shift (<8px) improves registration!
    g_kf = cv2.resize(cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY), (480, 202)).astype(np.float32)
    g_gd = cv2.resize(gd, (480, 202)).astype(np.float32)
    w = np.eye(2, 3, dtype=np.float32)
    dx, dy = 0.0, 0.0
    try:
        cv2.findTransformECC(
            cv2.GaussianBlur(g_gd, (5, 5), 0),
            cv2.GaussianBlur(g_kf, (5, 5), 0),
            w,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4),
        )
        dx, dy = float(w[0, 2]) * 4.0, float(w[1, 2]) * 4.0
        if 0.4 < np.hypot(dx, dy) <= 18.0:
            M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            cropped = cv2.warpAffine(cropped, M, (OUT_W, OUT_H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        pass

    qc = measure_source_defect_metrics(cropped, reference_for_macro_structure=gd)
    out_kf = KF_DIR / f"kf_f{frame_idx:04d}.png"
    cv2.imwrite(str(out_kf), cropped)

    # Save side-by-side Guide | Generated Keyframe visual QC tile
    a = cv2.cvtColor(cv2.resize(gd, (640, 269)), cv2.COLOR_GRAY2BGR)
    b = cv2.resize(cropped, (640, 269))
    cv2.putText(a, f"DEFECT-CORRECTED GUIDE f={frame_idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(b, f"KF f={frame_idx} NCC={qc['macro_structure_ncc_lowpass']:.3f} Gy/Gx={qc['anisotropy_gy_over_gx']:.2f} sev={qc['defect_severity_score']:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 100), 2)
    qc_p = QC_DIR / f"qc_kf_f{frame_idx:04d}.png"
    cv2.imwrite(str(qc_p), np.hstack([a, b]))
    print(json.dumps({
        "frame": frame_idx,
        "saved_kf": str(out_kf),
        "qc_strip": str(qc_p),
        "ecc_aligned_px": [round(dx, 2), round(dy, 2)],
        "macro_ncc": qc["macro_structure_ncc_lowpass"],
        "gy_over_gx": qc["anisotropy_gy_over_gx"],
        "fft_hstripe": qc["fft_hstripe_ratio"],
        "defect_severity": qc["defect_severity_score"],
    }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--ingest", type=Path)
    p.add_argument("--frame", type=int)
    args = p.parse_args()
    if args.prepare:
        prepare_all_slots()
    elif args.ingest and args.frame is not None:
        ingest_keyframe(args.ingest, args.frame)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
