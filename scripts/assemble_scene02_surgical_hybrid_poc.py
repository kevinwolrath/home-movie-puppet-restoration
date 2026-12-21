"""Assemble and verify the 3-shot Surgical Hybrid PoC comparison plates for Scene 02 (Mystic Valley).

For each of the 3 shots (Shot 1 f=5718, Shot 2 f=5808, Shot 3 f=6030):
  - Preserves unmodified raw 16:9 Nano Banana outputs with SHA-256 provenance.
  - Detects exact active letterbox bounds and crops cleanly back to 1920x808 (2.376:1).
  - Measures exact spatial alignment vs original workprint (zero-shift NCC, ECC affine shift/scale,
    and cyan/red alignment anaglyphs).
  - Produces one crisp 2x2 high-resolution comparison plate per shot:
      TL: Original Workprint
      TR: Preserved Zero-AI Colourised Baseline
      BL: Surgical Hybrid PoC (Master Assets + Nano Banana)
      BR: Relevant Theatrical Master Reference
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
ASSET_DIR = OUT_ROOT / "master_assets"
ZERO_AI_FRAMES = OUT_ROOT / "zero_ai_restoration/frames_1920x808"
HYBRID_DIR = OUT_ROOT / "surgical_hybrid_poc"
RAW_DIR = HYBRID_DIR / "raw_16x9"
CROPPED_DIR = HYBRID_DIR / "cropped_1920x808"
COMP_DIR = HYBRID_DIR / "comparisons"

F_START = 5706
OUT_W, OUT_H = 1920, 808

# Generated artifact sources (built-in Nano Banana, $0 RunPod)
ARTIFACT_DIR = Path(r"C:\Users\kevin\.gemini\antigravity\brain\e38bfb7e-75f1-4b50-8c1c-71c013075a67")
POC_SPECS = [
    {
        "shot_id": "shot1_f5718",
        "title": "SHOT 1 (f=5718, 03:58.50) - Mystic Valley Pond & Ferns",
        "wp_frame": 5718,
        "raw_src": ARTIFACT_DIR / "shot1_f5718_restored_16x9_v2_1797818662417.jpg",
        "master_ref": ASSET_DIR / "master_valley_pond_wide_0618.png",
        "master_ref_label": "THEATRICAL MASTER REF (06:17.75 - Wide Pond & Ferns)",
    },
    {
        "shot_id": "shot2_f5808",
        "title": "SHOT 2 (f=5808, 04:02.25) - Bare-Chested Jen Rising in Pond",
        "wp_frame": 5808,
        "raw_src": ARTIFACT_DIR / "f5808_restored_1982_35mm_v3_1797818781131.jpg",
        "master_ref": ASSET_DIR / "master_valley_pond_jen_0534.png",
        "master_ref_label": "THEATRICAL MASTER REF (05:33.79 - Bare-Chested Jen & Pond)",
    },
    {
        "shot_id": "shot3_f6030",
        "title": "SHOT 3 (f=6030, 04:11.50) - Furry Antennaed Creature Chirping",
        "wp_frame": 6030,
        "raw_src": ARTIFACT_DIR / "restored_f6030_1982_35mm_puppet_v3_1797818687128.jpg",
        "master_ref": ASSET_DIR / "master_creature_look_left_06202.png",
        "master_ref_label": "THEATRICAL MASTER REF (06:20.21 - Exact Same Puppet in Ferns)",
    },
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def detect_and_crop_letterbox(img_16x9: np.ndarray) -> tuple[np.ndarray, dict]:
    """Detect exact active vertical band matching 136/1080 letterbox ratio and resize to 1920x808."""
    h, w = img_16x9.shape[:2]
    row_mean = img_16x9.mean(axis=(1, 2))
    active = np.where(row_mean > 6.0)[0]
    y0_det = int(active[0])
    y1_det = int(active[-1]) + 1
    expected_y0 = int(round(h * (136.0 / 1080.0)))
    expected_y1 = int(round(h * (944.0 / 1080.0)))
    # Trim 2px inward if detected edge has dark anti-alias fringe, otherwise lock within +-4px of expected
    y0 = y0_det if abs(y0_det - expected_y0) <= 12 else expected_y0
    y1 = y1_det if abs(y1_det - expected_y1) <= 12 else expected_y1
    crop = img_16x9[y0:y1, 0:w]
    resized = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return resized, {
        "raw_shape": [h, w],
        "detected_y": [y0_det, y1_det],
        "expected_y": [expected_y0, expected_y1],
        "used_y": [y0, y1],
        "top_err_px": y0_det - expected_y0,
        "bot_err_px": y1_det - expected_y1,
    }


def measure_alignment(orig_1920: np.ndarray, cand_1920: np.ndarray) -> tuple[dict, np.ndarray]:
    """Measure luminance NCC, ECC affine shift/scale, and build a cyan/red alignment anaglyph."""
    g1 = cv2.resize(cv2.cvtColor(orig_1920, cv2.COLOR_BGR2GRAY), (480, 202)).astype(np.float32)
    g2 = cv2.resize(cv2.cvtColor(cand_1920, cv2.COLOR_BGR2GRAY), (480, 202)).astype(np.float32)
    g1n = (g1 - g1.mean()) / (g1.std() + 1e-6)
    g2n = (g2 - g2.mean()) / (g2.std() + 1e-6)
    ncc_zero = float(np.mean(g1n * g2n))

    # ECC affine alignment check on edge-enhanced luminance
    e1 = cv2.GaussianBlur(g1, (5, 5), 0)
    e2 = cv2.GaussianBlur(g2, (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            e1, e2, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4),
        )
        dx_1920 = float(warp[0, 2]) * (OUT_W / 480.0)
        dy_1920 = float(warp[1, 2]) * (OUT_H / 202.0)
        sx = float(np.hypot(warp[0, 0], warp[1, 0]))
        sy = float(np.hypot(warp[0, 1], warp[1, 1]))
    except cv2.error:
        cc, dx_1920, dy_1920, sx, sy = 0.0, 0.0, 0.0, 1.0, 1.0

    # Cyan (Original Workprint) vs Red (Candidate) anaglyph for immediate visual drift detection
    o_sm = cv2.cvtColor(cv2.resize(orig_1920, (720, 303)), cv2.COLOR_BGR2GRAY)
    c_sm = cv2.cvtColor(cv2.resize(cand_1920, (720, 303)), cv2.COLOR_BGR2GRAY)
    anaglyph = np.stack([o_sm, o_sm, c_sm], axis=-1)  # BGR: B+G=cyan (orig), R=red (cand)

    return {
        "zero_shift_ncc": round(ncc_zero, 4),
        "ecc_cc": round(float(cc), 4),
        "ecc_dx_px_1920": round(dx_1920, 2),
        "ecc_dy_px_1920": round(dy_1920, 2),
        "ecc_scale_x": round(sx, 4),
        "ecc_scale_y": round(sy, 4),
    }, anaglyph


def build_2x2_plate(
    title: str,
    tl_img: np.ndarray,
    tr_img: np.ndarray,
    bl_img: np.ndarray,
    br_img: np.ndarray,
    labels: tuple[str, str, str, str],
) -> np.ndarray:
    """Build crisp 1920-wide 2x2 comparison plate preserving exact 2.376:1 aspect ratio per panel."""
    pw, ph = 960, 404
    hdr_h = 34
    banner_h = 46
    colors = [(0, 255, 255), (210, 210, 210), (110, 255, 110), (255, 215, 120)]

    def make_tile(im: np.ndarray, lbl: str, col: tuple[int, int, int]) -> np.ndarray:
        tile = np.full((ph + hdr_h, pw, 3), 18, dtype=np.uint8)
        tile[hdr_h : hdr_h + ph, 0:pw] = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, lbl, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (pw - 1, ph + hdr_h - 1), (60, 60, 60), 1)
        return tile

    tiles = [make_tile(im, lb, co) for im, lb, co in zip((tl_img, tr_img, bl_img, br_img), labels, colors)]
    grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
    banner = np.full((banner_h, grid.shape[1], 3), 14, dtype=np.uint8)
    cv2.putText(banner, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (255, 250, 220), 2, cv2.LINE_AA)
    return np.vstack([banner, grid])


def main() -> None:
    for d in (RAW_DIR, CROPPED_DIR, COMP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    wp_path = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
    cap_w = cv2.VideoCapture(str(wp_path))

    report = {"poc_version": "scene02_surgical_hybrid_poc_v1", "cloud_runpod_usd": 0.0, "shots": []}
    anaglyphs = []

    for spec in POC_SPECS:
        sid = spec["shot_id"]
        fidx = spec["wp_frame"]

        # 1. Preserve unmodified 16:9 Nano Banana output
        raw_dst = RAW_DIR / f"{sid}_raw_16x9.jpg"
        shutil.copy2(spec["raw_src"], raw_dst)
        raw_img = cv2.imread(str(raw_dst))
        assert raw_img is not None, f"Missing raw image {raw_dst}"

        # 2. Un-letterbox back to exact 1920x808
        cropped, lb_info = detect_and_crop_letterbox(raw_img)
        crop_p = CROPPED_DIR / f"{sid}_surgical_hybrid_1920x808.png"
        cv2.imwrite(str(crop_p), cropped)

        # 3. Load Original Workprint, Zero-AI Colourised Baseline, and Theatrical Master Reference
        cap_w.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, wp_raw = cap_w.read()
        assert ok
        orig_1920 = cv2.resize(wp_raw[40:680], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        zero_ai_p = ZERO_AI_FRAMES / f"frame_{fidx - F_START:04d}.png"
        zero_ai_1920 = cv2.imread(str(zero_ai_p))
        assert zero_ai_1920 is not None, f"Missing zero-AI baseline frame {zero_ai_p}"
        master_ref_1920 = cv2.imread(str(spec["master_ref"]))
        assert master_ref_1920 is not None, f"Missing master ref {spec['master_ref']}"

        # 4. Quantitative spatial alignment & anaglyph
        align, ana = measure_alignment(orig_1920, cropped)
        cv2.putText(
            ana,
            f"{sid}: NCC={align['zero_shift_ncc']:.3f} dx={align['ecc_dx_px_1920']:+.1f}px dy={align['ecc_dy_px_1920']:+.1f}px",
            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 2, cv2.LINE_AA,
        )
        anaglyphs.append(ana)

        # 5. Build crisp 2x2 comparison plate
        plate = build_2x2_plate(
            f"SCENE 02 SURGICAL HYBRID POC - {spec['title']}",
            orig_1920,
            zero_ai_1920,
            cropped,
            master_ref_1920,
            (
                f"1. ORIGINAL WORKPRINT (f={fidx}, B&W)",
                "2. PRESERVED ZERO-AI BASELINE (Rejected Final)",
                "3. NEW SURGICAL HYBRID POC (Master Assets + Nano Banana)",
                f"4. {spec['master_ref_label']}",
            ),
        )
        plate_p = COMP_DIR / f"comparison_{sid}.png"
        cv2.imwrite(str(plate_p), plate)

        # Sharpness comparison
        def lap(im: np.ndarray) -> float:
            return round(float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)

        rec = {
            "shot_id": sid,
            "workprint_frame": fidx,
            "raw_16x9_path": str(raw_dst.resolve()),
            "raw_16x9_sha256": sha256_file(raw_dst),
            "cropped_1920x808_path": str(crop_p.resolve()),
            "comparison_plate_path": str(plate_p.resolve()),
            "letterbox": lb_info,
            "alignment": align,
            "sharpness_laplacian": {
                "original_workprint": lap(orig_1920),
                "zero_ai_baseline": lap(zero_ai_1920),
                "surgical_hybrid_poc": lap(cropped),
                "master_reference": lap(master_ref_1920),
            },
        }
        report["shots"].append(rec)
        print(
            f"{sid}: NCC={align['zero_shift_ncc']:.4f}, ECC=({align['ecc_dx_px_1920']:+.1f}, {align['ecc_dy_px_1920']:+.1f})px, "
            f"scale=({align['ecc_scale_x']:.3f}, {align['ecc_scale_y']:.3f}), "
            f"lap orig={rec['sharpness_laplacian']['original_workprint']} -> hybrid={rec['sharpness_laplacian']['surgical_hybrid_poc']}"
        )

    cap_w.release()
    ana_p = HYBRID_DIR / "poc_alignment_anaglyphs.png"
    cv2.imwrite(str(ana_p), np.vstack(anaglyphs))
    report["alignment_anaglyphs_path"] = str(ana_p.resolve())
    (HYBRID_DIR / "surgical_hybrid_poc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved 3 comparison plates and alignment anaglyphs in:", HYBRID_DIR)


if __name__ == "__main__":
    main()
