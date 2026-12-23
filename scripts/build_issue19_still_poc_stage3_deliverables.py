"""Issue #19 Single-Frame Object-Level Reconstruction POC — Stage 6 Final Deliverables:
1. Crop harmonised 16:9 letterboxed frames cleanly to exact 1920x808 (zero black letterbox bars!).
2. Build high-resolution side-by-side comparison sheets for Frame 1 (Jen f=5803) and Frame 2 (Animal f=5992)
   showing: Original Workprint, Identified Object Map, Raw Layer Composite, Final Harmonised 1920x808,
   relevant HD Theatrical Master references, and 1:1 close-up puppet crops (including rejected baselines).
3. Build unified two-frame overview sheet and write SHA-256-verified `poc_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"
POC_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc"
HYB_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/frames_standalone_1920x808"
VACE_JEN_F5803 = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_reconstruction/pilot_outputs/pilot_frames/excerpt_b_shot2_jen_emerging/vace_1_3b_primary/f_0035.jpg"
BRAIN_DIR = Path(r"C:\Users\kevin\.gemini\antigravity\brain\e38bfb7e-75f1-4b50-8c1c-71c013075a67")

JEN_HARM_SRC = BRAIN_DIR / "jen_harmonised_16x9_1798007785113.jpg"
ANIMAL_HARM_SRC = BRAIN_DIR / "harmonised_frame2_animal_f5992_1798007780339.jpg"
W, H = 1920, 808


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_master(f_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(MS_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, im = cap.read()
    cap.release()
    assert ok
    return im


def _crop_letterbox_to_1920x808(im_16x9: np.ndarray) -> np.ndarray:
    """Detect exact black letterbox bar boundaries and crop cleanly to 1920x808 (zero black edge line)."""
    row_mean = im_16x9.mean(axis=(1, 2))
    active = np.where(row_mean > 6.0)[0]
    y0, y1 = int(active[0]) + 2, int(active[-1]) - 1
    cropped = im_16x9[y0:y1, :]
    return cv2.resize(cropped, (W, H), interpolation=cv2.INTER_LANCZOS4)


def _tile(im: np.ndarray, tw: int, th: int, label: str, color: tuple[int, int, int] = (235, 250, 225)) -> np.ndarray:
    r = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(r, (0, 0), (tw, 34), (16, 18, 22), -1)
    cv2.putText(r, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return r


def main() -> None:
    manifest: dict = {"issue": 19, "scope": "two_still_frames_object_level_poc", "resolution": [W, H], "frames": {}}

    # =========================================================================
    # FRAME 1 — JEN (Shot 2, WP f=5803)
    # =========================================================================
    d1 = POC_ROOT / "frame1_jen_f5803"
    wp1 = cv2.imread(str(d1 / "01_original_workprint_f5803.png"))
    omap1 = cv2.imread(str(d1 / "02_identified_object_map_f5803.png"))
    rawc1 = cv2.imread(str(d1 / "05_raw_depth_ordered_composite_f5803.png"))
    final1 = _crop_letterbox_to_1920x808(cv2.imread(str(JEN_HARM_SRC)))
    final1_p = d1 / "06_final_harmonised_1920x808_f5803.png"
    cv2.imwrite(str(final1_p), final1)

    m8040 = _read_master(8040)
    m9452 = _read_master(9452)
    hyb1 = cv2.imread(str(HYB_DIR / f"f_{5803 - 5592:04d}.png"))
    vace1 = cv2.resize(cv2.imread(str(VACE_JEN_F5803)), (W, H), interpolation=cv2.INTER_LANCZOS4)

    tw, th = 800, 336
    row1 = np.hstack([
        _tile(wp1, tw, th, "1. ORIGINAL WORKPRINT (f=5803)", (0, 255, 255)),
        _tile(omap1, tw, th, "2. IDENTIFIED OBJECT MAP (5 Depth Planes)", (255, 220, 120)),
        _tile(rawc1, tw, th, "3. RAW DEPTH-ORDERED LAYER COMPOSITE", (200, 220, 255)),
    ])
    row2 = np.hstack([
        _tile(final1, tw, th, "4. FINAL HARMONISED 1920x808 (OBJECT-LEVEL POC)", (80, 255, 130)),
        _tile(m8040, tw, th, "5. HD MASTER REF: Valley Pond & Jen (S07 f=8040)", (240, 240, 240)),
        _tile(m9452, tw, th, "6. HD MASTER REF: Jen Face & Hair (S11 f=9452)", (240, 240, 240)),
    ])
    # Row 3: 4 equal 600x400 1:1 close-up face crops (WP | Rejected Hybrid | Rejected VACE Gray | Final Object-Level POC)
    fx0, fy0, fx1, fy1 = int(0.16 * W), int(0.02 * H), int(0.49 * W), int(0.76 * H)
    cw, ch = 600, 420
    row3 = np.hstack([
        _tile(wp1[fy0:fy1, fx0:fx1], cw, ch, "CLOSE-UP: Original Workprint f=5803", (0, 255, 255)),
        _tile(hyb1[fy0:fy1, fx0:fx1], cw, ch, "CLOSE-UP: Rejected Hybrid f=5803", (90, 120, 255)),
        _tile(vace1[fy0:fy1, fx0:fx1], cw, ch, "CLOSE-UP: Rejected VACE-1.3B Gray", (255, 180, 80)),
        _tile(final1[fy0:fy1, fx0:fx1], cw, ch, "CLOSE-UP: FINAL OBJECT-LEVEL POC", (80, 255, 130)),
    ])
    comp1_p = d1 / "07_comparison_sheet_f5803.png"
    cv2.imwrite(str(comp1_p), np.vstack([row1, row2, row3]))

    manifest["frames"]["frame1_jen_f5803"] = {
        "workprint_frame": 5803,
        "original_workprint": str((d1 / "01_original_workprint_f5803.png").resolve()),
        "identified_object_map": str((d1 / "02_identified_object_map_f5803.png").resolve()),
        "object_graph_json": str((d1 / "02_object_graph_f5803.json").resolve()),
        "extracted_hd_assets_sheet": str((d1 / "03_extracted_hd_master_assets_sheet.png").resolve()),
        "reconstructed_layers_sheet": str((d1 / "04_reconstructed_layers_sheet.png").resolve()),
        "raw_depth_ordered_composite": str((d1 / "05_raw_depth_ordered_composite_f5803.png").resolve()),
        "final_harmonised_1920x808": str(final1_p.resolve()),
        "final_sha256": _sha256(final1_p),
        "comparison_sheet": str(comp1_p.resolve()),
    }

    # =========================================================================
    # FRAME 2 — FURRY ANTENNAED ANIMAL (Shot 3, WP f=5992)
    # =========================================================================
    d2 = POC_ROOT / "frame2_animal_f5992"
    wp2 = cv2.imread(str(d2 / "01_original_workprint_f5992.png"))
    omap2 = cv2.imread(str(d2 / "02_identified_object_map_f5992.png"))
    rawc2 = cv2.imread(str(d2 / "05_raw_depth_ordered_composite_f5992.png"))
    final2 = _crop_letterbox_to_1920x808(cv2.imread(str(ANIMAL_HARM_SRC)))
    final2_p = d2 / "06_final_harmonised_1920x808_f5992.png"
    cv2.imwrite(str(final2_p), final2)

    m9065 = _read_master(9065)
    m9125 = _read_master(9125)
    hyb2 = cv2.imread(str(HYB_DIR / f"f_{5992 - 5592:04d}.png"))

    r2_1 = np.hstack([
        _tile(wp2, tw, th, "1. ORIGINAL WORKPRINT (f=5992)", (0, 255, 255)),
        _tile(omap2, tw, th, "2. IDENTIFIED OBJECT MAP (4 Depth Planes)", (255, 220, 120)),
        _tile(rawc2, tw, th, "3. RAW DEPTH-ORDERED LAYER COMPOSITE", (200, 220, 255)),
    ])
    r2_2 = np.hstack([
        _tile(final2, tw, th, "4. FINAL HARMONISED 1920x808 (OBJECT-LEVEL POC)", (80, 255, 130)),
        _tile(m9065, tw, th, "5. HD MASTER REF: Exact Animal & Antennae (S09 f=9065)", (240, 240, 240)),
        _tile(m9125, tw, th, "6. HD MASTER REF: Exact Animal Face & Fur (S09 f=9125)", (240, 240, 240)),
    ])
    ax0, ay0, ax1, ay1 = int(0.18 * W), int(0.10 * H), int(0.56 * W), int(0.92 * H)
    mx0, my0, mx1, my1 = int(0.42 * W), int(0.02 * H), int(0.76 * W), int(0.84 * H)
    r2_3 = np.hstack([
        _tile(wp2[ay0:ay1, ax0:ax1], cw, ch, "CLOSE-UP: Original Workprint f=5992", (0, 255, 255)),
        _tile(hyb2[ay0:ay1, ax0:ax1], cw, ch, "CLOSE-UP: Rejected Hybrid f=5992", (90, 120, 255)),
        _tile(m9065[my0:my1, mx0:mx1], cw, ch, "CLOSE-UP: HD Master S09 f=9065", (240, 240, 240)),
        _tile(final2[ay0:ay1, ax0:ax1], cw, ch, "CLOSE-UP: FINAL OBJECT-LEVEL POC", (80, 255, 130)),
    ])
    comp2_p = d2 / "07_comparison_sheet_f5992.png"
    cv2.imwrite(str(comp2_p), np.vstack([r2_1, r2_2, r2_3]))

    manifest["frames"]["frame2_animal_f5992"] = {
        "workprint_frame": 5992,
        "original_workprint": str((d2 / "01_original_workprint_f5992.png").resolve()),
        "identified_object_map": str((d2 / "02_identified_object_map_f5992.png").resolve()),
        "object_graph_json": str((d2 / "02_object_graph_f5992.json").resolve()),
        "extracted_hd_assets_sheet": str((d2 / "03_extracted_hd_master_assets_sheet.png").resolve()),
        "reconstructed_layers_sheet": str((d2 / "04_reconstructed_layers_sheet.png").resolve()),
        "raw_depth_ordered_composite": str((d2 / "05_raw_depth_ordered_composite_f5992.png").resolve()),
        "final_harmonised_1920x808": str(final2_p.resolve()),
        "final_sha256": _sha256(final2_p),
        "comparison_sheet": str(comp2_p.resolve()),
    }

    # Unified Two-Frame Overview Sheet
    ov_w, ov_h = 960, 404
    ov = np.vstack([
        np.hstack([
            _tile(wp1, ov_w, ov_h, "FRAME 1 ORIGINAL WORKPRINT: Jen (f=5803)", (0, 255, 255)),
            _tile(final1, ov_w, ov_h, "FRAME 1 OBJECT-LEVEL RECONSTRUCTION (1920x808)", (80, 255, 130)),
        ]),
        np.hstack([
            _tile(wp2, ov_w, ov_h, "FRAME 2 ORIGINAL WORKPRINT: Furry Animal (f=5992)", (0, 255, 255)),
            _tile(final2, ov_w, ov_h, "FRAME 2 OBJECT-LEVEL RECONSTRUCTION (1920x808)", (80, 255, 130)),
        ]),
    ])
    ov_p = POC_ROOT / "00_ISSUE19_STILL_POC_OVERVIEW_BOTH_FRAMES.png"
    cv2.imwrite(str(ov_p), ov)
    manifest["overview_sheet"] = str(ov_p.resolve())
    (POC_ROOT / "poc_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"FINAL DELIVERABLES BUILT -> {ov_p}")
    print(f"  Frame 1: {final1.shape} -> {final1_p}")
    print(f"  Frame 2: {final2.shape} -> {final2_p}")


if __name__ == "__main__":
    main()
