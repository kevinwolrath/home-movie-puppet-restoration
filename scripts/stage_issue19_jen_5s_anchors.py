"""Stage pixel-aligned isolated neutral-gray (#808080) Jen pose templates for Shot 2 anchors
(f=5773, 5779, 5785, 5793, 5814, 5826, 5839) using the EXACT same 1920x808 -> 1440x810 crop geometry
as our approved f=5803 Jen baseline, plus artifact-free Shot 1 tail anchor guides (f=5720, f=5748).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
GUIDES_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/complete_523f_prep/guides_1920x808"
STILL_POC_JEN = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc/frame1_jen_f5803"
ANIM_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc"
STAGE_DIR = ANIM_DIR / "staged_anchor_inputs"
W, H = 1920, 808

# EXACT same crop box as approved f=5803 Jen (x=0.08..0.56 -> 922x808 centered in 1440x810 neutral #808080!)
JEN_BOX = (int(0.08 * W), 0, int(0.56 * W), H)
CANVAS_W, CANVAS_H = 1440, 810
PASTE_X0 = (CANVAS_W - (JEN_BOX[2] - JEN_BOX[0])) // 2

# Per-anchor tight polygon around Jen's exact workprint silhouette (excludes pond/rocks/splice perforations!)
ANCHOR_POLYS = {
    5773: [(0.19, 0.56), (0.42, 0.56), (0.45, 0.90), (0.15, 0.90)],
    5779: [(0.16, 0.24), (0.46, 0.24), (0.48, 0.90), (0.14, 0.90)],
    5785: [(0.15, 0.08), (0.46, 0.08), (0.49, 0.92), (0.13, 0.92)],
    5793: [(0.16, 0.02), (0.46, 0.02), (0.50, 0.92), (0.12, 0.92)],
    5814: [(0.18, 0.02), (0.46, 0.02), (0.51, 0.92), (0.11, 0.92)],
    5826: [(0.18, 0.02), (0.46, 0.02), (0.51, 0.92), (0.11, 0.92)],
    5839: [(0.18, 0.02), (0.46, 0.02), (0.51, 0.92), (0.11, 0.92)],
}


def _read_clean_wp(f_idx: int) -> np.ndarray:
    gp = GUIDES_DIR / f"guide_f{f_idx:04d}.png"
    if gp.exists():
        im = cv2.imread(str(gp))
        if im is not None:
            return cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
    cap = cv2.VideoCapture(str(WP_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, raw = cap.read()
    cap.release()
    assert ok
    return cv2.resize(raw[40:680], (W, H), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Stage approved f=5803 isolated Jen anchor & exact pixel-aligned 1440x810 neutral-gray reference!
    # Re-project approved L2_actor_jen_emerging_rgba.png into the EXACT 1440x810 crop space so every new
    # anchor sees Jen at the exact pixel scale & position!
    l2_5803 = cv2.imread(str(STILL_POC_JEN / "04_independently_reconstructed_layers/L2_actor_jen_emerging_rgba.png"), cv2.IMREAD_UNCHANGED)
    assert l2_5803 is not None
    crop_l2 = l2_5803[JEN_BOX[1] : JEN_BOX[3], JEN_BOX[0] : JEN_BOX[2]]
    a = crop_l2[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.full((crop_l2.shape[0], crop_l2.shape[1], 3), 128, dtype=np.float32)
    jen_5803_on_gray = np.clip(crop_l2[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
    anchor_5803_16x9 = np.full((CANVAS_H, CANVAS_W, 3), 128, dtype=np.uint8)
    anchor_5803_16x9[:H, PASTE_X0 : PASTE_X0 + jen_5803_on_gray.shape[1]] = jen_5803_on_gray
    cv2.imwrite(str(STAGE_DIR / "approved_anchor_f5803_neutral_16x9.png"), anchor_5803_16x9)

    # 2. Stage all 7 Shot 2 neutral-gray pose templates (EXACT pixel alignment!)
    meta = {"jen_box_1920": list(JEN_BOX), "canvas_16x9": [CANVAS_W, CANVAS_H], "paste_x0": PASTE_X0, "anchors": []}
    for f, poly in ANCHOR_POLYS.items():
        wp = _read_clean_wp(f)
        # Clean horizontal scratch at f=5839 (around y=555..565) with light vertical median along that 10px band
        if f == 5839:
            band_y0, band_y1 = int(0.66 * H), int(0.71 * H)
            wp[band_y0:band_y1] = cv2.medianBlur(wp[band_y0:band_y1], 7)
        crop = wp[JEN_BOX[1] : JEN_BOX[3], JEN_BOX[0] : JEN_BOX[2]]
        pts = np.array([[int(x * W - JEN_BOX[0]), int(y * H - JEN_BOX[1])] for x, y in poly], dtype=np.int32)
        m = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(m, [pts], 255)
        ms = cv2.GaussianBlur(m, (27, 27), 0)[..., None].astype(np.float32) / 255.0
        on_gray = np.clip(crop.astype(np.float32) * ms + 128.0 * (1.0 - ms), 0, 255).astype(np.uint8)
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 128, dtype=np.uint8)
        canvas[:H, PASTE_X0 : PASTE_X0 + on_gray.shape[1]] = on_gray
        out_p = STAGE_DIR / f"pose_f{f:04d}_neutral_16x9.png"
        cv2.imwrite(str(out_p), canvas)
        meta["anchors"].append({"frame": f, "pose_path": str(out_p)})

    # 3. Also stage clean Shot 1 tail (f=5720) letterboxed 16:9 for HD Shot 1 background plate reconstruction!
    wp_5720 = _read_clean_wp(5720)
    lb_5720 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    lb_5720[136 : 136 + H, :] = wp_5720
    cv2.imwrite(str(STAGE_DIR / "shot1_f5720_clean_16x9.png"), lb_5720)
    # Check if an existing single-camera Shot 1 f=5718 baseline exists on disk
    s1_cands = list((ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413").rglob("*5718*single*cam*.png"))
    meta["existing_shot1_f5718_candidates"] = [str(p) for p in s1_cands[:5]]

    (STAGE_DIR / "anchor_stage_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Staged 7 Shot 2 pose anchors + approved f=5803 neutral anchor -> {STAGE_DIR}")
    print("Existing Shot 1 f=5718 candidates:", meta["existing_shot1_f5718_candidates"])


if __name__ == "__main__":
    main()
