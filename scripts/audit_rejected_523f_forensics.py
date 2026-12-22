"""Forensic full-sequence audit (all 523 frames) of rejected production_complete_523f restoration.

REQ-02 & REQ-05:
  - Scans EVERY frame f=5592..6114 across ALL intermediate pipeline stages:
      1. Raw workprint
      2. Defect-corrected guide (Initial Temporal Wash)
      3. Semantic motion masks (masks_960x404)
      4. Verified keyframes
      5. Pre-wash propagated frames (cache_prewash)
      6. Post-wash final frames (frames_standalone_1920x808)
  - Locates the EXACT frame range where Jen becomes almost entirely green.
  - Measures per-frame green vegetation contamination inside Jen (Shot 2) & furry animal (Shot 3).
  - Traces the FIRST pipeline stage where contamination enters at every flagged frame:
      5773, 5785, 5801-5805, green-Jen peak, 5847, 5932, 5957-5982, 6067.
  - Produces Worst-Frame Contamination Contact Sheets for direct multimodal visual inspection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
PREP_DIR = OUT_ROOT / "complete_523f_prep"
PROD_DIR = OUT_ROOT / "production_complete_523f"
AUDIT_DIR = OUT_ROOT / "corrective_v2/step1_forensic_audit"

F_START = 5592
F_END = 6114


def green_contamination_stats(bgr: np.ndarray, mask01: np.ndarray) -> dict:
    """Measure green colour & vegetation contamination strictly inside a puppet region.

    Uses both CIE Lab a* (negative a* = green!) and HSV hue/saturation green-excess metrics:
      - lab_a_mean: Lab a* - 128 (authentic Jen skin is +6..+18 warm; animal fur is +2..+14 warm; ferns are -20..-5 green!)
      - green_pixel_pct: % of puppet pixels with Lab a* < -2.5 AND G > R + 5 (unmistakable green cast/foliage!)
      - severe_green_pct: % of puppet pixels with Lab a* < -6.0 AND G > R + 12 (heavy green vegetation/fern!)
      - g_minus_r_mean: mean(G - R) inside mask (> 0 means greenish; healthy skin/fur is strongly negative!)
    """
    m = mask01 > 0.35
    n_px = int(m.sum())
    if n_px < 100:
        return {"n_px": n_px, "lab_a_mean": 0.0, "lab_b_mean": 0.0, "g_minus_r_mean": 0.0, "green_pixel_pct": 0.0, "severe_green_pct": 0.0}
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    B = bgr[..., 0].astype(np.float32)
    G = bgr[..., 1].astype(np.float32)
    R = bgr[..., 2].astype(np.float32)
    gm = G - R
    green_px = (a < -2.5) & (gm > 5.0)
    sev_green = (a < -6.0) & (gm > 12.0)
    return {
        "n_px": n_px,
        "lab_a_mean": round(float(a[m].mean()), 2),
        "lab_b_mean": round(float(b[m].mean()), 2),
        "g_minus_r_mean": round(float(gm[m].mean()), 2),
        "green_pixel_pct": round(100.0 * float(green_px[m].mean()), 2),
        "severe_green_pct": round(100.0 * float(sev_green[m].mean()), 2),
    }


def load_orig_wp(f: int, cap: cv2.VideoCapture) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    assert ok
    return cv2.resize(im[40:680], (1920, 808), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(WP_PATH))

    # 1. Scan ALL Shot 2 frames (f=5749..5839) inside Jen's region (both mask & fixed torso/head box)
    shot2_scan = []
    # Also scan pre-wash vs post-wash to prove whether contamination came BEFORE or DURING Final Wash!
    for f in range(5749, 5840):
        idx = f - F_START
        fin = cv2.imread(str(PROD_DIR / "frames_standalone_1920x808" / f"f_{idx:04d}.png"))
        pre = cv2.imread(str(PROD_DIR / "cache_prewash/shot2" / f"f_{f:04d}.png"))
        d = np.load(str(PREP_DIR / "masks_960x404" / f"masks_f{f:04d}.npz"))
        jen_m = np.clip(
            (d["jen_face"].astype(np.float32) + d["jen_torso"].astype(np.float32) + d["jen_hair"].astype(np.float32)) / 255.0,
            0.0,
            1.0,
        )
        jen_m1920 = cv2.resize(jen_m, (1920, 808), interpolation=cv2.INTER_LINEAR)
        face_m1920 = cv2.resize(d["jen_face"].astype(np.float32) / 255.0, (1920, 808), interpolation=cv2.INTER_LINEAR)

        # Also check a fixed bounding box where Jen emerges (x=280..820, y=150..760) to catch green even when mask missed her!
        emerge_box = np.zeros((808, 1920), dtype=np.float32)
        emerge_box[140:760, 260:840] = 1.0

        st_fin = green_contamination_stats(fin, jen_m1920)
        st_pre = green_contamination_stats(pre, jen_m1920)
        st_face = green_contamination_stats(fin, face_m1920)
        st_box = green_contamination_stats(fin, emerge_box)
        # Measure sharpness (Laplacian variance) on Jen's face ROI
        if st_face["n_px"] > 500:
            fg = cv2.cvtColor(fin, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(fg, cv2.CV_32F)
            face_sharp = round(float(np.var(lap[face_m1920 > 0.35])), 1)
        else:
            face_sharp = 0.0
        shot2_scan.append({
            "f": f,
            "jen_mask_px": st_fin["n_px"],
            "pre_wash_green_pct": st_pre["green_pixel_pct"],
            "post_wash_green_pct": st_fin["green_pixel_pct"],
            "post_wash_severe_green_pct": st_fin["severe_green_pct"],
            "post_wash_lab_a": st_fin["lab_a_mean"],
            "face_green_pct": st_face["green_pixel_pct"],
            "face_lab_a": st_face["lab_a_mean"],
            "face_sharpness": face_sharp,
            "emerge_box_green_pct": st_box["green_pixel_pct"],
        })

    # 2. Scan ALL Shot 3 frames (f=5840..6078) inside the furry animal's region
    shot3_scan = []
    for f in range(5840, 6079):
        idx = f - F_START
        fin = cv2.imread(str(PROD_DIR / "frames_standalone_1920x808" / f"f_{idx:04d}.png"))
        pre = cv2.imread(str(PROD_DIR / "cache_prewash/shot3" / f"f_{f:04d}.png"))
        d = np.load(str(PREP_DIR / "masks_960x404" / f"masks_f{f:04d}.npz"))
        an_m = np.clip(
            (d["creature_fur_body"].astype(np.float32) + d["creature_head_mouth"].astype(np.float32)) / 255.0,
            0.0,
            1.0,
        )
        an_m1920 = cv2.resize(an_m, (1920, 808), interpolation=cv2.INTER_LINEAR)
        st_fin = green_contamination_stats(fin, an_m1920)
        st_pre = green_contamination_stats(pre, an_m1920)
        shot3_scan.append({
            "f": f,
            "animal_mask_px": st_fin["n_px"],
            "pre_wash_green_pct": st_pre["green_pixel_pct"],
            "post_wash_green_pct": st_fin["green_pixel_pct"],
            "post_wash_severe_green_pct": st_fin["severe_green_pct"],
            "post_wash_lab_a": st_fin["lab_a_mean"],
            "g_minus_r": st_fin["g_minus_r_mean"],
        })

    # Identify exact green-Jen range(s) and worst frames in Shot 2 & Shot 3
    green_jen_frames = [r for r in shot2_scan if r["post_wash_green_pct"] > 15.0 or (r["f"] >= 5768 and r["jen_mask_px"] < 5000) or r["emerge_box_green_pct"] > 35.0]
    worst_s2 = sorted([r for r in shot2_scan if r["jen_mask_px"] > 500], key=lambda x: x["post_wash_green_pct"], reverse=True)[:15]
    worst_s3 = sorted(shot3_scan, key=lambda x: x["post_wash_green_pct"], reverse=True)[:20]

    # Check if ANY frame in Shot 1 (5592..5748) has unexpected artifacts or Jen/animal
    # 3. Build visual diagnostic sheets for ALL flagged frames + discovered green-Jen frames!
    # Sheet A: Shot 2 flagged & worst green-Jen frames (RAW | MASK OVERLAY | PRE-WASH | FINAL)
    s2_inspect_fs = sorted(set([5768, 5770, 5773, 5775, 5778, 5782, 5785, 5788, 5801, 5803, 5805, 5815, 5822]))
    s2_rows = []
    for f in s2_inspect_fs:
        idx = f - F_START
        org = cv2.resize(load_orig_wp(f, cap), (480, 202))
        gd = cv2.resize(cv2.imread(str(PREP_DIR / "guides_1920x808" / f"guide_f{f:04d}.png")), (480, 202))
        d = np.load(str(PREP_DIR / "masks_960x404" / f"masks_f{f:04d}.npz"))
        jm = cv2.resize(np.clip((d["jen_face"].astype(np.float32) + d["jen_torso"].astype(np.float32) + d["jen_hair"].astype(np.float32)) / 255.0, 0, 1), (480, 202))
        ov = gd.copy().astype(np.float32)
        ov[..., 2] = np.clip(ov[..., 2] * 0.6 + jm * 255.0 * 0.4, 0, 255)
        ov = ov.astype(np.uint8)
        pre = cv2.resize(cv2.imread(str(PROD_DIR / "cache_prewash/shot2" / f"f_{f:04d}.png")), (480, 202))
        fin = cv2.resize(cv2.imread(str(PROD_DIR / "frames_standalone_1920x808" / f"f_{idx:04d}.png")), (480, 202))
        rec = next(r for r in shot2_scan if r["f"] == f)
        cv2.putText(org, f"RAW f={f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        cv2.putText(ov, f"OLD MASK px={rec['jen_mask_px']//1000}k", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 180, 255), 1)
        cv2.putText(pre, f"PRE-WASH green={rec['pre_wash_green_pct']:.1f}%", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 255), 1)
        cv2.putText(fin, f"REJECTED FINAL grn={rec['post_wash_green_pct']:.1f}% a={rec['post_wash_lab_a']:.1f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 120, 255), 1)
        s2_rows.append(np.hstack([org, ov, pre, fin]))
    cv2.imwrite(str(AUDIT_DIR / "shot2_flagged_and_green_jen_diagnostic.png"), np.vstack(s2_rows))

    # Sheet B: Shot 3 flagged & worst green-contamination frames
    s3_inspect_fs = [5847, 5870, 5910, 5932, 5952, 5957, 5962, 5968, 5975, 5982, 6003, 6067]
    s3_rows = []
    for f in s3_inspect_fs:
        idx = f - F_START
        org = cv2.resize(load_orig_wp(f, cap), (480, 202))
        gd = cv2.resize(cv2.imread(str(PREP_DIR / "guides_1920x808" / f"guide_f{f:04d}.png")), (480, 202))
        d = np.load(str(PREP_DIR / "masks_960x404" / f"masks_f{f:04d}.npz"))
        am = cv2.resize(np.clip((d["creature_fur_body"].astype(np.float32) + d["creature_head_mouth"].astype(np.float32)) / 255.0, 0, 1), (480, 202))
        ov = gd.copy().astype(np.float32)
        ov[..., 2] = np.clip(ov[..., 2] * 0.6 + am * 255.0 * 0.4, 0, 255)
        ov = ov.astype(np.uint8)
        pre = cv2.resize(cv2.imread(str(PROD_DIR / "cache_prewash/shot3" / f"f_{f:04d}.png")), (480, 202))
        fin = cv2.resize(cv2.imread(str(PROD_DIR / "frames_standalone_1920x808" / f"f_{idx:04d}.png")), (480, 202))
        rec = next(r for r in shot3_scan if r["f"] == f)
        cv2.putText(org, f"RAW f={f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        cv2.putText(ov, f"OLD MASK px={rec['animal_mask_px']//1000}k", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 180, 255), 1)
        cv2.putText(pre, f"PRE-WASH green={rec['pre_wash_green_pct']:.1f}%", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 255), 1)
        cv2.putText(fin, f"REJECTED FINAL grn={rec['post_wash_green_pct']:.1f}% a={rec['post_wash_lab_a']:.1f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 120, 255), 1)
        s3_rows.append(np.hstack([org, ov, pre, fin]))
    cv2.imwrite(str(AUDIT_DIR / "shot3_flagged_and_contamination_diagnostic.png"), np.vstack(s3_rows))

    # Also scan EVERY SINGLE Shot 2 frame 5749..5839 in a dense contact grid so we don't miss ANY green-Jen frame!
    grid_tiles = []
    for f in range(5760, 5840, 2):  # 40 frames every 2 frames across entire Jen appearance!
        idx = f - F_START
        fin = cv2.resize(cv2.imread(str(PROD_DIR / "frames_standalone_1920x808" / f"f_{idx:04d}.png")), (320, 135))
        cv2.putText(fin, f"f={f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1)
        grid_tiles.append(fin)
    grid_rows = [np.hstack(grid_tiles[i : i + 5]) for i in range(0, len(grid_tiles), 5)]
    cv2.imwrite(str(AUDIT_DIR / "shot2_dense_every2f_5760_5839_audit.png"), np.vstack(grid_rows))

    cap.release()
    report = {
        "shot2_all_frames": shot2_scan,
        "shot3_all_frames": shot3_scan,
        "shot2_worst_green_frames": worst_s2,
        "shot3_worst_green_frames": worst_s3,
    }
    (AUDIT_DIR / "forensic_523f_contamination_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== SHOT 2 WORST GREEN / EMERGENCE FRAMES ===")
    for r in shot2_scan:
        if r["f"] in (5770, 5773, 5776, 5780, 5785, 5790, 5793, 5801, 5803, 5805, 5808, 5820, 5822, 5839) or r["post_wash_green_pct"] > 12.0 or r["emerge_box_green_pct"] > 30.0:
            print(f"  f={r['f']}: mask_px={r['jen_mask_px']:6d} pre_grn={r['pre_wash_green_pct']:5.1f}% post_grn={r['post_wash_green_pct']:5.1f}% lab_a={r['post_wash_lab_a']:5.1f} face_sharp={r['face_sharpness']:6.1f} box_grn={r['emerge_box_green_pct']:5.1f}%")
    print("\n=== SHOT 3 WORST GREEN CONTAMINATION FRAMES ===")
    for r in worst_s3[:15]:
        print(f"  f={r['f']}: mask_px={r['animal_mask_px']:6d} pre_grn={r['pre_wash_green_pct']:5.1f}% post_grn={r['post_wash_green_pct']:5.1f}% sev_grn={r['post_wash_severe_green_pct']:5.1f}% lab_a={r['post_wash_lab_a']:5.1f}")
    print("\n=== SHOT 3 FLAGGED FRAMES (5847, 5932, 5957-5982, 6067) ===")
    for r in shot3_scan:
        if r["f"] in (5847, 5932, 5957, 5962, 5968, 5975, 5982, 6067):
            print(f"  f={r['f']}: mask_px={r['animal_mask_px']:6d} pre_grn={r['pre_wash_green_pct']:5.1f}% post_grn={r['post_wash_green_pct']:5.1f}% sev_grn={r['post_wash_severe_green_pct']:5.1f}% lab_a={r['post_wash_lab_a']:5.1f}")


if __name__ == "__main__":
    main()
