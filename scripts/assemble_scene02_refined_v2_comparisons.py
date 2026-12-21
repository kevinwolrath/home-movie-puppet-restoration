"""Assemble and quantitatively verify the refined v2 keyframes for Scene 02 (Mystic Valley):
  - Shot 1 (f=5718): Locked-off Master BG & Vegetation Composite + Hybrid Pond/Stalk Core
  - Shot 2 (f=5808): Identity-locked 1982 Gelfling puppet Jen with INDEPENDENT face-only alignment QC
  - Shot 3 (f=6030): Photographic-authenticity-first 1982 Panavision 35mm furry creature

Preserves v1 checkpoints untouched and builds high-resolution comparison plates + face zoom audit.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from assemble_scene02_surgical_hybrid_poc import (
    ASSET_DIR,
    HYBRID_DIR,
    OUT_H,
    OUT_W,
    ROOT,
    ZERO_AI_FRAMES,
    build_2x2_plate,
    detect_and_crop_letterbox,
    measure_alignment,
    sha256_file,
)


V2_DIR = HYBRID_DIR / "refined_v2"
V2_RAW = V2_DIR / "raw_16x9"
V2_COMP = V2_DIR / "comparisons"
CKPT_V1 = HYBRID_DIR / "checkpoints_v1/cropped_1920x808"
ARTIFACT_DIR = Path(r"C:\Users\kevin\.gemini\antigravity\brain\e38bfb7e-75f1-4b50-8c1c-71c013075a67")

SHOT2_V2_RAW_SRC = ARTIFACT_DIR / "jen_pond_f5808_v2_restoration_attempt2_1797822399791.jpg"
SHOT3_V2_RAW_SRC = ARTIFACT_DIR / "restored_shot3_f6030_1982_35mm_v2_final_1797822465506.jpg"


def calm_wet_bangs_and_match_1982_optics(img_1920: np.ndarray) -> np.ndarray:
    """Gentle non-destructive 1982 Panavision optical-softness match & harsh bang specular roll-off
    strictly in Jen's forehead-bangs region (preserving all sculpted Gelfling face detail)."""
    out = img_1920.copy().astype(np.float32)
    # 1. Soften tiny harsh white specular pinpoints strictly inside upper wet hair bangs (x=420..760, y=55..235)
    roi = out[55:235, 420:760]
    hsv = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    # Bright low-saturation white glare specks on dark hair (V > 185, S < 45)
    glare = np.clip((hsv[..., 2] - 175.0) / 45.0, 0.0, 1.0) * np.clip((55.0 - hsv[..., 1]) / 30.0, 0.0, 1.0)
    glare = cv2.GaussianBlur(glare, (9, 9), 0)[..., None]
    roi_soft = cv2.GaussianBlur(roi, (0, 0), 2.5) * 0.72
    out[55:235, 420:760] = roi * (1.0 - 0.55 * glare) + roi_soft * (0.55 * glare)

    # 2. Subtle 1982 Panavision 35mm optical softness (0.45px halation blend) + natural fine grain
    soft = cv2.GaussianBlur(out, (0, 0), 0.55)
    out = out * 0.70 + soft * 0.30
    rng = np.random.default_rng(5808)
    grain = rng.normal(0.0, 1.4, (OUT_H // 2, OUT_W // 2, 1)).astype(np.float32)
    grain = cv2.resize(grain, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(out + grain, 0, 255).astype(np.uint8)


def independent_face_alignment_qc(orig_1920: np.ndarray, cand_1920: np.ndarray) -> dict:
    """Evaluate Jen's facial alignment strictly inside the face core (independent of whole-frame NCC)."""
    fx0, fx1, fy0, fy1 = 410, 700, 130, 400
    o_f = cv2.cvtColor(orig_1920[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    c_f = cv2.cvtColor(cand_1920[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    face_ncc = float(np.mean((o_f - o_f.mean()) / (o_f.std() + 1e-6) * (c_f - c_f.mean()) / (c_f.std() + 1e-6)))

    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            cv2.GaussianBlur(o_f, (5, 5), 0),
            cv2.GaussianBlur(c_f, (5, 5), 0),
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4),
        )
    except cv2.error:
        cc = 0.0

    def band_shift(a: np.ndarray, b: np.ndarray) -> dict:
        w = np.eye(2, 3, dtype=np.float32)
        try:
            c, w = cv2.findTransformECC(
                cv2.GaussianBlur(a, (5, 5), 0),
                cv2.GaussianBlur(b, (5, 5), 0),
                w,
                cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4),
            )
            return {"cc": round(float(c), 4), "dx_px": round(float(w[0, 2]), 2), "dy_px": round(float(w[1, 2]), 2)}
        except cv2.error:
            return {"cc": 0.0, "dx_px": 0.0, "dy_px": 0.0}

    return {
        "face_roi": [fx0, fy0, fx1, fy1],
        "face_ncc": round(face_ncc, 4),
        "face_ecc_cc": round(float(cc), 4),
        "face_dx_px": round(float(warp[0, 2]), 2),
        "face_dy_px": round(float(warp[1, 2]), 2),
        "face_scale_x": round(float(np.hypot(warp[0, 0], warp[1, 0])), 4),
        "face_scale_y": round(float(np.hypot(warp[0, 1], warp[1, 1])), 4),
        "eyes_brow_band": band_shift(o_f[0:130], c_f[0:130]),
        "mouth_jaw_band": band_shift(o_f[160:270], c_f[160:270]),
    }


def lap(im: np.ndarray) -> float:
    return round(float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)


def main() -> None:
    V2_RAW.mkdir(parents=True, exist_ok=True)
    V2_COMP.mkdir(parents=True, exist_ok=True)

    wp_path = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
    cap_w = cv2.VideoCapture(str(wp_path))

    def get_wp(fidx: int) -> np.ndarray:
        cap_w.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, im = cap_w.read()
        assert ok
        return cv2.resize(im[40:680], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)

    # Preserve unmodified raw 16:9 v2 outputs
    s2_raw_dst = V2_RAW / "shot2_f5808_v2_raw_16x9.jpg"
    s3_raw_dst = V2_RAW / "shot3_f6030_v2_raw_16x9.jpg"
    shutil.copy2(SHOT2_V2_RAW_SRC, s2_raw_dst)
    shutil.copy2(SHOT3_V2_RAW_SRC, s3_raw_dst)

    # Un-letterbox v2 Shot 2 & Shot 3 cleanly to 1920x808
    s2_crop_raw, s2_lb = detect_and_crop_letterbox(cv2.imread(str(s2_raw_dst)))
    s2_v2 = calm_wet_bangs_and_match_1982_optics(s2_crop_raw)
    s3_v2, s3_lb = detect_and_crop_letterbox(cv2.imread(str(s3_raw_dst)))
    s1_v2 = cv2.imread(str(V2_DIR / "shot1_v2_refined_1920x808.png"))
    s1_pure_master = cv2.imread(str(V2_DIR / "shot1_pure_direct_master_composite_1920x808.png"))

    cv2.imwrite(str(V2_DIR / "shot2_v2_refined_1920x808.png"), s2_v2)
    cv2.imwrite(str(V2_DIR / "shot3_v2_refined_1920x808.png"), s3_v2)

    # Load v1 checkpoints + originals + Master refs
    orig_s1, orig_s2, orig_s3 = get_wp(5718), get_wp(5808), get_wp(6030)
    cap_w.release()
    v1_s1 = cv2.imread(str(CKPT_V1 / "shot1_f5718_surgical_hybrid_1920x808.png"))
    v1_s2 = cv2.imread(str(CKPT_V1 / "shot2_f5808_surgical_hybrid_1920x808.png"))
    v1_s3 = cv2.imread(str(CKPT_V1 / "shot3_f6030_surgical_hybrid_1920x808.png"))
    m_s1 = cv2.imread(str(ASSET_DIR / "master_valley_pond_wide_0618.png"))
    m_s2 = cv2.imread(str(ASSET_DIR / "master_valley_pond_jen_0534.png"))
    m_s3 = cv2.imread(str(ASSET_DIR / "master_creature_look_left_06202.png"))
    m_jen_front = cv2.imread(str(ASSET_DIR / "master_jen_face_frontal_0643.png"))
    m_cr_up = cv2.imread(str(ASSET_DIR / "master_creature_upright_06207.png"))

    # Alignment QC
    al_s1, ana_s1 = measure_alignment(orig_s1, s1_v2)
    al_s2, ana_s2 = measure_alignment(orig_s2, s2_v2)
    al_s3, ana_s3 = measure_alignment(orig_s3, s3_v2)
    face_qc_v1 = independent_face_alignment_qc(orig_s2, v1_s2)
    face_qc_v2 = independent_face_alignment_qc(orig_s2, s2_v2)

    # 1. Shot 1 Refined Comparison Plate (Orig | v1 Checkpoint | v2 Locked Master BG + Hybrid | Pure Direct Master BG)
    plate_s1 = build_2x2_plate(
        f"SHOT 1 REFINED v2 (f=5718) - Locked-Off Direct Master BG Investigation (NCC={al_s1['zero_shift_ncc']:.3f}, lap={lap(s1_v2)})",
        orig_s1,
        v1_s1,
        s1_v2,
        s1_pure_master,
        (
            "1. ORIGINAL WORKPRINT (f=5718, B&W)",
            f"2. v1 CHECKPOINT PRESERVED (lap={lap(v1_s1)})",
            f"3. v2 REFINED: LOCKED MASTER BG + HYBRID CORE (lap={lap(s1_v2)})",
            "4. PURE DIRECT MASTER COMPOSITE ONLY (Zero-AI Reference Test)",
        ),
    )
    p_s1 = V2_COMP / "refined_v2_comparison_shot1_f5718.png"
    cv2.imwrite(str(p_s1), plate_s1)

    # 2. Shot 2 Refined Comparison Plate (Orig | v1 Checkpoint | v2 Identity-Locked Jen | Theatrical Master Ref)
    plate_s2 = build_2x2_plate(
        f"SHOT 2 REFINED v2 (f=5808) - Jen Puppet Identity & Face QC (Face NCC={face_qc_v2['face_ncc']:.3f}, Whole NCC={al_s2['zero_shift_ncc']:.3f})",
        orig_s2,
        v1_s2,
        s2_v2,
        m_s2,
        (
            "1. ORIGINAL WORKPRINT (f=5808, B&W)",
            f"2. v1 CHECKPOINT PRESERVED (Face NCC={face_qc_v1['face_ncc']:.3f})",
            f"3. v2 REFINED: 1982 GELFLING PUPPET JEN (Face NCC={face_qc_v2['face_ncc']:.3f})",
            "4. THEATRICAL MASTER REF (05:33.79 - Bare-Chested Jen & Pond)",
        ),
    )
    p_s2 = V2_COMP / "refined_v2_comparison_shot2_f5808.png"
    cv2.imwrite(str(p_s2), plate_s2)

    # 2B. Dedicated Independent Facial Alignment & Identity Close-Up Plate for Shot 2
    rx0, rx1, ry0, ry1 = 330, 790, 45, 455
    sz = (460, 410)
    f_orig = cv2.resize(orig_s2[ry0:ry1, rx0:rx1], sz)
    f_v1 = cv2.resize(v1_s2[ry0:ry1, rx0:rx1], sz)
    f_v2 = cv2.resize(s2_v2[ry0:ry1, rx0:rx1], sz)
    og = cv2.cvtColor(f_orig, cv2.COLOR_BGR2GRAY)
    v2g = cv2.cvtColor(f_v2, cv2.COLOR_BGR2GRAY)
    f_ana = np.stack([og, og, v2g], axis=-1)
    f_mref = np.hstack([
        cv2.resize(m_jen_front[70:490, 920:1360], (230, 410)),
        cv2.resize(m_s2[165:505, 1120:1420], (230, 410)),
    ])
    tiles_f = [
        (f_orig, "1. ORIG WORKPRINT FACE (f=5808)"),
        (f_v1, f"2. v1 FACE CHECKPOINT (NCC={face_qc_v1['face_ncc']:.3f})"),
        (f_v2, f"3. v2 REFINED GELFLING FACE (NCC={face_qc_v2['face_ncc']:.3f})"),
        (f_ana, f"4. FACE-ONLY ANAGLYPH (dx={face_qc_v2['face_dx_px']:+.1f}, dy={face_qc_v2['face_dy_px']:+.1f}px)"),
        (f_mref, "5. MASTER JEN REFS (06:43 | 05:34)"),
    ]
    strip_f = []
    for im, txt in tiles_f:
        c = im.copy()
        cv2.rectangle(c, (0, 0), (460, 28), (15, 15, 15), -1)
        cv2.putText(c, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)
        strip_f.append(c)
    p_s2_face = V2_COMP / "refined_v2_shot2_face_identity_audit.png"
    cv2.imwrite(str(p_s2_face), np.hstack(strip_f))

    # 3. Shot 3 Refined Comparison Plate (Orig | v1 Checkpoint | v2 1982 Photographic Authenticity | Master Creature)
    s3_v1_crop_lap = lap(cv2.resize(v1_s3[120:760, 320:1120], (500, 400)))
    s3_v2_crop_lap = lap(cv2.resize(s3_v2[120:760, 320:1120], (500, 400)))
    m_cr_crop_lap = lap(cv2.resize(m_s3[180:720, 380:1040], (500, 400)))
    m_up_crop_lap = lap(cv2.resize(m_cr_up[80:720, 420:1140], (500, 400)))
    plate_s3 = build_2x2_plate(
        f"SHOT 3 REFINED v2 (f=6030) - 1982 Photographic Authenticity vs Sharpness (NCC={al_s3['zero_shift_ncc']:.3f}, face lap {s3_v1_crop_lap}->{s3_v2_crop_lap} vs Master {m_cr_crop_lap}-{m_up_crop_lap})",
        orig_s3,
        v1_s3,
        s3_v2,
        m_s3,
        (
            "1. ORIGINAL WORKPRINT (f=6030, B&W)",
            f"2. v1 CHECKPOINT PRESERVED (Over-crisp crop lap={s3_v1_crop_lap})",
            f"3. v2 REFINED: 1982 PANAVISION FILM LOOK (crop lap={s3_v2_crop_lap})",
            f"4. THEATRICAL MASTER REF (06:20.21, crop lap={m_cr_crop_lap})",
        ),
    )
    p_s3 = V2_COMP / "refined_v2_comparison_shot3_f6030.png"
    cv2.imwrite(str(p_s3), plate_s3)

    report = {
        "version": "scene02_surgical_hybrid_refined_v2",
        "v1_checkpoints_preserved": str((HYBRID_DIR / "checkpoints_v1/checkpoint_v1_manifest.json").resolve()),
        "cloud_runpod_usd": 0.0,
        "shot1": {
            "path": str((V2_DIR / "shot1_v2_refined_1920x808.png").resolve()),
            "comparison_plate": str(p_s1.resolve()),
            "alignment": al_s1,
            "lap_v1": lap(v1_s1),
            "lap_v2": lap(s1_v2),
        },
        "shot2": {
            "path": str((V2_DIR / "shot2_v2_refined_1920x808.png").resolve()),
            "raw_16x9_sha256": sha256_file(s2_raw_dst),
            "comparison_plate": str(p_s2.resolve()),
            "face_audit_plate": str(p_s2_face.resolve()),
            "letterbox": s2_lb,
            "whole_frame_alignment": al_s2,
            "independent_face_alignment_v1": face_qc_v1,
            "independent_face_alignment_v2": face_qc_v2,
        },
        "shot3": {
            "path": str((V2_DIR / "shot3_v2_refined_1920x808.png").resolve()),
            "raw_16x9_sha256": sha256_file(s3_raw_dst),
            "comparison_plate": str(p_s3.resolve()),
            "letterbox": s3_lb,
            "alignment": al_s3,
            "creature_crop_lap_v1": s3_v1_crop_lap,
            "creature_crop_lap_v2": s3_v2_crop_lap,
            "master_creature_crop_lap_range": [m_cr_crop_lap, m_up_crop_lap],
        },
    }
    (V2_DIR / "refined_v2_qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Shot 1 v2:", al_s1, f"lap {lap(v1_s1)} -> {lap(s1_v2)}")
    print("Shot 2 v2 whole:", al_s2)
    print("Shot 2 v2 FACE-ONLY:", face_qc_v2)
    print("Shot 3 v2:", al_s3, f"creature crop lap {s3_v1_crop_lap} -> {s3_v2_crop_lap} (Master {m_cr_crop_lap}..{m_up_crop_lap})")


if __name__ == "__main__":
    main()
