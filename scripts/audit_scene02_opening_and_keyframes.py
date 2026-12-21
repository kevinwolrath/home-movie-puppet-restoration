"""Fast exact audit of Mystic Valley opening shot boundary (f=5592..5748) & existing f=5808/f=6030 keyframes."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.puppet_restore.source_defect_qc import measure_source_defect_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
WP_PATH = REPO_ROOT / "projects" / "puppet-theatre" / "sources" / "original-workprint.mp4"
MS_PATH = REPO_ROOT / "projects" / "puppet-theatre" / "sources" / "good-quality-master.mp4"
OUT_ROOT = REPO_ROOT / "projects" / "puppet-theatre" / "outputs" / "scene-02-0358-0413"
AUDIT_DIR = OUT_ROOT / "boundary_and_keyframe_audit"


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    wp = cv2.VideoCapture(str(WP_PATH))
    ms = cv2.VideoCapture(str(MS_PATH))

    # 1. Exact frame-by-frame motion & continuity check for f=5588..5749
    wp.set(cv2.CAP_PROP_POS_FRAMES, 5588)
    wp_frames = {}
    for f in range(5588, 5752):
        ok, im = wp.read()
        assert ok
        wp_frames[f] = cv2.cvtColor(im[40:680], cv2.COLOR_BGR2GRAY)

    # Check exact cuts and motion inside Shot 1 (f=5592..5748)
    g5718_sm = cv2.resize(wp_frames[5718], (320, 135)).astype(np.float32)
    shot1_profile = []
    for f in range(5589, 5751):
        diff = float(np.mean(np.abs(wp_frames[f].astype(np.float32) - wp_frames[f - 1].astype(np.float32))))
        sm = cv2.resize(wp_frames[f], (320, 135)).astype(np.float32)
        ncc5718 = float(np.corrcoef(sm.ravel(), g5718_sm.ravel())[0, 1])
        shot1_profile.append({"f": f, "diff": round(diff, 2), "ncc_vs_5718": round(ncc5718, 4)})

    # Fast sequential master check (read master frames 6900..7800 sequentially once -> 2 seconds!)
    ms.set(cv2.CAP_PROP_POS_FRAMES, 6900)
    ms_bank = {}
    for mf in range(6900, 7800):
        ok, mim = ms.read()
        if not ok:
            break
        ms_bank[mf] = cv2.resize(cv2.cvtColor(mim, cv2.COLOR_BGR2GRAY), (160, 68)).astype(np.float32)

    master_checks = {}
    for test_f in (5585, 5592, 5620, 5660, 5700, 5718):
        wp.set(cv2.CAP_PROP_POS_FRAMES, test_f)
        ok, wim = wp.read()
        assert ok
        wg = cv2.resize(cv2.cvtColor(wim[40:680], cv2.COLOR_BGR2GRAY), (160, 68)).astype(np.float32)
        best_ncc, best_mf = -1.0, -1
        for mf, mg in ms_bank.items():
            ncc = float(np.corrcoef(wg.ravel(), mg.ravel())[0, 1])
            if ncc > best_ncc:
                best_ncc, best_mf = ncc, mf
        master_checks[str(test_f)] = {"best_ncc": round(best_ncc, 4), "best_master_f": best_mf, "offset": best_mf - test_f}

    # Check if there are any unusual events/glitches/splashes in f=5592..5705
    s1_only = [p for p in shot1_profile if 5592 <= p["f"] <= 5748]
    high_diff_s1 = sorted(s1_only, key=lambda x: x["diff"], reverse=True)[:10]

    # 2. Reassess existing keyframes vs defect-corrected guides (full-res 1:1 crops + metrics!)
    kf_audit = {}
    crop_rows = []
    specs = [
        (
            "shot1_v3_f5718",
            OUT_ROOT / "surgical_hybrid_poc" / "checkpoints_shot1_single_camera_v3" / "shot1_f5718_single_camera_restored_1920x808.png",
            OUT_ROOT / "defect_corrected_guides_373f" / "frames_1920x808" / "guide_f5718.png",
            5718,
            (550, 120, 1150, 520),
        ),
        (
            "shot2_v2_f5808",
            OUT_ROOT / "surgical_hybrid_poc" / "refined_v2" / "shot2_v2_refined_1920x808.png",
            OUT_ROOT / "defect_corrected_guides_373f" / "frames_1920x808" / "guide_f5808.png",
            5808,
            (250, 50, 850, 450),
        ),
        (
            "shot3_v2_f6030",
            OUT_ROOT / "surgical_hybrid_poc" / "refined_v2" / "shot3_v2_refined_1920x808.png",
            OUT_ROOT / "defect_corrected_guides_373f" / "frames_1920x808" / "guide_f6030.png",
            6030,
            (460, 140, 1060, 540),
        ),
    ]
    for label, kf_p, gd_p, rf, (x0, y0, x1, y1) in specs:
        wp.set(cv2.CAP_PROP_POS_FRAMES, rf)
        _, rim = wp.read()
        raw_g = cv2.resize(cv2.cvtColor(rim[40:680], cv2.COLOR_BGR2GRAY), (1920, 808))
        gd = cv2.imread(str(gd_p), cv2.IMREAD_GRAYSCALE)
        kf = cv2.imread(str(kf_p))
        assert kf is not None, f"Missing {kf_p}"
        m_raw = measure_source_defect_metrics(raw_g)
        m_gd = measure_source_defect_metrics(gd, reference_for_macro_structure=raw_g)
        m_kf = measure_source_defect_metrics(kf, reference_for_macro_structure=gd)
        # Also measure inside the subject 1:1 crop specifically!
        m_kf_crop = measure_source_defect_metrics(kf[y0:y1, x0:x1], reference_for_macro_structure=gd[y0:y1, x0:x1])
        m_raw_crop = measure_source_defect_metrics(raw_g[y0:y1, x0:x1])
        kf_audit[label] = {
            "raw_full": m_raw,
            "cleaned_guide_full": m_gd,
            "existing_keyframe_full": m_kf,
            "raw_crop": m_raw_crop,
            "existing_keyframe_crop": m_kf_crop,
        }
        c_raw = cv2.cvtColor(raw_g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        c_gd = cv2.cvtColor(gd[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        c_kf = kf[y0:y1, x0:x1].copy()
        cv2.putText(c_raw, f"RAW f={rf} Gy/Gx={m_raw['anisotropy_gy_over_gx']:.2f} sev={m_raw['defect_severity_score']:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
        cv2.putText(c_gd, f"GUIDE Gy/Gx={m_gd['anisotropy_gy_over_gx']:.2f} sev={m_gd['defect_severity_score']:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 255, 100), 2)
        cv2.putText(c_kf, f"{label} Gy/Gx={m_kf['anisotropy_gy_over_gx']:.2f} FFT={m_kf['fft_hstripe_ratio']:.2f} sev={m_kf['defect_severity_score']:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 220, 255), 2)
        crop_rows.append(np.hstack([c_raw, c_gd, c_kf]))

    cv2.imwrite(str(AUDIT_DIR / "existing_keyframes_1to1_defect_audit.png"), np.vstack(crop_rows))
    wp.release()
    ms.release()

    report = {
        "shot1_boundary_resolution": {
            "hard_cut_entry_frame": 5592,
            "hard_cut_entry_sec": round(5592 / 23.976, 3),
            "shot1_end_frame": 5748,
            "shot1_total_frames": 5748 - 5592 + 1,
            "ncc_range_5592_to_5748_vs_5718": [
                min(p["ncc_vs_5718"] for p in s1_only),
                max(p["ncc_vs_5718"] for p in s1_only),
            ],
            "top_motion_or_glitch_frames_in_shot1": high_diff_s1,
            "boundary_frames": [p for p in shot1_profile if p["f"] in (5590, 5591, 5592, 5593, 5748, 5749)],
        },
        "master_match_checks": master_checks,
        "keyframe_defect_reassessment": kf_audit,
    }
    (AUDIT_DIR / "boundary_and_keyframe_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "shot1_boundary_resolution": report["shot1_boundary_resolution"],
        "master_match_checks": master_checks,
        "keyframe_summary": {
            k: {
                "raw_full_sev": v["raw_full"]["defect_severity_score"],
                "guide_full_sev": v["cleaned_guide_full"]["defect_severity_score"],
                "kf_full_gy_gx": v["existing_keyframe_full"]["anisotropy_gy_over_gx"],
                "kf_full_fft": v["existing_keyframe_full"]["fft_hstripe_ratio"],
                "kf_full_bw_asp": v["existing_keyframe_full"]["bw_aspect_y_over_x"],
                "kf_full_sev": v["existing_keyframe_full"]["defect_severity_score"],
                "kf_full_macro_ncc": v["existing_keyframe_full"]["macro_structure_ncc_lowpass"],
                "kf_crop_gy_gx": v["existing_keyframe_crop"]["anisotropy_gy_over_gx"],
                "kf_crop_sev": v["existing_keyframe_crop"]["defect_severity_score"],
            }
            for k, v in kf_audit.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
