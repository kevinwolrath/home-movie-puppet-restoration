"""Controlled A/B Benchmark: Temporal Reconstruction Using Defect-Corrected Guides vs Raw Degraded Workprint Guides.

Tests whether driving our established v2 CUDA RAFT-Large + Multi-Scale Guided PatchMatch propagation
from the new Defect-Corrected Guides (gate-weave stabilized, deflickered, dirt/scratch cleaned,
anisotropic horizontal-smear corrected) prevents propagation from reintroducing source degradation
while preserving genuine lighting changes, water movement, and puppet articulation!

Evaluates all three ~2s motion stress windows ($0.00 local RTX 4070 CUDA, zero paid cloud):
  1. Shot 1 (f=5706..5748, 43f): Single-camera Shot 1 baseline (f=5718) + separate water/stalk/static masks
  2. Shot 2 (f=5776..5825, 50f): Refined v2 Jen (f=5808) + separate face/hair/torso/water masks
  3. Shot 3 (f=5985..6039, 55f): Refined v2 Creature (f=6030) + separate fur/head/antennae/fern masks
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from puppet_restore.source_defect_qc import measure_source_defect_metrics
from run_scene02_three_2s_temporal_tests import (
    OUT_H,
    OUT_ROOT,
    OUT_W,
    WP_PATH,
    compute_temporal_qc,
    propagate_v2_cuda_local,
    read_wp_range_1920,
)
from run_scene02_zero_ai_master_restore import RaftEngine


GUIDES_1920_DIR = OUT_ROOT / "defect_corrected_guides_373f/frames_1920x808"
MASKS_DIR = OUT_ROOT / "separate_motion_masks_373f"
V2_DIR = OUT_ROOT / "surgical_hybrid_poc/refined_v2"
SHOT1_BASELINE_P = OUT_ROOT / "surgical_hybrid_poc/checkpoints_shot1_single_camera_v3/shot1_f5718_single_camera_restored_1920x808.png"
AB_DIR = OUT_ROOT / "cleaned_vs_raw_guide_ab_benchmark"


def load_cleaned_guides(f0: int, f1: int) -> list[np.ndarray]:
    out = []
    for f in range(f0, f1 + 1):
        im = cv2.imread(str(GUIDES_1920_DIR / f"guide_f{f:04d}.png"))
        assert im is not None, f"Missing cleaned guide for f={f}"
        out.append(im)
    return out


def avg_defect_metrics(frames_1920: list[np.ndarray], orig_1920: list[np.ndarray]) -> dict:
    """Average source_defect_qc metrics sampled evenly across the temporal clip."""
    idxs = np.linspace(0, len(frames_1920) - 1, min(7, len(frames_1920)), dtype=int)
    ms = [measure_source_defect_metrics(frames_1920[i], reference_for_macro_structure=orig_1920[i]) for i in idxs]
    return {
        "mean_gy_over_gx": round(float(np.mean([m["anisotropy_gy_over_gx"] for m in ms])), 4),
        "mean_fft_hstripe": round(float(np.mean([m["fft_hstripe_ratio"] for m in ms])), 4),
        "mean_bw_aspect": round(float(np.mean([m["bw_aspect_y_over_x"] for m in ms])), 3),
        "mean_defect_severity": round(float(np.mean([m["defect_severity_score"] for m in ms])), 4),
        "mean_macro_ncc": round(float(np.mean([m["macro_structure_ncc_lowpass"] for m in ms])), 4),
    }


def save_ab_video_and_sheet(
    out_dir: Path,
    tag: str,
    f_list: list[int],
    fps: float,
    orig_1920: list[np.ndarray],
    raw_prop_1920: list[np.ndarray],
    clean_prop_1920: list[np.ndarray],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = out_dir / "frames_3panel_ab"
    seq_dir.mkdir(exist_ok=True)
    pw, ph = 960, 404
    for i, f in enumerate(f_list):
        p1 = cv2.resize(orig_1920[i], (pw, ph), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(raw_prop_1920[i], (pw, ph), interpolation=cv2.INTER_AREA)
        p3 = cv2.resize(clean_prop_1920[i], (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(p1, f"1. ORIGINAL DEGRADED WORKPRINT f={f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(p2, "2. RAW-GUIDE PROPAGATION (Degraded Guide)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 170, 255), 2, cv2.LINE_AA)
        cv2.putText(p3, "3. CLEANED-GUIDE PROPAGATION (Defect-Corrected Guide)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.imwrite(str(seq_dir / f"frame_{i:04d}.png"), np.vstack([p1, p2, p3]))

    wav = out_dir / f"{tag}_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{f_list[0] / fps:.6f}", "-i", str(WP_PATH), "-t", f"{len(f_list) / fps:.6f}", "-vn", "-acodec", "pcm_s16le", str(wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    mp4 = out_dir / f"{tag}_ab_raw_vs_cleaned_guide.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", f"{fps:.6f}", "-i", str(seq_dir / "frame_%04d.png"), "-i", str(wav),
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # 4-frame side-by-side strip (Orig | Raw-Guide Prop | Cleaned-Guide Prop) for direct multimodal QC!
    picks = np.linspace(0, len(f_list) - 1, 4, dtype=int)
    rows = []
    for pi in picks:
        a = cv2.resize(orig_1920[pi], (480, 202), interpolation=cv2.INTER_AREA)
        b = cv2.resize(raw_prop_1920[pi], (480, 202), interpolation=cv2.INTER_AREA)
        c = cv2.resize(clean_prop_1920[pi], (480, 202), interpolation=cv2.INTER_AREA)
        cv2.putText(a, f"ORIG f={f_list[pi]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(b, f"RAW-GUIDE PROP f={f_list[pi]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 170, 255), 1, cv2.LINE_AA)
        cv2.putText(c, f"CLEANED-GUIDE PROP f={f_list[pi]}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 100), 1, cv2.LINE_AA)
        rows.append(np.hstack([a, b, c]))
    sheet = out_dir / f"{tag}_ab_qc_strip.png"
    cv2.imwrite(str(sheet), np.vstack(rows))
    return {"ab_comparison_mp4": str(mp4.resolve()), "ab_qc_strip_png": str(sheet.resolve())}


def main() -> None:
    t0 = time.time()
    AB_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raft = RaftEngine()

    cap_w = cv2.VideoCapture(str(WP_PATH))
    fps = cap_w.get(cv2.CAP_PROP_FPS)

    kf_s1 = cv2.imread(str(SHOT1_BASELINE_P))
    kf_s2 = cv2.imread(str(V2_DIR / "shot2_v2_refined_1920x808.png"))
    kf_s3 = cv2.imread(str(V2_DIR / "shot3_v2_refined_1920x808.png"))

    cases = [
        ("shot1_pond_43f", 5706, 5748, 5718, kf_s1, None, True),
        ("shot2_jen_50f", 5776, 5825, 5808, kf_s2, (410, 130, 700, 400), False),
        ("shot3_creature_55f", 5985, 6039, 6030, kf_s3, None, False),
    ]

    report = {"device": str(device), "cloud_cost_usd": 0.0, "cases": {}}
    for tag, f0, f1, kf_f, kf_im, face_roi, use_s1_static in cases:
        print(f"\n=== A/B BENCHMARK: {tag} (f={f0}..{f1}, anchor f={kf_f}) ===", flush=True)
        f_list = list(range(f0, f1 + 1))
        raw_dict = read_wp_range_1920(cap_w, f0, f1)
        orig_1920 = [raw_dict[f] for f in f_list]
        clean_guides_1920 = load_cleaned_guides(f0, f1)

        static_mask_1920 = None
        if use_s1_static:
            m_npz = np.load(str(MASKS_DIR / f"masks_f{kf_f:04d}.npz"))
            st_960 = m_npz["static_rock_foliage"].astype(np.float32) / 255.0
            static_mask_1920 = np.clip(cv2.resize(st_960, (OUT_W, OUT_H)) * 0.85, 0.0, 0.85)

        # A. Propagation driven by RAW DEGRADED workprint guide
        raw_prop = propagate_v2_cuda_local(
            guide_1920=orig_1920,
            keyframes_1920={kf_f - f0: kf_im},
            device=device,
            pm_iters=6,
            static_lock_mask_1920=static_mask_1920,
            static_plate_1920=kf_im if use_s1_static else None,
        )
        # B. Propagation driven by NEW DEFECT-CORRECTED guide
        clean_prop = propagate_v2_cuda_local(
            guide_1920=clean_guides_1920,
            keyframes_1920={kf_f - f0: kf_im},
            device=device,
            pm_iters=6,
            static_lock_mask_1920=static_mask_1920,
            static_plate_1920=kf_im if use_s1_static else None,
        )

        qc_raw = compute_temporal_qc(orig_1920, raw_prop, raft, static_mask=static_mask_1920, face_roi=face_roi)
        qc_clean = compute_temporal_qc(clean_guides_1920, clean_prop, raft, static_mask=static_mask_1920, face_roi=face_roi)
        def_raw = avg_defect_metrics(raw_prop, orig_1920)
        def_clean = avg_defect_metrics(clean_prop, orig_1920)
        outs = save_ab_video_and_sheet(AB_DIR / tag, tag, f_list, fps, orig_1920, raw_prop, clean_prop)

        report["cases"][tag] = {
            "raw_guide_temporal_qc": qc_raw,
            "cleaned_guide_temporal_qc": qc_clean,
            "raw_guide_defect_qc": def_raw,
            "cleaned_guide_defect_qc": def_clean,
            "outputs": outs,
        }
        print(
            f"  RAW-GUIDE  | flicker={qc_raw['flow_warped_flicker_err_mean']} | mot_corr={qc_raw['motion_correlation_vs_workprint']} | Gy/Gx={def_raw['mean_gy_over_gx']} | FFT={def_raw['mean_fft_hstripe']} | sev={def_raw['mean_defect_severity']}",
            flush=True,
        )
        print(
            f"  CLEAN-GUIDE| flicker={qc_clean['flow_warped_flicker_err_mean']} | mot_corr={qc_clean['motion_correlation_vs_workprint']} | Gy/Gx={def_clean['mean_gy_over_gx']} | FFT={def_clean['mean_fft_hstripe']} | sev={def_clean['mean_defect_severity']}",
            flush=True,
        )

    cap_w.release()
    report["runtime_seconds"] = round(time.time() - t0, 1)
    rep_p = AB_DIR / "cleaned_vs_raw_guide_ab_report.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nA/B BENCHMARK COMPLETE in {report['runtime_seconds']}s! Saved: {rep_p}", flush=True)


if __name__ == "__main__":
    main()
