#!/usr/bin/env python
"""Prepare and assemble the 5-second Dark Crystal Cloud A40 Restoration Experiment (00:10-00:15, f=240..359).

Modes:
  --mode prepare  (CPU-only, non-billable): packs the ECC-aligned 1920x808 work_bundle.tar
                  (f=260..360 workprint guides + approved kf_296/336/360), writes the exact
                  ready-to-execute cloud-a40-5s-job.json with real SHA-256 digests, and
                  validates it against cloud-gpu-controller without spending a cent.
  --mode assemble (CPU-only, post-run): unpacks retrieved restored_frames.tar + validates
                  gpu_execution_report.json (REQ-08), preserves master/black frames
                  pixel-identically (REQ-01/02), builds all 8 required comparison/transition
                  deliverables (REQ-03/04/07), and computes full QC metrics (REQ-05/06).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from puppet_restore.cloud_a40_restoration import (
    assemble_transition_and_comparisons,
    evaluate_experiment_quality,
    prepare_5s_work_bundle,
    validate_gpu_execution_report,
    verify_deliverable_timing_and_audio,
    verify_master_preservation_lossless,
)
from puppet_restore.cloud_gpu_driver import build_a40_restoration_job_spec
from puppet_restore.hybrid_reconstruct_30s import detect_fixed_widescreen_crop_box
from scripts.run_shot03_and_30s_ebsynth import SHOT03_BG_ROIS, SHOT03_FG_ROIS, _fit_shot03_fullbleed_ecc, _warp_to_fullbleed

DEFAULT_OUT = ROOT / "projects" / "puppet-theatre" / "outputs" / "cloud-a40-5s-experiment"
CGC_ROOT = Path(r"C:\dev-env\cloud-gpu-controller")
CGC_PYTHON = CGC_ROOT / ".venv" / "Scripts" / "python.exe"


def _read_video_range(path: Path, start: int, end_inclusive: int) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out: dict[int, np.ndarray] = {}
    try:
        for fi in range(start, end_inclusive + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Video {path} ended unexpectedly at frame {fi}")
            out[fi] = frame
    finally:
        cap.release()
    return out


def _prepare(output_dir: Path) -> dict[str, Any]:
    orig_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"
    exp02_orig360 = next(
        (ROOT / "projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency").rglob("original_001208_f0360.png")
    )
    kf_paths = {
        296: ROOT / "projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/keyframes/s03_f0296_aligned_238.png",
        336: ROOT / "projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency/cloud_exp_02_001207_nano_banana_cropped_238.png",
        360: ROOT / "projects/puppet-theatre/outputs/cloud-exp-01-funeral-google/cloud_exp_01_nano_banana_cropped_238.png",
    }

    inputs_dir = output_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = inputs_dir / "work_bundle.tar"
    worker_src = ROOT / "src" / "puppet_restore" / "cloud_a40_worker.py"
    worker_staged = inputs_dir / "cloud_a40_worker.py"
    shutil.copy2(worker_src, worker_staged)

    cached_raft = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    bundle_info = prepare_5s_work_bundle(
        workprint_30s=orig_30s,
        exp02_orig360_ref=exp02_orig360,
        keyframe_paths=kf_paths,
        bundle_output_path=bundle_path,
        active_range=(260, 359),
        right_anchor_frame=360,
        fade_end_frame=300,
        raft_weights_path=cached_raft if cached_raft.is_file() else None,
    )

    job_spec = build_a40_restoration_job_spec(
        job_name="dark-crystal-a40-5s-0010-0015",
        project="examples",
        gpu_type="NVIDIA A40",
        max_hourly_rate_usd="0.75",
        max_total_usd="1.00",
        max_runtime_minutes=15,
        bundle_path=bundle_path,
        worker_path=worker_staged,
        command=[
            "python3",
            "../inputs/cloud_a40_worker.py",
            "--bundle",
            "../inputs/work_bundle.tar",
            "--output-dir",
            "../outputs",
            "--require-cuda",
        ],
        container_disk_gb=25,
        max_output_mb=256,
        startup_timeout_minutes=10,
        env={"TORCH_HOME": "/job/work/torch_cache"},
    )
    job_path = output_dir / "cloud-a40-5s-job.json"
    job_path.write_text(json.dumps(job_spec, indent=2) + "\n", encoding="utf-8")

    cgc_validation = None
    cgc_estimate = None
    if CGC_PYTHON.is_file():
        v = subprocess.run(
            [str(CGC_PYTHON), "-m", "cloud_gpu_controller", "validate", str(job_path)],
            cwd=CGC_ROOT, capture_output=True, text=True, check=False,
        )
        cgc_validation = {"exit_code": v.returncode, "output": (v.stdout + v.stderr).strip()}
        est_code = (
            "import json\nfrom pathlib import Path\n"
            "from cloud_gpu_controller.estimate import estimate_job\n"
            "from cloud_gpu_controller.money import format_usd\n"
            "from cloud_gpu_controller.policy import Policy\n"
            "from cloud_gpu_controller.pricing import PriceBook\n"
            "from cloud_gpu_controller.providers.base import GpuOffer, StorageRates\n"
            "from cloud_gpu_controller.schema import load_job_spec\n"
            f"spec = load_job_spec(Path(r'{job_path}').read_text(encoding='utf-8'))\n"
            "pol = Policy.model_validate_json(Path('examples/live-benchmark/policy.json').read_text(encoding='utf-8'))\n"
            "now = 1_900_000_000\n"
            "out = {}\n"
            "for lbl, rate in [('a40_0.59', 590_000), ('cap_0.75', 750_000)]:\n"
            "    e = estimate_job(spec, pol, PriceBook([GpuOffer('NVIDIA A40', 1, rate, now, 'live')], StorageRates(137, 96, now, 'admin')), now)\n"
            "    out[lbl] = {'total_usd': format_usd(e.total_micros), 'lines_usd': {k: format_usd(v) for k, v in e.lines().items()}, 'billable_seconds': e.billable_seconds, 'window_seconds': e.window_seconds, 'phases': e.phases()}\n"
            "print(json.dumps(out))\n"
        )
        e_res = subprocess.run([str(CGC_PYTHON), "-c", est_code], cwd=CGC_ROOT, capture_output=True, text=True, check=False)
        if e_res.returncode == 0:
            cgc_estimate = json.loads(e_res.stdout)

    summary = {
        "mode": "prepare",
        "bundle": bundle_info,
        "job_spec_path": str(job_path),
        "cgc_validate": cgc_validation,
        "cgc_worst_case_estimate": cgc_estimate,
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _assemble(output_dir: Path, retrieved_dir: Path, actual_cost_usd: str | None) -> dict[str, Any]:
    gpu_report = json.loads((retrieved_dir / "gpu_execution_report.json").read_text(encoding="utf-8"))
    gpu_problems = validate_gpu_execution_report(gpu_report)
    if gpu_problems:
        raise RuntimeError(f"REQ-08 GPU execution report invalid: {gpu_problems}")

    restored_active: dict[int, np.ndarray] = {}
    with tarfile.open(retrieved_dir / "restored_frames.tar", "r") as tf:
        for member in tf.getmembers():
            if not member.name.startswith("frame_") or not member.name.endswith(".png"):
                continue
            fi = int(member.name[len("frame_") : -len(".png")])
            f = tf.extractfile(member)
            assert f is not None
            arr = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed decoding {member.name}")
            restored_active[fi] = img

    orig_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"
    s06_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/reconstructed-30s.mp4"
    eb_30s = ROOT / "projects/puppet-theatre/outputs/cloud-exp-06-autonomous-30s/funeral_reconstructed_30s_ebsynth_1920x808.mp4"
    exp02_orig360 = next(
        (ROOT / "projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency").rglob("original_001208_f0360.png")
    )
    cal = json.loads(
        (ROOT / "projects/puppet-theatre/outputs/qc-calibration-and-reviews/qc_calibration_and_shot04_round1.json").read_text(
            encoding="utf-8"
        )
    )["calibration"]

    orig_raw = _read_video_range(orig_30s, 0, 365)
    y0, y1 = detect_fixed_widescreen_crop_box([orig_raw[i] for i in range(365)])
    wp_all = {i: cv2.resize(orig_raw[i][y0:y1, :], (1920, 808), interpolation=cv2.INTER_LANCZOS4) for i in orig_raw}
    m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)

    # Master reference frames f=120..259 come verbatim from the exact 1080p master Shot 01 / Shot 02 black
    master_ref = _read_video_range(eb_30s, 120, 259)
    s06_interval = _read_video_range(s06_30s, 240, 359)
    eb_interval = _read_video_range(eb_30s, 240, 359)
    orig_interval = {
        fi: (master_ref[fi].copy() if fi < 260 else _warp_to_fullbleed(wp_all[fi], m_full))
        for fi in range(240, 360)
    }

    deliv_dir = output_dir / "deliverables"
    outputs = assemble_transition_and_comparisons(
        master_reference_frames=master_ref,
        original_interval_frames=orig_interval,
        smoke06_interval_frames=s06_interval,
        ebsynth_interval_frames=eb_interval,
        restored_active_frames=restored_active,
        experiment_range=(240, 359),
        active_restore_range=(260, 359),
        transition_range=(120, 359),
        audio_source_video=orig_30s,
        output_dir=deliv_dir,
        fps=24,
        comparison_frame_indices=[288, 312, 336, 359],
        panel_size=(960, 404),
    )

    master_check = verify_master_preservation_lossless(
        lossless_transition_path=Path(outputs["transition_preview_lossless"]),
        expected_preserved_frames={fi - 120: master_ref[fi] for fi in range(120, 260)},
        expected_modified_indices=list(range(140, 240)),
    )
    timing_checks = {
        k: verify_deliverable_timing_and_audio(
            Path(outputs[k]), expected_frames=120, expected_fps=24, expected_size=(1920, 808), require_audio=True
        )
        for k in ("restored_clip", "original_clip", "smoke06_clip", "ebsynth_clip")
    }
    timing_checks["comparison_4panel"] = verify_deliverable_timing_and_audio(
        Path(outputs["comparison_4panel"]),
        expected_frames=120, expected_fps=24, expected_size=(1920, 856), require_audio=True,
    )
    timing_checks["transition_preview_mp4"] = verify_deliverable_timing_and_audio(
        Path(outputs["transition_preview_mp4"]),
        expected_frames=240, expected_fps=24, expected_size=(1920, 808), require_audio=True,
    )

    transition_list = [master_ref[fi] for fi in range(120, 260)] + [restored_active[fi] for fi in range(260, 360)]
    quality = evaluate_experiment_quality(
        orig_frames=[orig_interval[fi] for fi in range(275, 360)],
        cand_frames=[restored_active[fi] for fi in range(275, 360)],
        smoke06_frames=[s06_interval[fi] for fi in range(275, 360)],
        ebsynth_frames=[eb_interval[fi] for fi in range(275, 360)],
        transition_frames=transition_list,
        keyframe_indices=[296, 336],
        start_frame_index=275,
        master_reference_stats={"lab_L_mean": 38.09, "hsv_S_mean": 178.48, "gray_p50": 24.0, "laplacian_var": 137.8},
        calibration=cal,
        foreground_rois=SHOT03_FG_ROIS,
        background_rois=SHOT03_BG_ROIS,
    )

    full_report = {
        "deliverables": outputs,
        "req01_master_preservation": master_check,
        "req03_req04_req07_timing_and_audio": timing_checks,
        "req05_req06_quality": quality,
        "req08_gpu_execution": gpu_report,
        "actual_cost_usd": actual_cost_usd,
    }
    report_path = deliv_dir / "experiment_quality_report.json"
    report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    return full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or assemble the 5s Dark Crystal Cloud A40 restoration experiment.")
    parser.add_argument("--mode", choices=["prepare", "assemble"], required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--retrieved-dir", type=Path, default=None, help="Directory holding retrieved restored_frames.tar & report.")
    parser.add_argument("--actual-cost-usd", type=str, default=None)
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        res = _prepare(args.output_dir)
    else:
        if args.retrieved_dir is None:
            raise SystemExit("--retrieved-dir is required for --mode assemble")
        res = _assemble(args.output_dir, args.retrieved_dir, args.actual_cost_usd)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
