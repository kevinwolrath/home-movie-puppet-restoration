"""Frozen acceptance tests for the Dark Crystal 5-second Cloud A40 Restoration Experiment (REQ-01..REQ-10).

Do not weaken assertions to manufacture passing results. All tests run completely offline
without provisioning cloud GPUs or incurring billable charges.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs" / "cloud-a40-5s-frozen-acceptance.json"
CGC_ROOT = Path(r"C:\dev-env\cloud-gpu-controller")
CGC_PYTHON = CGC_ROOT / ".venv" / "Scripts" / "python.exe"


def _make_synthetic_video(
    path: Path,
    frames_bgr: list[np.ndarray],
    *,
    fps: int = 24,
    with_audio: bool = True,
    lossless: bool = False,
) -> Path:
    h, w = frames_bgr[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = path.with_suffix(".tmp_v.mkv" if lossless else ".tmp_v.mp4")
    vcodec = ["-c:v", "ffv1", "-level", "3"] if lossless else ["-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p"]
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        *vcodec, str(tmp_v),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_bgr:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    assert proc.wait() == 0, err.decode("utf-8", errors="replace")
    if not with_audio:
        tmp_v.replace(path)
        return path
    dur = len(frames_bgr) / float(fps)
    mux = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(tmp_v),
        "-f", "lavfi", "-t", f"{dur:.6f}", "-i", "sine=frequency=440:sample_rate=48000",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest", str(path),
    ]
    res = subprocess.run(mux, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    tmp_v.unlink(missing_ok=True)
    return path


def _synthetic_frames(count: int, w: int = 160, h: int = 80) -> list[np.ndarray]:
    rng = np.random.default_rng(2026)
    base = rng.integers(30, 120, size=(h, w, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for i in range(count):
        f = base.copy()
        cx = 20 + (i * 2) % (w - 40)
        cv2.circle(f, (cx, h // 2), 14, (40 + (i * 5) % 160, 180, 210), -1)
        cv2.rectangle(f, (4, 4), (30, 24), (200, 80, 60), -1)
        frames.append(f)
    return frames


def test_frozen_acceptance_contract_exists_and_is_complete() -> None:
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert set(data["requirements"]) == {f"REQ-{i:02d}" for i in range(1, 11)}
    tl = data["verified_timeline"]
    assert tl["fps"] == 24
    assert tl["resolution"] == [1920, 808]
    assert tl["experiment_5s_interval_frames"] == [240, 359]
    assert tl["experiment_5s_active_restore_frames"] == [260, 359]
    assert tl["transition_preview_frames"] == [120, 359]
    assert tl["master_shot01_frames"][1] < tl["workprint_shot03_frames"][0]
    th = data["frozen_quality_thresholds"]
    assert th["laplacian_var_f300_359_min"] > data["empirical_baselines_f275_359"]["smoke06_f275_359"]["laplacian_var_f300_359"]
    assert th["gray_p50_f300_359_range"][0] > data["empirical_baselines_f275_359"]["ebsynth_f275_359"]["gray_p50_f300_359"]


# ================================================================ REQ-01 & REQ-02
def test_req01_req02_master_frames_pixel_identical_and_scope_isolated(tmp_path: Path) -> None:
    from puppet_restore.cloud_a40_restoration import (
        assemble_transition_and_comparisons,
        verify_master_preservation_lossless,
    )

    # Mini timeline: 0..19 master, 20..24 editorial black, 25..44 workprint (restored)
    total = 45
    w, h = 160, 80
    master_seq = _synthetic_frames(total, w=w, h=h)
    for i in range(20, 25):
        master_seq[i] = np.zeros((h, w, 3), dtype=np.uint8)
    workprint_seq = [f.copy() for f in master_seq]
    # Simulate restored workprint frames ONLY on [25..44]
    restored_active = {
        i: np.clip(workprint_seq[i].astype(np.int16) + 18, 0, 255).astype(np.uint8)
        for i in range(25, 45)
    }

    audio_src = _make_synthetic_video(tmp_path / "audio_src.mp4", workprint_seq, fps=24, with_audio=True)
    outputs = assemble_transition_and_comparisons(
        master_reference_frames={i: master_seq[i] for i in range(0, 25)},
        original_interval_frames={i: workprint_seq[i] for i in range(20, 45)},
        smoke06_interval_frames={i: workprint_seq[i] for i in range(20, 45)},
        ebsynth_interval_frames={i: workprint_seq[i] for i in range(20, 45)},
        restored_active_frames=restored_active,
        experiment_range=(20, 44),
        active_restore_range=(25, 44),
        transition_range=(10, 44),
        audio_source_video=audio_src,
        output_dir=tmp_path / "out",
        fps=24,
        comparison_frame_indices=[28, 35, 44],
        panel_size=(160, 80),
    )

    # REQ-01: lossless transition video must preserve every master/black frame [10..24] pixel-identically
    check = verify_master_preservation_lossless(
        lossless_transition_path=Path(outputs["transition_preview_lossless"]),
        expected_preserved_frames={i - 10: master_seq[i] for i in range(10, 25)},
        expected_modified_indices=list(range(15, 35)),
    )
    assert check["master_pixel_identical"] is True
    assert check["max_master_abs_diff"] == 0
    assert check["modified_count_in_scope"] == 20
    assert check["outside_scope_modified"] == 0


# ================================================================ REQ-03, REQ-04, REQ-07
def test_req03_req04_req07_frame_audio_and_synchronised_4panel_integrity(tmp_path: Path) -> None:
    from puppet_restore.cloud_a40_restoration import (
        assemble_transition_and_comparisons,
        verify_deliverable_timing_and_audio,
    )

    total = 60
    w, h = 160, 80
    frames = _synthetic_frames(total, w=w, h=h)
    for i in range(20, 25):
        frames[i] = np.zeros((h, w, 3), dtype=np.uint8)
    restored_active = {
        i: np.clip(frames[i].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        for i in range(25, 49)
    }
    audio_src = _make_synthetic_video(tmp_path / "source.mp4", frames, fps=24, with_audio=True)

    outputs = assemble_transition_and_comparisons(
        master_reference_frames={i: frames[i] for i in range(0, 25)},
        original_interval_frames={i: frames[i] for i in range(20, 49)},
        smoke06_interval_frames={i: frames[i] for i in range(20, 49)},
        ebsynth_interval_frames={i: frames[i] for i in range(20, 49)},
        restored_active_frames=restored_active,
        experiment_range=(20, 48),
        active_restore_range=(25, 48),
        transition_range=(10, 48),
        audio_source_video=audio_src,
        output_dir=tmp_path / "out",
        fps=24,
        comparison_frame_indices=[30, 40],
        panel_size=(160, 80),
    )

    # All four 5s-equivalent clips must have exact same frame count (29), fps (24), size, and audio timing
    for key in ("restored_clip", "original_clip", "smoke06_clip", "ebsynth_clip"):
        info = verify_deliverable_timing_and_audio(
            Path(outputs[key]), expected_frames=29, expected_fps=24, expected_size=(w, h), require_audio=True
        )
        assert info["ok"] is True, (key, info)

    # Synchronised 4-panel (2x2 grid) video has exact same frame count, fps, and audio
    p4 = verify_deliverable_timing_and_audio(
        Path(outputs["comparison_4panel"]),
        expected_frames=29, expected_fps=24, expected_size=(w * 2, (h + 24) * 2), require_audio=True,
    )
    assert p4["ok"] is True, p4

    # Transition preview has exact transition length (39 frames) and synced audio
    tr = verify_deliverable_timing_and_audio(
        Path(outputs["transition_preview_mp4"]),
        expected_frames=39, expected_fps=24, expected_size=(w, h), require_audio=True,
    )
    assert tr["ok"] is True, tr

    # Full-quality individual comparison frames exist
    assert len(outputs["comparison_frames"]) == 2
    for fp in outputs["comparison_frames"]:
        assert Path(fp).is_file()


# ================================================================ REQ-05 & REQ-06
def test_req05_req06_evaluates_source_fidelity_baselines_and_transition_temporal_metrics() -> None:
    from puppet_restore.cloud_a40_restoration import evaluate_experiment_quality

    frames = _synthetic_frames(24, w=320, h=136)
    # Candidate close to original (high fidelity), smoke06 degraded, ebsynth darkened
    cand = [f.copy() for f in frames]
    smoke06 = [cv2.GaussianBlur(f, (7, 7), 2.0) for f in frames]
    ebsynth = [np.clip(f.astype(np.float32) * 0.5, 0, 255).astype(np.uint8) for f in frames]
    transition = [np.zeros((136, 320, 3), dtype=np.uint8) for _ in range(6)] + cand

    report = evaluate_experiment_quality(
        orig_frames=frames,
        cand_frames=cand,
        smoke06_frames=smoke06,
        ebsynth_frames=ebsynth,
        transition_frames=transition,
        keyframe_indices=[6, 16],
        start_frame_index=0,
        master_reference_stats={"lab_L_mean": 38.09, "hsv_S_mean": 178.48, "gray_p50": 24.0, "laplacian_var": 137.8},
    )
    assert "candidate_vs_original_qc" in report
    assert "smoke06_vs_original_qc" in report
    assert "ebsynth_vs_original_qc" in report
    assert "photometric_comparison" in report
    assert "transition_temporal_consistency" in report
    assert report["candidate_vs_original_qc"]["headline"]["fg_mean_edge_f1"] >= 0.95
    assert report["transition_temporal_consistency"]["frame_count"] == len(transition)


# ================================================================ REQ-08
def test_req08_gpu_worker_refuses_cpu_fallback_when_cuda_required_and_validates_telemetry(tmp_path: Path) -> None:
    from puppet_restore.cloud_a40_restoration import validate_gpu_execution_report

    # 1. Worker must refuse to run with --require-cuda when CUDA is forced unavailable
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["CGC_FORCE_NO_CUDA"] = "1"
    res = subprocess.run(
        [
            sys.executable, "-m", "puppet_restore.cloud_a40_worker",
            "--bundle", str(tmp_path / "missing.tar"),
            "--output-dir", str(tmp_path / "out"),
            "--require-cuda",
        ],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert res.returncode != 0
    assert "cuda" in (res.stdout + res.stderr).lower()

    # 2. Telemetry validator rejects CPU reports and accepts genuine CUDA reports
    bad_cpu = {
        "backend": "cpu", "device_name": "CPU", "cuda_version": None, "model_id": "raft_large",
        "peak_vram_allocated_mb": 0.0, "peak_vram_reserved_mb": 0.0, "runtime_seconds": 1.2,
        "frames_processed": 100, "output_resolution": [1920, 808],
    }
    assert validate_gpu_execution_report(bad_cpu) != []

    good_gpu = {
        "backend": "cuda", "device_name": "NVIDIA A40", "cuda_version": "12.4",
        "torch_version": "2.5.1+cu124", "model_id": "torchvision:raft_large:Raft_Large_Weights.DEFAULT+cuda_patchmatch_1920x808",
        "peak_vram_allocated_mb": 8420.5, "peak_vram_reserved_mb": 10240.0, "runtime_seconds": 142.3,
        "frames_processed": 100, "output_resolution": [1920, 808],
    }
    assert validate_gpu_execution_report(good_gpu) == []


# ================================================================ REQ-09 & REQ-10 (Real Simulated Cloud Controller Integration)
def test_req09_req10_simulated_cloud_controller_integration_budget_failure_and_cleanup(tmp_path: Path) -> None:
    if not CGC_PYTHON.is_file():
        pytest.skip(f"cloud-gpu-controller venv not present at {CGC_PYTHON}")

    from puppet_restore.cloud_gpu_driver import (
        BudgetLimitExceededError,
        CloudJobDriver,
        build_a40_restoration_job_spec,
        start_simulated_controller,
    )

    # Create a tiny deterministic bundle file (mimics staged workprint/keyframe bundle)
    bundle = tmp_path / "inputs" / "work_bundle.tar"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    sample_png = tmp_path / "sample.png"
    cv2.imwrite(str(sample_png), _synthetic_frames(1, 64, 32)[0])
    with tarfile.open(bundle, "w") as tf:
        tf.add(sample_png, arcname="frame_0260.png")

    worker_script = ROOT / "src" / "puppet_restore" / "cloud_a40_worker.py"
    assert worker_script.is_file()

    # Start the REAL cloud-gpu-controller against its offline simulator (zero spend, zero network)
    with start_simulated_controller(
        cgc_root=CGC_ROOT,
        cgc_python=CGC_PYTHON,
        work_dir=tmp_path / "cgc-sim",
        project="dark-crystal",
        budget_usd="1.00",
        max_hourly_rate_usd="0.75",
    ) as sim:
        driver = CloudJobDriver(server_url=sim.url, token=sim.agent_token)

        # REQ-09: Reject BEFORE provisioning if estimated cost exceeds approved budget ceiling
        expensive_spec = build_a40_restoration_job_spec(
            job_name="dc-over-budget-test",
            project="dark-crystal",
            gpu_type="NVIDIA RTX A4000",  # simulator's standard GPU
            max_hourly_rate_usd="0.75",
            max_total_usd="1.00",
            max_runtime_minutes=15,
            bundle_path=bundle,
            worker_path=worker_script,
            command=["python3", "../inputs/cloud_a40_worker.py", "--bundle", "../inputs/work_bundle.tar", "--output-dir", "."],
        )
        with pytest.raises(BudgetLimitExceededError):
            driver.submit_and_run(
                spec=expensive_spec,
                input_files={"work_bundle.tar": bundle, "cloud_a40_worker.py": worker_script},
                output_dir=tmp_path / "should_not_exist",
                approved_budget_usd="0.01",  # deliberately tighter than estimate!
                idempotency_key="dc-over-budget",
            )
        assert sim.active_resources() == []

        # REQ-10 (success path): Submit representative job, upload inputs, monitor, retrieve artifacts, confirm cleanup
        ok_spec = build_a40_restoration_job_spec(
            job_name="dc-sim-restoration-test",
            project="dark-crystal",
            gpu_type="NVIDIA RTX A4000",
            max_hourly_rate_usd="0.75",
            max_total_usd="1.00",
            max_runtime_minutes=10,
            bundle_path=bundle,
            worker_path=worker_script,
            command=["python3", "../inputs/cloud_a40_worker.py", "--bundle", "../inputs/work_bundle.tar", "--output-dir", "."],
            env={"SIM_WORKLOAD_SECONDS": "2"},
        )
        run_res = driver.submit_and_run(
            spec=ok_spec,
            input_files={"work_bundle.tar": bundle, "cloud_a40_worker.py": worker_script},
            output_dir=tmp_path / "sim_outputs",
            approved_budget_usd="1.00",
            idempotency_key="dc-sim-ok-1",
            poll_interval_seconds=0.3,
            timeout_seconds=90.0,
        )
        assert run_res["state"] == "RECONCILED"
        assert run_res["outcome"] == "succeeded"
        assert len(run_res["fetched_files"]) >= 1
        assert sim.active_resources() == []

        # Failure handling path: failed simulated workload still confirms termination & zero residual resources
        fail_spec = build_a40_restoration_job_spec(
            job_name="dc-sim-failure-test",
            project="dark-crystal",
            gpu_type="NVIDIA RTX A4000",
            max_hourly_rate_usd="0.75",
            max_total_usd="1.00",
            max_runtime_minutes=10,
            bundle_path=bundle,
            worker_path=worker_script,
            command=["python3", "../inputs/cloud_a40_worker.py"],
            env={"SIM_WORKLOAD_SECONDS": "2", "SIM_EXIT_CODE": "2"},
        )
        fail_res = driver.submit_and_run(
            spec=fail_spec,
            input_files={"work_bundle.tar": bundle, "cloud_a40_worker.py": worker_script},
            output_dir=tmp_path / "sim_fail_outputs",
            approved_budget_usd="1.00",
            idempotency_key="dc-sim-fail-1",
            poll_interval_seconds=0.3,
            timeout_seconds=90.0,
        )
        assert fail_res["state"] == "RECONCILED"
        assert fail_res["outcome"] == "failed"
        assert fail_res["exit_code"] == 2
        assert sim.active_resources() == []


def test_ready_to_execute_a40_job_package_is_valid_and_safe() -> None:
    job_path = ROOT / "projects" / "puppet-theatre" / "manifests" / "cloud-a40-5s-job.json"
    # Note: versioned template lives under docs/infrastructure/ so Git tracks it without media!
    template_path = ROOT / "docs" / "infrastructure" / "cloud-a40-5s-job-template.json"
    assert template_path.is_file()
    spec = json.loads(template_path.read_text(encoding="utf-8"))
    assert spec["resources"]["gpu_type"] == "NVIDIA A40"
    assert spec["resources"]["gpu_count"] == 1
    assert spec["resources"]["temp_volume_gb"] == 0
    assert spec["storage"]["persistent"] is False
    assert spec["model_cache"]["persistent"] is False
    assert float(spec["limits"]["max_hourly_rate_usd"]) <= 0.75
    assert float(spec["limits"]["max_total_usd"]) <= 1.00
    assert spec["limits"]["max_runtime_minutes"] <= 15
    assert "@sha256:" in spec["image"]
    assert "--require-cuda" in spec["command"]
    assert not job_path.exists() or json.loads(job_path.read_text(encoding="utf-8"))["resources"]["gpu_type"] == "NVIDIA A40"
