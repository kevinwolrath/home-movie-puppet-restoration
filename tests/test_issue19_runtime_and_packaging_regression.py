"""Non-frozen regression tests for Issue #19 RunPod runtime enforcement, output packaging/transfer
limits, official VACE gray conditioning, and prioritized Jen Shot 2 pilot readiness.

Preserves all frozen acceptance tests in `tests/test_issue19_scene02_reconstruction_acceptance.py`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT_BUNDLE_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_reconstruction/pilot_bundle"
JEN_JOB_SPEC = PILOT_BUNDLE_DIR / "runpod_issue19_jen_shot2_pilot_job.json"
JEN_BUNDLE_TAR = PILOT_BUNDLE_DIR / "jen_shot2_work_bundle.tar"
WORKER_PATH = ROOT / "src/puppet_restore/runpod_vace_pilot_worker.py"
PLAN_JSON = ROOT / "docs/infrastructure/issue19-runpod-pilot-plan.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_prioritized_jen_shot2_jobspec_enforces_runtime_resolution_and_identity() -> None:
    assert JEN_JOB_SPEC.exists(), f"Missing prioritized Jen Shot 2 JobSpec: {JEN_JOB_SPEC}"
    assert JEN_BUNDLE_TAR.exists(), f"Missing prioritized Jen Shot 2 bundle: {JEN_BUNDLE_TAR}"

    spec = json.loads(JEN_JOB_SPEC.read_text(encoding="utf-8"))
    assert spec["name"] == "dark-crystal-issue19-jen-shot2-pilot-a40"
    assert spec["resources"]["gpu_type"] == "NVIDIA A40"
    assert spec["resources"]["gpu_count"] == 1
    assert spec["resources"]["temp_volume_gb"] == 0
    assert spec["storage"]["persistent"] is False
    assert spec["limits"]["max_runtime_minutes"] == 15
    assert spec["limits"]["max_hourly_rate_usd"] == "0.75"
    assert spec["limits"]["max_output_mb"] == 128

    cmd = spec["command"]
    assert "--out-dir" in cmd and cmd[cmd.index("--out-dir") + 1] == "../outputs"
    assert "--control-mode" in cmd and cmd[cmd.index("--control-mode") + 1] == "gray"
    assert "--width" in cmd and int(cmd[cmd.index("--width") + 1]) == 960
    assert "--height" in cmd and int(cmd[cmd.index("--height") + 1]) == 416
    assert "--max-runtime-seconds" in cmd and int(cmd[cmd.index("--max-runtime-seconds") + 1]) <= 900

    # Verify input SHA-256 matches on-disk worker & bundle
    inputs_by_name = {i["path"]: i for i in spec["inputs"]}
    assert inputs_by_name["runpod_vace_pilot_worker.py"]["sha256"] == _sha256(WORKER_PATH)
    assert inputs_by_name["jen_shot2_work_bundle.tar"]["sha256"] == _sha256(JEN_BUNDLE_TAR)

    # Verify bundle contains ONLY Shot 2 Jen emerging + verified non-contaminated Master Jen refs
    with tarfile.open(JEN_BUNDLE_TAR, "r") as tf:
        names = tf.getnames()
        mf = json.loads(tf.extractfile("pilot_manifest.json").read().decode("utf-8"))
    assert list(mf["excerpts"].keys()) == ["excerpt_b_shot2_jen_emerging"]
    refs = mf["excerpts"]["excerpt_b_shot2_jen_emerging"]["reference_images"]
    assert any("jen" in r.lower() for r in refs)
    assert all("urru" not in r.lower() and "mystic" not in r.lower() for r in refs)
    assert len([n for n in names if n.startswith("excerpts/excerpt_b_shot2_jen_emerging/workprint_frames/f_")]) == 72


def test_local_output_packaging_and_transfer_limit_regression(tmp_path: Path) -> None:
    """Prove worker packages outputs strictly into --out-dir well inside controller's 128 MB transfer cap."""
    out_dir = tmp_path / "outputs"
    work_dir = tmp_path / "work"
    out_dir.mkdir()
    work_dir.mkdir()

    env = dict(os.environ)
    env["CGC_WORK"] = str(work_dir)
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKER_PATH),
            "--bundle",
            str(JEN_BUNDLE_TAR),
            "--out-dir",
            str(out_dir),
            "--model-id",
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            "--control-mode",
            "gray",
            "--width",
            "960",
            "--height",
            "416",
            "--local-packaging-selftest",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Selftest failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"

    tar_p = out_dir / "reconstructed_pilot.tar"
    rep_p = out_dir / "gpu_execution_report.json"
    assert tar_p.exists() and rep_p.exists()
    # Only the 2 declared output artifacts should reside in /job/outputs (no temp extraction clutter!)
    assert sorted(p.name for p in out_dir.iterdir()) == ["gpu_execution_report.json", "reconstructed_pilot.tar"]

    total_bytes = tar_p.stat().st_size + rep_p.stat().st_size
    spec = json.loads(JEN_JOB_SPEC.read_text(encoding="utf-8"))
    limit_bytes = spec["limits"]["max_output_mb"] * 1_000_000
    # Must fit comfortably under transfer limit (< 25% of 128 MB for single-shot Jen!)
    assert total_bytes < limit_bytes * 0.25, f"Output {total_bytes / 1e6:.2f} MB too close to {limit_bytes / 1e6:.0f} MB cap"

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["control_mode"] == "gray"
    assert rep["reconstructed_pilot_tar_bytes"] == tar_p.stat().st_size
    with tarfile.open(tar_p, "r") as tf:
        members = tf.getnames()
    rec_frames = [m for m in members if "vace_1_3b_primary/f_" in m]
    ctrl_frames = [m for m in members if "stage2_control_guide/f_" in m]
    assert len(rec_frames) == 72 and len(ctrl_frames) == 72


def test_worker_stdlib_only_startup_ordering() -> None:
    """Confirm worker parses CLI args with zero third-party packages imported at top level."""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", str(WORKER_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--control-mode" in proc.stdout
    assert "--max-runtime-seconds" in proc.stdout
