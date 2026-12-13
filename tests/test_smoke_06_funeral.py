"""Frozen acceptance tests for GitHub Issue #9 (Smoke 06, REQ-01 through REQ-07).

Uses purely synthetic, title-agnostic media fixtures in temporary directories.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tests.fixtures import generate_synthetic_video


def _make_synthetic_shot_video(
    output_path: Path,
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: int = 24,
    color_bgr: tuple[int, int, int] = (70, 95, 160),
) -> Path:
    """Write a synthetic moving BGR video clip of exact frame count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(num_frames):
        frame = np.full((height, width, 3), color_bgr, dtype=np.uint8)
        cx = int(width * 0.25 + (i / max(1, num_frames)) * width * 0.5)
        cv2.circle(frame, (cx, height // 2), max(10, height // 5), (210, 175, 90), -1)
        cv2.rectangle(frame, (20, height - 40), (width - 20, height - 10), (40, 40, 180), -1)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return output_path


def test_req01_04_05_source_resolution_character_manifest_and_wan22_control_workflow(
    tmp_path: Path,
) -> None:
    """REQ-01, REQ-04, REQ-05: resolve Director's Cut, build character ref manifest, valid Wan2.2 Fun Control schema."""
    from puppet_restore.funeral_rebuild import (
        build_smoke06_source_resolution,
        build_wan22_fun_control_workflow,
    )
    from puppet_restore.media import compute_sha256
    from puppet_restore.scene_rebuild import MasterAssetSpec, build_reference_manifest

    dc = generate_synthetic_video(tmp_path / "original-workprint.mp4", duration_seconds=34.0, width=320, height=180, fps="24/1")
    ms = generate_synthetic_video(tmp_path / "good-quality-master.mp4", duration_seconds=34.0, width=480, height=202, fps="24/1")
    bgm = generate_synthetic_video(tmp_path / "bgm_workprint.mp4", duration_seconds=4.0, width=320, height=180, fps="24/1")

    dc_sha = compute_sha256(dc)
    ms_sha = compute_sha256(ms)
    bgm_sha = compute_sha256(bgm)

    resolved = build_smoke06_source_resolution(
        project_id="synthetic-s06",
        directors_cut_path=dc,
        master_path=ms,
        start_seconds=2.0,
        duration_seconds=30.0,
        nominal_label="00:11:53-00:12:23",
        bgm_workprint_path=bgm,
        out_path=tmp_path / "manifests" / "smoke-06-source.json",
    )

    # REQ-01: Director's Cut is authoritative; BGM is never silently substituted.
    assert resolved["authoritative_editorial_source"] == "directors_cut"
    assert resolved["bgm_workprint_substituted"] is False
    assert resolved["interval"]["duration_seconds"] == 30.0
    assert resolved["interval"]["expected_frames"] == 720
    assert resolved["sources"]["directors_cut"]["sha256"] == dc_sha
    assert compute_sha256(dc) == dc_sha
    assert compute_sha256(ms) == ms_sha
    assert compute_sha256(bgm) == bgm_sha

    # REQ-04: multi-character/prop/chamber asset extraction with masks & hashes.
    ref_manifest = build_reference_manifest(
        master_path=ms,
        output_dir=tmp_path / "char_assets",
        asset_specs=[
            MasterAssetSpec("char_01", "character_puppet", 3.0, "Character 1 portrait", segment_foreground=True),
            MasterAssetSpec("char_02", "character_puppet", 6.0, "Character 2 portrait", segment_foreground=True),
            MasterAssetSpec("prop_bier", "prop_bier", 9.0, "Funeral bier prop", segment_foreground=True),
            MasterAssetSpec("chamber_wide", "environment_chamber", 12.0, "Wide chamber set", segment_foreground=False),
        ],
        manifest_out_path=tmp_path / "manifests" / "smoke-06-refs.json",
    )
    assert len(ref_manifest["assets"]) == 4
    assert Path(ref_manifest["contact_sheet_path"]).exists()

    # REQ-05: Wan2.2-Fun-Control-5B temporal control-video workflow schema validation.
    wf = build_wan22_fun_control_workflow(
        unet_name="wan2.2_fun_control_5B_bf16.safetensors",
        clip_name="umt5-xxl-encoder-Q5_K_M.gguf",
        vae_name="wan2.2_vae.safetensors",
        ref_image_name="shot_03_keyframe.png",
        control_video_frames_prefix="ctrl_shot_03",
        control_video_path="ctrl_shot_03.mp4",
        positive_prompt="Practical 1980s puppet funeral procession carrying ornate bier past torch flame",
        negative_prompt="blurry, cgi, morphing, flicker",
        width=896,
        height=512,
        length_frames=81,
        steps=20,
        cfg=5.0,
        seed=901,
        filename_prefix="smoke06_shot03",
    )
    class_types = {n["class_type"] for n in wf.values()}
    assert "UNETLoader" in class_types
    assert "CLIPLoaderGGUF" in class_types
    assert "VAELoader" in class_types
    assert "Wan22FunControlToVideo" in class_types
    assert "LoadVideo" in class_types
    assert "KSampler" in class_types
    assert "VAEDecodeTiled" in class_types
    assert "SaveImage" in class_types


def test_req02_03_05_06_07_end_to_end_30s_pipeline_checkpoint_resume_and_fault_isolation(
    tmp_path: Path,
) -> None:
    """REQ-02,03,05,06,07: exact 30s CFR, preserved audio, master reuse + temporal reconstruction, checkpoint/resume, fault isolation."""
    from puppet_restore.funeral_rebuild import (
        FuneralShotPlan,
        Smoke06Config,
        run_smoke06_pipeline,
    )
    from puppet_restore.media import compute_sha256, verify_exact_cfr_output
    from puppet_restore.scene_rebuild import MasterAssetSpec, build_reference_manifest

    dc = generate_synthetic_video(
        tmp_path / "dc.mp4",
        duration_seconds=34.0,
        width=320,
        height=180,
        fps="24/1",
        audio_sample_rate=48000,
        audio_freq_hz=440,
    )
    ms = generate_synthetic_video(
        tmp_path / "master.mp4",
        duration_seconds=34.0,
        width=480,
        height=202,
        fps="24/1",
        audio_sample_rate=48000,
        audio_freq_hz=880,
    )
    ref_manifest_path = tmp_path / "manifests" / "refs.json"
    ref_manifest = build_reference_manifest(
        master_path=ms,
        output_dir=tmp_path / "refs",
        asset_specs=[
            MasterAssetSpec("skeksis_01", "character_puppet", 3.0, "Character ref 1", segment_foreground=True),
            MasterAssetSpec("chamber_01", "environment_chamber", 8.0, "Chamber ref", segment_foreground=False),
        ],
        manifest_out_path=ref_manifest_path,
    )
    baseline = tmp_path / "baseline_smoke05.png"
    baseline.write_bytes(b"baseline-bytes")
    baseline_map = {"smoke05_best": {"path": str(baseline), "sha256": compute_sha256(baseline)}}

    # Plan 4 editorial shots summing to EXACTLY 720 frames (30.000s at 24 fps):
    # - shot_01: exact_master_reuse (180f = 7.5s)
    # - shot_02: editorial_black_preserved (72f = 3.0s)
    # - shot_03: multi_ref_temporal_reconstruction (240f = 10.0s)
    # - shot_04: multi_ref_temporal_reconstruction (228f = 9.5s)
    shots = [
        FuneralShotPlan(
            shot_id="shot_01_master_match",
            start_frame=0,
            end_frame=179,
            method="exact_master_reuse",
            master_start_seconds=2.0,
            description="Exact master match shot",
            reference_asset_ids=["skeksis_01"],
        ),
        FuneralShotPlan(
            shot_id="shot_02_black_fade",
            start_frame=180,
            end_frame=251,
            method="editorial_black_preserved",
            description="Intentional editorial black transition",
            reference_asset_ids=[],
        ),
        FuneralShotPlan(
            shot_id="shot_03_procession",
            start_frame=252,
            end_frame=491,
            method="multi_ref_temporal_reconstruction",
            description="Exclusive funeral procession shot",
            reference_asset_ids=["skeksis_01", "chamber_01"],
            prompt="Practical puppets carrying ornate funeral bier",
        ),
        FuneralShotPlan(
            shot_id="shot_04_chamber_wide",
            start_frame=492,
            end_frame=719,
            method="multi_ref_temporal_reconstruction",
            description="Exclusive wide chamber shot",
            reference_asset_ids=["chamber_01"],
            prompt="Wide chamber funeral procession",
        ),
    ]

    gen_calls: list[str] = []

    def test_temporal_runner(
        shot: FuneralShotPlan,
        dc_shot_mp4: Path,
        ref_paths: list[Path],
        out_mp4: Path,
        out_keyframe_png: Path,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        gen_calls.append(shot.shot_id)
        im0 = cv2.resize(cv2.imread(str(ref_paths[0])), (width, height))
        out_keyframe_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_keyframe_png), im0)
        _make_synthetic_shot_video(
            out_mp4,
            width=width,
            height=height,
            num_frames=shot.num_frames,
            fps=24,
            color_bgr=(60, 80, 140) if "03" in shot.shot_id else (90, 60, 110),
        )
        return {
            "backend": "local_test_temporal_runner",
            "peak_vram_mb": 3100.0,
            "runtime_seconds": 0.3,
            "consumed_inputs": [
                {"path": str(p.resolve()), "sha256": compute_sha256(p)} for p in ref_paths
            ],
        }

    cfg = Smoke06Config(
        directors_cut_path=dc,
        master_path=ms,
        reference_manifest_path=ref_manifest_path,
        output_dir=tmp_path / "smoke06_out",
        start_seconds=2.0,
        duration_seconds=30.0,
        target_fps=24,
        output_width=480,
        output_height=202,
        shots=shots,
        baseline_outputs_to_verify=baseline_map,
    )

    first = run_smoke06_pipeline(cfg, temporal_runner=test_temporal_runner)
    assert len(gen_calls) == 2

    # REQ-02 & REQ-07: Required deliverables exist and pass exact 30s CFR check (720 frames).
    for key in (
        "original_30s",
        "reconstructed_30s",
        "side_by_side_30s",
        "shot_manifest",
        "execution_report",
    ):
        p = Path(first["artifacts"][key])
        assert p.exists(), f"Missing Smoke 06 deliverable {key}: {p}"
        assert p.stat().st_size > 0
    assert len(first["artifacts"]["master_comparison_stills"]) >= 1

    cfr = verify_exact_cfr_output(
        Path(first["artifacts"]["reconstructed_30s"]),
        expected_duration_seconds=30.0,
        expected_fps=24,
        audio_tolerance_seconds=0.05,
    )
    assert cfr["passed"] is True
    assert cfr["video_frames"] == 720

    # REQ-03: untouched Director's Cut audio preserved (NOT master 880 Hz audio!).
    assert first["audio_verification"]["correlation"] > 0.90

    # REQ-04 & REQ-05 & REQ-06: reference hash traceability, provenance, local-only, baselines unchanged.
    assert first["reference_traceability"]["all_traced_to_manifest"] is True
    assert first["telemetry"]["local_only"] is True
    assert first["telemetry"]["external_uploads"] is False
    assert first["baseline_regression_check"]["all_unchanged"] is True
    assert first["human_visual_review_required"] is True

    # REQ-06: Re-running resumes cleanly from per-shot checkpoints with ZERO repeated generation calls!
    second = run_smoke06_pipeline(cfg, temporal_runner=test_temporal_runner)
    assert len(gen_calls) == 2, "Completed Smoke 06 shots were regenerated instead of resumed!"
    assert all(s["resumed_from_checkpoint"] for s in second["shots"] if s["method"] == "multi_ref_temporal_reconstruction")

    # REQ-06 fault isolation: if one shot fails, unaffected shots still complete and failure is logged.
    fail_out = tmp_path / "smoke06_fault"
    cfg_fail = Smoke06Config(
        directors_cut_path=dc,
        master_path=ms,
        reference_manifest_path=ref_manifest_path,
        output_dir=fail_out,
        start_seconds=2.0,
        duration_seconds=30.0,
        target_fps=24,
        output_width=480,
        output_height=202,
        shots=shots,
        continue_on_shot_error=True,
    )

    def failing_one_shot(
        shot: FuneralShotPlan,
        dc_shot_mp4: Path,
        ref_paths: list[Path],
        out_mp4: Path,
        out_keyframe_png: Path,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        if shot.shot_id == "shot_03_procession":
            raise RuntimeError("Simulated VRAM error on shot_03")
        return test_temporal_runner(shot, dc_shot_mp4, ref_paths, out_mp4, out_keyframe_png, width, height)

    fault_res = run_smoke06_pipeline(cfg_fail, temporal_runner=failing_one_shot)
    s3 = next(s for s in fault_res["shots"] if s["shot_id"] == "shot_03_procession")
    s4 = next(s for s in fault_res["shots"] if s["shot_id"] == "shot_04_chamber_wide")
    assert s3["status"] == "failed_fallback_retained"
    assert "Simulated VRAM error" in s3["error"]
    assert s4["status"] == "completed"
    assert Path(fault_res["artifacts"]["reconstructed_30s"]).exists()
