"""Frozen acceptance tests for GitHub Issue #7 (Smoke 05 Stage 1, REQ-01 through REQ-09).

All fixtures are synthetic and title-agnostic; no copyrighted media or weights are committed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from tests.fixtures import generate_synthetic_video


def _make_synthetic_puppet_frame(
    *,
    width: int = 480,
    height: int = 202,
    hue_shift: int = 0,
    degraded: bool = False,
    pose_dx: int = 0,
) -> np.ndarray:
    """Create a rich synthetic puppet+prop+background frame for deterministic Stage 1 testing."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Warm earthy valley background gradient
    for y in range(height):
        img[y, :, 0] = min(255, 25 + y // 6 + hue_shift)
        img[y, :, 1] = min(255, 40 + y // 4)
        img[y, :, 2] = min(255, 65 + y // 3)
    # Background boulders
    cv2.ellipse(img, (width // 4, height // 2), (70, 45), 0, 0, 360, (48, 62, 78), -1)
    cv2.ellipse(img, (3 * width // 4, int(height * 0.55)), (80, 50), 0, 0, 360, (42, 56, 72), -1)
    # Puppet torso/tunic
    cx = int(width * 0.58) + pose_dx
    cv2.ellipse(img, (cx, int(height * 0.85)), (58, 52), 0, 0, 360, (150, 175, 195), -1)
    # Puppet head + hair + ear
    cv2.ellipse(img, (cx, int(height * 0.42)), (42, 48), 0, 0, 360, (95, 140, 185), -1)
    cv2.ellipse(img, (cx + 10, int(height * 0.25)), (44, 24), -10, 0, 360, (38, 45, 62), -1)
    cv2.circle(img, (cx - 14, int(height * 0.40)), 5, (25, 30, 35), -1)
    # Wooden flute + hands
    cv2.line(img, (cx - 65, int(height * 0.54)), (cx - 12, int(height * 0.50)), (55, 95, 145), 6)
    cv2.circle(img, (cx - 42, int(height * 0.55)), 11, (90, 130, 175), -1)
    cv2.circle(img, (cx - 22, int(height * 0.53)), 10, (90, 130, 175), -1)

    if degraded:
        # Simulate severe yellow-green VHS haze + blur + low contrast
        blurred = cv2.GaussianBlur(img, (11, 11), 3.0).astype(np.float32)
        blurred[:, :, 0] *= 0.45
        blurred[:, :, 1] = np.clip(blurred[:, :, 1] * 1.15 + 35, 0, 255)
        blurred[:, :, 2] = np.clip(blurred[:, :, 2] * 1.10 + 30, 0, 255)
        return blurred.astype(np.uint8)
    return img


def test_req01_02_source_hierarchy_and_master_asset_manifest(tmp_path: Path) -> None:
    """REQ-01 & REQ-02: Director's Cut authoritative editorial, Master visual assets indexed with masks/hashes."""
    from puppet_restore.media import compute_sha256
    from puppet_restore.scene_rebuild import (
        MasterAssetSpec,
        build_reference_manifest,
        build_smoke05_source_manifest,
    )

    dc = generate_synthetic_video(tmp_path / "directors_cut.mp4", duration_seconds=12.0, width=320, height=180, fps="24/1")
    master = generate_synthetic_video(tmp_path / "master.mp4", duration_seconds=12.0, width=480, height=202, fps="24/1")
    arch = generate_synthetic_video(tmp_path / "archive_bgm.mp4", duration_seconds=4.0, width=320, height=180, fps="24/1")

    dc_sha = compute_sha256(dc)
    ms_sha = compute_sha256(master)
    arch_sha = compute_sha256(arch)

    src_manifest = build_smoke05_source_manifest(
        project_id="synthetic-s05",
        directors_cut_path=dc,
        master_path=master,
        target_timestamp_seconds=5.0,
        sequence_start_seconds=1.0,
        sequence_duration_seconds=10.0,
        archive_workprint_path=arch,
        manifest_out_path=tmp_path / "manifests" / "smoke-05-source.json",
    )

    # REQ-01: updated source hierarchy and unchanged hashes
    assert src_manifest["source_hierarchy"][0]["role"] == "directors_cut_authoritative_editorial"
    assert src_manifest["source_hierarchy"][1]["role"] == "good_quality_master_authoritative_visual"
    assert any(
        s["role"] == "archive_bgm_workprint_supplementary" for s in src_manifest["source_hierarchy"]
    )
    assert src_manifest["target"]["timestamp_seconds"] == 5.0
    assert src_manifest["target"]["sequence_duration_seconds"] == 10.0
    assert src_manifest["sources"]["directors_cut"]["sha256"] == dc_sha
    assert compute_sha256(dc) == dc_sha
    assert compute_sha256(master) == ms_sha
    assert compute_sha256(arch) == arch_sha

    # REQ-02: extract master frames/assets + masks + hashes, all decodable
    assets_dir = tmp_path / "assets"
    ref_manifest = build_reference_manifest(
        master_path=master,
        output_dir=assets_dir,
        asset_specs=[
            MasterAssetSpec(
                asset_id="ref_face_01",
                category="character_face",
                timestamp_seconds=2.0,
                description="Synthetic puppet 3/4 face reference",
                segment_foreground=True,
            ),
            MasterAssetSpec(
                asset_id="ref_bg_01",
                category="environment_background",
                timestamp_seconds=6.0,
                description="Synthetic valley background plate",
                segment_foreground=False,
            ),
        ],
        manifest_out_path=tmp_path / "manifests" / "smoke-05-refs.json",
    )

    assert len(ref_manifest["assets"]) == 2
    for item in ref_manifest["assets"]:
        frame_p = Path(item["frame_path"])
        assert frame_p.exists()
        decoded = cv2.imread(str(frame_p))
        assert decoded is not None and decoded.shape[0] > 0
        assert len(item["frame_sha256"]) == 64
        if item["category"] == "character_face":
            mask_p = Path(item["mask_path"])
            assert mask_p.exists()
            m_img = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            assert m_img is not None and m_img.shape[:2] == decoded.shape[:2]
            assert len(item["mask_sha256"]) == 64
    assert Path(ref_manifest["contact_sheet_path"]).exists()


def test_req03_04_05_08_09_stage1_three_candidates_provenance_comparisons_and_regression(
    tmp_path: Path,
) -> None:
    """REQ-03..05, REQ-08..09: trace asset hashes, produce 3 distinct candidates, equal-size master comparison, telemetry."""
    from puppet_restore.media import compute_sha256
    from puppet_restore.scene_rebuild import (
        Stage1Config,
        build_flux2_klein_multi_ref_workflow,
        run_stage1_reconstruction,
    )

    # Create synthetic target frame + master asset PNGs + masks
    out_w, out_h = 480, 202
    target_png = tmp_path / "target_degraded.png"
    master_face_png = tmp_path / "master_face.png"
    master_prop_png = tmp_path / "master_prop.png"
    master_bg_png = tmp_path / "master_bg.png"
    face_mask_png = tmp_path / "master_face_mask.png"

    cv2.imwrite(str(target_png), _make_synthetic_puppet_frame(width=out_w, height=out_h, degraded=True))
    cv2.imwrite(str(master_face_png), _make_synthetic_puppet_frame(width=out_w, height=out_h, degraded=False, pose_dx=-8))
    cv2.imwrite(str(master_prop_png), _make_synthetic_puppet_frame(width=out_w, height=out_h, degraded=False, pose_dx=6))
    bg = np.full((out_h, out_w, 3), (45, 62, 78), dtype=np.uint8)
    cv2.ellipse(bg, (120, 100), (80, 50), 0, 0, 360, (35, 50, 68), -1)
    cv2.imwrite(str(master_bg_png), bg)

    # Foreground puppet mask
    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.ellipse(mask, (int(out_w * 0.58) - 8, int(out_h * 0.52)), (75, 85), 0, 0, 360, 255, -1)
    cv2.imwrite(str(face_mask_png), mask)

    ref_manifest = {
        "schema_version": "1.0",
        "assets": [
            {
                "asset_id": "face_01",
                "category": "character_face",
                "timestamp_seconds": 120.0,
                "frame_path": str(master_face_png.resolve()),
                "frame_sha256": compute_sha256(master_face_png),
                "mask_path": str(face_mask_png.resolve()),
                "mask_sha256": compute_sha256(face_mask_png),
            },
            {
                "asset_id": "prop_01",
                "category": "character_hands_prop",
                "timestamp_seconds": 260.0,
                "frame_path": str(master_prop_png.resolve()),
                "frame_sha256": compute_sha256(master_prop_png),
                "mask_path": str(face_mask_png.resolve()),
                "mask_sha256": compute_sha256(face_mask_png),
            },
            {
                "asset_id": "bg_01",
                "category": "environment_background",
                "timestamp_seconds": 790.0,
                "frame_path": str(master_bg_png.resolve()),
                "frame_sha256": compute_sha256(master_bg_png),
                "mask_path": None,
                "mask_sha256": None,
            },
        ],
    }
    ref_manifest_path = tmp_path / "ref_manifest.json"
    ref_manifest_path.write_text(json.dumps(ref_manifest, indent=2), encoding="utf-8")

    # Baseline file for REQ-09 regression check
    baseline_file = tmp_path / "baseline_A.mp4"
    baseline_file.write_bytes(b"synthetic-baseline-smoke02-bytes")
    baseline_hashes = {"A_restored": {"path": str(baseline_file), "sha256": compute_sha256(baseline_file)}}

    # Deterministic local test generator callback (simulates ComfyUI FLUX.2 Klein multi-ref output in unit test)
    def synthetic_multi_ref_runner(
        mode: str,
        ref_paths: list[Path],
        out_png: Path,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        # Actually read and blend consumed reference images so test verifies real image consumption.
        imgs = [cv2.resize(cv2.imread(str(p)), (width, height)) for p in ref_paths]
        if mode == "multi_ref_generation":
            blended = cv2.addWeighted(imgs[1], 0.65, imgs[-1], 0.35, 6.0)
        else:
            # Hybrid starts from Candidate A (imgs[0]) and harmonizes with master reference (imgs[1]).
            blended = cv2.addWeighted(imgs[0], 0.72, imgs[1], 0.28, 2.0)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_png), blended)
        return {
            "backend": "local_synthetic_test_flux2_runner",
            "model": "flux-2-klein-base-4b-fp8.safetensors",
            "device": "local",
            "peak_vram_mb": 4200.0,
            "runtime_seconds": 0.4,
            "consumed_inputs": [
                {"path": str(p.resolve()), "sha256": compute_sha256(p)} for p in ref_paths
            ],
        }

    cfg = Stage1Config(
        target_frame_path=target_png,
        reference_manifest_path=ref_manifest_path,
        master_comparison_frame_path=master_face_png,
        output_dir=tmp_path / "stage1_out",
        output_width=out_w,
        output_height=out_h,
        baseline_outputs_to_verify=baseline_hashes,
        use_neural_depth=False,
    )

    report = run_stage1_reconstruction(cfg, multi_ref_runner=synthetic_multi_ref_runner)

    # REQ-04: Three distinct full-resolution candidates + original + best
    c_paths = {
        "original": Path(report["artifacts"]["original_frame"]),
        "A": Path(report["artifacts"]["candidate_a_direct_reuse"]),
        "B": Path(report["artifacts"]["candidate_b_multi_ref_generation"]),
        "C": Path(report["artifacts"]["candidate_c_hybrid"]),
        "best": Path(report["artifacts"]["selected_best_frame"]),
    }
    imgs_dec: dict[str, np.ndarray] = {}
    for k, p in c_paths.items():
        assert p.exists(), f"Missing Stage 1 artifact {k}: {p}"
        im = cv2.imread(str(p))
        assert im is not None
        assert (im.shape[1], im.shape[0]) == (out_w, out_h)
        imgs_dec[k] = im

    # All three candidates must be genuinely distinct from each other and from the degraded source.
    assert float(np.mean(np.abs(imgs_dec["A"].astype(float) - imgs_dec["B"].astype(float)))) > 2.0
    assert float(np.mean(np.abs(imgs_dec["A"].astype(float) - imgs_dec["C"].astype(float)))) > 1.0
    assert float(np.mean(np.abs(imgs_dec["B"].astype(float) - imgs_dec["C"].astype(float)))) > 1.0
    assert float(np.mean(np.abs(imgs_dec["C"].astype(float) - imgs_dec["original"].astype(float)))) > 5.0

    # REQ-03: Trace consumed reference hashes back to reference manifest!
    assert report["reference_traceability"]["all_traced_to_manifest"] is True
    assert len(report["reference_traceability"]["consumed_manifest_asset_ids"]) >= 2

    # REQ-05: Comparisons (including equal-display-size master comparison) + human approval gate!
    cmp_orig_recon = Path(report["artifacts"]["comparison_original_vs_reconstruction"])
    cmp_master = Path(report["artifacts"]["comparison_master_equal_size"])
    cmp_all = Path(report["artifacts"]["comparison_all_candidates_grid"])
    for p in (cmp_orig_recon, cmp_master, cmp_all):
        assert p.exists()
    im_master_cmp = cv2.imread(str(cmp_master))
    assert im_master_cmp is not None
    # Equal display size side-by-side: width must be 2 * out_w!
    assert im_master_cmp.shape[1] == out_w * 2

    assert report["approval_gate"]["stage"] == "stage_1_frame"
    assert report["approval_gate"]["human_approval_required"] is True
    assert report["approval_gate"]["automated_metric_substitutes_for_approval"] is False

    # REQ-08 & REQ-09: local telemetry + unchanged baseline outputs
    assert report["telemetry"]["local_only"] is True
    assert report["telemetry"]["external_uploads"] is False
    assert report["telemetry"]["peak_vram_mb"] >= 0.0
    assert report["baseline_regression_check"]["all_unchanged"] is True

    # Also verify real FLUX.2 Klein multi-reference ComfyUI workflow graph builder schema.
    wf = build_flux2_klein_multi_ref_workflow(
        unet_name="flux-2-klein-base-4b-fp8.safetensors",
        clip_name="qwen_3_4b_fp8_mixed.safetensors",
        vae_name="full_encoder_small_decoder.safetensors",
        reference_image_names=["ref_struct.png", "ref_face.png", "ref_flute.png", "ref_bg.png"],
        positive_prompt="Practical 1980s puppet scene matching master film lighting and hair/fibre detail",
        width=1536,
        height=640,
        steps=24,
        cfg=4.5,
        seed=777,
        filename_prefix="smoke05_cand_b",
    )
    ref_latent_nodes = [n for n in wf.values() if n["class_type"] == "ReferenceLatent"]
    load_img_nodes = [n for n in wf.values() if n["class_type"] == "LoadImage"]
    assert len(load_img_nodes) == 4
    # 4 references chained on both positive and negative conditioning = 8 ReferenceLatent nodes!
    assert len(ref_latent_nodes) == 8


def test_req06_07_video_gates_refuse_without_explicit_approval_and_validate_timing(
    tmp_path: Path,
) -> None:
    """REQ-06 & REQ-07: video gates (2s/5s/10s) refuse execution without explicit prior approval."""
    from puppet_restore.scene_rebuild import (
        ApprovalRequiredError,
        StageApprovalGate,
        verify_video_gate_output,
    )

    gate_file = tmp_path / "approval_gates.json"
    gate = StageApprovalGate(gate_file)

    # Gate 2 (2s video) MUST refuse when Stage 1 is not explicitly approved by user.
    with pytest.raises(ApprovalRequiredError, match="stage_1_frame"):
        gate.require_prior_approval("stage_2_video_2s")

    # Even if Stage 1 is approved, Gate 3 (5s) MUST refuse until Gate 2 (2s) is approved.
    gate.record_approval("stage_1_frame", approved_by="user_test", notes="Visual check passed")
    gate.require_prior_approval("stage_2_video_2s")  # Now allowed!

    with pytest.raises(ApprovalRequiredError, match="stage_2_video_2s"):
        gate.require_prior_approval("stage_3_video_5s")

    with pytest.raises(ApprovalRequiredError, match="stage_3_video_5s"):
        gate.require_prior_approval("stage_4_video_10s")

    # REQ-06: Video gate duration/frame/audio validator on synthetic 2s clip.
    src_2s = generate_synthetic_video(tmp_path / "src_2s.mp4", duration_seconds=2.0, fps="24/1", audio_sample_rate=48000)
    rec_2s = generate_synthetic_video(tmp_path / "rec_2s.mp4", duration_seconds=2.0, fps="24/1", audio_sample_rate=48000)
    v = verify_video_gate_output(
        reconstructed_video=rec_2s,
        source_reference_video=src_2s,
        expected_duration_seconds=2.0,
        expected_fps=24,
    )
    assert v["passed"] is True
    assert v["cfr"]["video_frames"] == 48
    assert v["audio_verification"]["correlation"] > 0.90
