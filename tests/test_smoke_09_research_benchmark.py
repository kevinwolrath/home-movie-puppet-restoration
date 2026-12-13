"""Frozen CPU-only acceptance tests for Smoke 09 (Issue #15):
Research-led reconstruction benchmark — TAPE, SeedVR2, complete keyframe + EbSynth-style propagation, and VACE.

Requirements covered (strictly CPU-only; GPU rendering/inference results are NEVER fabricated):
- REQ-01: Same source frame at 728s (frame 360) and contiguous 2s interval (727-729s, frames 336..383, 48 frames at 24/1 fps exact);
          exact rational frame counts, original source/audio alignment preservation, unchanged source and prior baseline hashes.
- REQ-02: Verified upstream version, license, weights, actual inputs, and local 8 GB RTX 4070 feasibility for every method
          (TAPE, SeedVR2, EbSynth-style propagation, VACE, MoCha comparator). Validate hashed artifacts; unavailable methods
          explicitly recorded and never silently replaced or counted as successful.
- REQ-03: TAPE native neighboring-frame retrieval vs explicit cross-scene master-reference adaptation, and SeedVR2 native ComfyUI
          3B INT8 (low-memory) + 7B INT8 (higher quality) workflows. Neither alone counts as complete reconstruction.
- REQ-04: Layered complete visible character keyframe (head + neck + costume + ornaments + separate background & props + preserved
          unknown region), SHA-256 verification against corrected Smoke 07 catalogue, human keyframe approval gate before propagation,
          and real local EbSynth-style propagation with DIS optical-flow motion guides, edge guides, occlusion masks, and bidirectional
          temporal blending (explicitly documenting upstream core alone is not the full video pipeline).
- REQ-05: VACE native ComfyUI workflow conditioned on verified references, source video, puppet/prop masks, and non-human structural
          guidance (no human-only skeleton assumptions), comparing 1.3B low-memory vs 14B GGUF CPU-offload configurations.
- REQ-06: Standardized 1920x808 comparison canvas, detail crops, full-frame and detail comparison sheets, method matrix, telemetry
          schema, restoration-only diagnostic clip labelling, persistent approval gates default false, and dry-run readiness mode
          never fabricating benchmark results or marking GPU-dependent checks as passed.
- REQ-07: Local-only Windows RTX 4070 8 GB policy (no paid APIs, no external uploads), sequential job policy, unchanged baseline
          hashes, and Git exclusions for media/weights/projects/work/models.
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


def _make_moving_funeral_frame(
    *,
    width: int = 320,
    height: int = 136,
    dx: int = 0,
    blur_vhs: bool = False,
) -> np.ndarray:
    """Create a deterministic synthetic funeral puppet frame with head, neck, costume, bier, flame, unknown rear figure, and stone bg."""
    img = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    # Stone corridor wall blocks in background
    for bx in range(0, width, 40):
        for by in range(0, height, 28):
            shade = 26 + ((bx // 40 + by // 28) % 3) * 5
            cv2.rectangle(img, (bx + 2, by + 2), (bx + 37, by + 25), (shade, shade + 2, shade + 4), -1)

    # Front Skeksis complete visible silhouette: head + spire + neck + shoulders/costume + ornaments
    cx = 108 + dx
    # Costume / shoulders / ornate collar (below head, behind bier prow)
    cv2.ellipse(img, (cx + 8, 96), (34, 24), 0, 0, 360, (42, 48, 92), -1)
    cv2.rectangle(img, (cx - 12, 74), (cx + 28, 88), (62, 118, 165), -1)  # ornate collar trim
    # Head + beak
    cv2.ellipse(img, (cx, 58), (24, 13), -6, 0, 360, (92, 126, 150), -1)
    cv2.circle(img, (cx + 6, 54), 3, (20, 20, 24), -1)
    # Spire finial
    spire_pts = np.array([[cx + 10, 48], [cx + 20, 28], [cx + 24, 24], [cx + 16, 50]], dtype=np.int32)
    cv2.fillPoly(img, [spire_pts], (55, 80, 175))

    # Unknown rear pallbearer silhouette (distinct location, preserved strictly untouched)
    cv2.ellipse(img, (186, 78), (16, 10), 0, 0, 360, (48, 44, 52), -1)

    # Funeral bier prow + open scrolled railing
    cv2.rectangle(img, (90 + dx, 84), (164 + dx, 128), (58, 136, 186), 2)
    for sx in range(174 + dx, 236 + dx, 18):
        cv2.circle(img, (sx, 106), 6, (58, 136, 186), 1)

    # Carrying pole
    cv2.line(img, (4, 102), (90 + dx, 108), (72, 96, 126), 4)

    # Brazier flame
    flame_pts = np.array([[272, 14], [248, 92], [296, 92]], dtype=np.int32)
    cv2.fillPoly(img, [flame_pts], (88, 210, 252))

    if blur_vhs:
        img = np.asarray(cv2.GaussianBlur(img, (7, 7), 2.1), dtype=np.uint8)
    return img


def _write_mp4_with_audio_impulse(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    """Encode synthetic H.264 MP4 with deterministic 48kHz stereo AAC audio track for REQ-01 tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    duration_s = len(frames) / float(fps)
    raw_vid = path.with_suffix(".raw.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(raw_vid),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(raw_vid),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration_s:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    raw_vid.unlink(missing_ok=True)
    return path


def _build_synthetic_corrected_catalogue(root: Path) -> tuple[Path, dict[str, Path]]:
    """Build a synthetic schema 1.1 corrected character/prop/environment registry with SHA-256 verified crops."""
    from puppet_restore.media import compute_sha256

    crops_dir = root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    asset_specs = [
        ("skeksis_ritual_master_skekzok", "skeksis_ritual_master_skekzok__left__2430s", "left", 2430.0, (112, 152, 182)),
        ("skeksis_ritual_master_skekzok", "skeksis_ritual_master_skekzok__face_expression__1092s", "face_expression", 1092.0, (68, 98, 210)),
        ("skeksis_ritual_master_skekzok", "skeksis_ritual_master_skekzok__costume__168s", "costume", 168.0, (56, 62, 128)),
        ("skeksis_ritual_master_skekzok", "skeksis_ritual_master_skekzok__accessories__738s", "accessories", 738.0, (82, 148, 204)),
        ("skeksis_ritual_master_skekzok", "skeksis_ritual_master_skekzok__material__650s", "material", 650.0, (70, 82, 134)),
        ("prop_funeral_bier", "prop_funeral_bier__wide_deathbed__738s", "wide_deathbed", 738.0, (70, 158, 212)),
        ("prop_funeral_bier", "prop_funeral_bier__ornate_fabric_trim__738s", "ornate_fabric_trim", 738.0, (82, 162, 218)),
        ("prop_brazier_flame", "prop_brazier_flame__lit_brazier_flame__2360s", "lit_brazier_flame", 2360.0, (98, 224, 255)),
        ("env_funeral_stone_wall", "env_funeral_stone_wall__carved_stone_corridor__1295s", "carved_stone_corridor", 1295.0, (44, 48, 56)),
    ]
    assets: list[dict[str, Any]] = []
    paths: dict[str, Path] = {}
    for idx, (entity_id, asset_id, view, ts, bgr) in enumerate(asset_specs):
        p = crops_dir / f"{asset_id}.png"
        crop = np.full((120, 160, 3), bgr, dtype=np.uint8)
        # Distinct high-frequency carved/textured pattern per asset so textures are visibly crisp
        for x in range(8, 152, 12):
            cv2.line(crop, (x, 6), (x + 4, 114), (min(255, bgr[0] + 25), min(255, bgr[1] + 25), min(255, bgr[2] + 25)), 1)
        cv2.circle(crop, (50 + idx * 5, 55), 14, (215, 225, 240), 2)
        cv2.imwrite(str(p), crop)
        paths[asset_id] = p
        assets.append(
            {
                "asset_id": asset_id,
                "entity_id": entity_id,
                "view": view,
                "timestamp_seconds": ts,
                "source_type": "observed_master",
                "identity_review_state": "confirmed",
                "derived_crop_path": str(p),
                "derived_crop_sha256": compute_sha256(p),
            }
        )

    reg_path = root / "smoke-07-asset-registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "catalogue_audit": {"valid": True},
                "assets": assets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return reg_path, paths


def test_smoke09_req01_req02_req03_interval_registry_and_restoration_specs(tmp_path: Path) -> None:
    """REQ-01, REQ-02, REQ-03: Rational 727-729s interval, audio alignment, upstream provenance, TAPE & SeedVR2 specs."""
    from puppet_restore.media import compute_sha256
    from puppet_restore.smoke09_benchmark import (
        BenchmarkIntervalSpec,
        assert_smoke09_baselines_unchanged,
        audit_local_dependencies,
        build_default_method_registry,
        build_seedvr2_comfyui_workflow,
        build_tape_execution_plans,
        extract_benchmark_interval_with_audio,
        snapshot_smoke09_baselines,
        validate_method_registry,
    )

    # REQ-01: Build synthetic 4s (96-frame) 24fps clip with audio covering DC 726..730s
    # Interval 727..729s maps to clip offset 1.0..3.0s => exact frames 24..71 (48 frames), midpoint frame 48 (= DC 728.0s)
    frames = [_make_moving_funeral_frame(dx=(i % 7) - 3, blur_vhs=True) for i in range(96)]
    source_mp4 = _write_mp4_with_audio_impulse(tmp_path / "original-4s.mp4", frames, fps=24)
    prior_smoke08 = tmp_path / "smoke08_cand_b.png"
    cv2.imwrite(str(prior_smoke08), frames[48])

    baseline_snap = snapshot_smoke09_baselines({"source": source_mp4, "smoke08": prior_smoke08})

    spec = BenchmarkIntervalSpec(
        target_dc_timestamp_seconds=Fraction(728, 1),
        interval_start_dc_seconds=Fraction(727, 1),
        interval_end_dc_seconds=Fraction(729, 1),
        clip_start_dc_seconds=Fraction(726, 1),
        fps=Fraction(24, 1),
    )
    assert spec.target_frame_index == 48
    assert spec.interval_start_frame == 24
    assert spec.interval_end_frame_inclusive == 71
    assert spec.exact_frame_count == 48
    assert spec.exact_duration_seconds == Fraction(2, 1)
    assert spec.padded_4n_plus_1_frame_count == 49
    assert spec.midpoint_relative_index == 24

    extracted = extract_benchmark_interval_with_audio(
        source_video=source_mp4,
        interval_spec=spec,
        output_dir=tmp_path / "interval_727_729",
        target_canvas_size=(320, 136),
    )
    assert extracted["exact_frame_count"] == 48
    assert extracted["fps_rational"] == "24/1"
    assert extracted["duration_rational"] == "2/1"
    assert extracted["has_original_audio"] is True
    assert extracted["audio_sample_rate"] == 48000
    assert Path(extracted["target_frame_path"]).exists()
    assert Path(extracted["interval_clip_path"]).exists()
    assert len(extracted["frame_paths"]) == 48

    # Verify baseline immutability check passes and detects tampering
    check_ok = assert_smoke09_baselines_unchanged(baseline_snap)
    assert check_ok["all_unchanged"] is True

    tampered = tmp_path / "tampered.png"
    cv2.imwrite(str(tampered), frames[0])
    tampered_snap = snapshot_smoke09_baselines({"tampered": tampered})
    cv2.imwrite(str(tampered), frames[10])
    with pytest.raises(ValueError, match="hash mismatch|modified|tampered"):
        assert_smoke09_baselines_unchanged(tampered_snap)

    # REQ-02: Method registry records verified upstream commits, licenses, weights, inputs, and 8 GB feasibility
    registry = build_default_method_registry()
    reg_check = validate_method_registry(registry)
    assert reg_check["valid"] is True
    for key in ("tape", "seedvr2", "keyframe_ebsynth", "vace", "mocha"):
        assert key in registry["methods"]
        m = registry["methods"][key]
        assert m["upstream_commit"]
        assert m["license"]
        assert m["hardware_feasibility_rtx4070_8gb"]
    assert registry["methods"]["mocha"]["status"] == "research_comparator_deferred"
    assert registry["methods"]["mocha"]["counts_as_runnable"] is False

    # Audit local dependencies against an empty mock ComfyUI/models tree -> missing weights explicitly marked unavailable
    fake_comfy = tmp_path / "ComfyUI"
    (fake_comfy / "comfy_extras").mkdir(parents=True)
    (fake_comfy / "custom_nodes").mkdir(parents=True)
    fake_models = tmp_path / "models"
    fake_models.mkdir(parents=True)
    dep_audit = audit_local_dependencies(
        comfyui_dir=fake_comfy,
        models_dir=fake_models,
        work_dir=tmp_path / "work",
        method_registry=registry,
    )
    assert dep_audit["methods"]["seedvr2"]["available_for_gpu_run"] is False
    assert dep_audit["methods"]["seedvr2"]["status"] == "unavailable_missing_dependencies"
    assert dep_audit["methods"]["vace"]["available_for_gpu_run"] is False
    assert dep_audit["methods"]["tape"]["available_for_gpu_run"] is False
    assert dep_audit["methods"]["mocha"]["status"] == "research_comparator_deferred"
    # Native Python EbSynth-style propagation works locally without external binary (with optional binary explicitly flagged)
    assert dep_audit["methods"]["keyframe_ebsynth"]["native_pipeline_ready"] is True
    assert dep_audit["methods"]["keyframe_ebsynth"]["external_ebsynth_binary_present"] is False

    # REQ-03: TAPE native neighbor retrieval vs experimental cross-scene master adaptation
    reg_path, asset_paths = _build_synthetic_corrected_catalogue(tmp_path / "catalogue")
    tape_plans = build_tape_execution_plans(
        interval_clip_path=Path(extracted["interval_clip_path"]),
        frame_paths=[Path(p) for p in extracted["frame_paths"]],
        master_reference_paths=[
            asset_paths["skeksis_ritual_master_skekzok__left__2430s"],
            asset_paths["prop_funeral_bier__wide_deathbed__738s"],
            asset_paths["env_funeral_stone_wall__carved_stone_corridor__1295s"],
        ],
        tape_repo_dir=tmp_path / "work" / "TAPE",
        checkpoint_path=tmp_path / "work" / "TAPE" / "weights" / "checkpoint.pth",
        output_dir=tmp_path / "tape_out",
    )
    assert set(tape_plans.keys()) == {"tape_native_neighbors", "tape_master_adapted"}
    assert tape_plans["tape_native_neighbors"]["reference_mode"] == "native_same_video_neighbors"
    assert tape_plans["tape_native_neighbors"]["is_complete_reconstruction"] is False
    assert tape_plans["tape_master_adapted"]["reference_mode"] == "experimental_cross_scene_master_references"
    assert tape_plans["tape_master_adapted"]["is_complete_reconstruction"] is False
    adapted_refs_json = Path(tape_plans["tape_master_adapted"]["adapted_references_json"])
    assert adapted_refs_json.exists()
    refs_payload = json.loads(adapted_refs_json.read_text(encoding="utf-8"))
    assert len(refs_payload) == 48
    assert tape_plans["tape_master_adapted"]["master_reference_hashes"] == [
        compute_sha256(asset_paths["skeksis_ritual_master_skekzok__left__2430s"]),
        compute_sha256(asset_paths["prop_funeral_bier__wide_deathbed__738s"]),
        compute_sha256(asset_paths["env_funeral_stone_wall__carved_stone_corridor__1295s"]),
    ]

    # REQ-03: SeedVR2 native ComfyUI workflows (3B INT8 low-memory + 7B INT8 higher quality)
    wf_3b = build_seedvr2_comfyui_workflow(
        variant="3b_int8",
        input_image_name="smoke09_input.png",
        output_prefix="smoke09_seedvr2_3b",
        color_correction_method="lab",
        frames_per_chunk=9,
        temporal_overlap=1,
        seed=42,
    )
    wf_7b = build_seedvr2_comfyui_workflow(
        variant="7b_int8",
        input_image_name="smoke09_input.png",
        output_prefix="smoke09_seedvr2_7b",
        color_correction_method="wavelet",
        frames_per_chunk=5,
        temporal_overlap=1,
        seed=42,
    )
    assert wf_3b["meta"]["is_complete_reconstruction"] is False
    assert wf_3b["meta"]["variant"] == "3b_int8"
    assert wf_7b["meta"]["variant"] == "7b_int8"
    node_types_3b = {node["class_type"] for node in wf_3b["prompt"].values()}
    assert {"UNETLoader", "VAELoader", "SeedVR2Preprocess", "SeedVR2TemporalChunk", "SeedVR2Conditioning", "KSampler", "SeedVR2TemporalMerge", "SeedVR2PostProcessing"}.issubset(node_types_3b)
    assert any(n["inputs"].get("unet_name") == "seedvr2_3b_int8_convrot.safetensors" for n in wf_3b["prompt"].values())
    assert any(n["inputs"].get("unet_name") == "seedvr2_7b_int8_convrot.safetensors" for n in wf_7b["prompt"].values())
    assert Path(reg_path).exists()


def test_smoke09_req04_req05_req06_req07_keyframe_propagation_vace_and_gates(tmp_path: Path) -> None:
    """REQ-04, REQ-05, REQ-06, REQ-07: Complete layered keyframe, real CPU EbSynth-style propagation, VACE specs, gates, and no fabricated GPU results."""
    from puppet_restore.smoke09_benchmark import (
        DEFAULT_APPROVAL_GATES,
        build_complete_character_keyframe,
        build_non_human_structural_guides,
        build_smoke09_comparison_artifacts,
        build_vace_comfyui_workflow,
        check_stage_gate_or_raise,
        create_smoke09_readiness_report,
        propagate_keyframe_ebsynth_style,
        verify_git_exclusions,
    )

    reg_path, _ = _build_synthetic_corrected_catalogue(tmp_path / "cat")
    seq_vhs = [_make_moving_funeral_frame(dx=i - 2, blur_vhs=True) for i in range(5)]
    target_vhs = seq_vhs[2]  # midpoint keyframe
    h, w = target_vhs.shape[:2]

    # Build layered masks separating: head, spire, neck/costume/ornaments, props (bier/pole/flame), unknown rear figure
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir(parents=True)

    def _save_mask(name: str, draw_fn: Any) -> Path:
        m = np.zeros((h, w), dtype=np.uint8)
        draw_fn(m)
        p = masks_dir / f"{name}.png"
        cv2.imwrite(str(p), m)
        return p

    m_head = _save_mask("head", lambda m: cv2.ellipse(m, (108, 58), (25, 14), -6, 0, 360, 255, -1))
    m_spire = _save_mask("spire", lambda m: cv2.fillPoly(m, [np.array([[116, 50], [128, 24], [134, 24], [126, 52]], np.int32)], 255))
    m_costume = _save_mask("costume", lambda m: cv2.ellipse(m, (116, 94), (34, 22), 0, 0, 360, 255, -1))
    m_bier = _save_mask("bier", lambda m: cv2.rectangle(m, (88, 82), (240, 130), 255, -1))
    m_flame = _save_mask("flame", lambda m: cv2.fillPoly(m, [np.array([[272, 12], [244, 94], [298, 94]], np.int32)], 255))
    m_unknown = _save_mask("unknown", lambda m: cv2.ellipse(m, (186, 78), (17, 11), 0, 0, 360, 255, -1))

    keyframe_spec: dict[str, Any] = {
        "character_entity_id": "skeksis_ritual_master_skekzok",
        "background_asset_id": "env_funeral_stone_wall__carved_stone_corridor__1295s",
        "unknown_regions": [
            {
                "region_id": "r_rear_pallbearer_unknown",
                "entity_id": "unresolved_funeral_rear_pallbearer_01",
                "identity_status": "unknown",
                "mask_path": str(m_unknown),
                "preserve_source_only": True,
            }
        ],
        "character_layers": [
            {
                "layer_id": "costume_body",
                "part": "costume_and_shoulders",
                "entity_id": "skeksis_ritual_master_skekzok",
                "asset_id": "skeksis_ritual_master_skekzok__costume__168s",
                "mask_path": str(m_costume),
                "z_order": 10,
            },
            {
                "layer_id": "head_profile",
                "part": "head",
                "entity_id": "skeksis_ritual_master_skekzok",
                "asset_id": "skeksis_ritual_master_skekzok__left__2430s",
                "mask_path": str(m_head),
                "z_order": 20,
            },
            {
                "layer_id": "headdress_spire",
                "part": "ornaments",
                "entity_id": "skeksis_ritual_master_skekzok",
                "asset_id": "skeksis_ritual_master_skekzok__face_expression__1092s",
                "mask_path": str(m_spire),
                "z_order": 25,
            },
        ],
        "prop_layers": [
            {
                "layer_id": "funeral_bier",
                "entity_id": "prop_funeral_bier",
                "asset_id": "prop_funeral_bier__wide_deathbed__738s",
                "mask_path": str(m_bier),
                "z_order": 30,
                "occludes_character": True,
            },
            {
                "layer_id": "brazier_flame",
                "entity_id": "prop_brazier_flame",
                "asset_id": "prop_brazier_flame__lit_brazier_flame__2360s",
                "mask_path": str(m_flame),
                "z_order": 35,
                "occludes_character": False,
            },
        ],
    }

    # REQ-04: Complete layered keyframe covers head + costume + ornaments + separate background + props, preserving unknown bit-for-bit
    kf_res = build_complete_character_keyframe(
        source_frame_bgr=target_vhs,
        keyframe_spec=keyframe_spec,
        asset_registry_path=reg_path,
        output_dir=tmp_path / "keyframe_out",
    )
    kf_img = cv2.imread(kf_res["keyframe_path"])
    assert kf_img is not None and kf_img.shape == target_vhs.shape
    assert kf_res["includes_complete_character_parts"] == ["costume_and_shoulders", "head", "ornaments"]
    assert kf_res["background_restored_independently"] is True
    assert kf_res["unknown_region_preservation"]["passed"] is True
    assert kf_res["unknown_region_preservation"]["max_abs_diff"] == 0
    assert kf_res["reference_verification"]["all_verified"] is True
    assert len(kf_res["reference_verification"]["consumed_references"]) >= 5
    # Verify background actually improved/changed (not left as raw blurry VHS) while unknown stayed identical
    bg_diff = float(np.mean(np.abs(kf_img[:25, :60].astype(np.float32) - target_vhs[:25, :60].astype(np.float32))))
    assert bg_diff > 0.5

    # Reject tampered/unverified catalogue reference (negative test for REQ-04)
    bad_spec = json.loads(json.dumps(keyframe_spec))
    bad_spec["character_layers"][0]["asset_id"] = "fake_synthetic_asset_999"
    with pytest.raises(ValueError, match="not found|unverified|observed"):
        build_complete_character_keyframe(
            source_frame_bgr=target_vhs,
            keyframe_spec=bad_spec,
            asset_registry_path=reg_path,
            output_dir=tmp_path / "keyframe_bad",
        )

    # REQ-04: Approval gate refuses propagation while keyframe_approved_for_propagation=False
    gates = dict(DEFAULT_APPROVAL_GATES)
    assert gates["keyframe_approved_for_propagation"] is False
    assert gates["approved_for_2s_reconstruction"] is False
    assert gates["approved_for_5s_reconstruction"] is False
    assert gates["approved_for_30s_reconstruction"] is False
    with pytest.raises(PermissionError, match="keyframe_approved_for_propagation"):
        check_stage_gate_or_raise(gates, stage="keyframe_propagation")
    with pytest.raises(PermissionError, match="approved_for_2s_reconstruction"):
        check_stage_gate_or_raise(gates, stage="reconstruction_2s")

    # REQ-04: Real local CPU EbSynth-style propagation with DIS optical flow, edge guides, occlusion masks & temporal blending
    unknown_mask_arr = cv2.imread(str(m_unknown), cv2.IMREAD_GRAYSCALE)
    assert unknown_mask_arr is not None
    prop_res = propagate_keyframe_ebsynth_style(
        source_frames_bgr=seq_vhs,
        keyframe_bgr=kf_img,
        keyframe_index=2,
        unknown_mask=unknown_mask_arr,
        output_dir=tmp_path / "ebsynth_prop",
        external_ebsynth_bin=None,
    )
    assert prop_res["upstream_core_is_full_video_pipeline"] is False
    assert prop_res["engine_used"] == "native_dis_flow_patch_guided_blender"
    assert prop_res["frame_count"] == 5
    assert prop_res["uses_motion_guides"] is True
    assert prop_res["uses_edge_guides"] is True
    assert prop_res["uses_occlusion_masks"] is True
    assert prop_res["uses_bidirectional_temporal_blending"] is True
    assert prop_res["unknown_region_preserved_all_frames"] is True
    assert len(prop_res["output_frame_paths"]) == 5
    for p in prop_res["output_frame_paths"]:
        assert Path(p).exists()

    # REQ-05: VACE non-human structural guidance + native ComfyUI WanVaceToVideo workflows (1.3B + 14B GGUF)
    guides = build_non_human_structural_guides(
        source_frames_bgr=seq_vhs,
        output_dir=tmp_path / "vace_guides",
    )
    assert guides["uses_human_skeleton_assumption"] is False
    assert guides["guide_type"] == "non_human_structure_edge_luminance"
    assert len(guides["guide_frame_paths"]) == 5

    vace_1_3b = build_vace_comfyui_workflow(
        variant="wan21_vace_1.3b_fp16",
        reference_image_name="skekzok_complete_ref.png",
        control_video_name="funeral_727_729_struct.mp4",
        control_mask_name="funeral_727_729_mask.mp4",
        prompt="Authentic 1982 practical Jim Henson Skeksis puppet Ritual Master skekZok carrying ornate bronze funeral bier in dark torchlit stone corridor.",
        width=832,
        height=352,
        frame_length=49,
        output_prefix="smoke09_vace_1_3b",
        seed=109,
    )
    vace_14b = build_vace_comfyui_workflow(
        variant="wan21_vace_14b_gguf_offload",
        reference_image_name="skekzok_complete_ref.png",
        control_video_name="funeral_727_729_struct.mp4",
        control_mask_name="funeral_727_729_mask.mp4",
        prompt="Authentic 1982 practical Jim Henson Skeksis puppet Ritual Master skekZok carrying ornate bronze funeral bier in dark torchlit stone corridor.",
        width=832,
        height=352,
        frame_length=49,
        output_prefix="smoke09_vace_14b_gguf",
        seed=109,
    )
    assert vace_1_3b["meta"]["uses_human_skeleton_assumption"] is False
    assert vace_1_3b["meta"]["trim_to_exact_frames"] == 48
    assert any(n["class_type"] == "WanVaceToVideo" for n in vace_1_3b["prompt"].values())
    assert any(n["class_type"] == "TrimVideoLatent" for n in vace_1_3b["prompt"].values())
    assert any(n["class_type"] == "UnetLoaderGGUF" for n in vace_14b["prompt"].values())
    assert vace_14b["meta"]["cpu_offload_required_8gb"] is True

    # REQ-06: Standardized comparison artifacts, method matrix, restoration diagnostic label, and no fabricated GPU results
    comp = build_smoke09_comparison_artifacts(
        standard_canvas_size=(320, 136),
        panels=[
            ("ORIGINAL DC 728s", target_vhs),
            ("COMPLETE KEYFRAME (REQ-04)", kf_img),
        ],
        detail_crops={"head_costume": (64, 16, 110, 110), "bier_flame": (150, 14, 160, 118)},
        output_dir=tmp_path / "comparisons",
    )
    assert Path(comp["full_frame_sheet_path"]).exists()
    assert Path(comp["detail_crops_sheet_path"]).exists()

    readiness = create_smoke09_readiness_report(
        comfyui_dir=tmp_path / "ComfyUI",
        models_dir=tmp_path / "models",
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "readiness_out",
        baseline_hashes={"source": "abc123"},
        verified_catalogue_sha256="def456",
    )
    assert readiness["execution_state"] == "prepared_not_executed_gpu_reserved"
    assert readiness["gpu_execution_performed"] is False
    assert readiness["local_only"] is True
    assert readiness["external_uploads"] is False
    assert readiness["paid_apis"] is False
    assert readiness["automated_metrics_are_screening_only"] is True
    assert readiness["human_visual_review_required"] is True
    assert readiness["approval_gates"]["keyframe_approved_for_propagation"] is False
    assert readiness["approval_gates"]["approved_for_2s_reconstruction"] is False
    # Never fabricate or mark rendering-dependent requirements as passed!
    for req_id, req_state in readiness["rendering_dependent_requirements"].items():
        assert req_state["status"] == "pending_gpu_execution", f"{req_id} must not be marked passed before GPU execution"
    assert Path(readiness["report_json_path"]).exists()
    assert Path(readiness["report_md_path"]).exists()

    # REQ-07: Verify repository .gitignore excludes media, models, work, projects
    repo_root = Path(__file__).resolve().parents[1]
    git_excl = verify_git_exclusions(repo_root)
    assert git_excl["valid"] is True
    assert git_excl["missing_patterns"] == []
