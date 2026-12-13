"""Frozen acceptance tests for Smoke 08 (Issue #14): Emperor's funeral still PoC using corrected canonical assets.

Requirements covered:
- REQ-01: Decode target frame at 728s, record exact frame index/timestamp/source hash, match Smoke 07 target, preserve source & prior hashes.
- REQ-02: Every visible character has a region/mask and canonical ID or explicit unknown; evidence required; unknown never silently substituted.
- REQ-03: Every consumed reference resolves to an observed, corrected master asset with matching entity_id and SHA-256; reject stale/misassigned/synthetic.
- REQ-04: Produce >= 2 genuinely distinct reconstruction candidates (pose-aligned master composite + reference-conditioned masked synthesis/hybrid);
          match master canvas dimensions, align masks, preserve protected outside-mask & unknown-region pixels bit-for-bit before optional grading.
- REQ-05: Deliver original, Smoke 06 failure, Smoke 07 result, new candidates, equal-size master comparison, identity overlay, consumed-reference panel,
          and approval gate (default false) refusing unapproved video execution.
- REQ-06: Enforce staged 2s -> 5s -> 30s video approval gates and rational timing/audio/track-ID checks (no unapproved video execution).
- REQ-07: Local-only telemetry (VRAM, runtime, workflow/model/checkpoint paths), source & prior hash preservation, zero external uploads.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


def _make_puppet_scene_frame(
    *,
    width: int = 640,
    height: int = 270,
    head_bgr: tuple[int, int, int] = (95, 130, 155),
    spire_bgr: tuple[int, int, int] = (55, 85, 180),
    bier_bgr: tuple[int, int, int] = (55, 135, 185),
    blur_vhs: bool = False,
) -> np.ndarray:
    """Create a deterministic synthetic funeral-like scene with puppet head, curved spire, bier, pole, and flame."""
    img = np.full((height, width, 3), (20, 22, 26), dtype=np.uint8)
    rng = np.random.default_rng(77)
    noise = rng.integers(-5, 6, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Puppet head in left profile (x ~ 160..280, y ~ 70..145)
    cv2.ellipse(img, (215, 112), (46, 24), -8, 0, 360, head_bgr, -1)
    cv2.circle(img, (226, 104), 6, (25, 25, 30), -1)
    cv2.circle(img, (228, 102), 2, (215, 225, 240), -1)
    # Upward-curving spire finial
    spire_pts = np.array([[235, 92], [250, 62], [258, 52], [244, 96]], dtype=np.int32)
    cv2.fillPoly(img, [spire_pts], spire_bgr)

    # Shadowed unknown rear pallbearer shape (x ~ 320..395, y ~ 130..175)
    cv2.ellipse(img, (358, 154), (32, 18), 0, 0, 360, (44, 42, 46), -1)

    # Ornate funeral bier prow + open scrolled railing (x ~ 170..470, y ~ 110..260)
    cv2.rectangle(img, (180, 155), (310, 240), bier_bgr, 3)
    for sx in range(320, 460, 28):
        cv2.circle(img, (sx, 200), 10, bier_bgr, 2)

    # Carrying pole (x ~ 0..175, y ~ 175..235)
    cv2.line(img, (8, 192), (175, 210), (70, 95, 125), 7)

    # Lit fire brazier flame (x ~ 470..600, y ~ 10..175)
    flame_pts = np.array([[535, 20], [490, 165], [585, 165]], dtype=np.int32)
    cv2.fillPoly(img, [flame_pts], (90, 215, 255))

    if blur_vhs:
        img = cv2.GaussianBlur(img, (7, 7), 2.2)
    return img


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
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
            "14",
            "-preset",
            "ultrafast",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _build_synthetic_smoke08_fixture(tmp_path: Path) -> dict[str, Any]:
    from puppet_restore.character_library import (
        CharacterInventoryEntry,
        PropEnvironmentEntry,
        build_character_inventory,
        extract_canonical_asset,
        register_synthetic_asset,
    )
    from puppet_restore.media import compute_sha256

    f_master = _make_puppet_scene_frame(blur_vhs=False)
    f_dc = _make_puppet_scene_frame(blur_vhs=True)
    f_s06 = cv2.cvtColor(cv2.cvtColor(f_dc, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    f_s07 = cv2.GaussianBlur(f_dc, (3, 3), 0.8)

    master_mp4 = _write_mp4(tmp_path / "good-quality-master.mp4", [f_master] * 24, fps=24)
    dc_mp4 = _write_mp4(tmp_path / "original-30s.mp4", [f_dc] * 24, fps=24)
    s06_mp4 = _write_mp4(tmp_path / "reconstructed-30s.mp4", [f_s06] * 24, fps=24)
    s07_orig_png = tmp_path / "s07_original_frame.png"
    s07_cand_png = tmp_path / "s07_new_candidate_frame.png"
    # Extract frame 6 from dc_mp4 so Smoke 07 original matches decoded dc_mp4 frame 6 exactly
    cap = cv2.VideoCapture(str(dc_mp4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
    ok, f_dc_dec = cap.read()
    cap.release()
    assert ok and f_dc_dec is not None
    cv2.imwrite(str(s07_orig_png), f_dc_dec)
    cv2.imwrite(str(s07_cand_png), f_s07)

    lib_root = tmp_path / "asset_library"
    a_zok_left = extract_canonical_asset(
        master_mp4,
        "skeksis_ritual_master_skekzok",
        "character",
        "left",
        0.25,
        [155, 65, 130, 95],
        lib_root,
        asset_id="skeksis_ritual_master_skekzok__left__2430s",
    )
    a_zok_spire = extract_canonical_asset(
        master_mp4,
        "skeksis_ritual_master_skekzok",
        "character",
        "face_expression",
        0.50,
        [155, 45, 130, 115],
        lib_root,
        asset_id="skeksis_ritual_master_skekzok__face_expression__1092s",
    )
    a_ekt_other = extract_canonical_asset(
        master_mp4,
        "skeksis_ornamentalist_skekekt",
        "character",
        "left",
        0.25,
        [10, 10, 80, 80],
        lib_root,
        asset_id="skeksis_ornamentalist_skekekt__left__2333_5s",
    )
    a_bier = extract_canonical_asset(
        master_mp4,
        "prop_funeral_bier",
        "prop",
        "wide_deathbed",
        0.25,
        [170, 140, 300, 115],
        lib_root,
        asset_id="prop_funeral_bier__wide_deathbed__738s",
    )
    a_flame = extract_canonical_asset(
        master_mp4,
        "prop_brazier_flame",
        "prop",
        "lit_brazier_flame",
        0.25,
        [475, 15, 120, 160],
        lib_root,
        asset_id="prop_brazier_flame__lit_brazier_flame__2360s",
    )
    synth_src = tmp_path / "synth_tmp.png"
    cv2.imwrite(str(synth_src), f_master[65:160, 155:285])
    a_synth = register_synthetic_asset(
        "skeksis_ritual_master_skekzok",
        "character",
        "rear_proxy",
        synth_src,
        lib_root,
        "unapproved synthetic proxy",
        master_source_sha256=compute_sha256(master_mp4),
        approved=False,
    )

    inv_entries = [
        CharacterInventoryEntry(
            character_id="skeksis_ritual_master_skekzok",
            display_name="Ritual Master / High Priest (skekZok)",
            species_group="skeksis",
            role="principal",
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Left profile beak and upward-curving spire match DC 728s",
        ),
        CharacterInventoryEntry(
            character_id="unresolved_funeral_rear_pallbearer_01",
            display_name="Unresolved Funeral Rear Pallbearer",
            species_group="skeksis",
            role="recurring",
            coverage_status="unresolved",
            unresolved_flags=["vhs_blur"],
            identity_review_state="unknown",
            identity_review_basis="unresolved_vhs_blur",
            identity_review_evidence="Shadowed rear figure retained as unknown",
        ),
    ]
    inv_path = tmp_path / "manifests" / "smoke-07-character-inventory.json"
    build_character_inventory(inv_entries, inv_path)

    props_envs = [
        PropEnvironmentEntry(
            entity_id="prop_funeral_bier",
            display_name="Funeral Bier",
            entity_kind="prop",
            required_views=["wide_deathbed"],
        ),
        PropEnvironmentEntry(
            entity_id="prop_brazier_flame",
            display_name="Brazier Flame",
            entity_kind="prop",
            required_views=["lit_brazier_flame"],
        ),
    ]

    all_assets = [a_zok_left, a_zok_spire, a_ekt_other, a_bier, a_flame, a_synth]
    reg_path = tmp_path / "manifests" / "smoke-07-asset-registry.json"
    from dataclasses import asdict

    reg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "inventory_path": str(inv_path.resolve()),
                "props_and_environments": [asdict(p) for p in props_envs],
                "assets": [asdict(a) for a in all_assets],
                "catalogue_audit": {"valid": True},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    h, w = f_dc_dec.shape[:2]
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    m_zok = np.zeros((h, w), dtype=np.uint8)
    m_zok[50:155, 160:275] = 255
    m_unk = np.zeros((h, w), dtype=np.uint8)
    m_unk[130:178, 320:398] = 255
    m_bier = np.zeros((h, w), dtype=np.uint8)
    m_bier[150:250, 175:465] = 255
    m_flame = np.zeros((h, w), dtype=np.uint8)
    m_flame[15:175, 480:595] = 255

    p_m_zok = masks_dir / "mask_zok.png"
    p_m_unk = masks_dir / "mask_unk.png"
    p_m_bier = masks_dir / "mask_bier.png"
    p_m_flame = masks_dir / "mask_flame.png"
    cv2.imwrite(str(p_m_zok), m_zok)
    cv2.imwrite(str(p_m_unk), m_unk)
    cv2.imwrite(str(p_m_bier), m_bier)
    cv2.imwrite(str(p_m_flame), m_flame)

    return {
        "master_mp4": master_mp4,
        "dc_mp4": dc_mp4,
        "s06_mp4": s06_mp4,
        "s07_orig_png": s07_orig_png,
        "s07_cand_png": s07_cand_png,
        "reg_path": reg_path,
        "inv_path": inv_path,
        "all_assets": all_assets,
        "assets_by_id": {a.asset_id: a for a in all_assets},
        "masks": {"zok": p_m_zok, "unk": p_m_unk, "bier": p_m_bier, "flame": p_m_flame},
        "canvas_shape": (h, w),
    }


def test_req01_02_03_target_frame_identity_evidence_and_strict_reference_validation(tmp_path: Path) -> None:
    """REQ-01..03: exact target frame match, unknown preservation, reject stale/misassigned/synthetic refs."""
    from puppet_restore.smoke08_poc import (
        Smoke08RegionSpec,
        extract_smoke08_target_frame,
        validate_smoke08_consumed_references,
        validate_smoke08_region_assignments,
    )

    fx = _build_synthetic_smoke08_fixture(tmp_path)

    # REQ-01: Decode exact frame 6 and assert it matches Smoke 07 target frame
    decoded = extract_smoke08_target_frame(
        directors_cut_path=fx["dc_mp4"],
        target_frame_index=6,
        target_dc_timestamp_seconds=728.0,
        smoke07_original_frame_path=fx["s07_orig_png"],
        crop_dc_active=False,
    )
    assert decoded["target_frame_index"] == 6
    assert decoded["target_dc_timestamp_seconds"] == 728.0
    assert decoded["matches_smoke07_target"] is True
    assert len(decoded["source_sha256"]) == 64

    # REQ-02: Valid regions including explicit unknown with preserve_source_only=True
    good_regions = [
        Smoke08RegionSpec(
            region_id="r_front_skeksis_ritual_master",
            entity_id="skeksis_ritual_master_skekzok",
            entity_kind="character",
            identity_status="confirmed",
            evidence="Matched skekZok left profile (2430s) and curved spire (1092s) across DC 728-756s.",
            bbox=[160, 50, 115, 105],
            mask_path=fx["masks"]["zok"],
            view_hint="left",
            prompt="Authentic 1982 skekZok physical puppet head",
            reference_asset_ids=[
                "skeksis_ritual_master_skekzok__left__2430s",
                "skeksis_ritual_master_skekzok__face_expression__1092s",
            ],
            preserve_source_only=False,
        ),
        Smoke08RegionSpec(
            region_id="r_rear_pallbearer_unknown",
            entity_id="unresolved_funeral_rear_pallbearer_01",
            entity_kind="character",
            identity_status="unknown",
            evidence="Shadowed rear figure behind bier prow; retained as unknown source evidence.",
            bbox=[320, 130, 78, 48],
            mask_path=fx["masks"]["unk"],
            view_hint="unknown",
            prompt="",
            reference_asset_ids=[],
            preserve_source_only=True,
        ),
        Smoke08RegionSpec(
            region_id="r_prop_funeral_bier",
            entity_id="prop_funeral_bier",
            entity_kind="prop",
            identity_status="confirmed",
            evidence="Emperor's funeral bier scrollwork and open railing.",
            bbox=[175, 150, 290, 100],
            mask_path=fx["masks"]["bier"],
            view_hint="wide_deathbed",
            prompt="Ornate tarnished bronze bier",
            reference_asset_ids=["prop_funeral_bier__wide_deathbed__738s"],
            preserve_source_only=False,
        ),
    ]
    r_check = validate_smoke08_region_assignments(good_regions, canvas_shape=fx["canvas_shape"])
    assert r_check["valid"] is True, r_check

    # REQ-02 negative: silently editing an unknown character region or omitting evidence MUST fail!
    bad_unknown = Smoke08RegionSpec(
        region_id="r_bad_unk",
        entity_id="unresolved_funeral_rear_pallbearer_01",
        entity_kind="character",
        identity_status="unknown",
        evidence="Unknown figure",
        bbox=[320, 130, 78, 48],
        mask_path=fx["masks"]["unk"],
        view_hint="front",
        prompt="Replace with known Skeksis",
        reference_asset_ids=["skeksis_ritual_master_skekzok__left__2430s"],
        preserve_source_only=False,
    )
    bad_r_check = validate_smoke08_region_assignments([bad_unknown], canvas_shape=fx["canvas_shape"])
    assert bad_r_check["valid"] is False

    # REQ-03: Corrected registry reference validation MUST pass for matching observed assets
    ref_ok = validate_smoke08_consumed_references(good_regions, registry_path=fx["reg_path"])
    assert ref_ok["valid"] is True, ref_ok

    # REQ-03 negative 1: misassigned character reference (feeding skekEkt into skekZok) MUST fail!
    bad_char_ref = Smoke08RegionSpec(
        region_id="r_wrong_ref",
        entity_id="skeksis_ritual_master_skekzok",
        entity_kind="character",
        identity_status="confirmed",
        evidence="Test wrong character ref",
        bbox=[160, 50, 115, 105],
        mask_path=fx["masks"]["zok"],
        view_hint="left",
        prompt="test",
        reference_asset_ids=["skeksis_ornamentalist_skekekt__left__2333_5s"],
        preserve_source_only=False,
    )
    assert validate_smoke08_consumed_references([bad_char_ref], registry_path=fx["reg_path"])["valid"] is False

    # REQ-03 negative 2: unapproved synthetic asset MUST fail!
    bad_synth_ref = Smoke08RegionSpec(
        region_id="r_synth_ref",
        entity_id="skeksis_ritual_master_skekzok",
        entity_kind="character",
        identity_status="confirmed",
        evidence="Test synthetic ref",
        bbox=[160, 50, 115, 105],
        mask_path=fx["masks"]["zok"],
        view_hint="rear_proxy",
        prompt="test",
        reference_asset_ids=[fx["all_assets"][-1].asset_id],
        preserve_source_only=False,
    )
    assert validate_smoke08_consumed_references([bad_synth_ref], registry_path=fx["reg_path"])["valid"] is False


def test_req04_05_06_07_distinct_candidates_protected_pixels_deliverables_and_staged_gates(tmp_path: Path) -> None:
    """REQ-04..07: >=2 distinct candidates, 0 outside-mask diff, all review panels, staged video gates, telemetry & hashes."""
    from puppet_restore.media import compute_sha256
    from puppet_restore.smoke08_poc import (
        PoseCompositeAlignment,
        Smoke08RegionSpec,
        assert_smoke08_video_stage_approved,
        run_smoke08_still_poc,
        validate_smoke08_video_stage_spec,
    )

    fx = _build_synthetic_smoke08_fixture(tmp_path)
    master_sha_before = compute_sha256(fx["master_mp4"])
    dc_sha_before = compute_sha256(fx["dc_mp4"])
    s06_sha_before = compute_sha256(fx["s06_mp4"])
    s07_sha_before = compute_sha256(fx["s07_cand_png"])

    regions = [
        Smoke08RegionSpec(
            region_id="r_front_skeksis_ritual_master",
            entity_id="skeksis_ritual_master_skekzok",
            entity_kind="character",
            identity_status="confirmed",
            evidence="Matched skekZok left profile (2430s) and spire (1092s).",
            bbox=[160, 50, 115, 105],
            mask_path=fx["masks"]["zok"],
            view_hint="left",
            prompt="Authentic 1982 skekZok physical puppet head in left profile",
            reference_asset_ids=[
                "skeksis_ritual_master_skekzok__left__2430s",
                "skeksis_ritual_master_skekzok__face_expression__1092s",
            ],
            preserve_source_only=False,
            pose_alignment=PoseCompositeAlignment(
                primary_asset_id="skeksis_ritual_master_skekzok__left__2430s",
                src_landmarks=[[25.0, 48.0], [72.0, 38.0], [60.0, 70.0]],
                dst_landmarks=[[180.0, 112.0], [226.0, 104.0], [216.0, 134.0]],
                secondary_asset_id="skeksis_ritual_master_skekzok__face_expression__1092s",
                secondary_src_landmarks=[[80.0, 48.0], [95.0, 18.0], [102.0, 8.0]],
                secondary_dst_landmarks=[[235.0, 92.0], [250.0, 62.0], [258.0, 52.0]],
            ),
        ),
        Smoke08RegionSpec(
            region_id="r_rear_pallbearer_unknown",
            entity_id="unresolved_funeral_rear_pallbearer_01",
            entity_kind="character",
            identity_status="unknown",
            evidence="Shadowed rear figure retained as unknown source evidence.",
            bbox=[320, 130, 78, 48],
            mask_path=fx["masks"]["unk"],
            view_hint="unknown",
            prompt="",
            reference_asset_ids=[],
            preserve_source_only=True,
        ),
        Smoke08RegionSpec(
            region_id="r_prop_funeral_bier",
            entity_id="prop_funeral_bier",
            entity_kind="prop",
            identity_status="confirmed",
            evidence="Ornate funeral bier and open scrollwork.",
            bbox=[175, 150, 290, 100],
            mask_path=fx["masks"]["bier"],
            view_hint="wide_deathbed",
            prompt="Ornate bronze scrollwork",
            reference_asset_ids=["prop_funeral_bier__wide_deathbed__738s"],
            preserve_source_only=False,
        ),
        Smoke08RegionSpec(
            region_id="r_prop_brazier_flame",
            entity_id="prop_brazier_flame",
            entity_kind="prop",
            identity_status="confirmed",
            evidence="Practical studio brazier flame.",
            bbox=[480, 15, 115, 160],
            mask_path=fx["masks"]["flame"],
            view_hint="lit_brazier_flame",
            prompt="Flickering orange flame",
            reference_asset_ids=["prop_brazier_flame__lit_brazier_flame__2360s"],
            preserve_source_only=False,
        ),
    ]

    # Deterministic local test synthesizer for Candidate B (distinct from Candidate A!)
    def _test_synthesizer(
        region: Smoke08RegionSpec,
        anchor_bgr: np.ndarray,
        mask_u8: np.ndarray,
        ref_paths: list[Path],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        out = anchor_bgr.copy()
        # Apply distinct contrast & warm relighting inside mask only
        boosted = np.clip(anchor_bgr.astype(np.float32) * np.array([0.92, 1.04, 1.12]) + 6.0, 0, 255).astype(np.uint8)
        out[mask_u8 > 0] = boosted[mask_u8 > 0]
        return out, {
            "backend": "local_test_conditioned_synthesizer",
            "model_checkpoint": "flux-2-klein-base-4b-fp8.safetensors",
            "workflow_path": str((tmp_path / "wf.json").resolve()),
            "peak_vram_mb": 4096.0,
            "runtime_seconds": 0.15,
            "consumed_inputs": [{"path": str(p.resolve()), "sha256": compute_sha256(p)} for p in ref_paths],
        }

    baselines = {
        "master": {"path": str(fx["master_mp4"]), "sha256": master_sha_before},
        "dc_30s": {"path": str(fx["dc_mp4"]), "sha256": dc_sha_before},
        "smoke06": {"path": str(fx["s06_mp4"]), "sha256": s06_sha_before},
        "smoke07": {"path": str(fx["s07_cand_png"]), "sha256": s07_sha_before},
    }

    report = run_smoke08_still_poc(
        directors_cut_path=fx["dc_mp4"],
        failed_smoke06_path=fx["s06_mp4"],
        prior_smoke07_frame_path=fx["s07_cand_png"],
        smoke07_original_frame_path=fx["s07_orig_png"],
        master_comparison_frame_path=Path(fx["assets_by_id"]["skeksis_ritual_master_skekzok__left__2430s"].original_frame_path),
        registry_path=fx["reg_path"],
        target_frame_index=6,
        target_dc_timestamp_seconds=728.0,
        regions=regions,
        output_dir=tmp_path / "smoke08_out",
        baseline_outputs_to_verify=baselines,
        conditioned_synthesizer=_test_synthesizer,
        crop_dc_active=False,
    )

    # REQ-04: At least 2 genuinely distinct candidates, matching canvas, 0 outside-mask diff & unknown region preserved!
    cands = report["candidates"]
    assert "candidate_a_pose_aligned_composite" in cands
    assert "candidate_b_hybrid_flux2" in cands
    assert report["candidate_distinctness"]["genuinely_distinct"] is True
    assert report["candidate_distinctness"]["mean_abs_diff_inside_masks"] > 1.0

    for cname, cdata in cands.items():
        assert cdata["outside_mask_preservation"]["passed"] is True, cname
        assert cdata["outside_mask_preservation"]["max_abs_diff_outside"] == 0, cname
        assert cdata["unknown_region_preservation"]["passed"] is True, cname
        assert cdata["unknown_region_preservation"]["max_abs_diff_unknown"] == 0, cname
        im = cv2.imread(cdata["final_path"])
        assert im is not None and im.shape[:2] == fx["canvas_shape"]

    # REQ-05: All deliverables present + approval gate defaults to False + video refused!
    assert report["human_visual_review_required"] is True
    assert report["automated_checks_cannot_grant_visual_approval"] is True
    for key in (
        "original_frame",
        "failed_smoke06_frame",
        "prior_smoke07_frame",
        "comparison_all_candidates",
        "comparison_head_bier_zoom",
        "comparison_master_equal_size",
        "identity_labeled_overlay",
        "canonical_references_panel",
        "report_json",
        "report_md",
        "approval_gate",
    ):
        p = Path(report["artifacts"][key])
        assert p.exists() and p.stat().st_size > 0, f"Missing deliverable {key}: {p}"

    gate_p = Path(report["artifacts"]["approval_gate"])
    gate_data = json.loads(gate_p.read_text(encoding="utf-8"))
    assert gate_data["approved_for_video_generation"] is False
    assert gate_data["stage_2s_approved"] is False
    assert gate_data["stage_5s_approved"] is False
    assert gate_data["stage_30s_approved"] is False

    # REQ-06: Video execution MUST refuse unapproved stages (2s, 5s, 30s)
    with pytest.raises(PermissionError):
        assert_smoke08_video_stage_approved(gate_p, stage="2s")
    with pytest.raises(PermissionError):
        assert_smoke08_video_stage_approved(gate_p, stage="5s")
    with pytest.raises(PermissionError):
        assert_smoke08_video_stage_approved(gate_p, stage="30s")

    # Rational stage timing/audio/track validation check
    spec_ok = validate_smoke08_video_stage_spec(
        stage="2s",
        fps_num=24000,
        fps_den=1001,
        frame_count=48,
        source_audio_aligned=True,
        track_ids=[1],
        reference_asset_ids=["skeksis_ritual_master_skekzok__left__2430s"],
    )
    assert spec_ok["valid"] is True

    # REQ-07: Local-only telemetry & all source/prior hashes unchanged!
    assert report["telemetry"]["local_only"] is True
    assert report["telemetry"]["external_uploads"] is False
    assert report["baseline_regression_check"]["all_unchanged"] is True
    assert compute_sha256(fx["master_mp4"]) == master_sha_before
    assert compute_sha256(fx["dc_mp4"]) == dc_sha_before
    assert compute_sha256(fx["s06_mp4"]) == s06_sha_before
    assert compute_sha256(fx["s07_cand_png"]) == s07_sha_before
