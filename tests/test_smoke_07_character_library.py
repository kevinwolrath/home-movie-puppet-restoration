"""Frozen acceptance tests for Smoke 07 (Issue #11): canonical digital puppet library & identity-constrained reconstruction.

Requirements covered:
- REQ-01: Complete character inventory with stable IDs, aliases, evidence, coverage status, explicit unresolved flags.
- REQ-02: Canonical turnaround & detail sheets, coverage validator, explicit unavailability, synthetic views excluded from authoritative use.
- REQ-03: Asset decoding, master source hash, timestamp/frame index, crop/mask separation, original pixel preservation.
- REQ-04: Recurring prop and environment catalogue with equivalent provenance and coverage validation.
- REQ-05: Character/prop identification, retrieval, persistent shot-level tracking, explicit abstention, held-out confusion matrix, zero train/test leakage.
- REQ-06: Identity-constrained masked reconstruction consuming authoritative assets & masks, zero pixel change outside permitted masks before grading.
- REQ-07: Independent fidelity verification flagging wrong character, missing/extra character, altered geometry, and stone-like material substitution.
- REQ-08: Still benchmark deliverables (original, failed prior baseline, new candidate, identity overlays, canonical refs, equal-size master comparison) & video approval gate.
- REQ-09: Local telemetry, source & prior baseline hash preservation, no external uploads.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest


def _make_distinct_puppet_frame(
    *,
    width: int = 480,
    height: int = 202,
    bg_bgr: tuple[int, int, int] = (24, 22, 26),
    puppet_center: tuple[int, int] = (240, 105),
    body_bgr: tuple[int, int, int] = (45, 55, 175),
    accent_bgr: tuple[int, int, int] = (40, 195, 220),
    head_shape: str = "circle",
    prop_bar: bool = False,
) -> np.ndarray:
    """Render a deterministic synthetic puppet frame with distinct silhouette, colour, and texture."""
    img = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    # Subtle textured chamber background
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cx, cy = puppet_center

    # Ornate robed body
    cv2.ellipse(img, (cx, cy + 40), (48, 52), 0, 0, 360, body_bgr, -1)
    cv2.rectangle(img, (cx - 24, cy + 10), (cx + 24, cy + 72), accent_bgr, 3)
    for dy in range(18, 68, 12):
        cv2.line(img, (cx - 20, cy + dy), (cx + 20, cy + dy), accent_bgr, 2)

    # Distinct sculpted puppet head silhouette
    if head_shape == "circle":
        cv2.circle(img, (cx, cy - 18), 26, accent_bgr, -1)
        cv2.circle(img, (cx - 8, cy - 22), 5, (20, 20, 20), -1)
        cv2.circle(img, (cx + 8, cy - 22), 5, (20, 20, 20), -1)
    elif head_shape == "triangle":
        pts = np.array([[cx, cy - 48], [cx - 32, cy + 2], [cx + 32, cy + 2]], dtype=np.int32)
        cv2.fillPoly(img, [pts], accent_bgr)
        cv2.line(img, (cx - 30, cy - 12), (cx - 52, cy - 8), body_bgr, 6)
    else:
        cv2.rectangle(img, (cx - 28, cy - 44), (cx + 28, cy + 4), accent_bgr, -1)
        cv2.circle(img, (cx, cy - 20), 10, body_bgr, -1)

    if prop_bar:
        # Open-scrolled horizontal prop frame (simulating funeral bier railing + poles)
        cv2.line(img, (20, cy + 32), (width - 20, cy + 32), (55, 130, 175), 5)
        cv2.line(img, (150, cy + 54), (width - 60, cy + 54), (55, 130, 175), 4)
        for sx in range(175, width - 80, 36):
            cv2.circle(img, (sx, cy + 43), 9, (70, 165, 205), 2)
    return img


def _write_synthetic_mp4_from_frames(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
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
            "16",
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


def test_req01_02_03_04_inventory_turnaround_provenance_and_prop_catalogue(tmp_path: Path) -> None:
    """REQ-01..04: inventory completeness/unresolved flags, turnaround coverage, synthetic exclusion, asset hashes & prop catalogue."""
    from puppet_restore.character_library import (
        REQUIRED_DETAIL_VIEWS,
        REQUIRED_TURNAROUND_VIEWS,
        CharacterInventoryEntry,
        PropEnvironmentEntry,
        build_character_inventory,
        extract_canonical_asset,
        query_authoritative_assets,
        register_synthetic_asset,
        render_character_turnaround_sheet,
        validate_asset_registry,
    )
    from puppet_restore.media import compute_sha256

    # Build a synthetic 2-second master video with distinct puppet frames.
    f_char_a = _make_distinct_puppet_frame(body_bgr=(40, 45, 195), accent_bgr=(45, 195, 230), head_shape="triangle", prop_bar=True)
    f_char_b = _make_distinct_puppet_frame(body_bgr=(180, 60, 50), accent_bgr=(60, 210, 110), head_shape="circle", prop_bar=False)
    master_mp4 = _write_synthetic_mp4_from_frames(tmp_path / "master.mp4", [f_char_a] * 24 + [f_char_b] * 24, fps=24)
    master_sha_before = compute_sha256(master_mp4)

    # REQ-01: Inventory with principal, recurring, representative species, and explicitly unresolved identity.
    inventory_entries = [
        CharacterInventoryEntry(
            character_id="puppet_alpha",
            display_name="Puppet Alpha (Principal)",
            species_group="group_a",
            role="principal",
            aliases=["Alpha", "High Herald"],
            evidence=[{"source": "master", "timestamp_seconds": 0.2, "note": "Clear front/profile"}],
            coverage_status="partial",
            unresolved_flags=[],
            unavailable_views={
                "rear": "No unobstructed rear view in synthetic master",
                "mouth": "Mouth interior occluded in fixture",
                "hands": "Hands outside tight framing in fixture",
                "accessories": "Combined with costume ref",
                "material": "Covered by close-up costume crop",
                "right": "Only left profile observed",
                "three_quarter": "Not observed in fixture",
                "face_expression": "Covered by front view",
            },
        ),
        CharacterInventoryEntry(
            character_id="puppet_beta",
            display_name="Puppet Beta (Principal)",
            species_group="group_a",
            role="principal",
            aliases=["Beta"],
            evidence=[{"source": "master", "timestamp_seconds": 1.2}],
            coverage_status="partial",
            unresolved_flags=[],
            unavailable_views={
                v: "Unavailable in synthetic master"
                for v in (*REQUIRED_TURNAROUND_VIEWS, *REQUIRED_DETAIL_VIEWS)
                if v != "front"
            },
        ),
        CharacterInventoryEntry(
            character_id="villager_species_rep",
            display_name="Villager Species Representative Library",
            species_group="villagers",
            role="species_representative",
            aliases=["Chorus Villagers"],
            evidence=[{"source": "master", "timestamp_seconds": 1.5}],
            coverage_status="needs_mining",
            unresolved_flags=[],
            unavailable_views={},
        ),
        CharacterInventoryEntry(
            character_id="unresolved_bg_figure_01",
            display_name="Unresolved Background Figure 01",
            species_group="group_a",
            role="recurring",
            aliases=[],
            evidence=[{"source": "workprint", "timestamp_seconds": 15.0}],
            coverage_status="unresolved",
            unresolved_flags=["identity_ambiguous_in_dark_shadow"],
            unavailable_views={},
        ),
    ]
    inv_path = tmp_path / "manifests" / "character-inventory.json"
    inv = build_character_inventory(inventory_entries, inv_path)
    assert inv_path.exists()
    assert inv["human_review_required"] is True
    assert inv["unresolved_character_ids"] == ["unresolved_bg_figure_01"]

    # REQ-03: Extract observed master assets preserving original uncut pixels separately from derived crops/masks.
    lib_root = tmp_path / "asset_library"
    a_front = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="puppet_alpha",
        entity_kind="character",
        view="front",
        timestamp_seconds=0.25,
        crop_box=[170, 40, 140, 150],
        output_root=lib_root,
        lighting="warm_torch",
        costume_variant="ceremonial_robe",
    )
    a_left = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="puppet_alpha",
        entity_kind="character",
        view="left",
        timestamp_seconds=0.50,
        crop_box=[170, 40, 140, 150],
        output_root=lib_root,
        lighting="warm_torch",
        costume_variant="ceremonial_robe",
    )
    a_costume = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="puppet_alpha",
        entity_kind="character",
        view="costume",
        timestamp_seconds=0.60,
        crop_box=[180, 95, 120, 90],
        output_root=lib_root,
        lighting="warm_torch",
        costume_variant="ceremonial_robe",
    )
    b_front = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="puppet_beta",
        entity_kind="character",
        view="front",
        timestamp_seconds=1.25,
        crop_box=[170, 40, 140, 150],
        output_root=lib_root,
        lighting="neutral_studio",
        costume_variant="standard_robe",
    )

    # REQ-02: Synthetic/inferred view must be clearly labelled & excluded from authoritative reference use until approved!
    synth_img = tmp_path / "synth_rear.png"
    cv2.imwrite(str(synth_img), f_char_a[40:190, 170:310])
    a_synth_rear = register_synthetic_asset(
        entity_id="puppet_alpha",
        entity_kind="character",
        view="rear",
        source_image_path=synth_img,
        output_root=lib_root,
        generator_note="3D proxy inferred rear view",
        master_source_sha256=master_sha_before,
    )
    assert a_synth_rear.provenance_kind == "inferred_synthetic"
    assert a_synth_rear.approved_for_authoritative_use is False

    # REQ-04: Prop & environment catalogue with equivalent provenance and view coverage checks.
    props_envs = [
        PropEnvironmentEntry(
            entity_id="prop_ceremonial_bier",
            display_name="Ceremonial Funeral Bier",
            entity_kind="prop",
            required_views=["side_profile", "railing_detail"],
            unavailable_views={"railing_detail": "Covered by side profile crop in fixture"},
            evidence=[{"source": "master", "timestamp_seconds": 0.25}],
            coverage_status="partial",
        ),
        PropEnvironmentEntry(
            entity_id="env_stone_chamber",
            display_name="Carved Stone Chamber",
            entity_kind="environment",
            required_views=["wide_establishing"],
            unavailable_views={},
            evidence=[{"source": "master", "timestamp_seconds": 0.25}],
            coverage_status="complete",
        ),
    ]
    prop_asset = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="prop_ceremonial_bier",
        entity_kind="prop",
        view="side_profile",
        timestamp_seconds=0.25,
        crop_box=[20, 115, 440, 60],
        output_root=lib_root,
        lighting="warm_torch",
        costume_variant="bronze_scrolled",
    )
    env_asset = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="env_stone_chamber",
        entity_kind="environment",
        view="wide_establishing",
        timestamp_seconds=0.25,
        crop_box=[0, 0, 480, 202],
        output_root=lib_root,
        lighting="warm_torch",
        costume_variant="default",
    )

    all_assets = [a_front, a_left, a_costume, b_front, a_synth_rear, prop_asset, env_asset]

    # Verify observed vs derived separation & authoritative query exclusion of synthetic views.
    assert Path(a_front.original_frame_path) != Path(a_front.derived_crop_path)
    assert Path(a_front.mask_path).exists()
    assert a_front.master_source_sha256 == master_sha_before
    auth_alpha = query_authoritative_assets(all_assets, entity_id="puppet_alpha")
    assert all(a.provenance_kind == "observed_master" for a in auth_alpha)
    assert a_synth_rear.asset_id not in {a.asset_id for a in auth_alpha}

    # Validate full registry + coverage!
    validation = validate_asset_registry(inventory_entries, props_envs, all_assets)
    assert validation["valid"] is True, validation
    assert validation["hash_mismatches"] == []
    assert validation["missing_unacknowledged_views"] == {}

    # Render turnaround contact sheet for puppet_alpha and confirm it decodes.
    sheet_png = render_character_turnaround_sheet(
        entity_id="puppet_alpha",
        display_name="Puppet Alpha (Principal)",
        required_views=list(REQUIRED_TURNAROUND_VIEWS) + list(REQUIRED_DETAIL_VIEWS),
        unavailable_views=inventory_entries[0].unavailable_views,
        assets=all_assets,
        out_png=tmp_path / "sheets" / "puppet_alpha_turnaround.png",
    )
    assert sheet_png.exists()
    im = cv2.imread(str(sheet_png))
    assert im is not None and im.shape[0] > 100 and im.shape[1] > 100
    assert compute_sha256(master_mp4) == master_sha_before


def test_req05_identification_tracking_abstention_confusion_matrix_and_leakage_guard(tmp_path: Path) -> None:
    """REQ-05: curated unambiguous IDs, persistent tracking across frames, explicit abstention, held-out confusion matrix, no leakage."""
    from puppet_restore.character_library import (
        CanonicalIdentityIndex,
        HeldOutSample,
        ShotIdentityTracker,
        evaluate_identifier_on_held_out,
        extract_canonical_asset,
    )

    # Create 3 distinct characters (including two similar crimson/gold puppets with different silhouettes & accents)
    # and 1 completely unseen unknown character!
    f_a1 = _make_distinct_puppet_frame(body_bgr=(35, 45, 200), accent_bgr=(40, 200, 235), head_shape="triangle")
    f_a2 = _make_distinct_puppet_frame(body_bgr=(38, 48, 195), accent_bgr=(44, 195, 230), head_shape="triangle", puppet_center=(246, 105))
    f_b1 = _make_distinct_puppet_frame(body_bgr=(35, 160, 50), accent_bgr=(215, 185, 45), head_shape="circle")
    f_b2 = _make_distinct_puppet_frame(body_bgr=(38, 155, 55), accent_bgr=(210, 180, 50), head_shape="circle", puppet_center=(234, 107))
    f_c1 = _make_distinct_puppet_frame(body_bgr=(195, 55, 130), accent_bgr=(190, 220, 240), head_shape="square")
    f_c2 = _make_distinct_puppet_frame(body_bgr=(190, 58, 128), accent_bgr=(185, 215, 235), head_shape="square", puppet_center=(242, 104))
    # Unseen/unknown character (completely different uniform grey/blue texture)
    f_unk = _make_distinct_puppet_frame(bg_bgr=(120, 120, 120), body_bgr=(115, 120, 125), accent_bgr=(130, 130, 135), head_shape="circle")

    master_mp4 = _write_synthetic_mp4_from_frames(
        tmp_path / "master_id.mp4",
        [f_a1] * 12 + [f_b1] * 12 + [f_c1] * 12,
        fps=24,
    )
    lib_root = tmp_path / "lib"
    gallery = [
        extract_canonical_asset(master_mp4, "char_a", "character", "front", 0.1, [175, 45, 130, 145], lib_root),
        extract_canonical_asset(master_mp4, "char_b", "character", "front", 0.6, [175, 45, 130, 145], lib_root),
        extract_canonical_asset(master_mp4, "char_c", "character", "front", 1.1, [175, 45, 130, 145], lib_root),
    ]
    index = CanonicalIdentityIndex.from_assets(gallery)

    # Save held-out query crops (strictly distinct images/hashes from gallery!)
    q_dir = tmp_path / "held_out"
    q_dir.mkdir()
    qa_p, qb_p, qc_p, qu_p = q_dir / "qa.png", q_dir / "qb.png", q_dir / "qc.png", q_dir / "qu.png"
    cv2.imwrite(str(qa_p), f_a2[45:190, 181:311])
    cv2.imwrite(str(qb_p), f_b2[45:190, 169:299])
    cv2.imwrite(str(qc_p), f_c2[45:190, 177:307])
    cv2.imwrite(str(qu_p), f_unk[45:190, 175:305])

    # Partial occlusion test on char_a (bottom 30% occluded by black bar)
    occ_a = f_a2[45:190, 181:311].copy()
    occ_a[int(occ_a.shape[0] * 0.72) :, :] = 0
    qa_occ_p = q_dir / "qa_occ.png"
    cv2.imwrite(str(qa_occ_p), occ_a)

    held_out = [
        HeldOutSample(sample_id="s_a", image_path=qa_p, expected_entity_id="char_a"),
        HeldOutSample(sample_id="s_a_occ", image_path=qa_occ_p, expected_entity_id="char_a"),
        HeldOutSample(sample_id="s_b", image_path=qb_p, expected_entity_id="char_b"),
        HeldOutSample(sample_id="s_c", image_path=qc_p, expected_entity_id="char_c"),
        HeldOutSample(sample_id="s_unk", image_path=qu_p, expected_entity_id="UNKNOWN"),
    ]
    report = evaluate_identifier_on_held_out(index, held_out, min_similarity=0.65, min_margin=0.04)
    assert report["train_test_leakage_detected"] is False
    assert report["known_accuracy"] >= 0.75
    assert report["unknown_abstention_accuracy"] == 1.0
    assert "confusion_matrix" in report
    assert report["predictions"]["s_a"]["predicted_id"] == "char_a"
    assert report["predictions"]["s_b"]["predicted_id"] == "char_b"
    assert report["predictions"]["s_c"]["predicted_id"] == "char_c"
    assert report["predictions"]["s_unk"]["abstained"] is True
    assert report["predictions"]["s_unk"]["predicted_id"] == "UNKNOWN"

    # Leakage guard MUST fail if a gallery crop is fed back as held-out!
    with pytest.raises(ValueError, match="leakage"):
        evaluate_identifier_on_held_out(
            index,
            [HeldOutSample(sample_id="leak", image_path=Path(gallery[0].derived_crop_path), expected_entity_id="char_a")],
        )

    # Persistent shot-level tracking across 4 frames with 2 moving characters!
    tracker = ShotIdentityTracker(index=index, min_similarity=0.65, min_margin=0.04)
    track_history: list[dict[int, str]] = []
    for step in range(4):
        dx = step * 6
        dets = [
            {"bbox": [40 + dx, 40, 120, 140], "crop_bgr": f_a2[45:190, 181:311]},
            {"bbox": [260 + dx, 40, 120, 140], "crop_bgr": f_b2[45:190, 169:299]},
        ]
        tracked = tracker.update(frame_index=step, detections=dets)
        assert len(tracked) == 2
        track_history.append({t["track_id"]: t["entity_id"] for t in tracked})
    # Persistent IDs remain identical across all 4 frames!
    assert track_history[0] == track_history[1] == track_history[2] == track_history[3]
    assert set(track_history[0].values()) == {"char_a", "char_b"}

    # Manual override persistence test
    ov_path = tmp_path / "overrides.json"
    index.save_manual_override(ov_path, region_key="shot3_r1", entity_id="char_c", reviewer="tester", reason="Verified visually")
    loaded = index.load_manual_overrides(ov_path)
    assert loaded["shot3_r1"]["entity_id"] == "char_c"


def test_req06_07_08_09_masked_reconstruction_negative_fidelity_fixtures_and_still_benchmark(tmp_path: Path) -> None:
    """REQ-06..09: masked pixel preservation, negative fidelity fixtures, benchmark deliverables, video approval gate, baseline hashes."""
    from puppet_restore.character_library import extract_canonical_asset, register_synthetic_asset
    from puppet_restore.identity_reconstruct import (
        RegionAssignment,
        assert_smoke07_video_gate_approved,
        reconstruct_frame_identity_constrained,
        run_smoke07_still_benchmark,
        verify_reconstruction_fidelity,
        verify_unchanged_outside_mask,
    )
    from puppet_restore.media import compute_sha256

    f_char_a = _make_distinct_puppet_frame(body_bgr=(35, 45, 195), accent_bgr=(45, 200, 235), head_shape="triangle", prop_bar=True)
    f_char_b = _make_distinct_puppet_frame(body_bgr=(185, 55, 45), accent_bgr=(50, 215, 95), head_shape="circle", prop_bar=False)
    master_mp4 = _write_synthetic_mp4_from_frames(tmp_path / "master.mp4", [f_char_a] * 24 + [f_char_b] * 24, fps=24)
    dc_mp4 = _write_synthetic_mp4_from_frames(tmp_path / "dc.mp4", [f_char_a] * 24, fps=24)
    failed_s06_mp4 = _write_synthetic_mp4_from_frames(
        tmp_path / "smoke06_failed.mp4",
        [cv2.cvtColor(cv2.cvtColor(f_char_a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)] * 24,
        fps=24,
    )

    lib_root = tmp_path / "lib"
    a_ref = extract_canonical_asset(master_mp4, "char_a", "character", "front", 0.25, [170, 40, 140, 150], lib_root)
    b_ref = extract_canonical_asset(master_mp4, "char_b", "character", "front", 1.25, [170, 40, 140, 150], lib_root)
    prop_ref = extract_canonical_asset(master_mp4, "prop_bier", "prop", "side_profile", 0.25, [20, 125, 440, 45], lib_root)
    synth_png = tmp_path / "synth.png"
    cv2.imwrite(str(synth_png), f_char_a[40:190, 170:310])
    synth_ref = register_synthetic_asset("char_a", "character", "rear", synth_png, lib_root, "unapproved synth")

    # Masks for character A and prop bier
    h, w = f_char_a.shape[:2]
    mask_char = np.zeros((h, w), dtype=np.uint8)
    mask_char[45:185, 175:305] = 255
    mask_prop = np.zeros((h, w), dtype=np.uint8)
    mask_prop[128:168, 25:455] = 255
    mask_char_p = tmp_path / "mask_char.png"
    mask_prop_p = tmp_path / "mask_prop.png"
    cv2.imwrite(str(mask_char_p), mask_char)
    cv2.imwrite(str(mask_prop_p), mask_prop)

    assignments = [
        RegionAssignment(
            region_id="r_char_a",
            entity_id="char_a",
            entity_kind="character",
            bbox=[175, 45, 130, 140],
            mask_path=mask_char_p,
            view_hint="front",
            confidence=0.92,
            source="manual_override",
            prompt="Reconstruct char_a strictly from canonical ref",
            reference_asset_ids=[a_ref.asset_id],
        ),
        RegionAssignment(
            region_id="r_prop_bier",
            entity_id="prop_bier",
            entity_kind="prop",
            bbox=[25, 128, 430, 40],
            mask_path=mask_prop_p,
            view_hint="side_profile",
            confidence=0.90,
            source="manual_override",
            prompt="Preserve open-scrolled bier geometry",
            reference_asset_ids=[prop_ref.asset_id],
        ),
    ]

    # REQ-02/REQ-06: Must refuse unapproved synthetic asset in authoritative reconstruction!
    bad_assign = [
        RegionAssignment(
            region_id="r_bad",
            entity_id="char_a",
            entity_kind="character",
            bbox=[175, 45, 130, 140],
            mask_path=mask_char_p,
            view_hint="rear",
            confidence=0.9,
            source="manual_override",
            prompt="Bad synthetic ref",
            reference_asset_ids=[synth_ref.asset_id],
        )
    ]
    with pytest.raises(ValueError, match="unapproved|authoritative"):
        reconstruct_frame_identity_constrained(
            source_bgr=f_char_a,
            region_assignments=bad_assign,
            all_assets=[a_ref, b_ref, prop_ref, synth_ref],
            output_dir=tmp_path / "bad_run",
        )

    # REQ-06: Good masked reconstruction preserves pixels OUTSIDE permitted masks 100% unchanged!
    def test_region_reconstructor(
        region: RegionAssignment,
        src_bgr: np.ndarray,
        mask_u8: np.ndarray,
        ref_paths: list[Path],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        out = src_bgr.copy()
        # Slightly sharpen inside mask only
        blur = cv2.GaussianBlur(src_bgr, (3, 3), 0)
        sharp = cv2.addWeighted(src_bgr, 1.35, blur, -0.35, 0)
        out[mask_u8 > 0] = sharp[mask_u8 > 0]
        return out, {
            "backend": "local_test_masked_reconstructor",
            "peak_vram_mb": 2048.0,
            "runtime_seconds": 0.1,
            "consumed_inputs": [{"path": str(p.resolve()), "sha256": compute_sha256(p)} for p in ref_paths],
        }

    recon = reconstruct_frame_identity_constrained(
        source_bgr=f_char_a,
        region_assignments=assignments,
        all_assets=[a_ref, b_ref, prop_ref, synth_ref],
        output_dir=tmp_path / "good_run",
        region_reconstructor=test_region_reconstructor,
    )
    assert recon["outside_mask_preservation"]["passed"] is True
    assert recon["outside_mask_preservation"]["max_abs_diff_outside"] == 0
    assert recon["reference_traceability"]["all_traced_to_authoritative_registry"] is True
    assert set(recon["reference_traceability"]["consumed_asset_ids"]) == {a_ref.asset_id, prop_ref.asset_id}

    union_mask = np.maximum(mask_char, mask_prop)
    good_bgr = cv2.imread(recon["pre_grade_candidate_path"])
    assert good_bgr is not None
    assert verify_unchanged_outside_mask(f_char_a, good_bgr, union_mask)["passed"] is True

    # REQ-07: Frozen NEGATIVE fidelity fixtures MUST flag all 4 failure modes!
    all_obs = [a_ref, b_ref, prop_ref]
    # 1. Wrong character substituted into r_char_a (char_b pasted into char_a's mask!)
    wrong_char_img = f_char_a.copy()
    wrong_char_img[mask_char > 0] = f_char_b[mask_char > 0]
    f_wrong = verify_reconstruction_fidelity(f_char_a, wrong_char_img, assignments, all_obs, union_mask)
    assert f_wrong["automated_scores_are_screening_only"] is True
    assert "wrong_character_suspected" in f_wrong["flags"]
    assert f_wrong["passed_screening"] is False

    # 2a. Missing character (assigned mask wiped to flat dark background!)
    missing_img = f_char_a.copy()
    missing_img[mask_char > 0] = (24, 22, 26)
    f_missing = verify_reconstruction_fidelity(f_char_a, missing_img, assignments, all_obs, union_mask)
    assert "missing_character_suspected" in f_missing["flags"]
    assert f_missing["passed_screening"] is False

    # 2b. Extra hallucinated character outside permitted masks!
    extra_img = f_char_a.copy()
    cv2.circle(extra_img, (65, 65), 34, (40, 220, 250), -1)
    f_extra = verify_reconstruction_fidelity(f_char_a, extra_img, assignments, all_obs, union_mask)
    assert "extra_character_suspected" in f_extra["flags"]
    assert f_extra["passed_screening"] is False

    # 3. Altered prop geometry (open-scrolled bier replaced with solid blank block!)
    bad_geom_img = f_char_a.copy()
    bad_geom_img[mask_prop > 0] = (60, 120, 150)
    f_geom = verify_reconstruction_fidelity(f_char_a, bad_geom_img, assignments, all_obs, union_mask)
    assert "altered_geometry_suspected" in f_geom["flags"]
    assert f_geom["passed_screening"] is False

    # 4. Stone-like desaturated grey material substitution!
    stone_img = f_char_a.copy()
    gray_patch = cv2.cvtColor(cv2.cvtColor(f_char_a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    stone_img[mask_char > 0] = gray_patch[mask_char > 0]
    f_stone = verify_reconstruction_fidelity(f_char_a, stone_img, assignments, all_obs, union_mask)
    assert "stone_like_material_substitution" in f_stone["flags"]
    assert f_stone["passed_screening"] is False

    # Good candidate should pass screening cleanly!
    f_good = verify_reconstruction_fidelity(f_char_a, good_bgr, assignments, all_obs, union_mask)
    assert f_good["passed_screening"] is True
    assert f_good["flags"] == []

    # REQ-08 & REQ-09: Full still benchmark deliverables + video gate refusal + baseline hash preservation!
    baseline_f = tmp_path / "smoke06_baseline.mp4"
    baseline_f.write_bytes(b"smoke06-baseline")
    baselines = {"smoke06_recon": {"path": str(baseline_f), "sha256": compute_sha256(baseline_f)}}

    bench = run_smoke07_still_benchmark(
        directors_cut_path=dc_mp4,
        failed_smoke06_path=failed_s06_mp4,
        master_comparison_frame_path=Path(a_ref.original_frame_path),
        target_frame_index=6,
        target_dc_timestamp_seconds=728.0,
        region_assignments=assignments,
        all_assets=[a_ref, b_ref, prop_ref, synth_ref],
        output_dir=tmp_path / "smoke07_bench",
        baseline_outputs_to_verify=baselines,
        region_reconstructor=test_region_reconstructor,
    )
    for key in (
        "original_frame",
        "failed_smoke06_frame",
        "new_candidate_frame",
        "identity_labeled_overlay",
        "canonical_references_panel",
        "comparison_orig_smoke06_smoke07",
        "comparison_master_equal_size",
        "benchmark_report",
        "approval_gate",
        "markdown_report",
    ):
        p = Path(bench["artifacts"][key])
        assert p.exists(), f"Missing Smoke 07 deliverable {key}: {p}"
        assert p.stat().st_size > 0

    assert bench["baseline_regression_check"]["all_unchanged"] is True
    assert bench["telemetry"]["local_only"] is True
    assert bench["telemetry"]["external_uploads"] is False

    # REQ-08: Video generation MUST be refused before explicit human approval!
    gate_path = Path(bench["artifacts"]["approval_gate"])
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_data["approved_for_video_generation"] is False
    with pytest.raises(PermissionError, match="approval"):
        assert_smoke07_video_gate_approved(gate_path)
