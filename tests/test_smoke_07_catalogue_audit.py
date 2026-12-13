"""Frozen acceptance tests for Dark Crystal character catalogue audit and correction (REQ-01..REQ-06).

Requirements covered:
- REQ-01: Every observed reference resolves to an existing source file, timestamp, and valid crop coordinates;
          representative crops reproduced from the source match stored references.
- REQ-02: Flag identical or unexplained overlapping/duplicate character crops assigned to different named characters;
          shared source frames with distinct non-overlapping crops are allowed.
- REQ-03: Every catalogue entry has an explicit identity review state (confirmed, uncertain, unknown);
          automated similarity scores alone must never establish confirmed identity.
- REQ-04: Distinguish missing views as not_yet_extracted, occluded_in_reviewed_frames, or not_found_in_reviewed_ranges;
          forbid unsupported blanket claims that a view does not exist anywhere in the film.
- REQ-05: Every reference sheet and compact overview is regenerated from its corrected manifest;
          labels, timestamps, crop paths, review states, and view statuses must agree; synthetic images
          are kept separate and never serve as identity evidence.
- REQ-06: Original media remains unchanged, existing outputs remain recoverable, and no media is uploaded externally.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _make_two_character_frame(
    *,
    width: int = 640,
    height: int = 270,
    left_bgr: tuple[int, int, int] = (40, 50, 190),
    right_bgr: tuple[int, int, int] = (180, 140, 45),
) -> np.ndarray:
    """Create a deterministic frame containing two visually distinct puppets side by side."""
    img = np.full((height, width, 3), (22, 20, 26), dtype=np.uint8)
    rng = np.random.default_rng(123)
    noise = rng.integers(-5, 6, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Left puppet (x ~ 60..240)
    cv2.ellipse(img, (150, 175), (62, 72), 0, 0, 360, left_bgr, -1)
    cv2.circle(img, (150, 95), 42, (55, 200, 235), -1)
    cv2.circle(img, (136, 88), 7, (15, 15, 20), -1)
    cv2.circle(img, (164, 88), 7, (15, 15, 20), -1)

    # Right puppet (x ~ 400..580)
    cv2.ellipse(img, (490, 175), (66, 70), 0, 0, 360, right_bgr, -1)
    pts = np.array([[490, 48], [442, 125], [538, 125]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (95, 215, 115))
    cv2.circle(img, (490, 95), 9, (30, 30, 35), -1)
    return img


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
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


def test_req01_observed_reference_provenance_and_source_crop_reproduction(tmp_path: Path) -> None:
    """REQ-01: observed refs resolve to source, timestamp, valid crop_box, and reproduce stored crops."""
    from puppet_restore.character_library import (
        CharacterInventoryEntry,
        audit_character_catalogue,
        extract_canonical_asset,
        reproduce_and_compare_observed_crops,
    )

    f0 = _make_two_character_frame()
    master_mp4 = _write_synthetic_video(tmp_path / "master.mp4", [f0] * 36, fps=24)
    lib_root = tmp_path / "asset_library"

    rec_a = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="char_left",
        entity_kind="character",
        view="front",
        timestamp_seconds=0.5,
        crop_box=[70, 40, 160, 210],
        output_root=lib_root,
        asset_id="char_left__front__0_5s",
    )

    # Exact reproduction from source video must succeed with zero/near-zero diff.
    repro = reproduce_and_compare_observed_crops([rec_a], sample_limit=5, scratch_dir=tmp_path / "repro")
    assert repro["all_matched"] is True, repro
    assert repro["checked_count"] == 1
    assert repro["mismatches"] == []

    # Tampering with stored crop pixels must be caught immediately by reproduction check.
    crop_im = cv2.imread(rec_a.derived_crop_path)
    assert crop_im is not None
    crop_im[10:60, 10:60] = (0, 255, 0)
    cv2.imwrite(rec_a.derived_crop_path, crop_im)
    bad_repro = reproduce_and_compare_observed_crops([rec_a], sample_limit=5, scratch_dir=tmp_path / "repro_bad")
    assert bad_repro["all_matched"] is False
    assert len(bad_repro["mismatches"]) == 1

    # Invalid/out-of-bounds crop coordinates must fail audit.
    rec_oob = extract_canonical_asset(
        master_path=master_mp4,
        entity_id="char_right",
        entity_kind="character",
        view="front",
        timestamp_seconds=0.5,
        crop_box=[410, 40, 160, 210],
        output_root=lib_root,
        asset_id="char_right__front__0_5s",
    )
    rec_oob.crop_box = [600, 40, 200, 210]  # extends past width 640
    inv = [
        CharacterInventoryEntry(
            character_id="char_right",
            display_name="Char Right",
            species_group="group_a",
            role="recurring",
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Distinctive triangular green head and ochre torso",
        )
    ]
    audit = audit_character_catalogue(inv, [], [rec_oob])
    assert audit["req01_provenance_passed"] is False
    assert any("crop_box" in err for err in audit["req01_errors"])


def test_req02_cross_character_duplicate_detection_allows_shared_frames(tmp_path: Path) -> None:
    """REQ-02: shared source frames with distinct crops pass; identical or overlapping cross-character crops fail."""
    from puppet_restore.character_library import (
        CharacterInventoryEntry,
        audit_character_catalogue,
        extract_canonical_asset,
    )

    f0 = _make_two_character_frame()
    master_mp4 = _write_synthetic_video(tmp_path / "master.mp4", [f0] * 36, fps=24)
    lib_root = tmp_path / "asset_library"

    # Distinct crops on the SAME source frame -> ALLOWED!
    rec_left = extract_canonical_asset(
        master_mp4, "char_left", "character", "front", 0.5, [70, 40, 160, 210], lib_root
    )
    rec_right = extract_canonical_asset(
        master_mp4, "char_right", "character", "front", 0.5, [410, 40, 160, 210], lib_root
    )
    inv = [
        CharacterInventoryEntry(
            character_id="char_left",
            display_name="Char Left",
            species_group="g",
            role="recurring",
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Circular yellow head and crimson torso",
        ),
        CharacterInventoryEntry(
            character_id="char_right",
            display_name="Char Right",
            species_group="g",
            role="recurring",
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Triangular green head and blue-gold torso",
        ),
    ]
    ok_audit = audit_character_catalogue(inv, [], [rec_left, rec_right])
    assert ok_audit["req02_no_unexplained_duplicates_passed"] is True, ok_audit
    assert ok_audit["req02_duplicate_flags"] == []

    # Exact duplicate crop assigned to a DIFFERENT character -> MUST FLAG!
    rec_dup = extract_canonical_asset(
        master_mp4, "char_right", "character", "three_quarter", 0.5, [70, 40, 160, 210], lib_root
    )
    dup_audit = audit_character_catalogue(inv, [], [rec_left, rec_dup])
    assert dup_audit["req02_no_unexplained_duplicates_passed"] is False
    assert len(dup_audit["req02_duplicate_flags"]) >= 1

    # Near-duplicate / shifted crop of the SAME character at an adjacent timestamp assigned to another character -> MUST FLAG!
    rec_near_dup = extract_canonical_asset(
        master_mp4, "char_right", "character", "three_quarter", 0.75, [74, 42, 158, 206], lib_root
    )
    near_audit = audit_character_catalogue(inv, [], [rec_left, rec_near_dup])
    assert near_audit["req02_no_unexplained_duplicates_passed"] is False
    assert len(near_audit["req02_duplicate_flags"]) >= 1


def test_req03_identity_review_states_reject_automated_only_confirmation(tmp_path: Path) -> None:
    """REQ-03: explicit review states (confirmed/uncertain/unknown); automated scores alone cannot confirm identity."""
    from puppet_restore.character_library import (
        CharacterInventoryEntry,
        audit_character_catalogue,
        build_character_inventory,
    )

    valid_entries = [
        CharacterInventoryEntry(
            character_id="char_confirmed",
            display_name="Confirmed Puppet",
            species_group="g",
            role="recurring",
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Matched beak geometry, red feather plume, and earrings across 3 scenes",
        ),
        CharacterInventoryEntry(
            character_id="char_uncertain",
            display_name="Uncertain Puppet",
            species_group="g",
            role="recurring",
            identity_review_state="uncertain",
            identity_review_basis="automated_similarity_only",
            identity_review_evidence="High embedding similarity but face partially occluded",
        ),
        CharacterInventoryEntry(
            character_id="char_unknown",
            display_name="Unknown Puppet",
            species_group="g",
            role="recurring",
            coverage_status="unresolved",
            unresolved_flags=["heavy_vhs_blur"],
            identity_review_state="unknown",
            identity_review_basis="unresolved_visual_evidence",
            identity_review_evidence="Heavily blurred figure behind bier",
        ),
    ]
    inv_json = build_character_inventory(valid_entries, tmp_path / "inv.json")
    assert inv_json["review_state_counts"] == {"confirmed": 1, "uncertain": 1, "unknown": 1}

    ok_audit = audit_character_catalogue(valid_entries, [], [])
    assert ok_audit["req03_review_states_passed"] is True, ok_audit

    # Automated similarity alone MUST NOT establish confirmed identity!
    bad_auto = [
        CharacterInventoryEntry(
            character_id="char_bad_auto",
            display_name="Auto Confirmed",
            species_group="g",
            role="recurring",
            identity_review_state="confirmed",
            identity_review_basis="automated_similarity_only",
            identity_review_evidence="DINOv2 cosine=0.91",
        )
    ]
    bad_audit = audit_character_catalogue(bad_auto, [], [])
    assert bad_audit["req03_review_states_passed"] is False
    assert any("automated" in err.lower() for err in bad_audit["req03_errors"])

    # Invalid review state string MUST fail!
    bad_state = [
        CharacterInventoryEntry(
            character_id="char_bad_state",
            display_name="Bad State",
            species_group="g",
            role="recurring",
            identity_review_state="verified_ish",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Some note",
        )
    ]
    bad_state_audit = audit_character_catalogue(bad_state, [], [])
    assert bad_state_audit["req03_review_states_passed"] is False


def test_req04_missing_view_taxonomy_and_forbid_unsupported_filmwide_claims(tmp_path: Path) -> None:
    """REQ-04: missing views use strict 3-way taxonomy and forbid unsupported film-wide non-existence claims."""
    from puppet_restore.character_library import (
        ALL_PRINCIPAL_REQUIRED_VIEWS,
        CharacterInventoryEntry,
        audit_character_catalogue,
        extract_canonical_asset,
    )

    f0 = _make_two_character_frame()
    master_mp4 = _write_synthetic_video(tmp_path / "master.mp4", [f0] * 24, fps=24)
    lib_root = tmp_path / "lib"
    rec = extract_canonical_asset(master_mp4, "hero", "character", "front", 0.25, [70, 40, 160, 210], lib_root)

    good_missing = {
        v: (
            {"status": "not_yet_extracted", "reason": "Pending bounded range extraction", "reviewed_ranges": []}
            if v in ("left", "right", "hands", "accessories", "material", "costume", "face_expression", "three_quarter")
            else (
                {
                    "status": "occluded_in_reviewed_frames",
                    "reason": "Mouth closed in reviewed frames 0-1s",
                    "reviewed_ranges": ["0s-1s"],
                }
                if v == "mouth"
                else {
                    "status": "not_found_in_reviewed_ranges",
                    "reason": "No rear view observed in reviewed range 0-1s",
                    "reviewed_ranges": ["0s-1s"],
                }
            )
        )
        for v in ALL_PRINCIPAL_REQUIRED_VIEWS
        if v != "front"
    }
    good_entry = CharacterInventoryEntry(
        character_id="hero",
        display_name="Hero Puppet",
        species_group="g",
        role="principal",
        unavailable_views={v: str(d["reason"]) for v, d in good_missing.items()},
        missing_view_statuses=good_missing,
        identity_review_state="confirmed",
        identity_review_basis="human_visual_anatomy_costume_review",
        identity_review_evidence="Distinctive yellow head and red torso",
    )
    ok_audit = audit_character_catalogue([good_entry], [], [rec])
    assert ok_audit["req04_missing_views_passed"] is True, ok_audit

    # Unsupported film-wide claim ("no rear view exists in master" with no reviewed_ranges or invalid status) MUST fail!
    bad_missing = dict(good_missing)
    bad_missing["rear"] = {
        "status": "not_found_in_reviewed_ranges",
        "reason": "No rear view exists anywhere in the film",
        "reviewed_ranges": [],
    }
    bad_entry = CharacterInventoryEntry(
        character_id="hero",
        display_name="Hero Puppet",
        species_group="g",
        role="principal",
        unavailable_views={v: str(d["reason"]) for v, d in bad_missing.items()},
        missing_view_statuses=bad_missing,
        identity_review_state="confirmed",
        identity_review_basis="human_visual_anatomy_costume_review",
        identity_review_evidence="Distinctive yellow head and red torso",
    )
    bad_audit = audit_character_catalogue([bad_entry], [], [rec])
    assert bad_audit["req04_missing_views_passed"] is False


def test_req05_req06_sheet_overview_consistency_synthetic_isolation_and_source_immutability(tmp_path: Path) -> None:
    """REQ-05 & REQ-06: sheets and compact overview agree with manifest, isolate synthetics, keep source immutable."""
    from puppet_restore.character_library import (
        ALL_PRINCIPAL_REQUIRED_VIEWS,
        CharacterInventoryEntry,
        extract_canonical_asset,
        register_synthetic_asset,
        render_character_catalogue_overview,
        render_character_turnaround_sheet,
        verify_sheets_match_manifest,
    )
    from puppet_restore.media import compute_sha256

    f0 = _make_two_character_frame()
    master_mp4 = _write_synthetic_video(tmp_path / "master.mp4", [f0] * 24, fps=24)
    master_sha_before = compute_sha256(master_mp4)
    lib_root = tmp_path / "lib"

    # Context crop containing two puppets, with explicit target_subject_box isolating the left puppet
    rec_left = extract_canonical_asset(
        master_mp4,
        "char_left",
        "character",
        "front",
        0.5,
        [40, 20, 400, 230],
        lib_root,
        target_subject_box=[30, 20, 160, 210],
        contains_other_characters=True,
    )
    # Mask MUST zero out pixels outside target_subject_box so other faces never become identity refs!
    mask_im = cv2.imread(rec_left.mask_path, cv2.IMREAD_GRAYSCALE)
    assert mask_im is not None
    assert int(mask_im[:, 220:].max()) == 0, "Other character pixels outside target_subject_box must be masked out"

    # Synthetic proxy asset must stay separate and never appear as observed portrait evidence
    synth_src = tmp_path / "synth_front.png"
    cv2.imwrite(str(synth_src), f0[40:250, 410:570])
    synth_only_rec = register_synthetic_asset(
        entity_id="char_synth_only",
        entity_kind="character",
        view="front",
        source_image_path=synth_src,
        output_root=lib_root,
        generator_note="Proxy only",
        master_source_sha256=master_sha_before,
        approved=False,
    )

    missing_left = {
        v: {"status": "not_yet_extracted", "reason": "Pending extraction", "reviewed_ranges": []}
        for v in ALL_PRINCIPAL_REQUIRED_VIEWS
        if v != "front"
    }
    entries = [
        CharacterInventoryEntry(
            character_id="char_left",
            display_name="Left Puppet With Very Long Readable Display Name",
            species_group="g",
            role="principal",
            unavailable_views={v: str(d["reason"]) for v, d in missing_left.items()},
            missing_view_statuses=missing_left,
            identity_review_state="confirmed",
            identity_review_basis="human_visual_anatomy_costume_review",
            identity_review_evidence="Yellow circular head, crimson body",
        ),
        CharacterInventoryEntry(
            character_id="char_synth_only",
            display_name="Unobserved Character",
            species_group="g",
            role="recurring",
            coverage_status="unresolved",
            unresolved_flags=["no_observed_master_frame"],
            identity_review_state="unknown",
            identity_review_basis="unresolved_visual_evidence",
            identity_review_evidence="Only synthetic proxy exists; no observed master crop",
        ),
    ]
    all_assets = [rec_left, synth_only_rec]

    sheets_dir = tmp_path / "sheets"
    sheet_meta: dict[str, dict[str, object]] = {}
    sheet_png, meta = render_character_turnaround_sheet(
        entity_id="char_left",
        display_name=entries[0].display_name,
        required_views=list(ALL_PRINCIPAL_REQUIRED_VIEWS),
        unavailable_views=entries[0].unavailable_views,
        missing_view_statuses=entries[0].missing_view_statuses,
        identity_review_state=entries[0].identity_review_state,
        assets=all_assets,
        out_png=sheets_dir / "char_left_sheet.png",
        return_metadata=True,
    )
    sheet_meta["char_left"] = meta
    assert sheet_png.exists()

    overview_png, overview_meta = render_character_catalogue_overview(
        inventory=entries,
        assets=all_assets,
        out_png=sheets_dir / "catalogue_overview.png",
        return_metadata=True,
    )
    assert overview_png.exists()
    ov_im = cv2.imread(str(overview_png))
    assert ov_im is not None and ov_im.shape[0] > 150 and ov_im.shape[1] > 300
    # Synthetic-only character MUST NOT have a synthetic asset selected as its observed portrait!
    ov_by_id = {c["character_id"]: c for c in overview_meta["cards"]}
    assert ov_by_id["char_left"]["portrait_asset_id"] == rec_left.asset_id
    assert ov_by_id["char_synth_only"]["portrait_asset_id"] is None

    # Sheet-to-manifest agreement verification (REQ-05)
    check = verify_sheets_match_manifest(
        inventory=entries,
        assets=all_assets,
        sheet_metadata=sheet_meta,
        overview_metadata=overview_meta,
    )
    assert check["valid"] is True, check

    # Tampering review state in sheet metadata must be caught by REQ-05 check!
    bad_meta = json.loads(json.dumps(sheet_meta))
    bad_meta["char_left"]["identity_review_state"] = "unknown"
    bad_check = verify_sheets_match_manifest(
        inventory=entries,
        assets=all_assets,
        sheet_metadata=bad_meta,
        overview_metadata=overview_meta,
    )
    assert bad_check["valid"] is False

    # REQ-06: source media unchanged!
    assert compute_sha256(master_mp4) == master_sha_before
