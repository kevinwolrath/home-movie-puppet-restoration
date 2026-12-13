"""Frozen acceptance tests for production script catalogue & Archive workprint validation.

Covers REQ-SCRIPT-01 through REQ-SCRIPT-08 and Internet Archive checksum/provenance verification.
Uses purely synthetic, title-agnostic fixtures generated in temporary directories.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

from tests.fixtures import generate_synthetic_video


def _write_minimal_pdf(path: Path, num_pages: int = 3) -> Path:
    """Create a valid minimal multi-page PDF file without external binary fixtures."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        writer.write(fh)
    return path


def _write_synthetic_ocr(path: Path) -> Path:
    """Create a deterministic synthetic post-production script OCR fixture with intentional OCR noise."""
    text = """
--- PDF PAGE 1 ---
SYNTHETIC PUPPET THEATRE
Post Production Script
Reel 1 (1A) Page 1
Scene Action & Complete Dialogue Shot No. Start End Ftge.
1: FADE IN:
12'1 EXT. VALLEY. DUSK.
L.S. of STONE RIDGE and LANTERN TOWER. MUSIC STARTS
NARRATOR: Long ago the puppet village stood quiet. 1/1 14'2 22'6 8'4

--- PDF PAGE 2 ---
Reel 1 (1A) Page 2
2: INT. EARTHEN TAVERN. NIGHT.
45'0 M.S. of RED-HOODED VILLAGERS dancing around wooden tables with hearth smoke.
MUSIC CONTINUES
VILLAGER (fictional language): "Kora-tan! Vesh!" 2/1 48'4 56'10 8'6
3: C.U. of SHAGGY PUPPET nodding by clay mugs.
62'0 Panning gently past hanging lanterns. 2/2 63'0 70'12 7'12

--- PDF PAGE 3 ---
Reel 1 (1A) Page 3
4: INT. CAVERN HALL. NIGHT.
88'3 M.L.S. of Snot ELDER holding wooden staff in yvood haze. FADE CUL.
95'11 DISSOLVE TO: 3/1 96'0 104'8 8'8
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def _write_synthetic_archive_dir(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic Internet Archive directory with MP4, _files.xml, and _meta.xml."""
    arch_dir = tmp_path / "SyntheticArchiveWorkprint"
    arch_dir.mkdir(parents=True, exist_ok=True)
    mp4 = generate_synthetic_video(
        arch_dir / "Synthetic - Workprint.mp4",
        duration_seconds=4.0,
        width=320,
        height=180,
        fps="25/1",
        audio_sample_rate=44100,
        audio_channels=1,
    )
    raw = mp4.read_bytes()
    md5_hex = hashlib.md5(raw).hexdigest()
    sha1_hex = hashlib.sha1(raw).hexdigest()
    crc32_hex = f"{zlib.crc32(raw) & 0xFFFFFFFF:08x}"

    files_xml = arch_dir / "SyntheticArchiveWorkprint_files.xml"
    files_xml.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<files>
  <file name="Synthetic - Workprint.mp4" source="original">
    <size>{len(raw)}</size>
    <md5>{md5_hex}</md5>
    <sha1>{sha1_hex}</sha1>
    <crc32>{crc32_hex}</crc32>
    <format>MPEG4</format>
  </file>
</files>
""",
        encoding="utf-8",
    )
    meta_xml = arch_dir / "SyntheticArchiveWorkprint_meta.xml"
    meta_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<metadata>
  <identifier>SyntheticArchiveWorkprint</identifier>
  <title>Synthetic Production Workprint</title>
  <mediatype>movies</mediatype>
  <publicdate>2020-01-01 00:00:00</publicdate>
</metadata>
""",
        encoding="utf-8",
    )
    return arch_dir, mp4


def test_req_script_01_to_04_extracts_verbatim_shots_with_pages_and_ocr_flags(
    tmp_path: Path,
) -> None:
    """REQ-SCRIPT-01..04: preserve hashes, extract shots/footage/camera/dialogue, keep verbatim & flag OCR."""
    from puppet_restore.media import compute_sha256
    from puppet_restore.script_catalogue import parse_production_script

    pdf_path = _write_minimal_pdf(tmp_path / "script.pdf", num_pages=3)
    ocr_path = _write_synthetic_ocr(tmp_path / "script_ocr.txt")

    pdf_sha_before = compute_sha256(pdf_path)
    ocr_sha_before = compute_sha256(ocr_path)

    parsed = parse_production_script(pdf_path=pdf_path, ocr_txt_path=ocr_path)

    # REQ-SCRIPT-01: source files completely unchanged.
    assert parsed["source_integrity"]["pdf_sha256_before"] == pdf_sha_before
    assert parsed["source_integrity"]["pdf_sha256_after"] == pdf_sha_before
    assert parsed["source_integrity"]["ocr_sha256_before"] == ocr_sha_before
    assert parsed["source_integrity"]["ocr_sha256_after"] == ocr_sha_before
    assert parsed["source_integrity"]["all_unchanged"] is True

    # REQ-SCRIPT-02 & REQ-SCRIPT-03: identifiable records with valid PDF page references.
    entries = parsed["entries"]
    assert len(entries) >= 4
    for entry in entries:
        assert entry["shot_id"]
        assert 1 <= entry["script_page"] <= 3
        assert entry["verbatim_description"]
        assert isinstance(entry["footage_measurements"], list)
        assert isinstance(entry["camera_directions"], list)
        assert isinstance(entry["dialogue_lines"], list)
        assert isinstance(entry["production_notes"], list)

    # Verify extracted footage measurements, camera framing, dialogue, and music notes.
    page2_entries = [e for e in entries if e["script_page"] == 2]
    assert len(page2_entries) >= 2
    joined_p2_camera = " ".join(" ".join(e["camera_directions"]) for e in page2_entries)
    assert "M.S." in joined_p2_camera or "C.U." in joined_p2_camera
    joined_p2_ftge = " ".join(" ".join(e["footage_measurements"]) for e in page2_entries)
    assert "45'0" in joined_p2_ftge or "48'4" in joined_p2_ftge
    assert any(len(e["dialogue_lines"]) > 0 for e in page2_entries)

    # REQ-SCRIPT-04: preserve verbatim OCR errors without silent rewriting AND flag uncertainty.
    page3_entries = [e for e in entries if e["script_page"] == 3]
    assert len(page3_entries) >= 1
    p3_text = " ".join(e["verbatim_description"] for e in page3_entries)
    assert "Snot" in p3_text or "FADE CUL" in p3_text or "yvood" in p3_text
    assert any(e["ocr_uncertain"] is True and len(e["ocr_flags"]) > 0 for e in page3_entries)


def test_req_script_05_06_07_catalogue_associations_discrepancies_and_prompt_integration(
    tmp_path: Path,
) -> None:
    """REQ-SCRIPT-05..07: unmatched shots explicit, discrepancies tracked, prompts separate from source text."""
    from puppet_restore.script_catalogue import (
        ShotAssociation,
        build_prompt_from_catalogue_entries,
        build_shot_catalogue,
        parse_production_script,
        save_shot_catalogue,
    )

    pdf_path = _write_minimal_pdf(tmp_path / "script.pdf", num_pages=3)
    ocr_path = _write_synthetic_ocr(tmp_path / "script_ocr.txt")
    parsed = parse_production_script(pdf_path=pdf_path, ocr_txt_path=ocr_path)

    # Associate ONLY the first two entries; leave the remaining entries explicitly unmatched.
    first_id = parsed["entries"][0]["shot_id"]
    second_id = parsed["entries"][1]["shot_id"]
    associations = {
        first_id: ShotAssociation(
            workprint_start_s=10.0,
            workprint_end_s=18.0,
            master_start_s=10.0,
            master_end_s=18.0,
            directors_cut_start_s=10.0,
            directors_cut_end_s=18.0,
            matching_confidence=0.92,
            restoration_method="master_reference_match",
            characters=["Narrator"],
            environments=["Stone Ridge"],
            original_language="English",
            available_references=["master_ref_01.png"],
        ),
        second_id: ShotAssociation(
            workprint_start_s=45.0,
            workprint_end_s=55.0,
            master_start_s=None,
            master_end_s=None,
            directors_cut_start_s=44.0,
            directors_cut_end_s=54.0,
            matching_confidence=0.80,
            missing_or_unfinished=["black_missing_visual_interval"],
            restoration_method="comfyui_wan22_missing_interval_reconstruction",
            characters=["Villagers"],
            environments=["Earthen Tavern"],
            original_language="Fictional language",
            discrepancies=[
                "Present in primary editorial workprint and script; cut/shortened in good-quality master; "
                "black visual gap in supplementary Director's Cut."
            ],
        ),
    }

    catalogue = build_shot_catalogue(
        project_id="synthetic-project",
        parsed_script=parsed,
        associations=associations,
        source_registry={
            "primary_editorial_workprint": {"provenance_status": "archive_verified"},
            "good_quality_master": {"provenance_status": "local_master"},
            "production_script": {"provenance_status": "post_production_script_pdf_ocr"},
            "supplementary_directors_cut": {"provenance_status": "unconfirmed"},
        },
        scope_label="smoke_test_sequences",
    )

    cat_path = tmp_path / "shot-catalogue.json"
    save_shot_catalogue(catalogue, cat_path)
    loaded = json.loads(cat_path.read_text(encoding="utf-8"))

    # Hierarchy policy: script never auto-overrides workprint.
    assert loaded["source_hierarchy"][0] == "primary_editorial_workprint"
    assert loaded["script_overrides_workprint"] is False

    # REQ-SCRIPT-05: unmatched shots are explicitly marked unmatched with null timestamps.
    unmatched = [s for s in loaded["shots"] if s["match_status"] == "unmatched"]
    assert len(unmatched) >= 2
    for u in unmatched:
        assert u["workprint_timestamps"] is None
        assert u["master_timestamps"] is None
        assert u["matching_confidence"] == 0.0

    # REQ-SCRIPT-06: discrepancies recorded explicitly.
    matched_b = next(s for s in loaded["shots"] if s["shot_id"] == second_id)
    assert len(matched_b["unresolved_discrepancies"]) >= 1
    assert matched_b["source_provenance"]["supplementary_directors_cut"] == "unconfirmed"

    # REQ-SCRIPT-07: reconstruction prompt uses documented details while separating verbatim text.
    prompt_bundle = build_prompt_from_catalogue_entries(
        [matched_b],
        base_style_prompt="1980s practical puppetry film on 35mm grain",
    )
    assert prompt_bundle["verbatim_source_citations"]
    assert prompt_bundle["ai_reconstruction_prompt"] != matched_b["verbatim_description"]
    assert "no invented dialogue" in prompt_bundle["ai_reconstruction_prompt"].lower()
    assert "practical" in prompt_bundle["ai_reconstruction_prompt"].lower()


def test_archive_workprint_validation_verifies_checksums_and_metadata(tmp_path: Path) -> None:
    """Validate Internet Archive downloaded workprint MP4 against _files.xml checksums and _meta.xml."""
    from puppet_restore.archive_ingest import validate_archive_workprint
    from puppet_restore.media import compute_sha256

    arch_dir, mp4 = _write_synthetic_archive_dir(tmp_path)
    sha_before = compute_sha256(mp4)

    result = validate_archive_workprint(
        archive_dir=arch_dir,
        video_filename="Synthetic - Workprint.mp4",
        archive_url="https://archive.org/details/SyntheticArchiveWorkprint",
    )

    assert result["checksums_valid"] is True
    assert result["checks"]["size_match"] is True
    assert result["checks"]["md5_match"] is True
    assert result["checks"]["sha1_match"] is True
    assert result["checks"]["crc32_match"] is True
    assert result["metadata"]["identifier"] == "SyntheticArchiveWorkprint"
    assert result["provenance"]["source_role"] == "primary_editorial_workprint"
    assert result["provenance"]["provenance_status"] == "archive_verified"
    assert compute_sha256(mp4) == sha_before
