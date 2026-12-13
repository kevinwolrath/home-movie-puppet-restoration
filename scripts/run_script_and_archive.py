"""Validate Internet Archive workprint, parse production script, and build structured shot catalogue.

Updates the local ignored project manifest with multi-source hierarchy and provenance
without modifying any source files or restarting completed processing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from puppet_restore.archive_ingest import validate_archive_workprint
from puppet_restore.media import compute_sha256
from puppet_restore.script_catalogue import (
    ShotAssociation,
    build_prompt_from_catalogue_entries,
    build_shot_catalogue,
    parse_production_script,
    save_shot_catalogue,
    search_script_entries,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate Archive workprint, parse production script, and build shot catalogue"
    )
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--archive-video", required=True)
    parser.add_argument("--archive-url", required=True)
    parser.add_argument("--script-pdf", type=Path, required=True)
    parser.add_argument("--script-ocr", type=Path, required=True)
    parser.add_argument("--catalogue-out", type=Path, required=True)
    parser.add_argument("--archive-report-out", type=Path, required=True)
    parser.add_argument("--seq-a-pages", type=int, nargs=2, default=[17, 18])
    parser.add_argument("--seq-b-pages", type=int, nargs=2, default=[63, 66])
    parser.add_argument(
        "--seq-a-keywords",
        nargs="+",
        default=["funeral", "harp", "valley", "master", "belongings"],
    )
    parser.add_argument(
        "--seq-b-keywords",
        nargs="+",
        default=["banquet", "danc", "music", "drum", "pipe", "table", "village"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_raw: dict[str, Any] = json.loads(args.manifest.read_text(encoding="utf-8"))

    # 1. Validate Internet Archive primary editorial workprint against XML checksums & metadata.
    archive_report = validate_archive_workprint(
        archive_dir=args.archive_dir,
        video_filename=args.archive_video,
        archive_url=args.archive_url,
    )
    args.archive_report_out.parent.mkdir(parents=True, exist_ok=True)
    args.archive_report_out.write_text(json.dumps(archive_report, indent=2), encoding="utf-8")

    # 2. Parse post-production script PDF + OCR text preserving SHA-256 hashes & verbatim text.
    parsed_script = parse_production_script(
        pdf_path=args.script_pdf,
        ocr_txt_path=args.script_ocr,
    )

    # 3. Select smoke-test script neighborhood keeping unmatched nearby entries explicit per REQ-SCRIPT-05.
    a_p0, a_p1 = args.seq_a_pages
    b_p0, b_p1 = args.seq_b_pages
    seq_a_entries = search_script_entries(
        parsed_script, keywords=list(args.seq_a_keywords), page_range=(a_p0, a_p1)
    )
    seq_b_entries = search_script_entries(
        parsed_script, keywords=list(args.seq_b_keywords), page_range=(b_p0, b_p1)
    )
    smoke_pages = set(range(a_p0, a_p1 + 1)) | set(range(b_p0, b_p1 + 1))
    smoke_scope_ids = {
        e["shot_id"]
        for e in parsed_script["entries"]
        if e["script_page"] in smoke_pages
    }

    wp_refs_a = [r["path"] for r in manifest_raw["sequence_a"].get("reference_frames", [])]
    wp_refs_b = [r["path"] for r in manifest_raw["sequence_b"].get("reference_frames", [])]

    associations: dict[str, ShotAssociation] = {}

    # Associate verified Sequence A funeral shots (archive primary workprint 14:50-15:50 / DC 13:35-14:35).
    for e in seq_a_entries:
        sid = e["shot_id"]
        desc_l = e["verbatim_description"].lower()
        if any(k in desc_l for k in ("harp", "funeral", "belongings")):
            associations[sid] = ShotAssociation(
                workprint_start_s=890.0,
                workprint_end_s=950.0,
                master_start_s=None,
                master_end_s=None,
                directors_cut_start_s=815.0,
                directors_cut_end_s=875.0,
                matching_confidence=0.82,
                characters=["Young Protagonist", "Elders"],
                environments=["Valley Funeral Grounds"],
                original_language="Original workprint dialogue (fictional/early language in primary workprint; English in post-production script)",
                available_references=wp_refs_a,
                missing_or_unfinished=["degraded_workprint_transfer_absent_from_master"],
                restoration_method="reversible_denoise_realesrgan_reference_color_restore",
                discrepancies=[
                    (
                        "Primary Archive workprint (14:50-16:55, B&W mono) contains extended funeral ritual and dialogue; "
                        "supplementary Director's Cut (13:35-14:35, provenance unconfirmed) uses degraded yellow-haze colour VHS; "
                        "good-quality master cuts the funeral sequence; Nov. 1982 post-production script reflects the shortened theatrical cut."
                    )
                ],
            )

    # Associate verified Sequence B village banquet/celebration shots (archive 55:05-56:05 / DC 50:45-51:45 / master 46:00-46:35).
    for e in seq_b_entries:
        sid = e["shot_id"]
        desc_l = e["verbatim_description"].lower()
        if any(k in desc_l for k in ("banquet", "danc", "musician", "table", "pipe", "drum")):
            associations[sid] = ShotAssociation(
                workprint_start_s=3305.0,
                workprint_end_s=3365.0,
                master_start_s=2760.0,
                master_end_s=2795.0,
                directors_cut_start_s=3045.0,
                directors_cut_end_s=3105.0,
                matching_confidence=0.85,
                characters=["Village Musicians", "Village Dancers", "Two Young Protagonists"],
                environments=["Earthen Village Tavern Interior"],
                original_language="Fictional village dialect / instrumental folk music (preserved untouched)",
                available_references=wp_refs_b,
                missing_or_unfinished=[
                    "two_black_missing_visual_gaps_in_supplementary_directors_cut_3056.22s_3066.52s_and_3075.03s_3079.95s"
                ],
                restoration_method="comfyui_wan22_ti2v_5b_gguf_missing_interval_reconstruction",
                discrepancies=[
                    (
                        "Primary Archive workprint (55:05-56:05, B&W) preserves continuous village celebration including musician cutaways (55:15-55:18); "
                        "supplementary Director's Cut (50:45-51:45, provenance unconfirmed) has two black slugs (10.30s + 4.92s) over continuous music; "
                        "good-quality master (46:00-46:35) shortens the celebration by ~20s; post-production script (pp. 63-66) lists theatrical continuity shots."
                    )
                ],
            )

    source_registry = {
        "primary_editorial_workprint": {
            "path": archive_report["video_path"],
            "sha256": archive_report["actual_checksums"]["sha256"],
            "md5": archive_report["actual_checksums"]["md5"],
            "sha1": archive_report["actual_checksums"]["sha1"],
            "crc32": archive_report["actual_checksums"]["crc32"],
            "archive_url": args.archive_url,
            "checksums_valid": archive_report["checksums_valid"],
            "provenance_status": archive_report["provenance"]["provenance_status"],
        },
        "good_quality_master": {
            "path": manifest_raw["sources"]["master"]["path"],
            "sha256": manifest_raw["sources"]["master"]["sha256"],
            "provenance_status": "local_visual_quality_reference",
        },
        "production_script": {
            "pdf_path": parsed_script["pdf_path"],
            "pdf_sha256": parsed_script["source_integrity"]["pdf_sha256_after"],
            "ocr_txt_path": parsed_script["ocr_txt_path"],
            "ocr_sha256": parsed_script["source_integrity"]["ocr_sha256_after"],
            "pdf_page_count": parsed_script["pdf_page_count"],
            "provenance_status": "post_production_script_pdf_ocr",
        },
        "supplementary_directors_cut": {
            "path": manifest_raw["sources"]["workprint"]["path"],
            "sha256": manifest_raw["sources"]["workprint"]["sha256"],
            "provenance_status": "unconfirmed",
            "note": (
                "Labelled Director's Cut with mixed colour and B&W footage; treated as a "
                "provisional reconstruction reference rather than original unmodified workprint."
            ),
        },
    }

    catalogue = build_shot_catalogue(
        project_id=args.project_id,
        parsed_script=parsed_script,
        associations=associations,
        source_registry=source_registry,
        scope_label="smoke_test_sequences_A_and_B",
        entry_filter_ids=smoke_scope_ids,
    )

    # REQ-SCRIPT-07: generate script-grounded prompt bundle for Sequence B keeping verbatim text separate.
    matched_b_shots = [
        s
        for s in catalogue["shots"]
        if s["script_page"] in set(range(b_p0, b_p1 + 1)) and s["match_status"] != "unmatched"
    ]
    prompt_bundle = build_prompt_from_catalogue_entries(
        matched_b_shots[:6],
        base_style_prompt="1980s practical puppetry fantasy cinema on 35mm film grain in warm candlelit earthen tavern",
    )
    catalogue["smoke_test_prompt_integration"] = {
        "sequence_b_prompt_bundle": prompt_bundle,
        "notes": (
            "Extracted verbatim production script text is kept strictly separate from the "
            "AI reconstruction prompt context."
        ),
    }

    save_shot_catalogue(catalogue, args.catalogue_out)

    # 4. Update local ignored smoke-manifest.json with multi-source registry & unconfirmed flag
    #    (preserving existing source hashes and locked A/B ranges).
    manifest_raw["sources"]["workprint"]["provenance_status"] = "unconfirmed"
    manifest_raw["sources"]["workprint"]["source_role"] = "supplementary_directors_cut"
    manifest_raw["sources"]["primary_editorial_workprint"] = {
        "path": archive_report["video_path"],
        "size_bytes": archive_report["actual_checksums"]["size"],
        "sha256": archive_report["actual_checksums"]["sha256"],
        "md5": archive_report["actual_checksums"]["md5"],
        "sha1": archive_report["actual_checksums"]["sha1"],
        "crc32": archive_report["actual_checksums"]["crc32"],
        "archive_url": args.archive_url,
        "checksums_valid": archive_report["checksums_valid"],
        "provenance_status": archive_report["provenance"]["provenance_status"],
        "source_role": "primary_editorial_workprint",
    }
    manifest_raw["sources"]["production_script_pdf"] = {
        "path": str(args.script_pdf.resolve()),
        "sha256": compute_sha256(args.script_pdf),
        "provenance_status": "post_production_script_pdf",
    }
    manifest_raw["sources"]["production_script_ocr"] = {
        "path": str(args.script_ocr.resolve()),
        "sha256": compute_sha256(args.script_ocr),
        "provenance_status": "post_production_script_ocr",
    }
    manifest_raw.setdefault("notes", [])
    provisional_note = (
        "Earlier workprint file is labelled Director's Cut (mixed colour/B&W) and recorded as "
        "provenance_status='unconfirmed' (provisional reconstruction reference). Downloaded "
        "Internet Archive workprint MP4 is verified against Archive XML checksums and registered as "
        "primary_editorial_workprint."
    )
    if provisional_note not in manifest_raw["notes"]:
        manifest_raw["notes"].append(provisional_note)

    args.manifest.write_text(json.dumps(manifest_raw, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "archive_checksums_valid": archive_report["checksums_valid"],
                "archive_sha256": archive_report["actual_checksums"]["sha256"],
                "script_sources_unchanged": parsed_script["source_integrity"]["all_unchanged"],
                "catalogue_path": str(args.catalogue_out.resolve()),
                "catalogue_summary": catalogue["summary"],
                "manifest_updated": str(args.manifest.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
