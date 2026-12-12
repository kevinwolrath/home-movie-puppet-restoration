"""Title-agnostic post-production script & OCR parser and structured shot catalogue.

Implements REQ-SCRIPT-01 through REQ-SCRIPT-08:
- Preserves PDF and OCR TXT sources unchanged with before/after SHA-256 verification.
- Extracts identifiable shot/scene numbers, verbatim descriptions, dialogue, camera
  directions, 35mm footage measurements, and production notes with exact PDF page links.
- Flags uncertain OCR readings without silently rewriting source wording.
- Keeps extracted source text strictly separate from AI-generated prompts.
- Associates shots with workprint/master/supplementary sources and marks unmatched shots
  explicitly rather than fabricating matches.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from puppet_restore.media import compute_sha256

CATALOGUE_SCHEMA_VERSION = "1.0"

SOURCE_HIERARCHY = [
    "primary_editorial_workprint",
    "good_quality_master",
    "production_script",
    "supplementary_directors_cut",
    "storyboards_and_artwork",
]

_PAGE_MARKER_RE = re.compile(r"^---\s*PDF\s+PAGE\s+(\d+)\s*---\s*$", re.IGNORECASE)
_REEL_HEADER_RE = re.compile(
    r"Ree[li1]\s+(\d+)\s*(?:\(([A-Za-z0-9]+)\))?\s*Pa[gv]e\s+(\d+)", re.IGNORECASE
)
_SHOT_START_RE = re.compile(
    r"^\s*(?:[\(\[]?(\d{1,3})[\)\]:\.]\s+|(\d{1,3})\s+(?=(?:FADE|EXT\.|INT\.|L\.S\.|M\.S\.|C\.U\.|M\.L\.S\.|B\.C\.U\.|CLOSE|WIDE|DISSOLVE|CUT|PAN|TILT|TRACK)))"
)
_FOOTAGE_RE = re.compile(r"\b\d{1,4}['’\"°]\d{1,2}\b")
_SHOT_NO_RE = re.compile(r"\b\d{1,2}/\d{1,3}\b")
_CAMERA_RE = re.compile(
    r"(?<!\w)(?:EXT\.|INT\.|L\.S\.|M\.L\.S\.|M\.S\.|M\.C\.U\.|C\.U\.|B\.C\.U\.|E\.C\.U\.|V\.L\.S\.|"
    r"FADE\s+IN:?|FADE\s+OUT\.?|DISSOLVE\s+TO:?|CUT\s+TO:?|PANNING|PAN|TILT|TRACKING|"
    r"HIGH\s+ANGLE|LOW\s+ANGLE|CLOSE\s+UP|LONG\s+SHOT|MEDIUM\s+SHOT)(?!\w)",
    re.IGNORECASE,
)
_PROD_NOTE_RE = re.compile(
    r"\b(?:MUSIC\s+(?:STARTS|STOPS|CONTINUES|OUT|IN|FADES)|SFX|SOUND|TITLE|LOGO|OPTICAL|MATTE|"
    r"EFFECTS|LEADER|FOOTAGE|REEL|SUPERIMPOSE)\b",
    re.IGNORECASE,
)
_DIALOGUE_RE = re.compile(
    r"^\s*[-•]?\s*([A-Z][A-Z0-9\s\.]{0,28}(?:\s*\([^)]{1,32}\))?):\s+(.+)$"
)

# Common OCR corruption patterns in scanned typewriter scripts (flagged, never silently altered).
_OCR_NOISE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("degree_or_quote_in_footage", re.compile(r"\b\d+[°\"`]\d+\b")),
    ("known_typewriter_ocr_typo", re.compile(r"\b(?:Snot|FADE\s+CUL|CRYSVAL|yvood|Seript|hUSIC|KUSIC|Pige|Reei|Pave)\b")),
    ("stray_punctuation_cluster", re.compile(r"[~|]{1,}|(?:\s[;:,]\s){2,}")),
    ("mixed_digit_letter_token", re.compile(r"\b(?:[A-Za-z]+\d+[A-Za-z]+|\d+[A-Za-z]{2,})\b")),
]


@dataclass
class ShotAssociation:
    workprint_start_s: float | None = None
    workprint_end_s: float | None = None
    master_start_s: float | None = None
    master_end_s: float | None = None
    directors_cut_start_s: float | None = None
    directors_cut_end_s: float | None = None
    matching_confidence: float = 0.0
    characters: list[str] = field(default_factory=list)
    environments: list[str] = field(default_factory=list)
    original_language: str = "unspecified"
    available_references: list[str] = field(default_factory=list)
    missing_or_unfinished: list[str] = field(default_factory=list)
    restoration_method: str = "unassigned"
    discrepancies: list[str] = field(default_factory=list)


def _detect_ocr_flags(text: str) -> list[str]:
    flags: list[str] = []
    for label, pattern in _OCR_NOISE_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            sample = ", ".join(str(m).strip() for m in matches[:3])
            flags.append(f"{label}: {sample}")
    return flags


def _is_header_noise(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if _REEL_HEADER_RE.search(stripped):
        return True
    if re.search(r"Action\s*&\s*Complete\s*Dialogue", stripped, re.IGNORECASE):
        return True
    return stripped in {"H", "Scene", "No.", "Noe", "Start", "End"}


def parse_production_script(
    *,
    pdf_path: Path,
    ocr_txt_path: Path,
) -> dict[str, Any]:
    """Parse post-production script OCR with PDF page validation and SHA-256 source integrity checks."""
    resolved_pdf = pdf_path.resolve()
    resolved_ocr = ocr_txt_path.resolve()
    if not resolved_pdf.exists():
        raise FileNotFoundError(f"Production script PDF not found: {resolved_pdf}")
    if not resolved_ocr.exists():
        raise FileNotFoundError(f"Production script OCR text not found: {resolved_ocr}")

    pdf_sha_before = compute_sha256(resolved_pdf)
    ocr_sha_before = compute_sha256(resolved_ocr)

    reader = PdfReader(str(resolved_pdf))
    pdf_page_count = len(reader.pages)
    # Inspect whether PDF has embedded text or is scan-only.
    sample_pdf_text_len = sum(len((reader.pages[i].extract_text() or "").strip()) for i in range(min(3, pdf_page_count)))

    raw_text = resolved_ocr.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()

    pages: dict[int, list[str]] = {}
    current_page = 1
    for line in lines:
        m = _PAGE_MARKER_RE.match(line.strip())
        if m:
            current_page = int(m.group(1))
            pages.setdefault(current_page, [])
        else:
            pages.setdefault(current_page, []).append(line)

    entries: list[dict[str, Any]] = []
    current_reel = "unspecified"
    entry_counter = 0

    for page_num in sorted(pages.keys()):
        if page_num < 1 or page_num > pdf_page_count:
            raise ValueError(
                f"OCR page reference {page_num} outside PDF page count (1..{pdf_page_count})"
            )
        page_lines = pages[page_num]
        for ln in page_lines:
            rm = _REEL_HEADER_RE.search(ln)
            if rm:
                reel_num = rm.group(1)
                reel_sub = rm.group(2) or ""
                current_reel = f"Reel {reel_num} ({reel_sub})" if reel_sub else f"Reel {reel_num}"

        # Segment page lines into shot/scene blocks without altering verbatim wording.
        blocks: list[tuple[str, list[str]]] = []
        active_label = ""
        active_lines: list[str] = []

        for ln in page_lines:
            if _is_header_noise(ln):
                continue
            sm = _SHOT_START_RE.match(ln)
            if sm:
                if active_lines:
                    blocks.append((active_label, active_lines))
                active_label = (sm.group(1) or sm.group(2) or "").strip()
                active_lines = [ln]
            else:
                if not active_lines:
                    active_label = f"p{page_num}_unnumbered"
                active_lines.append(ln)
        if active_lines:
            blocks.append((active_label, active_lines))

        for block_idx, (shot_label, block_lines) in enumerate(blocks, start=1):
            verbatim = "\n".join(block_lines).strip()
            if not verbatim:
                continue
            entry_counter += 1
            shot_refs = _SHOT_NO_RE.findall(verbatim)
            footage = _FOOTAGE_RE.findall(verbatim)
            camera_dirs = sorted({m.group(0).strip() for m in _CAMERA_RE.finditer(verbatim)})
            prod_notes = sorted({m.group(0).strip() for m in _PROD_NOTE_RE.finditer(verbatim)})

            dialogue_lines: list[dict[str, str]] = []
            for bl in block_lines:
                dm = _DIALOGUE_RE.match(bl)
                if dm:
                    speaker = dm.group(1).strip()
                    # Avoid mistaking camera transitions like "DISSOLVE TO:" for character dialogue.
                    if not re.match(r"^(?:FADE|DISSOLVE|CUT|EXT|INT|SCENE|NOTE|REEL)", speaker, re.IGNORECASE):
                        dialogue_lines.append({"speaker": speaker, "verbatim_line": dm.group(2).strip()})

            ocr_flags = _detect_ocr_flags(verbatim)
            entries.append(
                {
                    "shot_id": f"SCRIPT-P{page_num:03d}-{block_idx:02d}",
                    "sequence_index": entry_counter,
                    "script_page": page_num,
                    "reel": current_reel,
                    "script_shot_number": shot_label,
                    "sub_shot_numbers": shot_refs,
                    "verbatim_description": verbatim,
                    "camera_directions": camera_dirs,
                    "footage_measurements": footage,
                    "dialogue_lines": dialogue_lines,
                    "production_notes": prod_notes,
                    "ocr_uncertain": len(ocr_flags) > 0,
                    "ocr_flags": ocr_flags,
                    "pdf_consult_recommended": len(ocr_flags) > 0,
                }
            )

    pdf_sha_after = compute_sha256(resolved_pdf)
    ocr_sha_after = compute_sha256(resolved_ocr)

    return {
        "parsed_at_utc": datetime.now(UTC).isoformat(),
        "pdf_path": str(resolved_pdf),
        "ocr_txt_path": str(resolved_ocr),
        "pdf_page_count": pdf_page_count,
        "pdf_has_embedded_text": sample_pdf_text_len > 20,
        "ocr_page_count": len(pages),
        "total_entries": len(entries),
        "uncertain_ocr_entries": sum(1 for e in entries if e["ocr_uncertain"]),
        "source_integrity": {
            "pdf_sha256_before": pdf_sha_before,
            "pdf_sha256_after": pdf_sha_after,
            "ocr_sha256_before": ocr_sha_before,
            "ocr_sha256_after": ocr_sha_after,
            "all_unchanged": (pdf_sha_before == pdf_sha_after and ocr_sha_before == ocr_sha_after),
        },
        "entries": entries,
    }


def search_script_entries(
    parsed_script: dict[str, Any],
    *,
    keywords: list[str],
    page_range: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Search extracted script records by keywords and optional PDF page range."""
    lower_kws = [k.lower() for k in keywords]
    results: list[dict[str, Any]] = []
    for entry in parsed_script.get("entries", []):
        pg = int(entry["script_page"])
        if page_range is not None and not (page_range[0] <= pg <= page_range[1]):
            continue
        blob = entry["verbatim_description"].lower()
        if any(kw in blob for kw in lower_kws):
            results.append(entry)
    return results


def build_shot_catalogue(
    *,
    project_id: str,
    parsed_script: dict[str, Any],
    associations: dict[str, ShotAssociation],
    source_registry: dict[str, dict[str, Any]],
    scope_label: str = "smoke_test_sequences",
    entry_filter_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build reusable machine-readable JSON shot catalogue with strict source separation."""
    provenance_summary = {
        role: str(meta.get("provenance_status", "unspecified"))
        for role, meta in source_registry.items()
    }

    shots_out: list[dict[str, Any]] = []
    for entry in parsed_script.get("entries", []):
        sid = str(entry["shot_id"])
        if entry_filter_ids is not None and sid not in entry_filter_ids:
            continue

        assoc = associations.get(sid)
        if assoc is not None and (
            assoc.workprint_start_s is not None
            or assoc.master_start_s is not None
            or assoc.directors_cut_start_s is not None
        ):
            match_status = "matched" if assoc.matching_confidence >= 0.7 else "provisional_match"
            wp_ts = (
                {"start_seconds": assoc.workprint_start_s, "end_seconds": assoc.workprint_end_s}
                if assoc.workprint_start_s is not None
                else None
            )
            ms_ts = (
                {"start_seconds": assoc.master_start_s, "end_seconds": assoc.master_end_s}
                if assoc.master_start_s is not None
                else None
            )
            dc_ts = (
                {"start_seconds": assoc.directors_cut_start_s, "end_seconds": assoc.directors_cut_end_s}
                if assoc.directors_cut_start_s is not None
                else None
            )
            shots_out.append(
                {
                    "shot_id": sid,
                    "script_page": entry["script_page"],
                    "reel": entry["reel"],
                    "script_shot_number": entry["script_shot_number"],
                    "sub_shot_numbers": entry["sub_shot_numbers"],
                    "verbatim_description": entry["verbatim_description"],
                    "ocr_uncertain": entry["ocr_uncertain"],
                    "ocr_flags": entry["ocr_flags"],
                    "footage_measurements": entry["footage_measurements"],
                    "camera_framing_and_movement": entry["camera_directions"],
                    "original_dialogue": entry["dialogue_lines"],
                    "original_language": assoc.original_language,
                    "production_notes": entry["production_notes"],
                    "workprint_timestamps": wp_ts,
                    "master_timestamps": ms_ts,
                    "directors_cut_timestamps": dc_ts,
                    "characters": assoc.characters,
                    "environments": assoc.environments,
                    "available_references": assoc.available_references,
                    "missing_or_unfinished_elements": assoc.missing_or_unfinished,
                    "required_method": assoc.restoration_method,
                    "source_provenance": provenance_summary,
                    "match_status": match_status,
                    "matching_confidence": assoc.matching_confidence,
                    "unresolved_discrepancies": assoc.discrepancies,
                    "ai_interpretation": None,
                }
            )
        else:
            # REQ-SCRIPT-05: record unmatched shots explicitly rather than fabricating matches.
            shots_out.append(
                {
                    "shot_id": sid,
                    "script_page": entry["script_page"],
                    "reel": entry["reel"],
                    "script_shot_number": entry["script_shot_number"],
                    "sub_shot_numbers": entry["sub_shot_numbers"],
                    "verbatim_description": entry["verbatim_description"],
                    "ocr_uncertain": entry["ocr_uncertain"],
                    "ocr_flags": entry["ocr_flags"],
                    "footage_measurements": entry["footage_measurements"],
                    "camera_framing_and_movement": entry["camera_directions"],
                    "original_dialogue": entry["dialogue_lines"],
                    "original_language": "unspecified",
                    "production_notes": entry["production_notes"],
                    "workprint_timestamps": None,
                    "master_timestamps": None,
                    "directors_cut_timestamps": None,
                    "characters": [],
                    "environments": [],
                    "available_references": [],
                    "missing_or_unfinished_elements": [],
                    "required_method": "unmatched_pending_review",
                    "source_provenance": provenance_summary,
                    "match_status": "unmatched",
                    "matching_confidence": 0.0,
                    "unresolved_discrepancies": [],
                    "ai_interpretation": None,
                }
            )

    matched_count = sum(1 for s in shots_out if s["match_status"] != "unmatched")
    unmatched_count = len(shots_out) - matched_count

    return {
        "schema_version": CATALOGUE_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "project_id": project_id,
        "scope": scope_label,
        "source_hierarchy": SOURCE_HIERARCHY,
        "script_overrides_workprint": False,
        "source_registry": source_registry,
        "script_source_integrity": parsed_script["source_integrity"],
        "summary": {
            "total_script_entries_parsed": parsed_script["total_entries"],
            "catalogue_shots_count": len(shots_out),
            "matched_shots": matched_count,
            "unmatched_shots": unmatched_count,
            "uncertain_ocr_shots": sum(1 for s in shots_out if s["ocr_uncertain"]),
            "discrepancy_shots": sum(1 for s in shots_out if s["unresolved_discrepancies"]),
        },
        "shots": shots_out,
    }


def build_prompt_from_catalogue_entries(
    catalogue_entries: list[dict[str, Any]],
    *,
    base_style_prompt: str,
) -> dict[str, Any]:
    """Synthesize a visual reconstruction prompt from documented script entries while separating verbatim text."""
    citations: list[dict[str, Any]] = []
    camera_terms: list[str] = []
    env_terms: list[str] = []
    char_terms: list[str] = []

    for entry in catalogue_entries:
        citations.append(
            {
                "shot_id": entry["shot_id"],
                "script_page": entry["script_page"],
                "script_shot_number": entry["script_shot_number"],
                "verbatim_description": entry["verbatim_description"],
                "ocr_uncertain": entry.get("ocr_uncertain", False),
            }
        )
        for c in entry.get("camera_framing_and_movement", []):
            if c not in camera_terms:
                camera_terms.append(c)
        for env in entry.get("environments", []):
            if env not in env_terms:
                env_terms.append(env)
        for ch in entry.get("characters", []):
            if ch not in char_terms:
                char_terms.append(ch)

    parts = [base_style_prompt.rstrip(".")]
    if env_terms:
        parts.append(f"Setting: {', '.join(env_terms)}")
    if char_terms:
        parts.append(f"Subjects: {', '.join(char_terms)} as handcrafted practical puppets")
    if camera_terms:
        parts.append(f"Documented framing cues: {', '.join(camera_terms[:6])}")
    parts.append(
        "Preserve authentic practical puppetry texture, lighting, and timing; no invented dialogue"
    )

    return {
        "ai_reconstruction_prompt": ". ".join(parts) + ".",
        "verbatim_source_citations": citations,
        "source_text_kept_separate": True,
    }


def save_shot_catalogue(catalogue: dict[str, Any], path: Path) -> Path:
    """Persist structured shot catalogue atomically to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(catalogue, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path


def association_to_dict(assoc: ShotAssociation) -> dict[str, Any]:
    """Serialize ShotAssociation cleanly."""
    return asdict(assoc)
