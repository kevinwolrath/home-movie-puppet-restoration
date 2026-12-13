"""Canonical digital puppet asset library, coverage validation, identification, and shot-level tracking (Smoke 07)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, overload

import cv2
import numpy as np

from puppet_restore.media import compute_sha256, probe_media

REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = (
    "front",
    "left",
    "right",
    "rear",
    "three_quarter",
)

REQUIRED_DETAIL_VIEWS: tuple[str, ...] = (
    "face_expression",
    "mouth",
    "hands",
    "costume",
    "accessories",
    "material",
)

ALL_PRINCIPAL_REQUIRED_VIEWS: tuple[str, ...] = REQUIRED_TURNAROUND_VIEWS + REQUIRED_DETAIL_VIEWS

VALID_IDENTITY_REVIEW_STATES: tuple[str, ...] = (
    "confirmed",
    "uncertain",
    "unknown",
)

VALID_MISSING_VIEW_STATES: tuple[str, ...] = (
    "not_yet_extracted",
    "occluded_in_reviewed_frames",
    "not_found_in_reviewed_ranges",
)

AUTOMATED_ONLY_REVIEW_BASES: frozenset[str] = frozenset(
    {
        "automated_similarity_only",
        "automated_only",
        "embedding_only",
        "cosine_similarity_only",
        "auto",
    }
)

_UNSUPPORTED_FILMWIDE_CLAIM_RE = re.compile(
    r"\b(?:does\s+not\s+exist|doesn['’]t\s+exist|no\s+.{0,40}\s+exists?)\s+(?:anywhere\s+)?in\s+(?:the\s+)?(?:film|movie|master)\b",
    re.IGNORECASE,
)

PORTRAIT_VIEW_PRIORITY: tuple[str, ...] = (
    "front",
    "three_quarter",
    "face_expression",
    "left",
    "right",
    "costume",
    "accessories",
    "mouth",
    "material",
    "hands",
    "rear",
)

_MASTER_HASH_CACHE: dict[str, str] = {}
_MASTER_FPS_CACHE: dict[str, float] = {}


def _cached_sha256(path: Path) -> str:
    key = str(path.resolve())
    if key not in _MASTER_HASH_CACHE:
        _MASTER_HASH_CACHE[key] = compute_sha256(path)
    return _MASTER_HASH_CACHE[key]


def _cached_fps(path: Path) -> float:
    key = str(path.resolve())
    if key not in _MASTER_FPS_CACHE:
        info = probe_media(path)
        fps = 24.0
        if info.video is not None:
            rate = info.video.avg_frame_rate or info.video.r_frame_rate or "24/1"
            if "/" in str(rate):
                num, den = str(rate).split("/", 1)
                if float(den) > 0:
                    fps = float(num) / float(den)
            else:
                fps = float(rate)
        _MASTER_FPS_CACHE[key] = fps
    return _MASTER_FPS_CACHE[key]


@dataclass
class CharacterInventoryEntry:
    character_id: str
    display_name: str
    species_group: str
    role: str  # "principal" | "recurring" | "species_representative"
    aliases: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    coverage_status: str = "needs_mining"  # "complete" | "partial" | "needs_mining" | "unresolved"
    unresolved_flags: list[str] = field(default_factory=list)
    unavailable_views: dict[str, str] = field(default_factory=dict)
    human_review_required: bool = True
    identity_review_state: str = "uncertain"  # "confirmed" | "uncertain" | "unknown"
    identity_review_basis: str = ""
    identity_review_evidence: str = ""
    missing_view_statuses: dict[str, dict[str, Any]] = field(default_factory=dict)
    preferred_portrait_asset_id: str | None = None


@dataclass
class PropEnvironmentEntry:
    entity_id: str
    display_name: str
    entity_kind: str  # "prop" | "environment"
    required_views: list[str] = field(default_factory=list)
    unavailable_views: dict[str, str] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    coverage_status: str = "needs_mining"
    human_review_required: bool = True


@dataclass
class AssetRecord:
    asset_id: str
    entity_id: str
    entity_kind: str  # "character" | "prop" | "environment"
    view: str
    provenance_kind: str  # "observed_master" | "inferred_synthetic"
    approved_for_authoritative_use: bool
    master_source_path: str
    master_source_sha256: str
    timestamp_seconds: float | None
    frame_index: int | None
    original_frame_path: str
    original_frame_sha256: str
    derived_crop_path: str
    derived_crop_sha256: str
    crop_box: list[int]  # [x, y, w, h]
    mask_path: str
    mask_sha256: str
    lighting: str = "unspecified"
    costume_variant: str = "default"
    notes: str = ""
    target_subject_box: list[int] | None = None  # relative [x, y, w, h] inside derived crop
    contains_other_characters: bool = False
    other_characters_masked_out: bool = False


def build_character_inventory(
    entries: list[CharacterInventoryEntry],
    out_path: Path,
) -> dict[str, Any]:
    """Validate and serialize complete character inventory (REQ-01, REQ-03)."""
    seen_ids: set[str] = set()
    unresolved_ids: list[str] = []
    review_state_counts: dict[str, int] = {state: 0 for state in VALID_IDENTITY_REVIEW_STATES}
    for entry in entries:
        if not entry.character_id or not entry.character_id.strip():
            raise ValueError("CharacterInventoryEntry requires a non-empty stable character_id")
        if entry.character_id in seen_ids:
            raise ValueError(f"Duplicate character_id (never silently merge identities): {entry.character_id}")
        seen_ids.add(entry.character_id)
        if entry.coverage_status == "unresolved" or len(entry.unresolved_flags) > 0:
            unresolved_ids.append(entry.character_id)
        if entry.identity_review_state in review_state_counts:
            review_state_counts[entry.identity_review_state] += 1

    payload: dict[str, Any] = {
        "schema_version": "1.1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_characters": len(entries),
        "principal_count": sum(1 for e in entries if e.role == "principal"),
        "recurring_count": sum(1 for e in entries if e.role == "recurring"),
        "species_representative_count": sum(1 for e in entries if e.role == "species_representative"),
        "review_state_counts": review_state_counts,
        "confirmed_character_ids": [e.character_id for e in entries if e.identity_review_state == "confirmed"],
        "uncertain_character_ids": [e.character_id for e in entries if e.identity_review_state == "uncertain"],
        "unknown_character_ids": [e.character_id for e in entries if e.identity_review_state == "unknown"],
        "unresolved_character_ids": unresolved_ids,
        "human_review_required": True,
        "characters": [asdict(e) for e in entries],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _extract_full_master_frame(master_path: Path, timestamp_seconds: float, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not out_png.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{timestamp_seconds:.4f}",
                "-i",
                str(master_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
        )
    return out_png


def _compute_crop_foreground_mask(
    crop_bgr: np.ndarray,
    *,
    target_subject_box: list[int] | None = None,
) -> np.ndarray:
    """Compute a clean foreground alpha mask inside an extracted entity crop.

    When target_subject_box ([tx, ty, tw, th] relative to crop_bgr) is supplied,
    pixels outside the target subject region are strictly zeroed so other faces
    or characters in a shared context crop never enter identity references.
    """
    h, w = crop_bgr.shape[:2]
    if target_subject_box is not None and len(target_subject_box) == 4:
        tx, ty, tw, th = [int(v) for v in target_subject_box]
        tx = max(0, min(tx, w - 1))
        ty = max(0, min(ty, h - 1))
        tw = max(1, min(tw, w - tx))
        th = max(1, min(th, h - ty))
        sub_mask = _compute_crop_foreground_mask(crop_bgr[ty : ty + th, tx : tx + tw])
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ty : ty + th, tx : tx + tw] = sub_mask
        return full_mask

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    # Identify non-letterbox active pixels and central foreground saliency
    non_black = (gray > 8).astype(np.uint8) * 255
    if int(non_black.mean()) < 10:
        return np.full((h, w), 255, dtype=np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 90)
    dilated = cv2.dilate(edges, np.ones((9, 9), dtype=np.uint8), iterations=2)
    # Combine non-black active region with soft elliptical center prior so puppet head/body is retained cleanly
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    ell = (((xx - cx) / max(w * 0.48, 1.0)) ** 2 + ((yy - cy) / max(h * 0.48, 1.0)) ** 2) <= 1.0
    mask = np.where((non_black > 0) & ((dilated > 0) | ell), 255, 0).astype(np.uint8)
    mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    mask = np.asarray(mask_closed, dtype=np.uint8)
    if int((mask > 0).sum()) < int(0.15 * h * w):
        mask = non_black
    return mask


def extract_canonical_asset(
    master_path: Path,
    entity_id: str,
    entity_kind: str,
    view: str,
    timestamp_seconds: float,
    crop_box: list[int],
    output_root: Path,
    *,
    lighting: str = "observed_master",
    costume_variant: str = "default",
    notes: str = "",
    asset_id: str | None = None,
    target_subject_box: list[int] | None = None,
    contains_other_characters: bool = False,
) -> AssetRecord:
    """Extract an observed master frame and separate derived crop/mask with full SHA-256 provenance (REQ-01, REQ-03)."""
    if not master_path.exists():
        raise FileNotFoundError(f"Master source not found: {master_path}")
    if len(crop_box) != 4:
        raise ValueError(f"crop_box must be [x, y, w, h], got {crop_box}")

    master_sha = _cached_sha256(master_path)
    fps = _cached_fps(master_path)
    frame_index = round(timestamp_seconds * fps)
    ts_ms = round(timestamp_seconds * 1000)

    # Original uncut master frame preserved separately under observed/frames/
    observed_dir = output_root / "observed" / "frames"
    derived_crops_dir = output_root / "derived" / "crops" / entity_id
    derived_masks_dir = output_root / "derived" / "masks" / entity_id
    observed_dir.mkdir(parents=True, exist_ok=True)
    derived_crops_dir.mkdir(parents=True, exist_ok=True)
    derived_masks_dir.mkdir(parents=True, exist_ok=True)

    orig_frame_path = observed_dir / f"master_t{ts_ms:08d}ms_f{frame_index:06d}.png"
    _extract_full_master_frame(master_path, timestamp_seconds, orig_frame_path)
    orig_im = cv2.imread(str(orig_frame_path))
    if orig_im is None:
        raise RuntimeError(f"Failed to decode extracted master frame: {orig_frame_path}")

    img_h, img_w = orig_im.shape[:2]
    x, y, w, h = [int(v) for v in crop_box]
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    clamped_box = [x, y, w, h]

    clamped_target_box: list[int] | None = None
    if target_subject_box is not None:
        if len(target_subject_box) != 4:
            raise ValueError(f"target_subject_box must be [x, y, w, h], got {target_subject_box}")
        tx, ty, tw, th = [int(v) for v in target_subject_box]
        tx = max(0, min(tx, w - 1))
        ty = max(0, min(ty, h - 1))
        tw = max(1, min(tw, w - tx))
        th = max(1, min(th, h - ty))
        clamped_target_box = [tx, ty, tw, th]

    crop_im = orig_im[y : y + h, x : x + w].copy()
    mask_im = _compute_crop_foreground_mask(crop_im, target_subject_box=clamped_target_box)

    box_sig = hashlib.sha1(f"{entity_id}_{view}_{ts_ms}_{clamped_box}".encode()).hexdigest()[:8]
    aid = asset_id or f"{entity_id}__{view}__f{frame_index:06d}_{box_sig}"
    crop_path = derived_crops_dir / f"{aid}.png"
    mask_path = derived_masks_dir / f"{aid}_mask.png"
    cv2.imwrite(str(crop_path), crop_im)
    cv2.imwrite(str(mask_path), mask_im)

    return AssetRecord(
        asset_id=aid,
        entity_id=entity_id,
        entity_kind=entity_kind,
        view=view,
        provenance_kind="observed_master",
        approved_for_authoritative_use=True,
        master_source_path=str(master_path.resolve()),
        master_source_sha256=master_sha,
        timestamp_seconds=round(timestamp_seconds, 4),
        frame_index=frame_index,
        original_frame_path=str(orig_frame_path.resolve()),
        original_frame_sha256=compute_sha256(orig_frame_path),
        derived_crop_path=str(crop_path.resolve()),
        derived_crop_sha256=compute_sha256(crop_path),
        crop_box=clamped_box,
        mask_path=str(mask_path.resolve()),
        mask_sha256=compute_sha256(mask_path),
        lighting=lighting,
        costume_variant=costume_variant,
        notes=notes,
        target_subject_box=clamped_target_box,
        contains_other_characters=bool(contains_other_characters),
        other_characters_masked_out=clamped_target_box is not None,
    )


def register_synthetic_asset(
    entity_id: str,
    entity_kind: str,
    view: str,
    source_image_path: Path,
    output_root: Path,
    generator_note: str,
    *,
    master_source_sha256: str = "",
    approved: bool = False,
) -> AssetRecord:
    """Register an inferred/synthetic view strictly separated and excluded from authoritative use until approved (REQ-02)."""
    im = cv2.imread(str(source_image_path))
    if im is None:
        raise FileNotFoundError(f"Synthetic image unreadable: {source_image_path}")
    h, w = im.shape[:2]
    synth_dir = output_root / "derived" / "synthetic" / entity_id
    mask_dir = output_root / "derived" / "synthetic_masks" / entity_id
    synth_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    sig = compute_sha256(source_image_path)[:10]
    aid = f"{entity_id}__{view}__synthetic_{sig}"
    dst_img = synth_dir / f"{aid}.png"
    dst_mask = mask_dir / f"{aid}_mask.png"
    cv2.imwrite(str(dst_img), im)
    cv2.imwrite(str(dst_mask), _compute_crop_foreground_mask(im))

    return AssetRecord(
        asset_id=aid,
        entity_id=entity_id,
        entity_kind=entity_kind,
        view=view,
        provenance_kind="inferred_synthetic",
        approved_for_authoritative_use=bool(approved),
        master_source_path="inferred_synthetic",
        master_source_sha256=master_source_sha256,
        timestamp_seconds=None,
        frame_index=None,
        original_frame_path=str(source_image_path.resolve()),
        original_frame_sha256=compute_sha256(source_image_path),
        derived_crop_path=str(dst_img.resolve()),
        derived_crop_sha256=compute_sha256(dst_img),
        crop_box=[0, 0, w, h],
        mask_path=str(dst_mask.resolve()),
        mask_sha256=compute_sha256(dst_mask),
        lighting="inferred",
        costume_variant="synthetic_proxy",
        notes=generator_note,
    )


def query_authoritative_assets(
    assets: list[AssetRecord],
    *,
    entity_id: str | None = None,
    view: str | None = None,
) -> list[AssetRecord]:
    """Return ONLY observed master assets or explicitly human-approved synthetic assets (REQ-02)."""
    out: list[AssetRecord] = []
    for asset in assets:
        if asset.provenance_kind != "observed_master" and not asset.approved_for_authoritative_use:
            continue
        if entity_id is not None and asset.entity_id != entity_id:
            continue
        if view is not None and asset.view != view:
            continue
        out.append(asset)
    return out


def validate_asset_registry(
    inventory: list[CharacterInventoryEntry],
    props_envs: list[PropEnvironmentEntry],
    assets: list[AssetRecord],
) -> dict[str, Any]:
    """Validate decoding, SHA-256 hashes, pixel separation, and per-entity view coverage (REQ-02, REQ-03, REQ-04)."""
    decode_errors: list[str] = []
    hash_mismatches: list[str] = []
    separation_errors: list[str] = []
    synthetic_unapproved_ids: list[str] = []
    missing_unacknowledged_views: dict[str, list[str]] = {}

    for asset in assets:
        orig_p = Path(asset.original_frame_path)
        crop_p = Path(asset.derived_crop_path)
        mask_p = Path(asset.mask_path)

        if asset.provenance_kind == "observed_master":
            if orig_p.resolve() == crop_p.resolve():
                separation_errors.append(f"{asset.asset_id}: original_frame_path equals derived_crop_path")
            if not asset.master_source_sha256:
                hash_mismatches.append(f"{asset.asset_id}: missing master_source_sha256")
        else:
            if not asset.approved_for_authoritative_use:
                synthetic_unapproved_ids.append(asset.asset_id)

        for label, p, expected_sha in (
            ("original_frame", orig_p, asset.original_frame_sha256),
            ("derived_crop", crop_p, asset.derived_crop_sha256),
            ("mask", mask_p, asset.mask_sha256),
        ):
            if not p.exists():
                decode_errors.append(f"{asset.asset_id}: missing {label} at {p}")
                continue
            im = cv2.imread(str(p))
            if im is None or im.size == 0:
                decode_errors.append(f"{asset.asset_id}: unreadable {label} at {p}")
            actual_sha = compute_sha256(p)
            if actual_sha != expected_sha:
                hash_mismatches.append(f"{asset.asset_id}: {label} sha256 mismatch")

    auth_assets = query_authoritative_assets(assets)
    views_by_entity: dict[str, set[str]] = {}
    for a in auth_assets:
        views_by_entity.setdefault(a.entity_id, set()).add(a.view)

    coverage_summary: dict[str, dict[str, Any]] = {}
    for char in inventory:
        if char.role != "principal":
            coverage_summary[char.character_id] = {
                "role": char.role,
                "observed_views": sorted(views_by_entity.get(char.character_id, set())),
                "unavailable_views": char.unavailable_views,
                "missing_unacknowledged": [],
            }
            continue
        obs = views_by_entity.get(char.character_id, set())
        missing = [
            v
            for v in ALL_PRINCIPAL_REQUIRED_VIEWS
            if v not in obs and not char.unavailable_views.get(v, "").strip()
        ]
        if missing:
            missing_unacknowledged_views[char.character_id] = missing
        coverage_summary[char.character_id] = {
            "role": char.role,
            "observed_views": sorted(obs),
            "unavailable_views": char.unavailable_views,
            "missing_unacknowledged": missing,
        }

    for pe in props_envs:
        obs = views_by_entity.get(pe.entity_id, set())
        missing = [
            v
            for v in pe.required_views
            if v not in obs and not pe.unavailable_views.get(v, "").strip()
        ]
        if missing:
            missing_unacknowledged_views[pe.entity_id] = missing
        coverage_summary[pe.entity_id] = {
            "role": pe.entity_kind,
            "observed_views": sorted(obs),
            "unavailable_views": pe.unavailable_views,
            "missing_unacknowledged": missing,
        }

    valid = (
        len(decode_errors) == 0
        and len(hash_mismatches) == 0
        and len(separation_errors) == 0
        and len(missing_unacknowledged_views) == 0
    )
    return {
        "valid": valid,
        "total_assets": len(assets),
        "authoritative_asset_count": len(auth_assets),
        "synthetic_unapproved_ids": synthetic_unapproved_ids,
        "decode_errors": decode_errors,
        "hash_mismatches": hash_mismatches,
        "separation_errors": separation_errors,
        "missing_unacknowledged_views": missing_unacknowledged_views,
        "coverage_summary": coverage_summary,
    }


def _wrap_text_to_width(
    text: str,
    max_width_px: int,
    *,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    font_scale: float = 0.44,
    thickness: int = 1,
    max_lines: int = 4,
) -> list[str]:
    """Word-wrap text cleanly so no words are split mid-word or clipped horizontally."""
    words = text.strip().split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        candidate = f"{cur} {w}"
        (tw, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
        if tw <= max_width_px:
            cur = candidate
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    remaining_idx = sum(len(line.split()) for line in lines)
    tail = " ".join(words[remaining_idx:])
    if tail:
        # Fit final line cleanly if needed
        while tail:
            (tw, _), _ = cv2.getTextSize(tail, font, font_scale, thickness)
            if tw <= max_width_px:
                break
            if " " in tail:
                tail = tail.rsplit(" ", 1)[0] + "..."
            else:
                tail = tail[:-4] + "..." if len(tail) > 4 else tail[:-1]
        lines.append(tail)
    return lines[:max_lines]


def _put_fitted_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    max_width_px: int,
    *,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    base_scale: float = 0.68,
    min_scale: float = 0.34,
    color: tuple[int, int, int] = (240, 240, 240),
    thickness: int = 2,
) -> None:
    """Draw single-line text scaled down gracefully so it never clips outside max_width_px."""
    scale = base_scale
    while scale > min_scale:
        (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
        if tw <= max_width_px:
            break
        scale = round(scale - 0.03, 3)
    draw_thick = thickness if scale >= 0.50 else 1
    cv2.putText(img, text, org, font, max(scale, min_scale), color, draw_thick, cv2.LINE_AA)


def _review_state_style(review_state: str | None) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    st = (review_state or "uncertain").strip().lower()
    if st == "confirmed":
        return "CONFIRMED", (35, 115, 55), (235, 250, 238)
    if st == "unknown":
        return "UNKNOWN", (45, 50, 145), (245, 235, 235)
    return "UNCERTAIN", (30, 115, 165), (250, 245, 230)


def _missing_status_style(status: str | None) -> tuple[str, tuple[int, int, int]]:
    st = (status or "not_yet_extracted").strip().lower()
    if st == "occluded_in_reviewed_frames":
        return "OCCLUDED (REVIEWED)", (55, 70, 115)
    if st == "not_found_in_reviewed_ranges":
        return "NOT FOUND IN RANGES", (75, 50, 85)
    return "NOT YET EXTRACTED", (55, 65, 80)


@overload
def render_character_turnaround_sheet(
    *,
    entity_id: str,
    display_name: str,
    required_views: list[str],
    unavailable_views: dict[str, str],
    assets: list[AssetRecord],
    out_png: Path,
    tile_w: int = 360,
    tile_h: int = 280,
    cols: int = 4,
    missing_view_statuses: dict[str, dict[str, Any]] | None = None,
    identity_review_state: str | None = None,
    return_metadata: Literal[False] = False,
) -> Path: ...


@overload
def render_character_turnaround_sheet(
    *,
    entity_id: str,
    display_name: str,
    required_views: list[str],
    unavailable_views: dict[str, str],
    assets: list[AssetRecord],
    out_png: Path,
    tile_w: int = 360,
    tile_h: int = 280,
    cols: int = 4,
    missing_view_statuses: dict[str, dict[str, Any]] | None = None,
    identity_review_state: str | None = None,
    return_metadata: Literal[True],
) -> tuple[Path, dict[str, Any]]: ...


def render_character_turnaround_sheet(
    *,
    entity_id: str,
    display_name: str,
    required_views: list[str],
    unavailable_views: dict[str, str],
    assets: list[AssetRecord],
    out_png: Path,
    tile_w: int = 360,
    tile_h: int = 280,
    cols: int = 4,
    missing_view_statuses: dict[str, dict[str, Any]] | None = None,
    identity_review_state: str | None = None,
    return_metadata: bool = False,
) -> Path | tuple[Path, dict[str, Any]]:
    """Render a visual turnaround & detail sheet strictly separating observed master assets, missing-view states, and synthetic previews (REQ-02, REQ-04, REQ-05)."""
    ent_assets = [a for a in assets if a.entity_id == entity_id]
    obs_by_view: dict[str, list[AssetRecord]] = {}
    synth_assets: list[AssetRecord] = []
    for a in ent_assets:
        if a.provenance_kind == "observed_master":
            obs_by_view.setdefault(a.view, []).append(a)
        else:
            synth_assets.append(a)

    # Ensure every required view plus any extra observed views appear in the observed grid.
    ordered_views: list[str] = list(required_views)
    for v in obs_by_view:
        if v not in ordered_views:
            ordered_views.append(v)

    mvs = missing_view_statuses or {}
    rendered_tiles_meta: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    for v in ordered_views:
        tile = np.full((tile_h, tile_w, 3), (24, 24, 28), dtype=np.uint8)
        obs = obs_by_view.get(v, [])
        chosen = obs[0] if obs else None

        if chosen is not None:
            im = cv2.imread(chosen.derived_crop_path)
            if im is not None:
                ih, iw = im.shape[:2]
                avail_h = tile_h - 50
                scale = min((tile_w - 16) / max(iw, 1), avail_h / max(ih, 1))
                nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
                resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
                ox = (tile_w - nw) // 2
                oy = 42 + (avail_h - nh) // 2
                tile[oy : oy + nh, ox : ox + nw] = resized

                # Clearly mark target subject when multi-character context remains in crop
                if chosen.contains_other_characters and chosen.target_subject_box is not None:
                    tx, ty, tw_box, th_box = chosen.target_subject_box
                    rx1 = ox + round(tx * scale)
                    ry1 = oy + round(ty * scale)
                    rx2 = ox + round((tx + tw_box) * scale)
                    ry2 = oy + round((ty + th_box) * scale)
                    cv2.rectangle(tile, (rx1, ry1), (rx2, ry2), (0, 235, 255), 2)
                    cv2.rectangle(tile, (rx1, max(40, ry1 - 16)), (min(tile_w - 2, rx1 + 58), ry1), (0, 140, 165), -1)
                    cv2.putText(
                        tile,
                        "TARGET",
                        (rx1 + 4, max(52, ry1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )

            hdr_col = (30, 88, 48)
            tag = f"OBS t={chosen.timestamp_seconds:.1f}s" if chosen.timestamp_seconds is not None else "OBSERVED"
            if chosen.contains_other_characters:
                tag += " [TARGET]"
            cv2.rectangle(tile, (0, 0), (tile_w, 38), hdr_col, -1)
            _put_fitted_text(
                tile,
                f"{v.upper()} | {tag}",
                (8, 25),
                tile_w - 16,
                base_scale=0.45,
                min_scale=0.33,
                color=(240, 248, 242),
                thickness=1,
            )
            rendered_tiles_meta.append(
                {
                    "view": v,
                    "status": "observed_master",
                    "asset_id": chosen.asset_id,
                    "timestamp_seconds": chosen.timestamp_seconds,
                    "derived_crop_path": chosen.derived_crop_path,
                    "provenance_kind": chosen.provenance_kind,
                    "contains_other_characters": chosen.contains_other_characters,
                }
            )
        else:
            info = mvs.get(v, {})
            miss_status = str(info.get("status", "not_yet_extracted"))
            reason = str(info.get("reason") or unavailable_views.get(v) or "Not yet extracted from bounded ranges")
            ranges = info.get("reviewed_ranges") or []
            status_label, hdr_col = _missing_status_style(miss_status)

            cv2.rectangle(tile, (0, 0), (tile_w, 38), hdr_col, -1)
            _put_fitted_text(
                tile,
                f"{v.upper()} | {status_label}",
                (8, 25),
                tile_w - 16,
                base_scale=0.43,
                min_scale=0.32,
                color=(225, 230, 248),
                thickness=1,
            )
            lines = _wrap_text_to_width(reason, tile_w - 24, font_scale=0.43, thickness=1, max_lines=5)
            start_y = max(72, (tile_h - len(lines) * 22) // 2 + 12)
            for li, line in enumerate(lines):
                cv2.putText(
                    tile,
                    line,
                    (12, start_y + li * 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (185, 190, 205),
                    1,
                    cv2.LINE_AA,
                )
            if ranges:
                range_txt = f"Reviewed: {', '.join(str(r) for r in ranges)}"
                _put_fitted_text(
                    tile,
                    range_txt,
                    (12, tile_h - 16),
                    tile_w - 24,
                    base_scale=0.38,
                    min_scale=0.30,
                    color=(140, 165, 195),
                    thickness=1,
                )
            rendered_tiles_meta.append(
                {
                    "view": v,
                    "status": miss_status,
                    "asset_id": None,
                    "timestamp_seconds": None,
                    "derived_crop_path": None,
                    "provenance_kind": None,
                    "reason": reason,
                    "reviewed_ranges": list(ranges),
                }
            )

        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (70, 72, 84), 1)
        tiles.append(tile)

    while len(tiles) % cols != 0:
        tiles.append(np.full((tile_h, tile_w, 3), (18, 18, 22), dtype=np.uint8))

    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    body = np.vstack(rows)

    # Strictly separate synthetic / proxy previews into their own warning-banded section below observed views
    rendered_synth_meta: list[dict[str, Any]] = []
    if synth_assets:
        syn_banner = np.full((34, body.shape[1], 3), (28, 52, 120), dtype=np.uint8)
        _put_fitted_text(
            syn_banner,
            "SEPARATE SYNTHETIC / PROXY PREVIEWS (NOT IDENTITY EVIDENCE - EXCLUDED FROM AUTHORITATIVE USE)",
            (14, 23),
            body.shape[1] - 28,
            base_scale=0.48,
            min_scale=0.34,
            color=(255, 235, 200),
            thickness=1,
        )
        syn_tiles: list[np.ndarray] = []
        for s_asset in synth_assets:
            st = np.full((tile_h, tile_w, 3), (26, 22, 22), dtype=np.uint8)
            im = cv2.imread(s_asset.derived_crop_path)
            if im is not None:
                ih, iw = im.shape[:2]
                avail_h = tile_h - 50
                scale = min((tile_w - 16) / max(iw, 1), avail_h / max(ih, 1))
                nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
                resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
                ox = (tile_w - nw) // 2
                oy = 42 + (avail_h - nh) // 2
                st[oy : oy + nh, ox : ox + nw] = resized
            cv2.rectangle(st, (0, 0), (tile_w, 38), (30, 75, 165), -1)
            lbl = f"{s_asset.view.upper()} | SYNTHETIC PROXY"
            _put_fitted_text(
                st,
                lbl,
                (8, 25),
                tile_w - 16,
                base_scale=0.42,
                min_scale=0.30,
                color=(255, 240, 225),
                thickness=1,
            )
            cv2.rectangle(st, (0, 0), (tile_w - 1, tile_h - 1), (60, 95, 185), 2)
            syn_tiles.append(st)
            rendered_synth_meta.append(
                {
                    "view": s_asset.view,
                    "asset_id": s_asset.asset_id,
                    "derived_crop_path": s_asset.derived_crop_path,
                    "provenance_kind": s_asset.provenance_kind,
                    "approved_for_authoritative_use": s_asset.approved_for_authoritative_use,
                }
            )
        while len(syn_tiles) % cols != 0:
            syn_tiles.append(np.full((tile_h, tile_w, 3), (18, 18, 22), dtype=np.uint8))
        syn_rows = [np.hstack(syn_tiles[i : i + cols]) for i in range(0, len(syn_tiles), cols)]
        body = np.vstack([body, syn_banner, np.vstack(syn_rows)])

    banner_h = 58
    banner = np.full((banner_h, body.shape[1], 3), (16, 18, 24), dtype=np.uint8)
    badge_w = 0
    if identity_review_state is not None:
        b_txt, b_bg, b_fg = _review_state_style(identity_review_state)
        badge_label = f"REVIEW: {b_txt}"
        (btw, _), _ = cv2.getTextSize(badge_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        badge_w = btw + 28
        bx1 = body.shape[1] - badge_w - 14
        cv2.rectangle(banner, (bx1, 13), (body.shape[1] - 14, 45), b_bg, -1)
        cv2.rectangle(banner, (bx1, 13), (body.shape[1] - 14, 45), (160, 165, 175), 1)
        cv2.putText(banner, badge_label, (bx1 + 12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.50, b_fg, 1, cv2.LINE_AA)

    title_max_w = body.shape[1] - badge_w - 40
    _put_fitted_text(
        banner,
        f"PUPPET REFERENCE SHEET: {display_name} ({entity_id})",
        (16, 37),
        title_max_w,
        base_scale=0.68,
        min_scale=0.38,
        color=(242, 244, 248),
        thickness=2,
    )
    sheet = np.vstack([banner, body])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)

    meta: dict[str, Any] = {
        "entity_id": entity_id,
        "display_name": display_name,
        "identity_review_state": identity_review_state,
        "sheet_path": str(out_png.resolve()),
        "sheet_sha256": compute_sha256(out_png),
        "tiles": rendered_tiles_meta,
        "synthetic_previews": rendered_synth_meta,
    }
    if return_metadata:
        return out_png, meta
    return out_png


def select_best_observed_portrait(
    entry: CharacterInventoryEntry,
    assets: list[AssetRecord],
) -> AssetRecord | None:
    """Select the single best observed master portrait for a character (never synthetic)."""
    obs = [
        a
        for a in assets
        if a.entity_id == entry.character_id and a.provenance_kind == "observed_master"
    ]
    if not obs:
        return None
    if entry.preferred_portrait_asset_id:
        for a in obs:
            if a.asset_id == entry.preferred_portrait_asset_id:
                return a
    # Prefer isolated single-character crops over multi-character crops, then by portrait view priority.
    priority = {v: i for i, v in enumerate(PORTRAIT_VIEW_PRIORITY)}
    obs_sorted = sorted(
        obs,
        key=lambda a: (
            1 if a.contains_other_characters else 0,
            priority.get(a.view, 99),
            a.asset_id,
        ),
    )
    return obs_sorted[0]


@overload
def render_character_catalogue_overview(
    *,
    inventory: list[CharacterInventoryEntry],
    assets: list[AssetRecord],
    out_png: Path,
    cols: int = 7,
    card_w: int = 270,
    card_h: int = 315,
    return_metadata: Literal[False] = False,
) -> Path: ...


@overload
def render_character_catalogue_overview(
    *,
    inventory: list[CharacterInventoryEntry],
    assets: list[AssetRecord],
    out_png: Path,
    cols: int = 7,
    card_w: int = 270,
    card_h: int = 315,
    return_metadata: Literal[True],
) -> tuple[Path, dict[str, Any]]: ...


def render_character_catalogue_overview(
    *,
    inventory: list[CharacterInventoryEntry],
    assets: list[AssetRecord],
    out_png: Path,
    cols: int = 7,
    card_w: int = 270,
    card_h: int = 315,
    return_metadata: bool = False,
) -> Path | tuple[Path, dict[str, Any]]:
    """Render a compact catalogue overview poster showing one best observed portrait per character (REQ-05)."""
    actual_cols = max(1, min(cols, len(inventory)))
    cards: list[np.ndarray] = []
    cards_meta: list[dict[str, Any]] = []

    img_top = 34
    img_h = card_h - 110  # generous footer for 2-line readable name + provenance line

    for entry in inventory:
        card = np.full((card_h, card_w, 3), (24, 25, 30), dtype=np.uint8)
        badge_txt, badge_bg, badge_fg = _review_state_style(entry.identity_review_state)
        cv2.rectangle(card, (0, 0), (card_w, 30), badge_bg, -1)
        _put_fitted_text(
            card,
            f"{badge_txt} | {entry.role.replace('_', ' ').upper()}",
            (8, 20),
            card_w - 16,
            base_scale=0.40,
            min_scale=0.30,
            color=badge_fg,
            thickness=1,
        )

        best = select_best_observed_portrait(entry, assets)
        if best is not None:
            im = cv2.imread(best.derived_crop_path)
            if im is not None:
                ih, iw = im.shape[:2]
                scale = min((card_w - 16) / max(iw, 1), img_h / max(ih, 1))
                nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
                resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
                ox = (card_w - nw) // 2
                oy = img_top + (img_h - nh) // 2
                card[oy : oy + nh, ox : ox + nw] = resized
                if best.contains_other_characters and best.target_subject_box is not None:
                    tx, ty, tw_box, th_box = best.target_subject_box
                    rx1 = ox + round(tx * scale)
                    ry1 = oy + round(ty * scale)
                    rx2 = ox + round((tx + tw_box) * scale)
                    ry2 = oy + round((ty + th_box) * scale)
                    cv2.rectangle(card, (rx1, ry1), (rx2, ry2), (0, 235, 255), 2)
            prov_line = (
                f"obs: {best.view} @ t={best.timestamp_seconds:.1f}s"
                if best.timestamp_seconds is not None
                else f"obs: {best.view}"
            )
        else:
            cv2.rectangle(card, (14, img_top + 12), (card_w - 14, img_top + img_h - 12), (34, 34, 42), -1)
            cv2.rectangle(card, (14, img_top + 12), (card_w - 14, img_top + img_h - 12), (80, 75, 110), 1)
            msg = "NO OBSERVED MASTER PORTRAIT"
            lines_no = _wrap_text_to_width(msg, card_w - 40, font_scale=0.44, thickness=1, max_lines=2)
            for li, ln in enumerate(lines_no):
                cv2.putText(card, ln, (24, img_top + img_h // 2 - 8 + li * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 190, 210), 1, cv2.LINE_AA)
            prov_line = "unresolved / evidence retained"

        # Readable footer background
        footer_y = img_top + img_h + 4
        cv2.rectangle(card, (0, footer_y), (card_w, card_h), (18, 19, 24), -1)
        name_lines = _wrap_text_to_width(entry.display_name, card_w - 16, font_scale=0.46, thickness=1, max_lines=2)
        for li, nl in enumerate(name_lines):
            cv2.putText(
                card,
                nl,
                (8, footer_y + 20 + li * 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (244, 246, 250),
                1,
                cv2.LINE_AA,
            )
        _put_fitted_text(
            card,
            prov_line,
            (8, card_h - 12),
            card_w - 16,
            base_scale=0.38,
            min_scale=0.29,
            color=(150, 185, 165) if best is not None else (180, 155, 165),
            thickness=1,
        )
        cv2.rectangle(card, (0, 0), (card_w - 1, card_h - 1), (75, 78, 92), 1)
        cards.append(card)
        cards_meta.append(
            {
                "character_id": entry.character_id,
                "display_name": entry.display_name,
                "identity_review_state": entry.identity_review_state,
                "portrait_asset_id": best.asset_id if best is not None else None,
                "portrait_view": best.view if best is not None else None,
                "portrait_timestamp_seconds": best.timestamp_seconds if best is not None else None,
                "portrait_crop_path": best.derived_crop_path if best is not None else None,
            }
        )

    while len(cards) % actual_cols != 0:
        cards.append(np.full((card_h, card_w, 3), (16, 17, 21), dtype=np.uint8))

    rows = [np.hstack(cards[i : i + actual_cols]) for i in range(0, len(cards), actual_cols)]
    body = np.vstack(rows)

    n_conf = sum(1 for e in inventory if e.identity_review_state == "confirmed")
    n_unc = sum(1 for e in inventory if e.identity_review_state == "uncertain")
    n_unk = sum(1 for e in inventory if e.identity_review_state == "unknown")

    banner = np.full((66, body.shape[1], 3), (14, 16, 22), dtype=np.uint8)
    _put_fitted_text(
        banner,
        f"DARK CRYSTAL CHARACTER CATALOGUE OVERVIEW ({len(inventory)} ENTRIES)  |  CONFIRMED: {n_conf}  |  UNCERTAIN: {n_unc}  |  UNKNOWN: {n_unk}",
        (16, 30),
        body.shape[1] - 32,
        base_scale=0.66,
        min_scale=0.36,
        color=(245, 247, 250),
        thickness=2,
    )
    _put_fitted_text(
        banner,
        "Observed master portraits only (synthetic/proxy images strictly excluded). Yellow box marks target subject when multi-character context remains.",
        (16, 54),
        body.shape[1] - 32,
        base_scale=0.45,
        min_scale=0.30,
        color=(175, 195, 215),
        thickness=1,
    )

    poster = np.vstack([banner, body])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), poster)

    meta: dict[str, Any] = {
        "overview_path": str(out_png.resolve()),
        "overview_sha256": compute_sha256(out_png),
        "total_characters": len(inventory),
        "review_state_counts": {"confirmed": n_conf, "uncertain": n_unc, "unknown": n_unk},
        "cards": cards_meta,
    }
    if return_metadata:
        return out_png, meta
    return out_png


def reproduce_and_compare_observed_crops(
    assets: list[AssetRecord],
    *,
    sample_limit: int | None = None,
    scratch_dir: Path | None = None,
    max_mean_abs_diff: float = 2.0,
) -> dict[str, Any]:
    """Re-extract representative observed master frames directly from source video and compare cropped pixels (REQ-01)."""
    observed = [a for a in assets if a.provenance_kind == "observed_master"]
    if sample_limit is not None and sample_limit < len(observed):
        # Deterministically sample evenly across the list
        step = max(1, len(observed) // max(sample_limit, 1))
        chosen = observed[::step][:sample_limit]
    else:
        chosen = observed

    mismatches: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    cleanup_tmp: tempfile.TemporaryDirectory[str] | None = None
    if scratch_dir is None:
        cleanup_tmp = tempfile.TemporaryDirectory(prefix="repro_crop_")
        work_dir = Path(cleanup_tmp.name)
    else:
        work_dir = scratch_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        frame_cache: dict[tuple[str, float], Path] = {}
        for asset in chosen:
            src_p = Path(asset.master_source_path)
            crop_p = Path(asset.derived_crop_path)
            if not src_p.exists():
                mismatches.append({"asset_id": asset.asset_id, "error": f"master source missing: {src_p}"})
                continue
            if asset.timestamp_seconds is None or asset.timestamp_seconds < 0:
                mismatches.append({"asset_id": asset.asset_id, "error": "missing/negative timestamp_seconds"})
                continue
            if not crop_p.exists():
                mismatches.append({"asset_id": asset.asset_id, "error": f"stored crop missing: {crop_p}"})
                continue
            stored_crop = cv2.imread(str(crop_p))
            if stored_crop is None:
                mismatches.append({"asset_id": asset.asset_id, "error": f"stored crop unreadable: {crop_p}"})
                continue

            fkey = (str(src_p.resolve()), float(asset.timestamp_seconds))
            if fkey not in frame_cache:
                ts_ms = round(float(asset.timestamp_seconds) * 1000)
                out_f = work_dir / f"repro_{hashlib.sha1(str(fkey).encode()).hexdigest()[:10]}_{ts_ms}ms.png"
                _extract_full_master_frame(src_p, float(asset.timestamp_seconds), out_f)
                frame_cache[fkey] = out_f
            repro_frame = cv2.imread(str(frame_cache[fkey]))
            if repro_frame is None:
                mismatches.append({"asset_id": asset.asset_id, "error": "failed to decode reproduced frame"})
                continue

            fh, fw = repro_frame.shape[:2]
            x, y, w, h = [int(v) for v in asset.crop_box]
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > fw or y + h > fh:
                mismatches.append({"asset_id": asset.asset_id, "error": f"invalid crop_box {asset.crop_box} for {fw}x{fh}"})
                continue

            repro_crop = repro_frame[y : y + h, x : x + w]
            if repro_crop.shape != stored_crop.shape:
                mismatches.append(
                    {
                        "asset_id": asset.asset_id,
                        "error": f"shape mismatch: repro {repro_crop.shape} vs stored {stored_crop.shape}",
                    }
                )
                continue

            mad = float(np.abs(repro_crop.astype(np.float32) - stored_crop.astype(np.float32)).mean())
            rec = {"asset_id": asset.asset_id, "mean_abs_diff": round(mad, 4), "matched": mad <= max_mean_abs_diff}
            comparisons.append(rec)
            if not rec["matched"]:
                mismatches.append(rec)
    finally:
        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()

    return {
        "checked_count": len(chosen),
        "all_matched": len(mismatches) == 0,
        "mismatches": mismatches,
        "comparisons": comparisons,
    }


def _visual_similarity_pair(im_a: np.ndarray, im_b: np.ndarray) -> tuple[float, float]:
    """Return (normalized grayscale correlation, mean absolute pixel diff on 64x64 RGB) for duplicate screening."""
    ra = cv2.resize(im_a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    rb = cv2.resize(im_b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    mad = float(np.abs(ra - rb).mean())
    ga = cv2.cvtColor(ra.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32).flatten()
    gb = cv2.cvtColor(rb.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32).flatten()
    ga -= float(ga.mean())
    gb -= float(gb.mean())
    denom = float(np.linalg.norm(ga) * np.linalg.norm(gb))
    ncc = float(np.dot(ga, gb) / denom) if denom > 1e-6 else 0.0
    return ncc, mad


def audit_character_catalogue(
    inventory: list[CharacterInventoryEntry],
    props_envs: list[PropEnvironmentEntry],
    assets: list[AssetRecord],
) -> dict[str, Any]:
    """Run deterministic catalogue audit covering REQ-01, REQ-02, REQ-03, and REQ-04."""
    req01_errors: list[str] = []
    req02_flags: list[dict[str, Any]] = []
    req03_errors: list[str] = []
    req04_errors: list[str] = []

    inv_by_id = {c.character_id: c for c in inventory}

    # --- REQ-01: Observed provenance, valid source/timestamp/crop_box, exact original-to-crop agreement ---
    for asset in assets:
        if asset.provenance_kind != "observed_master":
            continue
        src_p = Path(asset.master_source_path)
        orig_p = Path(asset.original_frame_path)
        crop_p = Path(asset.derived_crop_path)
        if not src_p.exists():
            req01_errors.append(f"{asset.asset_id}: master_source_path missing ({src_p})")
        if asset.timestamp_seconds is None or asset.timestamp_seconds < 0:
            req01_errors.append(f"{asset.asset_id}: invalid timestamp_seconds ({asset.timestamp_seconds})")
        if not orig_p.exists() or not crop_p.exists():
            req01_errors.append(f"{asset.asset_id}: original_frame_path or derived_crop_path missing")
            continue
        orig_im = cv2.imread(str(orig_p))
        crop_im = cv2.imread(str(crop_p))
        if orig_im is None or crop_im is None:
            req01_errors.append(f"{asset.asset_id}: failed to decode original frame or derived crop")
            continue
        fh, fw = orig_im.shape[:2]
        if len(asset.crop_box) != 4:
            req01_errors.append(f"{asset.asset_id}: malformed crop_box {asset.crop_box}")
            continue
        x, y, w, h = [int(v) for v in asset.crop_box]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > fw or y + h > fh:
            req01_errors.append(f"{asset.asset_id}: out-of-bounds crop_box {asset.crop_box} for frame {fw}x{fh}")
            continue
        expected_crop = orig_im[y : y + h, x : x + w]
        if expected_crop.shape != crop_im.shape or float(np.abs(expected_crop.astype(np.float32) - crop_im.astype(np.float32)).mean()) > 1.0:
            req01_errors.append(f"{asset.asset_id}: derived crop pixels do not match original frame slice at crop_box {asset.crop_box}")

    # --- REQ-02: Cross-character duplicate & unexplained overlap detection (shared frames with distinct crops allowed) ---
    char_obs = [a for a in assets if a.entity_kind == "character" and a.provenance_kind == "observed_master"]
    decoded_crops: dict[str, np.ndarray] = {}
    for a in char_obs:
        im = cv2.imread(a.derived_crop_path)
        if im is not None:
            decoded_crops[a.asset_id] = im

    for i in range(len(char_obs)):
        a = char_obs[i]
        for j in range(i + 1, len(char_obs)):
            b = char_obs[j]
            if a.entity_id == b.entity_id:
                continue
            # Skip intentional species-ensemble wide shot vs individual member check ONLY if exact crop isn't identical
            role_a = inv_by_id[a.entity_id].role if a.entity_id in inv_by_id else ""
            role_b = inv_by_id[b.entity_id].role if b.entity_id in inv_by_id else ""

            if a.derived_crop_sha256 == b.derived_crop_sha256:
                req02_flags.append(
                    {
                        "reason": "exact_sha256_duplicate_across_characters",
                        "asset_a": a.asset_id,
                        "entity_a": a.entity_id,
                        "asset_b": b.asset_id,
                        "entity_b": b.entity_id,
                    }
                )
                continue

            same_frame = a.original_frame_sha256 == b.original_frame_sha256 or (
                a.timestamp_seconds is not None
                and b.timestamp_seconds is not None
                and abs(a.timestamp_seconds - b.timestamp_seconds) < 0.05
            )
            if same_frame and len(a.crop_box) == 4 and len(b.crop_box) == 4:
                iou = _bbox_iou(a.crop_box, b.crop_box)
                if iou >= 0.45:
                    req02_flags.append(
                        {
                            "reason": "high_iou_same_frame_overlap_across_characters",
                            "iou": round(iou, 4),
                            "asset_a": a.asset_id,
                            "entity_a": a.entity_id,
                            "asset_b": b.asset_id,
                            "entity_b": b.entity_id,
                        }
                    )
                    continue

            # Near-duplicate visual check across different named individual characters
            if role_a != "species_representative" and role_b != "species_representative":
                im_a = decoded_crops.get(a.asset_id)
                im_b = decoded_crops.get(b.asset_id)
                if im_a is not None and im_b is not None:
                    ncc, mad = _visual_similarity_pair(im_a, im_b)
                    if (ncc >= 0.92 and mad <= 18.0) or mad <= 10.0:
                        req02_flags.append(
                            {
                                "reason": "near_identical_visual_crop_across_characters",
                                "ncc": round(ncc, 4),
                                "mean_abs_diff": round(mad, 3),
                                "asset_a": a.asset_id,
                                "entity_a": a.entity_id,
                                "asset_b": b.asset_id,
                                "entity_b": b.entity_id,
                            }
                        )

    # --- REQ-03: Explicit identity review states; automated similarity scores alone cannot confirm ---
    for entry in inventory:
        if entry.identity_review_state not in VALID_IDENTITY_REVIEW_STATES:
            req03_errors.append(
                f"{entry.character_id}: invalid identity_review_state '{entry.identity_review_state}' "
                f"(must be one of {VALID_IDENTITY_REVIEW_STATES})"
            )
            continue
        if entry.identity_review_state == "confirmed":
            basis = entry.identity_review_basis.strip().lower()
            if not basis or basis in AUTOMATED_ONLY_REVIEW_BASES or "automated" in basis or "similarity_only" in basis:
                req03_errors.append(
                    f"{entry.character_id}: confirmed identity cannot rely on automated similarity alone "
                    f"(identity_review_basis='{entry.identity_review_basis}')"
                )
            if not entry.identity_review_evidence.strip():
                req03_errors.append(
                    f"{entry.character_id}: confirmed identity requires non-empty identity_review_evidence"
                )
            if entry.coverage_status == "unresolved":
                req03_errors.append(
                    f"{entry.character_id}: unresolved entry cannot be marked confirmed"
                )

    # --- REQ-04: Missing view taxonomy & ban unsupported film-wide non-existence claims ---
    obs_views_by_entity: dict[str, set[str]] = {}
    for a in assets:
        if a.provenance_kind == "observed_master":
            obs_views_by_entity.setdefault(a.entity_id, set()).add(a.view)

    for entry in inventory:
        if entry.coverage_status == "unresolved":
            continue
        req_views = (
            list(ALL_PRINCIPAL_REQUIRED_VIEWS)
            if entry.role == "principal"
            else ["front", "three_quarter", "costume"]
        )
        obs = obs_views_by_entity.get(entry.character_id, set())
        for v in req_views:
            if v in obs:
                continue
            st_info = entry.missing_view_statuses.get(v)
            if not isinstance(st_info, dict):
                req04_errors.append(
                    f"{entry.character_id}: missing view '{v}' lacks structured missing_view_statuses entry"
                )
                continue
            st = str(st_info.get("status", "")).strip()
            reason = str(st_info.get("reason", "")).strip()
            reviewed_ranges = st_info.get("reviewed_ranges") or []
            if st not in VALID_MISSING_VIEW_STATES:
                req04_errors.append(
                    f"{entry.character_id}: missing view '{v}' has invalid status '{st}' "
                    f"(must be one of {VALID_MISSING_VIEW_STATES})"
                )
            if not reason:
                req04_errors.append(f"{entry.character_id}: missing view '{v}' has empty reason")
            if st in ("occluded_in_reviewed_frames", "not_found_in_reviewed_ranges") and len(reviewed_ranges) == 0:
                req04_errors.append(
                    f"{entry.character_id}: missing view '{v}' with status '{st}' requires non-empty reviewed_ranges"
                )
            if _UNSUPPORTED_FILMWIDE_CLAIM_RE.search(reason):
                req04_errors.append(
                    f"{entry.character_id}: missing view '{v}' makes unsupported film-wide non-existence claim: '{reason}'"
                )

    base_val = validate_asset_registry(inventory, props_envs, assets)
    return {
        "valid": (
            base_val["valid"]
            and len(req01_errors) == 0
            and len(req02_flags) == 0
            and len(req03_errors) == 0
            and len(req04_errors) == 0
        ),
        "base_registry_validation": base_val,
        "req01_provenance_passed": len(req01_errors) == 0,
        "req01_errors": req01_errors,
        "req02_no_unexplained_duplicates_passed": len(req02_flags) == 0,
        "req02_duplicate_flags": req02_flags,
        "req03_review_states_passed": len(req03_errors) == 0,
        "req03_errors": req03_errors,
        "req04_missing_views_passed": len(req04_errors) == 0,
        "req04_errors": req04_errors,
    }


def verify_sheets_match_manifest(
    *,
    inventory: list[CharacterInventoryEntry],
    assets: list[AssetRecord],
    sheet_metadata: dict[str, dict[str, Any]],
    overview_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Verify regenerated reference sheets and compact overview agree 1:1 with the manifest (REQ-05)."""
    errors: list[str] = []
    inv_by_id = {c.character_id: c for c in inventory}
    assets_by_id = {a.asset_id: a for a in assets}

    for eid, meta in sheet_metadata.items():
        sheet_p = Path(str(meta.get("sheet_path", "")))
        if not sheet_p.exists():
            errors.append(f"sheet {eid}: file missing at {sheet_p}")
            continue
        im = cv2.imread(str(sheet_p))
        if im is None or im.size == 0:
            errors.append(f"sheet {eid}: unreadable image at {sheet_p}")
        if meta.get("sheet_sha256") and compute_sha256(sheet_p) != meta["sheet_sha256"]:
            errors.append(f"sheet {eid}: sha256 mismatch (stale sheet)")

        if eid in inv_by_id:
            ch = inv_by_id[eid]
            if meta.get("display_name") != ch.display_name:
                errors.append(f"sheet {eid}: display_name mismatch")
            if meta.get("identity_review_state") != ch.identity_review_state:
                errors.append(
                    f"sheet {eid}: review state mismatch ({meta.get('identity_review_state')} != {ch.identity_review_state})"
                )

        for tile in meta.get("tiles", []):
            aid = tile.get("asset_id")
            if aid is None:
                continue
            if aid not in assets_by_id:
                errors.append(f"sheet {eid}: references unknown asset_id {aid}")
                continue
            a = assets_by_id[aid]
            if a.provenance_kind != "observed_master":
                errors.append(f"sheet {eid}: non-observed asset {aid} rendered in observed slot")
            if tile.get("view") != a.view:
                errors.append(f"sheet {eid}: view mismatch for {aid}")
            if tile.get("timestamp_seconds") != a.timestamp_seconds:
                errors.append(f"sheet {eid}: timestamp mismatch for {aid}")
            if tile.get("derived_crop_path") != a.derived_crop_path:
                errors.append(f"sheet {eid}: crop path mismatch for {aid}")

    # Verify overview poster
    ov_p = Path(str(overview_metadata.get("overview_path", "")))
    if not ov_p.exists():
        errors.append(f"overview missing at {ov_p}")
    else:
        ov_im = cv2.imread(str(ov_p))
        if ov_im is None or ov_im.size == 0:
            errors.append(f"overview unreadable at {ov_p}")
        if overview_metadata.get("overview_sha256") and compute_sha256(ov_p) != overview_metadata["overview_sha256"]:
            errors.append("overview sha256 mismatch (stale overview)")

    ov_cards = {c["character_id"]: c for c in overview_metadata.get("cards", [])}
    for ch in inventory:
        if ch.character_id not in ov_cards:
            errors.append(f"overview missing character {ch.character_id}")
            continue
        card = ov_cards[ch.character_id]
        if card.get("display_name") != ch.display_name:
            errors.append(f"overview {ch.character_id}: display_name mismatch")
        if card.get("identity_review_state") != ch.identity_review_state:
            errors.append(f"overview {ch.character_id}: review state mismatch")
        pid = card.get("portrait_asset_id")
        if pid is not None:
            if pid not in assets_by_id:
                errors.append(f"overview {ch.character_id}: unknown portrait_asset_id {pid}")
            else:
                a = assets_by_id[pid]
                if a.provenance_kind != "observed_master":
                    errors.append(f"overview {ch.character_id}: synthetic portrait {pid} used in overview")
                if card.get("portrait_crop_path") != a.derived_crop_path:
                    errors.append(f"overview {ch.character_id}: portrait_crop_path mismatch")
                if card.get("portrait_timestamp_seconds") != a.timestamp_seconds:
                    errors.append(f"overview {ch.character_id}: portrait_timestamp_seconds mismatch")

    return {"valid": len(errors) == 0, "errors": errors}


# ---------------------------------------------------------------------------
# REQ-05: Identification, Retrieval, Persistent Tracking & Held-Out Evaluation
# ---------------------------------------------------------------------------


def extract_identity_embedding(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Extract a deterministic multi-cue appearance + shape descriptor robust to partial occlusion."""
    im = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    if mask is not None:
        m = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
        valid = (m > 0).astype(np.uint8)
    else:
        gray0 = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        valid = (gray0 > 6).astype(np.uint8)
    if int(valid.sum()) < 64:
        valid = np.ones((128, 128), dtype=np.uint8)

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)

    feats: list[np.ndarray] = []

    # 1. Global + 2x2 spatial grid HSV (H-S) & Lab color histograms
    regions = [
        (slice(0, 128), slice(0, 128), 1.4),
        (slice(0, 64), slice(0, 64), 0.9),
        (slice(0, 64), slice(64, 128), 0.9),
        (slice(64, 128), slice(0, 64), 0.7),
        (slice(64, 128), slice(64, 128), 0.7),
    ]
    for ry, rx, weight in regions:
        reg_m = (valid[ry, rx] * 255).astype(np.uint8)
        if int((reg_m > 0).sum()) < 24:
            feats.append(np.zeros(96 + 36, dtype=np.float32))
            continue
        hs = cv2.calcHist([hsv[ry, rx]], [0, 1], reg_m, [12, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
        hs /= float(hs.sum()) + 1e-6
        lab_h = np.concatenate(
            [
                cv2.calcHist([lab[ry, rx]], [ch], reg_m, [12], [0, 256]).flatten().astype(np.float32)
                for ch in (0, 1, 2)
            ]
        )
        lab_h /= float(lab_h.sum()) + 1e-6
        feats.append(np.concatenate([hs * weight, lab_h * weight]))

    # 2. Gradient orientation structure descriptor (4x4 cells x 8 bins = 128 dims)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) * valid.astype(np.float32)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / 22.5
    bin_idx = np.clip(ang.astype(np.int32), 0, 7)
    hog_cells: list[np.ndarray] = []
    for cy in range(0, 128, 32):
        for cx in range(0, 128, 32):
            cell_m = mag[cy : cy + 32, cx : cx + 32].flatten()
            cell_b = bin_idx[cy : cy + 32, cx : cx + 32].flatten()
            h8 = np.bincount(cell_b, weights=cell_m, minlength=8).astype(np.float32)
            h8 /= float(np.linalg.norm(h8)) + 1e-6
            hog_cells.append(h8 * 0.55)
    feats.append(np.concatenate(hog_cells))

    vec = np.concatenate(feats).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / (norm + 1e-8)


@dataclass
class IdentificationResult:
    predicted_id: str
    confidence: float
    second_best_id: str | None
    margin: float
    abstained: bool
    abstention_reason: str | None
    top_candidates: list[dict[str, Any]]
    evidence_asset_ids: list[str]


class _LocalDinoEmbedder:
    """Optional local DINOv2 semantic visual embedder (CPU, zero network, zero GPU contention)."""

    def __init__(self, model_dir: Path) -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        self.model.eval()

    def embed(self, image_bgr: np.ndarray) -> np.ndarray:
        import torch
        from PIL import Image

        pil_im = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=pil_im, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**inputs)
            hs = out.last_hidden_state[0]
            cls_tok = hs[0]
            patch_mean = hs[1:].mean(dim=0)
            feat = torch.cat([cls_tok, patch_mean], dim=0).cpu().numpy().astype(np.float32)
        return feat / (float(np.linalg.norm(feat)) + 1e-8)


class CanonicalIdentityIndex:
    """Searchable appearance index built strictly from authoritative observed assets (REQ-05)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        gallery_hashes: set[str],
        embedder: _LocalDinoEmbedder | None = None,
    ) -> None:
        self.records = records
        self.gallery_hashes = gallery_hashes
        self._embedder = embedder

    def _compute_embedding(self, image_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self._embedder is not None:
            return self._embedder.embed(image_bgr)
        return extract_identity_embedding(image_bgr, mask=mask)

    @classmethod
    def from_assets(
        cls,
        assets: list[AssetRecord],
        *,
        embedding_model_dir: Path | None = None,
    ) -> CanonicalIdentityIndex:
        auth = query_authoritative_assets(assets)
        embedder = (
            _LocalDinoEmbedder(embedding_model_dir)
            if embedding_model_dir is not None and embedding_model_dir.exists()
            else None
        )
        records: list[dict[str, Any]] = []
        gallery_hashes: set[str] = set()
        for asset in auth:
            crop_p = Path(asset.derived_crop_path)
            mask_p = Path(asset.mask_path)
            im = cv2.imread(str(crop_p))
            if im is None:
                continue
            mask_im = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) if mask_p.exists() else None
            embed_im = im
            if asset.other_characters_masked_out and asset.target_subject_box is not None:
                tx, ty, tw_box, th_box = asset.target_subject_box
                sub = im[ty : ty + th_box, tx : tx + tw_box]
                if sub.size > 0:
                    embed_im = sub
            emb = embedder.embed(embed_im) if embedder is not None else extract_identity_embedding(im, mask=mask_im)
            records.append(
                {
                    "asset_id": asset.asset_id,
                    "entity_id": asset.entity_id,
                    "entity_kind": asset.entity_kind,
                    "view": asset.view,
                    "embedding": emb,
                }
            )
            gallery_hashes.add(asset.derived_crop_sha256)
            gallery_hashes.add(compute_sha256(crop_p))
        return cls(records=records, gallery_hashes=gallery_hashes, embedder=embedder)

    def identify(
        self,
        crop_bgr: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        min_similarity: float = 0.62,
        min_margin: float = 0.04,
    ) -> IdentificationResult:
        if not self.records:
            return IdentificationResult(
                predicted_id="UNKNOWN",
                confidence=0.0,
                second_best_id=None,
                margin=0.0,
                abstained=True,
                abstention_reason="empty_authoritative_index",
                top_candidates=[],
                evidence_asset_ids=[],
            )
        q = self._compute_embedding(crop_bgr, mask=mask)
        best_by_entity: dict[str, tuple[float, str]] = {}
        for rec in self.records:
            sim = float(np.dot(q, rec["embedding"]))
            eid = str(rec["entity_id"])
            if eid not in best_by_entity or sim > best_by_entity[eid][0]:
                best_by_entity[eid] = (sim, str(rec["asset_id"]))

        ranked = sorted(best_by_entity.items(), key=lambda kv: kv[1][0], reverse=True)
        top_eid, (top_sim, top_aid) = ranked[0]
        second_eid = ranked[1][0] if len(ranked) > 1 else None
        second_sim = ranked[1][1][0] if len(ranked) > 1 else 0.0
        margin = top_sim - second_sim

        top_candidates = [
            {"entity_id": eid, "similarity": round(sim, 4), "evidence_asset_id": aid}
            for eid, (sim, aid) in ranked[:5]
        ]

        if top_sim < min_similarity:
            return IdentificationResult(
                predicted_id="UNKNOWN",
                confidence=round(top_sim, 4),
                second_best_id=second_eid,
                margin=round(margin, 4),
                abstained=True,
                abstention_reason=f"below_min_similarity ({top_sim:.3f} < {min_similarity:.3f})",
                top_candidates=top_candidates,
                evidence_asset_ids=[top_aid],
            )
        if second_eid is not None and margin < min_margin:
            return IdentificationResult(
                predicted_id="UNKNOWN",
                confidence=round(top_sim, 4),
                second_best_id=second_eid,
                margin=round(margin, 4),
                abstained=True,
                abstention_reason=f"ambiguous_margin ({margin:.3f} < {min_margin:.3f})",
                top_candidates=top_candidates,
                evidence_asset_ids=[top_aid, ranked[1][1][1]],
            )

        return IdentificationResult(
            predicted_id=top_eid,
            confidence=round(top_sim, 4),
            second_best_id=second_eid,
            margin=round(margin, 4),
            abstained=False,
            abstention_reason=None,
            top_candidates=top_candidates,
            evidence_asset_ids=[top_aid],
        )

    @staticmethod
    def save_manual_override(
        overrides_path: Path,
        *,
        region_key: str,
        entity_id: str,
        reviewer: str,
        reason: str,
    ) -> dict[str, Any]:
        overrides_path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = (
            json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
        )
        data[region_key] = {
            "entity_id": entity_id,
            "reviewer": reviewer,
            "reason": reason,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }
        overrides_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    @staticmethod
    def load_manual_overrides(overrides_path: Path) -> dict[str, Any]:
        if not overrides_path.exists():
            return {}
        loaded: dict[str, Any] = json.loads(overrides_path.read_text(encoding="utf-8"))
        return loaded


@dataclass
class HeldOutSample:
    sample_id: str
    image_path: Path
    expected_entity_id: str  # canonical entity_id or "UNKNOWN"


def evaluate_identifier_on_held_out(
    index: CanonicalIdentityIndex,
    samples: list[HeldOutSample],
    *,
    min_similarity: float = 0.62,
    min_margin: float = 0.04,
) -> dict[str, Any]:
    """Evaluate retrieval accuracy, unknown abstention, and confusion matrix with strict leakage guard (REQ-05)."""
    # Strict train/test leakage guard by cryptographic SHA-256 comparison!
    for sample in samples:
        sha = compute_sha256(sample.image_path)
        if sha in index.gallery_hashes:
            raise ValueError(
                f"Train/test leakage detected: held-out sample {sample.sample_id} ({sample.image_path}) "
                f"shares SHA-256 {sha} with gallery asset"
            )

    predictions: dict[str, dict[str, Any]] = {}
    confusion: dict[str, dict[str, int]] = {}
    known_total = 0
    known_correct = 0
    unknown_total = 0
    unknown_correct = 0

    for sample in samples:
        im = cv2.imread(str(sample.image_path))
        if im is None:
            raise FileNotFoundError(f"Held-out sample unreadable: {sample.image_path}")
        res = index.identify(im, min_similarity=min_similarity, min_margin=min_margin)
        pred = res.predicted_id
        exp = sample.expected_entity_id
        confusion.setdefault(exp, {})
        confusion[exp][pred] = confusion[exp].get(pred, 0) + 1

        if exp == "UNKNOWN":
            unknown_total += 1
            if res.abstained and pred == "UNKNOWN":
                unknown_correct += 1
        else:
            known_total += 1
            if pred == exp and not res.abstained:
                known_correct += 1

        predictions[sample.sample_id] = {
            "expected_entity_id": exp,
            "predicted_id": pred,
            "confidence": res.confidence,
            "margin": res.margin,
            "abstained": res.abstained,
            "abstention_reason": res.abstention_reason,
            "top_candidates": res.top_candidates[:3],
        }

    return {
        "train_test_leakage_detected": False,
        "total_samples": len(samples),
        "known_samples": known_total,
        "known_correct": known_correct,
        "known_accuracy": round(known_correct / max(known_total, 1), 4),
        "unknown_samples": unknown_total,
        "unknown_correct": unknown_correct,
        "unknown_abstention_accuracy": round(unknown_correct / max(unknown_total, 1), 4) if unknown_total else 1.0,
        "confusion_matrix": confusion,
        "predictions": predictions,
    }


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(union, 1))


class ShotIdentityTracker:
    """Persistent shot-level multi-character tracker combining IoU and canonical appearance affinity (REQ-05)."""

    def __init__(
        self,
        index: CanonicalIdentityIndex,
        *,
        min_similarity: float = 0.62,
        min_margin: float = 0.04,
        match_threshold: float = 0.35,
    ) -> None:
        self.index = index
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.match_threshold = match_threshold
        self._next_track_id = 1
        self._active_tracks: dict[int, dict[str, Any]] = {}

    def update(self, frame_index: int, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Associate frame detections to persistent track IDs and smoothed canonical identities."""
        det_embs: list[np.ndarray] = []
        det_ids: list[IdentificationResult] = []
        for det in detections:
            crop = det["crop_bgr"]
            mask = det.get("mask")
            det_embs.append(extract_identity_embedding(crop, mask=mask))
            det_ids.append(self.index.identify(crop, mask=mask, min_similarity=self.min_similarity, min_margin=self.min_margin))

        assigned_tracks: dict[int, int] = {}
        used_tracks: set[int] = set()

        # Greedy best-affinity association between active tracks and current detections
        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self._active_tracks.items():
            for di, det in enumerate(detections):
                iou = _bbox_iou(tr["bbox"], det["bbox"])
                app = float(np.dot(tr["embedding"], det_embs[di]))
                score = 0.55 * iou + 0.45 * app
                if score >= self.match_threshold:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True)
        for _score, tid, di in pairs:
            if tid in used_tracks or di in assigned_tracks:
                continue
            used_tracks.add(tid)
            assigned_tracks[di] = tid

        results: list[dict[str, Any]] = []
        for di, det in enumerate(detections):
            id_res = det_ids[di]
            if di in assigned_tracks:
                tid = assigned_tracks[di]
                tr = self._active_tracks[tid]
                tr["bbox"] = list(det["bbox"])
                tr["embedding"] = 0.7 * tr["embedding"] + 0.3 * det_embs[di]
                tr["embedding"] /= float(np.linalg.norm(tr["embedding"])) + 1e-8
                tr["last_frame"] = frame_index
                if not id_res.abstained:
                    tr["votes"][id_res.predicted_id] = tr["votes"].get(id_res.predicted_id, 0) + 1
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                votes: dict[str, int] = {}
                if not id_res.abstained:
                    votes[id_res.predicted_id] = 1
                self._active_tracks[tid] = {
                    "bbox": list(det["bbox"]),
                    "embedding": det_embs[di],
                    "last_frame": frame_index,
                    "votes": votes,
                }
                tr = self._active_tracks[tid]

            entity_id = (
                max(tr["votes"].items(), key=lambda kv: kv[1])[0] if tr["votes"] else "UNKNOWN"
            )
            results.append(
                {
                    "frame_index": frame_index,
                    "track_id": tid,
                    "bbox": list(det["bbox"]),
                    "entity_id": entity_id,
                    "frame_predicted_id": id_res.predicted_id,
                    "confidence": id_res.confidence,
                    "abstained": entity_id == "UNKNOWN",
                    "abstention_reason": id_res.abstention_reason,
                }
            )
        return results


def scan_master_shot_index(
    master_path: Path,
    out_path: Path,
    *,
    sample_interval_seconds: float = 2.0,
    cut_threshold: float = 22.0,
) -> dict[str, Any]:
    """Scan the entire good-quality master to build a deterministic shot index for asset mining."""
    info = probe_media(master_path)
    duration_s = float(info.duration_seconds)
    master_sha = _cached_sha256(master_path)

    cap = cv2.VideoCapture(str(master_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    prev_small: np.ndarray | None = None
    shots: list[dict[str, Any]] = []
    shot_start = 0.0
    shot_idx = 0

    t = 0.0
    while t < duration_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok:
            break
        small = cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        luma = float(small.mean())
        diff = float(np.abs(small - prev_small).mean()) if prev_small is not None else 0.0
        if prev_small is not None and diff >= cut_threshold:
            shots.append(
                {
                    "shot_index": shot_idx,
                    "start_seconds": round(shot_start, 2),
                    "end_seconds": round(t, 2),
                    "mid_seconds": round((shot_start + t) / 2.0, 2),
                    "mid_frame_index": round(((shot_start + t) / 2.0) * fps),
                    "mean_luma": round(luma, 2),
                }
            )
            shot_idx += 1
            shot_start = t
        prev_small = small
        t += sample_interval_seconds
    cap.release()

    if shot_start < duration_s:
        shots.append(
            {
                "shot_index": shot_idx,
                "start_seconds": round(shot_start, 2),
                "end_seconds": round(duration_s, 2),
                "mid_seconds": round((shot_start + duration_s) / 2.0, 2),
                "mid_frame_index": round(((shot_start + duration_s) / 2.0) * fps),
                "mean_luma": 0.0,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "master_source_path": str(master_path.resolve()),
        "master_source_sha256": master_sha,
        "duration_seconds": round(duration_s, 3),
        "fps": round(fps, 4),
        "sample_interval_seconds": sample_interval_seconds,
        "total_shots_indexed": len(shots),
        "shots": shots,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
