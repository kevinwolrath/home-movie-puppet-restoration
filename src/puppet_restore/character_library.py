"""Canonical digital puppet asset library, coverage validation, identification, and shot-level tracking (Smoke 07)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


def build_character_inventory(
    entries: list[CharacterInventoryEntry],
    out_path: Path,
) -> dict[str, Any]:
    """Validate and serialize complete character inventory (REQ-01)."""
    seen_ids: set[str] = set()
    unresolved_ids: list[str] = []
    for entry in entries:
        if not entry.character_id or not entry.character_id.strip():
            raise ValueError("CharacterInventoryEntry requires a non-empty stable character_id")
        if entry.character_id in seen_ids:
            raise ValueError(f"Duplicate character_id (never silently merge identities): {entry.character_id}")
        seen_ids.add(entry.character_id)
        if entry.coverage_status == "unresolved" or len(entry.unresolved_flags) > 0:
            unresolved_ids.append(entry.character_id)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "total_characters": len(entries),
        "principal_count": sum(1 for e in entries if e.role == "principal"),
        "recurring_count": sum(1 for e in entries if e.role == "recurring"),
        "species_representative_count": sum(1 for e in entries if e.role == "species_representative"),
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


def _compute_crop_foreground_mask(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute a clean foreground alpha mask inside an extracted entity crop."""
    h, w = crop_bgr.shape[:2]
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
) -> AssetRecord:
    """Extract an observed master frame and separate derived crop/mask with full SHA-256 provenance (REQ-03)."""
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

    crop_im = orig_im[y : y + h, x : x + w].copy()
    mask_im = _compute_crop_foreground_mask(crop_im)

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


def render_character_turnaround_sheet(
    *,
    entity_id: str,
    display_name: str,
    required_views: list[str],
    unavailable_views: dict[str, str],
    assets: list[AssetRecord],
    out_png: Path,
    tile_w: int = 340,
    tile_h: int = 260,
    cols: int = 4,
) -> Path:
    """Render a visual turnaround & detail sheet separating observed master assets, synthetic views, and unavailable slots (REQ-02)."""
    ent_assets = [a for a in assets if a.entity_id == entity_id]
    by_view: dict[str, list[AssetRecord]] = {}
    for a in ent_assets:
        by_view.setdefault(a.view, []).append(a)

    # Ensure every required view plus any extra observed views appear cleanly.
    ordered_views: list[str] = list(required_views)
    for v in by_view:
        if v not in ordered_views:
            ordered_views.append(v)

    tiles: list[np.ndarray] = []
    for v in ordered_views:
        tile = np.full((tile_h, tile_w, 3), (24, 24, 28), dtype=np.uint8)
        obs = [a for a in by_view.get(v, []) if a.provenance_kind == "observed_master"]
        syn = [a for a in by_view.get(v, []) if a.provenance_kind != "observed_master"]
        chosen = obs[0] if obs else (syn[0] if syn else None)

        if chosen is not None:
            im = cv2.imread(chosen.derived_crop_path)
            if im is not None:
                ih, iw = im.shape[:2]
                avail_h = tile_h - 46
                scale = min((tile_w - 16) / max(iw, 1), avail_h / max(ih, 1))
                nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
                resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
                ox = (tile_w - nw) // 2
                oy = 40 + (avail_h - nh) // 2
                tile[oy : oy + nh, ox : ox + nw] = resized

            if chosen.provenance_kind == "observed_master":
                hdr_col = (30, 85, 45)
                tag = f"OBSERVED t={chosen.timestamp_seconds:.1f}s" if chosen.timestamp_seconds is not None else "OBSERVED"
            else:
                hdr_col = (30, 75, 165)
                tag = "SYNTHETIC (UNAPPROVED)" if not chosen.approved_for_authoritative_use else "SYNTHETIC (APPROVED)"
            cv2.rectangle(tile, (0, 0), (tile_w, 36), hdr_col, -1)
            cv2.putText(tile, f"{v.upper()} | {tag}"[:38], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 245, 240), 1, cv2.LINE_AA)
        else:
            reason = unavailable_views.get(v, "NOT YET MINED")
            cv2.rectangle(tile, (0, 0), (tile_w, 36), (45, 45, 65), -1)
            cv2.putText(tile, f"{v.upper()} | UNAVAILABLE"[:38], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 255), 1, cv2.LINE_AA)
            # Wrap reason cleanly onto 2 lines
            cv2.putText(tile, reason[:38], (12, tile_h // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 170, 185), 1, cv2.LINE_AA)
            if len(reason) > 38:
                cv2.putText(tile, reason[38:76], (12, tile_h // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 170, 185), 1, cv2.LINE_AA)

        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (70, 70, 80), 1)
        tiles.append(tile)

    while len(tiles) % cols != 0:
        tiles.append(np.full((tile_h, tile_w, 3), (18, 18, 22), dtype=np.uint8))

    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    body = np.vstack(rows)
    banner = np.full((52, body.shape[1], 3), (16, 18, 24), dtype=np.uint8)
    cv2.putText(
        banner,
        f"CANONICAL DIGITAL PUPPET SHEET: {display_name} ({entity_id})",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    sheet = np.vstack([banner, body])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png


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
            emb = embedder.embed(im) if embedder is not None else extract_identity_embedding(im, mask=mask_im)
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
