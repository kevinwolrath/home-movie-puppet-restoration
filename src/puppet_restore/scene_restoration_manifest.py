"""Scene Restoration Manifest schema and validator enforcing the permanent Source Asset Reuse Policy.

Implements REQ-02, REQ-03, REQ-05, REQ-06, and AC-04:
- Records complete shot boundaries and exact master match checks.
- Catalogues genuine observed Master photographic assets with provenance, timestamps,
  frame indices, SHA-256 hashes, viewing angles, and masking strategy.
- Enforces the 6-level mandatory restoration hierarchy per region.
- Requires explicit justification whenever selective generative AI is requested and rejects
  generated assets masquerading as canonical observed Master assets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCENE_MANIFEST_SCHEMA_VERSION = "1.0"
POLICY_VERSION = "source-asset-reuse-v1"

MANDATORY_RESTORATION_HIERARCHY: tuple[str, ...] = (
    "exact_master_substitution",
    "master_asset_extraction",
    "master_asset_align_warp_composite",
    "conventional_restoration",
    "source_guided_propagation",
    "selective_generative_ai",
)

VALID_MASTER_MATCH_STATUSES: frozenset[str] = frozenset(
    {
        "exact_match",
        "partial_dissolve",
        "partial_match",
        "unmatched_exclusive",
    }
)

VALID_OBSERVED_PROVENANCES: frozenset[str] = frozenset(
    {
        "observed_master_frame",
        "observed_master_crop",
        "audited_master_library",
    }
)


def validate_scene_restoration_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate a scene restoration manifest against REQ-02..REQ-06 and AC-04.

    Returns a list of deterministic error messages (empty list == valid).
    """
    errors: list[str] = []

    for req_key in ("schema_version", "scene_id", "policy_version", "restoration_hierarchy", "workprint_source", "master_source", "shots"):
        if req_key not in manifest:
            errors.append(f"Missing required top-level key: {req_key}")

    hierarchy = manifest.get("restoration_hierarchy")
    if list(hierarchy or []) != list(MANDATORY_RESTORATION_HIERARCHY):
        errors.append(
            f"restoration_hierarchy must match mandatory priority order: {list(MANDATORY_RESTORATION_HIERARCHY)}"
        )

    for src_key in ("workprint_source", "master_source"):
        src = manifest.get(src_key) or {}
        if not src.get("path"):
            errors.append(f"{src_key}.path is required")
        if not src.get("sha256"):
            errors.append(f"{src_key}.sha256 is required for source integrity")

    shots = manifest.get("shots")
    if not isinstance(shots, list) or not shots:
        errors.append("shots must be a non-empty list")
        return errors

    for idx, shot in enumerate(shots):
        sid = shot.get("shot_id", f"shot[{idx}]")
        fr = shot.get("frame_range")
        if not (isinstance(fr, list) and len(fr) == 2 and all(isinstance(v, int) for v in fr) and fr[0] <= fr[1]):
            errors.append(f"{sid}: frame_range must be [start_int, end_int]")
        if not shot.get("timecode_range"):
            errors.append(f"{sid}: timecode_range is required")

        mm = shot.get("master_match")
        if not isinstance(mm, dict) or mm.get("status") not in VALID_MASTER_MATCH_STATUSES:
            errors.append(f"{sid}: master_match.status must be one of {sorted(VALID_MASTER_MATCH_STATUSES)}")
        elif mm["status"] == "exact_match" and not mm.get("master_frame_range"):
            errors.append(f"{sid}: exact_match requires master_frame_range")

        dmg = shot.get("workprint_damage_assessment")
        if not isinstance(dmg, list) or not dmg:
            errors.append(f"{sid}: workprint_damage_assessment must be a non-empty list")

        primary = shot.get("selected_primary_method")
        if primary not in MANDATORY_RESTORATION_HIERARCHY:
            errors.append(f"{sid}: selected_primary_method '{primary}' not in mandatory hierarchy")

        assets = shot.get("reusable_master_assets", [])
        if not isinstance(assets, list):
            errors.append(f"{sid}: reusable_master_assets must be a list")
        else:
            for a_idx, asset in enumerate(assets):
                aid = asset.get("asset_id", f"asset[{a_idx}]")
                for a_key in ("asset_id", "master_frame", "timestamp", "sha256", "viewing_angle", "mask_strategy", "provenance"):
                    if asset.get(a_key) in (None, ""):
                        errors.append(f"{sid}.{aid}: missing required asset provenance field '{a_key}'")
                prov = asset.get("provenance")
                if prov not in VALID_OBSERVED_PROVENANCES:
                    errors.append(
                        f"{sid}.{aid}: provenance '{prov}' invalid; generated/synthetic assets may not replace observed Master assets"
                    )

        regions = shot.get("regions")
        if not isinstance(regions, list) or not regions:
            errors.append(f"{sid}: regions must be a non-empty list")
        else:
            for r_idx, reg in enumerate(regions):
                rid = reg.get("region_id", f"region[{r_idx}]")
                method = reg.get("selected_method")
                if method not in MANDATORY_RESTORATION_HIERARCHY:
                    errors.append(f"{sid}.{rid}: selected_method '{method}' not in mandatory hierarchy")
                if not isinstance(reg.get("direct_asset_reuse_feasible"), bool):
                    errors.append(f"{sid}.{rid}: direct_asset_reuse_feasible must be bool")
                ai_req = reg.get("generative_ai_required")
                if not isinstance(ai_req, bool):
                    errors.append(f"{sid}.{rid}: generative_ai_required must be bool")
                if method == "selective_generative_ai" and not ai_req:
                    errors.append(f"{sid}.{rid}: selected_method='selective_generative_ai' requires generative_ai_required=True")
                if ai_req:
                    just = (reg.get("generative_justification") or "").strip()
                    if len(just) < 15:
                        errors.append(
                            f"{sid}.{rid}: generative_justification is mandatory (>=15 chars explaining why steps 1-5 are insufficient)"
                        )

    return errors


def load_and_validate_scene_manifest(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Load JSON manifest and return (manifest_dict, validation_errors)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, validate_scene_restoration_manifest(data)
