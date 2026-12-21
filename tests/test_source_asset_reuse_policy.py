"""Frozen deterministic acceptance tests for the permanent Source Asset Reuse and Restoration Policy.

Covers AC-01 through AC-06 and REQ-01 through REQ-07.
Frozen before implementation; do not weaken assertions to pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_frozen_policy_contract_exists() -> None:
    contract = json.loads(_read("docs/source-asset-reuse-policy-frozen-acceptance.json"))
    assert set(contract["requirements"]) == {f"REQ-{i:02d}" for i in range(1, 8)}
    assert set(contract["acceptance_criteria"]) == {f"AC-{i:02d}" for i in range(1, 7)}


def test_ac01_agents_md_contains_mandatory_hierarchy_for_all_agents() -> None:
    """AC-01: AGENTS.md contains the mandatory 6-step restoration hierarchy and applies it to all agents."""
    text = _read("AGENTS.md")
    low = text.lower()
    assert "source asset reuse and restoration policy" in low
    assert "applies to every" in low or "all agents" in low
    # All 6 ordered hierarchy stages must appear in strict priority order
    stages = [
        "directly substitute exact matching footage",
        "extract and reuse genuine photographic assets",
        "align, warp, track and composite",
        "conventional restoration",
        "source-guided texture and appearance propagation",
        "use generative ai only for remaining deficiencies",
    ]
    positions = [low.find(s) for s in stages]
    for stage, pos in zip(stages, positions):
        assert pos != -1, f"Missing mandatory hierarchy stage in AGENTS.md: {stage}"
    assert positions == sorted(positions), "Hierarchy stages in AGENTS.md are out of required priority order"

    # REQ-01, REQ-03, REQ-04, REQ-05, REQ-06, REQ-07 core clauses
    assert "not a generative remake" in low
    assert "master as an asset library" in low or "reusable photographic material" in low
    assert "adapted to the workprint performance" in low
    assert "masked, localised" in low or "masked, localized" in low
    assert "scene restoration manifest" in low
    assert "changes the original performance is a regression" in low


def test_ac02_technique_md_documents_practical_restoration_workflow() -> None:
    """AC-02: TECHNIQUE.md documents the practical asset-first restoration workflow."""
    text = _read("TECHNIQUE.md")
    low = text.lower()
    assert "source asset reuse" in low
    assert "exact matching footage" in low or "exact master" in low
    assert "extract" in low and "photographic assets" in low
    assert "align, warp" in low or "warp, track and composite" in low
    assert "conventional restoration" in low
    assert "source-guided" in low and "propagation" in low
    assert "generative ai" in low and ("remaining deficiencies" in low or "supplementary" in low)
    assert "scene restoration manifest" in low
    assert "run_scene02_zero_ai_master_restore.py" in text


def test_ac03_agent_specific_instructions_reference_shared_policy_without_contradiction() -> None:
    """AC-03: CLAUDE.md, GEMINI.md, and docs/architecture.md align with AGENTS.md without contradictions."""
    for rel in ("CLAUDE.md", "GEMINI.md", "docs/architecture.md"):
        text = _read(rel)
        low = text.lower()
        assert "agents.md" in low, f"{rel} must reference AGENTS.md"
        assert "source asset reuse" in low or "asset-first" in low or "reusable photographic" in low, (
            f"{rel} must reference the Source Asset Reuse and Restoration Policy"
        )
        assert "not a generative remake" in low or "not a remake" in low or "film restoration" in low


def test_ac04_scene_manifest_schema_enforces_assessment_and_ai_justification() -> None:
    """AC-04: Scene restoration manifest records master matching, asset reuse, selected methods, and AI justification."""
    from puppet_restore.scene_restoration_manifest import (
        MANDATORY_RESTORATION_HIERARCHY,
        validate_scene_restoration_manifest,
    )

    assert len(MANDATORY_RESTORATION_HIERARCHY) == 6
    assert MANDATORY_RESTORATION_HIERARCHY[0] == "exact_master_substitution"
    assert MANDATORY_RESTORATION_HIERARCHY[-1] == "selective_generative_ai"

    # Valid zero-AI manifest passes cleanly
    valid = {
        "schema_version": "1.0",
        "scene_id": "synthetic-scene-01",
        "policy_version": "source-asset-reuse-v1",
        "restoration_hierarchy": list(MANDATORY_RESTORATION_HIERARCHY),
        "workprint_source": {"path": "wp.mp4", "sha256": "a" * 64, "frame_range": [0, 99], "fps": 23.976},
        "master_source": {"path": "master.mp4", "sha256": "b" * 64},
        "shots": [
            {
                "shot_id": "shot_01",
                "frame_range": [0, 49],
                "timecode_range": "00:00.00-00:02.04",
                "master_match": {
                    "status": "exact_match",
                    "master_frame_range": [100, 149],
                    "frame_offset": 100,
                    "ncc": 0.94,
                },
                "workprint_damage_assessment": ["none_master_available"],
                "reusable_master_assets": [],
                "regions": [
                    {
                        "region_id": "full_frame",
                        "selected_method": "exact_master_substitution",
                        "direct_asset_reuse_feasible": True,
                        "generative_ai_required": False,
                        "generative_justification": None,
                    }
                ],
                "selected_primary_method": "exact_master_substitution",
            },
            {
                "shot_id": "shot_02",
                "frame_range": [50, 99],
                "timecode_range": "00:02.08-00:04.12",
                "master_match": {
                    "status": "unmatched_exclusive",
                    "master_frame_range": None,
                    "frame_offset": None,
                    "ncc": 0.36,
                },
                "workprint_damage_assessment": ["bw_telecine", "soft_focus"],
                "reusable_master_assets": [
                    {
                        "asset_id": "puppet_face_front",
                        "master_frame": 500,
                        "timestamp": "00:20.85",
                        "sha256": "c" * 64,
                        "viewing_angle": "frontal",
                        "mask_strategy": "guided_filter_tracked",
                        "provenance": "observed_master_frame",
                    }
                ],
                "regions": [
                    {
                        "region_id": "puppet_face",
                        "selected_method": "master_asset_align_warp_composite",
                        "direct_asset_reuse_feasible": True,
                        "generative_ai_required": False,
                        "generative_justification": None,
                    }
                ],
                "selected_primary_method": "master_asset_align_warp_composite",
            },
        ],
    }
    errors = validate_scene_restoration_manifest(valid)
    assert errors == []

    # Invalid manifest: uses selective_generative_ai WITHOUT justification -> MUST fail validation!
    missing_just = json.loads(json.dumps(valid))
    missing_just["shots"][1]["regions"][0]["selected_method"] = "selective_generative_ai"
    missing_just["shots"][1]["regions"][0]["generative_ai_required"] = True
    missing_just["shots"][1]["regions"][0]["generative_justification"] = ""
    errs_ai = validate_scene_restoration_manifest(missing_just)
    assert any("generative_justification" in e for e in errs_ai)

    # Invalid manifest: generated asset masquerading as observed master asset -> MUST fail validation!
    fake_asset = json.loads(json.dumps(valid))
    fake_asset["shots"][1]["reusable_master_assets"][0]["provenance"] = "generated_ai"
    errs_fake = validate_scene_restoration_manifest(fake_asset)
    assert any("provenance" in e for e in errs_fake)


def test_ac05_existing_safeguards_remain_intact() -> None:
    """AC-05: Source integrity, spending safeguards, autonomous execution, and frozen QC remain intact."""
    agents = _read("AGENTS.md").lower()
    assert "source media is immutable" in agents
    assert "no paid services or new external uploads without explicit authorization" in agents
    assert "autonomous quality control" in agents
    assert "production agents may not modify frozen qc" in agents
    assert "iterate autonomously" in agents
    assert "work directly on main" in agents
    assert "keep media, weights and secrets out of git" in agents

    # Handover files updated cleanly and remain valid
    for rel in ("CURRENT_STATE.md", "NEXT_TASK.md", "checkpoints/CURRENT.json"):
        assert (ROOT / rel).is_file(), rel
    cur_state = _read("CURRENT_STATE.md").lower()
    assert "source asset reuse" in cur_state or "asset-first" in cur_state
    assert "mystic valley" in cur_state


def test_ac06_mystic_valley_plan_and_manifest_follow_hierarchy() -> None:
    """AC-06: Active Mystic Valley plan and scene manifest explicitly follow the 6-step hierarchy."""
    from puppet_restore.scene_restoration_manifest import validate_scene_restoration_manifest

    plan = _read("docs/infrastructure/SCENE02_MYSTIC_VALLEY_RESTORATION_PLAN.md").lower()
    for term in (
        "directly substitute exact matching footage",
        "extract and reuse genuine photographic assets",
        "align, warp, track and composite",
        "conventional restoration",
        "source-guided",
        "selective generative",
        "proof-of-concept",
    ):
        assert term in plan, f"Mystic Valley plan missing required policy term: {term}"

    manifest_path = ROOT / "docs/infrastructure/scene02-mystic-valley-restoration-manifest.json"
    assert manifest_path.is_file(), "Missing committed Scene 02 restoration manifest"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = validate_scene_restoration_manifest(manifest)
    assert errors == [], f"Scene 02 manifest failed validation: {errors}"
    assert manifest["scene_id"] == "scene-02-mystic-valley-0358-0415"
    assert any(s["master_match"]["status"] == "exact_match" for s in manifest["shots"])
    assert any(
        s["selected_primary_method"] in ("master_asset_align_warp_composite", "master_asset_extraction")
        for s in manifest["shots"]
    )
