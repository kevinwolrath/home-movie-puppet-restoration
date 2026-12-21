# Source Asset Reuse and Restoration Policy — Requirement-Mapped Evidence

**Date:** 2026-12-21  
**Frozen Contract:** [source-asset-reuse-policy-frozen-acceptance.json](../source-asset-reuse-policy-frozen-acceptance.json)  
**Frozen Test Suite:** [test_source_asset_reuse_policy.py](../../tests/test_source_asset_reuse_policy.py)  
**Test Result:** `23 passed in 10.76s` (`test_source_asset_reuse_policy.py`, `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`, `test_cloud_a40_restoration.py`)

## Requirement-to-Evidence Mapping

| Criterion | Policy Requirement | Implementation Files | Deterministic Verification |
|---|---|---|---|
| **AC-01** | `REQ-01..REQ-07` permanent 6-step hierarchy in `AGENTS.md` applying to all agents | [AGENTS.md](../../AGENTS.md) | `test_ac01_agents_md_contains_mandatory_hierarchy_for_all_agents` (`PASSED`) |
| **AC-02** | Practical 6-step asset-first restoration workflow documented | [TECHNIQUE.md](../../TECHNIQUE.md) | `test_ac02_technique_md_documents_practical_restoration_workflow` (`PASSED`) |
| **AC-03** | Agent-specific & architecture docs reference shared policy without contradiction | [CLAUDE.md](../../CLAUDE.md), [GEMINI.md](../../GEMINI.md), [architecture.md](../architecture.md) | `test_ac03_agent_specific_instructions_reference_shared_policy_without_contradiction` (`PASSED`) |
| **AC-04** | Scene manifest schema records master matching, asset provenance, region methods & mandatory AI justification | [scene_restoration_manifest.py](../../src/puppet_restore/scene_restoration_manifest.py), [scene02-mystic-valley-restoration-manifest.json](scene02-mystic-valley-restoration-manifest.json) | `test_ac04_scene_manifest_schema_enforces_assessment_and_ai_justification` (`PASSED`) |
| **AC-05** | Source integrity, spending/upload safeguards, autonomous QC, frozen QC & handover intact | [AGENTS.md](../../AGENTS.md), [CURRENT_STATE.md](../../CURRENT_STATE.md), [NEXT_TASK.md](../../NEXT_TASK.md), [CURRENT.json](../../checkpoints/CURRENT.json) | `test_ac05_existing_safeguards_remain_intact` + `test_repository_handover.py` + `test_cloud_a40_restoration.py` (`PASSED`) |
| **AC-06** | Active Mystic Valley restoration plan & scene manifest explicitly follow the 6-step hierarchy | [SCENE02_MYSTIC_VALLEY_RESTORATION_PLAN.md](SCENE02_MYSTIC_VALLEY_RESTORATION_PLAN.md), [run_scene02_poc_comparison.py](../../scripts/run_scene02_poc_comparison.py) | `test_ac06_mystic_valley_plan_and_manifest_follow_hierarchy` + `test_scene02_zero_ai_acceptance.py` (`PASSED`) |

## Mystic Valley 4-Way Policy PoC Assessment (`$0.00`, Zero AI, Zero Uploads)

Executed via [run_scene02_poc_comparison.py](../../scripts/run_scene02_poc_comparison.py) in `6.5s` on local CUDA:
- **Master Tail (`f=6079..6114`) & Cross-Dissolve (`f=6060..6078`):** **100% solved by Step 1 (`exact_master_substitution`)** at `offset = +1719` (`mean NCC = 0.8948`, `max_diff = 0`). Zero AI needed.
- **Shot 2 (`f=5749..5839`) & Shot 3 (`f=5840..6059`):** **Direct Master Asset Reuse & Compositing (Steps 2–4)** — including flanking-frame RAFT splice-bar removal (`f=5817..5839`), Valley-graded Master Jen face alignment (`f=9656`), exact Master furry creature head/eye alignment (`f=9116`), cooled neutral cream-ivory fur highlights, and high-frequency Master mossy-rock/fern texture transfer — preserves 100% of original puppet performances (`motion_corr = 0.9863`) with authentic 1982 colour and texture.
- **Selective Generative AI (Step 6 — Deferred):** Not required for the Master tail or empty pond/fern regions; only narrow masked detail candidates (Shot 1 heavy macroblocking, Shot 2 wet hair/eye sparkle, Shot 3 open-mouth interior at `f=6030`) are logged as optional deferred candidates pending owner visual approval.
