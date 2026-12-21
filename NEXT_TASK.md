# Next task — Scene 02 (Mystic Valley) asset-first PoC review & decision

## Objective

Review the Scene 02 (`00:03:58–00:04:15`) 4-way Source Asset Reuse Proof-of-Concept
comparisons (`Original Workprint` vs `Conventional Restoration` vs `Direct Master
Asset Reuse & Compositing` vs `Selective Generative Gap Map`) to determine the
least invasive effective restoration combination per shot before authorizing any
external upload or cloud GPU spend.

## Required inputs and scope

- Policy & manifest: `AGENTS.md`, `TECHNIQUE.md`,
  `docs/infrastructure/SCENE02_MYSTIC_VALLEY_RESTORATION_PLAN.md`,
  `docs/infrastructure/scene02-mystic-valley-restoration-manifest.json`.
- Scripts: `scripts/run_scene02_zero_ai_master_restore.py`,
  `scripts/run_scene02_poc_comparison.py`.
- Outputs (gitignored):
  `projects/puppet-theatre/outputs/scene-02-0358-0413/zero_ai_restoration/` and
  `projects/puppet-theatre/outputs/scene-02-0358-0413/poc_4way_comparison/`.
- No paid cloud jobs, no RunPod provisioning, and no unauthorized Nano Banana
  uploads during non-billable preparation.

## Acceptance criteria

- All frozen tests pass (`test_source_asset_reuse_policy.py`,
  `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`).
- Every Scene 02 shot documents exact master match results, reusable observed
  Master assets, selected restoration methods, and explicit justification for
  any selective generative assistance.
- Visual review confirms authentic 1982 colour, clean Shot 2 splice-bar removal,
  preserved puppet performance (`motion_corr >= 0.95`), and pixel-identical HD
  Master tail (`04:13.54–04:15.00`).

## Completion condition

Owner reviews the Mystic Valley PoC comparison and selects either:
1. Full 17s render using the refined Direct Master Asset Reuse & Compositing
   pipeline (`$0.00`, zero AI), or
2. Explicitly authorized sparse, masked generative detail recovery strictly on
   the documented residual sharpness gaps (never whole-frame regeneration).
