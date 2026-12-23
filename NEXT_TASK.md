# Next task — Issue #20: Owner Pilot Visual Review -> Full 523-Frame Horizontal Damage Baseline

## Objective

Await explicit owner visual review of the completed **Issue #20 Short Real-Footage Pilot** (`Shot 1: f=5710..5748` and `Shot 2: f=5800..5839`, native `1280×720`, horizontal recording damage only).

Do **not** apply to the full 523-frame Mystic Valley sequence (`f=5592..6114`), promote any baseline (`approved: true`), start Issue #21 Stage A/B, or resume Issue #19 restoration until the owner reviews and approves the pilot footage.

## Pilot deliverables awaiting visual review

- Shot 1 Original vs Corrected comparison MP4 (`f=5710..5748`): `projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot/shot1_pilot_comparison_orig_vs_corr.mp4`
- Shot 2 Original vs Corrected comparison MP4 (`f=5800..5839`): `projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot/shot2_pilot_comparison_orig_vs_corr.mp4`
- Shot 1 before/after crops & validity sheet: `projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot/pilot_crops_before_after_shot1.png`
- Shot 2 before/after crops & validity sheet: `projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot/pilot_crops_before_after_shot2.png`
- Unapproved pilot manifest (`approved: false`): `projects/puppet-theatre/outputs/scene-02-0358-0413/issue20_pilot/issue20_pilot_baseline_manifest.json`

## Completion condition (after pilot approval)

1. Owner approves pilot before-and-after footage and motion preservation.
2. Run `--mode full` across all `523` frames (`f=5592..6114`, preserving Shot 3's genuine `-823 px` camera pan `f=5918..5982` and untouched pixel-identical HD Master tail `f=6079..6114`).
3. Obtain explicit owner visual approval of the full 523-frame lossless candidate before promoting it (`approved: true`), documenting in `TECHNIQUE.md` / `AGENTS.md`, and proceeding to Issue #21 Stage A.
