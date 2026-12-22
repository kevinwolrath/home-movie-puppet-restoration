# Next task — Scene 02 (Mystic Valley) Human Visual Review of Corrective Restoration

## Objective

Owner reviews the completed corrective Mystic Valley (`f=5592..6114`, `523` frames, `21.81s`) deliverables — comparing Original vs Rejected Baseline vs Corrected Regional Restoration, plus the isolated moving puppet videos, segmentation overlays, and separate Master reference sheets — and decides whether to:
1. Approve Mystic Valley and select the next Dark Crystal scene (which will automatically follow the permanent 9-step actor-first regional workflow codified in `TECHNIQUE.md`), or
2. Request targeted refinements to any specific shot or frame range (all 6 regional layers remain cached under `corrective_v2/production_523f_corrected/cache_regional/` for fast local iteration).

## Key deliverables to review (`projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/`)

- `production_523f_corrected/scene02_mystic_valley_corrected_523f_3panel_orig_vs_rejected_vs_corrected.mp4`
- `production_523f_corrected/scene02_mystic_valley_corrected_523f_standalone.mp4`
- `production_523f_corrected/scene02_mystic_valley_corrected_523f_lossless_master.mkv`
- `production_523f_corrected/scene02_mystic_valley_corrected_523f_before_vs_after_final_wash.mp4`
- `production_523f_corrected/before_after_flagged_defects_sheet.png`
- `production_523f_corrected/worst_frame_contamination_audit_corrected.png`
- `isolated_puppet_layers/isolated_jen_neutral_bg.mp4`
- `isolated_puppet_layers/isolated_furry_animal_neutral_bg.mp4`
- `isolated_puppet_layers/segmentation_overlay_shot1_and_shot2_jen.mp4`
- `isolated_puppet_layers/segmentation_overlay_shot3_furry_animal.mp4`
- `reference_packs/jen_master_reference_sheet.png`
- `reference_packs/furry_antennaed_animal_master_reference_sheet.png`

## Constraints

- Do not proceed to another scene until human visual review of Mystic Valley is complete.
- Do not modify frozen acceptance contracts (`docs/scene02-corrective-frozen-acceptance.json`, `tests/test_scene02_corrective_acceptance.py`).
- Keep `production_complete_523f/` preserved untouched as the rejected baseline.
- Keep Batface separate; no paid cloud GPU execution without explicit approval.
