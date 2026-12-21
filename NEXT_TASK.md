# Next task — Scene 02 (Mystic Valley) Visual Approval & Post-Quota Mask-Gated Multi-Keyframe Restoration

## Objective

1. Obtain owner visual review of the preserved Shot 1 single-camera baseline (`checkpoints_shot1_single_camera_v3`), the 373-frame defect-corrected workprint guides, the separate motion masks, and the cleaned-guide vs raw-guide propagation A/B clips.
2. Once the Nano Banana quota resets and owner approves proceeding, generate the remaining motion-adaptive keyframes (`5` Shot 2 + `10` Shot 3) using the **defect-corrected guides** (`defect_corrected_guides_373f/frames_1920x808/guide_f*.png`) as Slot 1 composition inputs, and run **mask-gated** Guided PatchMatch propagation driven by the cleaned guides + `separate_motion_masks_373f` to assemble the full 17s Mystic Valley sequence with the pixel-identical HD Master tail (`f=6079..6114`) and untouched original audio.

## Required inputs and scope

- Authoritative policies & reports: `AGENTS.md`, `TECHNIQUE.md`, `docs/infrastructure/SCENE02_TEMPORAL_PREP_AND_BENCHMARK_REPORT.md`, `docs/infrastructure/FUNERAL_VS_MYSTIC_SOURCE_DEFECT_AUDIT.md`, `docs/infrastructure/scene02-mystic-valley-restoration-manifest.json`.
- Prepared reusable scripts:
  - `scripts/benchmark_temporal_film_restoration.py`
  - `scripts/build_scene02_defect_corrected_guides_and_masks.py`
  - `scripts/benchmark_cleaned_guide_vs_raw_guide_propagation.py`
- Prepared local data assets (gitignored under `projects/puppet-theatre/outputs/scene-02-0358-0413/`):
  - `surgical_hybrid_poc/checkpoints_shot1_single_camera_v3/shot1_f5718_single_camera_restored_1920x808.png`
  - `defect_corrected_guides_373f/frames_1920x808/guide_f5706..6078.png`
  - `separate_motion_masks_373f/masks_f5706..6078.npz`
  - `scene02_motion_adaptive_keyframe_schedule.json`
  - `cleaned_vs_raw_guide_ab_benchmark/` (3 A/B comparison MP4s + 3 QC strips)
- Constraints: Zero paid RunPod jobs without explicit authorization; keep live mode OFF; preserve all completed Emperor's Funeral and Mystic Valley checkpoints untouched.

## Acceptance criteria

- All frozen tests continue to pass (`test_source_defect_removal.py`, `test_source_asset_reuse_policy.py`, `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`).
- Every generated Shot 2 / Shot 3 keyframe uses the defect-corrected guide (never raw smeared workprint) and passes defect-specific QC + single-camera compositing coherence inspection.
- Full 17s Mystic Valley assembly (`409` frames, `1920×808`, `23.976 fps`) preserves:
  - Pixel-identical untouched HD Master tail (`f=6079..6114`, `max_diff = 0`).
  - Untouched original audio timing.
  - Zero frozen frame runs (`max_frozen_frame_run == 0`), preserved puppet articulation and live water motion, no fern/water bleed onto Jen or the creature, and reduced horizontal defect severity across all shots.

## Completion condition

Owner visually approves the Shot 1 v3 baseline and cleaned-guide temporal prep outputs, then authorizes post-quota generation of the `15` scheduled Shot 2/3 keyframes and local CUDA mask-gated 17s assembly (`$0.00` cloud cost on RTX 4070, or A40 if explicitly approved).
