# Current state — Scene 02 (Mystic Valley) Defect-Corrected Guides, Masks & Temporal Prep

## Objective and phase

The repository operates permanently under the **Source Asset Reuse and Restoration Policy** (`REQ-01..REQ-07`), **Mandatory Source Defect Recognition & Removal** (`REQ-08`), and **Compositing Coherence / Single-Camera QC** (`AGENTS.md`, `TECHNIQUE.md`).

- **Completed Prior Milestone — Emperor's Funeral (`00:11:53–00:12:23`, 30s):**
  A40 v2 CUDA + local workprint-seeded EbSynth practical flames restoration (`restored_funeral_30s_a40_flamefix.mp4`, commit `c303f80`) preserved untouched. Read-only forensic audit (`docs/infrastructure/FUNERAL_VS_MYSTIC_SOURCE_DEFECT_AUDIT.md`) confirmed Funeral does **not** share Mystic Valley's 4× horizontal analog VHS bandwidth collapse (`Gy/Gx = 1.19–1.44`, dominant defect was `16×16` MPEG macroblocks already mitigated to `blkX16 = 1.07–1.14`). All RunPod pods destroyed, live mode OFF, zero residual cloud resources (`US$14.067436` remaining prepaid balance).
- **Active Scene — Mystic Valley Pond & Furry Creature (`00:03:58–00:04:15`):**
  All non-billable temporal preparation completed (`$0.00` cloud spend, `0` Nano Banana calls during quota reset). Ready for owner visual approval of Shot 1 v3 baseline and post-quota multi-keyframe propagation.

## Best-known results & preserved checkpoints

- **Shot 1 Cohesive Single-Camera Baseline (Preserved Pending Owner Approval):**
  - Immutable SHA-256 checkpoint: `projects/puppet-theatre/outputs/scene-02-0358-0413/surgical_hybrid_poc/checkpoints_shot1_single_camera_v3/` (`shot1_f5718_single_camera_restored_1920x808.png`).
  - `Gy/Gx = 1.618`, `FFT = 1.983`, `defect_severity = 0.331` (vs raw `1.688`), `Macro NCC = 0.996`, `ECC = (-0.81, +0.08) px`. Eliminates collage ghosting and horizontal smearing.
- **Shot 2 & Shot 3 Refined Keyframe Checkpoints (Preserved):**
  - `surgical_hybrid_poc/refined_v2/`: Shot 2 `f=5808` Jen (`face_ncc = 0.961`, `face_ecc = 0.973`) and Shot 3 `f=6030` Creature (`NCC = 0.982`).
  - `surgical_hybrid_poc/checkpoints_v1/`, `zero_ai_restoration/` (`409f`, pixel-identical HD Master tail `f=6079..6114`), and `source_defect_poc_shot1/checkpoints_rejected_collage_v1/` all preserved intact.
- **Complete 373-Frame Defect-Corrected Workprint Guides & Separate Motion Masks:**
  - Built by `scripts/build_scene02_defect_corrected_guides_and_masks.py` for all B&W workprint frames (`f=5706..6078`, `1920×808` lossless PNGs + compressed `.npz` per-frame masks):
    - Shot 1 (`43f`): `Gy/Gx 2.78 → 1.46`, `FFT 3.91 → 0.58`, `Sev 1.69 → 0.042`, gate weave cut `8.1×`, `f=5748` VHS glitch erased.
    - Shot 2 (`91f`): `Gy/Gx 2.11 → 1.61`, `Sev 0.60 → 0.12`, 22-frame splice tape (`f=5817..5839`) removed, gate weave cut `6.5×`, flicker cut `0.80 → 0.34`.
    - Shot 3 (`239f`): `Gy/Gx 1.79 → 1.46`, `Sev 0.43 → 0.048`, `f=6009` 1-frame film hair automatically erased, optical dissolve (`f=6060..6078`) preserved untouched.
  - Separate per-frame motion masks visually audited (`water`, `foliage_moving_stalk`, `static_rock_foliage`, `jen_face`, `jen_hair`, `jen_torso`, `rock_foliage`, `creature_fur_body`, `creature_head_mouth`, `antennae` strictly above brow, `foliage_ferns`).
  - Motion-adaptive keyframe schedule saved to `projects/puppet-theatre/outputs/scene-02-0358-0413/scene02_motion_adaptive_keyframe_schedule.json` (`Shot 1: [5718]`, `Shot 2: 6 keys`, `Shot 3: 11 keys`).
- **Temporal Film Restoration Benchmark & Cleaned-vs-Raw Guide A/B Propagation Benchmark:**
  - Documented in `docs/infrastructure/SCENE02_TEMPORAL_PREP_AND_BENCHMARK_REPORT.md`.
  - Winning temporal stack: `bg_roi_subpixel_ecc_highpass` (gate weave `6.3×–8.1×` reduction, beating `vidstab` `5×`), `bg_gated_rolling_median9` (flashes `27.62 → 1.005`, preserving genuine lighting ramps), flow-gated `raft_3frame_outlier` (erases `f=6009` hair `99.5 → 31.5`, preserves rapid puppet shake at `35.03 dB`).
  - Controlled local CUDA A/B propagation proved cleaned guides reduce re-introduced defects on every shot (`-9.1%` Shot 1, `-22.2%` Shot 2, `-38.4%` Shot 3), cut flicker (`-16.7%` Shot 1, `-20.1%` Shot 2), eliminate `f=5748` VHS streaks and `f=5817..5825` splice-tape face bleed-through, and confirm mask-gated multi-keyframe propagation is needed for distant head/face turns.

## Confirmed functionality

- Frozen acceptance tests passing: `test_source_defect_removal.py`, `test_source_asset_reuse_policy.py`, `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`.
- Defect-specific QC evaluator (`src/puppet_restore/source_defect_qc.py`) calibrated on authentic Master vs synthetic degradation.
- Scene restoration manifest validator (`src/puppet_restore/scene_restoration_manifest.py`) and Smoke 07/08/09/10 & A40 v2 tooling preserved intact.

## Known defects and open items

- **Shot 1 v3 baseline:** Pending owner visual approval of `shot1_f5718_single_camera_restored_1920x808.png`.
- **Shots 2 & 3 remaining adaptive keyframes:** `5` Shot 2 keyframes (`5749, 5776, 5791, 5823, 5839`) and `10` Shot 3 keyframes (`5840, 5889, 5925, 5935, 5945, 5958, 5971, 5992, 6058, 6078`) await Nano Banana quota reset, using the new defect-corrected guides (`defect_corrected_guides_373f`) as Slot 1 inputs.
- **Mask-gated propagation upgrade:** Add semantic mask gating from `separate_motion_masks_373f` into Guided PatchMatch so fern/water patches cannot bleed onto Jen or the creature's snout during rapid turns (observed at `f=6003` in single-anchor A/B).
- **Shot 2 `f=5822` minor splice seam:** Slight vertical edge at right cheek boundary where physical splice crossed Jen's cheek/hair.
- **Cloud infrastructure (`cloud-gpu-controller`):** Live mode OFF; `REQ-28` (independent off-host watchdog) remains open. No cloud jobs authorized for Scene 02.

See `checkpoints/CURRENT.json`, `NEXT_TASK.md`, and `docs/infrastructure/SCENE02_TEMPORAL_PREP_AND_BENCHMARK_REPORT.md` for exact paths and next steps.
