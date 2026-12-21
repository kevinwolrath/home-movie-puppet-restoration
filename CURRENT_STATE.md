# Current state — Source Asset Reuse Policy & Mystic Valley Scene 02

## Objective and phase

The repository now operates under the permanent **Source Asset Reuse and
Restoration Policy** (`AGENTS.md`, `TECHNIQUE.md`), prioritizing direct master
footage substitution, genuine photographic Master asset extraction/compositing,
and conventional workprint recovery before any selective generative AI.

- **Completed Prior Milestone — Emperor's Funeral (`00:11:53–00:12:23`, 30s):**
  A40 v2 CUDA + local workprint-seeded EbSynth practical flames restoration
  (`restored_funeral_30s_a40_flamefix.mp4`, commit `c303f80`) reviewed visually;
  owner moved on to Scene 02. All RunPod pods destroyed, live mode OFF, zero
  residual cloud resources (`US$14.067436` remaining prepaid balance).
- **Active Scene — Mystic Valley Pond & Furry Creature (`00:03:58–00:04:15`):**
  Non-billable asset-first preparation and Proof-of-Concept evaluation
  (`$0.00`, zero generative AI, zero external uploads).

## Best-known results

- **Scene 02 Zero-AI Master-Asset Baseline (`dc9a3a2`):**
  - Executed via `scripts/run_scene02_zero_ai_master_restore.py` (`409` frames,
    `1920×808`, `23.976 fps`, untouched original audio, `$0.00`).
  - `04:13.54–04:15.00` (`f=6079..6114`): pixel-identical untouched HD Master
    (`offset = +1719`, `mean NCC = 0.8948`, `max_diff = 0`).
  - Shot 2 (`f=5817..5839`): physical film splice tape removed across 22 frames
    using clean flanking-frame CUDA RAFT interpolation.
  - Shots 1–3 (`f=5706..6078`): segmented Master photographic asset reuse &
    direct Master Jen face registration (`motion_correlation_vs_workprint = 0.9863`).
  - Verified by `tests/test_scene02_zero_ai_acceptance.py` (`2 passed`).
- **Scene 02 4-Way Policy PoC Comparison:**
  - `scripts/run_scene02_poc_comparison.py` demonstrates Original Workprint vs
    Conventional Restoration vs Direct Master Asset Reuse (enhanced with direct
    Master texture-patch & creature/face warping) vs Selective Generative Gap Map.
- **Emperor's Funeral Baseline (Preserved):**
  - Local CPU `cloud-exp-06-autonomous-30s` (`shot04_r9`) and A40 v2 + EbSynth
    flame-fix (`restored_funeral_30s_a40_flamefix.mp4`) preserved under
    `projects/puppet-theatre/outputs/`.

## Confirmed functionality

- Permanent Source Asset Reuse Policy frozen and verified by
  `tests/test_source_asset_reuse_policy.py` (`AC-01..AC-06`).
- Scene restoration manifest schema & validator in
  `src/puppet_restore/scene_restoration_manifest.py` with committed Scene 02
  manifest in `docs/infrastructure/scene02-mystic-valley-restoration-manifest.json`.
- Smoke 07 asset registry, Smoke 08 still PoC, CPU EbSynth propagation, QC
  engine, and A40 v2 CUDA worker tooling preserved intact.

## Known defects and open items

- **Scene 02 remaining visual gaps (documented in manifest):**
  - ~360p B&W telecine softness ceiling on Shots 1–3 compared to 1080p HD Master.
  - Shot 2 `f=5822` minor lower-jaw splice-edge residual and Shot 3 bright fur
    highlight warmth (addressed in the enhanced Direct Master Asset Reuse PoC).
- **Cloud infrastructure (`cloud-gpu-controller`):** Live mode remains OFF;
  `REQ-28` (independent off-host watchdog) remains open. No cloud jobs
  authorized for Scene 02.

See `checkpoints/CURRENT.json` and `NEXT_TASK.md` for exact paths and active next steps.
