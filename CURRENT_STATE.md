# Current state — Scene 02 (Mystic Valley) Complete 523-Frame Production Completed

## Objective and phase

The repository operates permanently under the **Source Asset Reuse and Restoration Policy** (`REQ-01..REQ-07`), **Mandatory Source Defect Recognition & Removal** (`REQ-08`), **Reusable Initial & Final Temporal Restoration Washes** (`src/puppet_restore/temporal_film_wash.py`, documented in `TECHNIQUE.md`), and **Compositing Coherence / Single-Camera QC** (`AGENTS.md`, `TECHNIQUE.md`).

- **Completed Milestone — Scene 02 Mystic Valley Complete Sequence (`00:03:53.23–00:04:15.00`, `f=5592..6114`, `523` frames / `21.81s`):**
  - Full playable restored scene assembled locally on RTX 4070 CUDA (`$0.00` cloud spend, live mode OFF, zero RunPod pods).
  - Opening shot boundary resolved to exact hard cut **`f=5592`** (`diff = 62.2` vs `f=5591`, restoring the complete 157-frame Shot 1 `f=5592..5748`).
  - Shot 2 `f=5822` cheek-boundary splice seam eliminated via bar-free `f=5827` cheek refinement (visually verified).
  - Existing primary keyframes reassessed against defect-corrected guides (`f=5718` v3, `f=5808` v2, `f=6030` v2 all passed 1:1 visual audit) and combined with `9` newly generated single-camera defect-corrected keyframes (`12` total: `5718`, all `6/6` Shot 2 keys `5749, 5776, 5793, 5808, 5820, 5839`, and `5` Shot 3 keys `5840, 5925, 5935, 5945, 6030`).
  - Propagated via **semantic mask-gated local CUDA RAFT-Large + Multi-Scale Guided PatchMatch** (eliminating fern-on-creature bleed and splice/VHS defect re-introduction), blended across the measured optical dissolve (`f=6060..6078`) into `36` **pixel-identical untouched HD Master tail frames** (`f=6079..6114`, offset `+1719`, `max_diff == 0`), polished with the validated **Final Temporal Restoration Wash**, and exported in all 4 deliverables with untouched original audio.
- **Completed Prior Milestone — Emperor's Funeral (`00:11:53–00:12:23`, 30s):**
  Preserved untouched (`restored_funeral_30s_a40_flamefix.mp4`, commit `c303f80`). Read-only forensic audit (`docs/infrastructure/FUNERAL_VS_MYSTIC_SOURCE_DEFECT_AUDIT.md`) confirmed Funeral does not share Mystic Valley's 4× horizontal VHS bandwidth collapse.

## Best-known results & deliverables (`production_complete_523f/`)

- **Standalone restored scene (`1920×808`, `24000/1001 fps`, `523` frames, original audio):**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/scene02_mystic_valley_complete_523f_restored.mp4`
- **Original vs restored comparison:**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/scene02_mystic_valley_complete_523f_orig_vs_restored.mp4`
- **Before vs after Final Temporal Wash comparison:**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/scene02_mystic_valley_complete_523f_before_vs_after_final_wash.mp4`
- **Lossless restoration master (`FFV1` lossless RGB + `pcm_s16le` audio, Master tail `max_diff == 0`):**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/scene02_mystic_valley_complete_523f_lossless_master.mkv`
- **Measured QC (`scene02_complete_523f_production_report.json`):**
  - Shot 1 (`157f`): defect severity `1.810 → 0.412` (`-77.2%`), `Macro NCC = 0.991`, `flow_flicker = 2.54`, `static_bg_mad = 1.08`, `moving_water = 4.75`, `max_frozen_run = 0`.
  - Shot 2 (`91f`): defect severity `0.819 → 0.206` (`-74.9%`), `flow_flicker = 3.98`, `face_roi_ncc_mean = 0.887` (`min = 0.799`), `max_frozen_run = 0`, `f=5822` splice completely seamless.
  - Shot 3 (`239f`): defect severity `0.523 → 0.156` (`-70.1%`), `Gy/Gx = 1.482`, `motion_corr = 0.929`, `Macro NCC = 0.945`, `max_frozen_run = 0`, zero fern bleed on snout (`f=6003`).
  - Untouched HD Master tail (`36f`, `f=6079..6114`): `master_tail_max_pixel_diff = 0`.

## Confirmed functionality

- Reusable **Initial & Final Temporal Restoration Washes** (`src/puppet_restore/temporal_film_wash.py`) verified by `tests/test_temporal_film_wash.py` and documented in `TECHNIQUE.md`.
- All 21 frozen acceptance and wash unit tests pass (`test_temporal_film_wash.py`, `test_source_defect_removal.py`, `test_source_asset_reuse_policy.py`, `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`).

## Known defects and open items

- **Shot 3 rapid-shake mid-span (`f=5958..6003`):** `5` scheduled Shot 3 intermediate keyframes (`5889, 5958, 5971, 5992, 6058`) hit the `~4h51m` rolling Nano Banana quota cap during batch generation. Mask-gated propagation kept fern bleed at zero and preserved motion (`0.929`), with minor softness during the fastest fur-shake frames (`f=5958`); generating those 4–5 optional keyframes after quota resets can sharpen that 1.5-second turn further without rebuilding Shot 1 or Shot 2 (per-shot cache ready).
- **Cloud infrastructure (`cloud-gpu-controller`):** Live mode OFF; `REQ-28` remains open. Zero cloud spend on Scene 02 (`US$14.067436` remaining prepaid balance).

See `checkpoints/CURRENT.json` and `NEXT_TASK.md` for exact paths and next steps.
