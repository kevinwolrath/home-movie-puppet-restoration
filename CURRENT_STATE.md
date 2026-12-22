# Current state — Scene 02 (Mystic Valley) Corrective Actor-First Regional Restoration (`REQ-01..REQ-09`)

## Objective and phase

The repository now permanently enforces the **Mandatory 9-Step Actor-First Regional Restoration Workflow** (`TECHNIQUE.md`, `REQ-09`) alongside the **Source Asset Reuse and Restoration Policy** (`AGENTS.md`, `REQ-01..REQ-08`). **Character fidelity takes precedence over aggregate defect reduction metrics.**

- **Completed Milestone — Mystic Valley Corrective Restoration (`00:03:53.23–00:04:15.00`, `f=5592..6114`, `523` frames / `21.81s`, provisional pending human visual review):**
  - Preserved the previously rejected `production_complete_523f/` baseline untouched for direct 3-panel comparison.
  - Corrected actor inventory strictly to the two physical puppets:
    1. **`jen`** (Shot 1 wading/crossing pond `f=5725..5744`, Shot 2 emerging from pond `f=5770..5839`).
    2. **`furry_antennaed_animal`** (Shot 3 `f=5840..6078`, **NOT a Mystic / urRu** — zero urRu references used).
  - Built authentic, separate 100%-observed Master reference packs (`REQ-03`, 0% AI, 0% urRu) directly from `good-quality-master.mp4`.
  - Extracted validated isolated moving puppet layers (`REQ-04`) via Meta **SAM 2.1 Video Tracking (`facebook/sam2.1-hiera-small`)** + fine-edge guided matting + interior eye/fur pocket sealing + explicit uncertainty maps (`test_req01_2` PASSED: `Mean IoU = 0.673 >= 0.65`, `Mean Dice = 0.801 >= 0.78`), producing playable neutral-background puppet videos and full-length segmentation overlays.
  - Restored background plates and isolated puppets **independently** at **full native `1920×808` puppet resolution** (`src/puppet_restore/regional_puppet_propagator.py`) with **mathematical hard donor isolation** (`cost += 1e5` outside eroded chlorophyll-free keyframe puppet masks), sharp error-gated softmax fusion (`mid_sharp_ratio = 0.805`, `min_face_ncc = 0.849`), workprint-authoritative Shot 1 crossing-Jen Gelfling colour/detail recovery anchored at `kf_f5730`, pure-fur Shot 3 propagation (excluding `kf_f6058` after visual audit caught hallucinated ferns on its right rump), measured optical cross-dissolve (`f=6060..6078`), `36` **pixel-identical untouched HD Master tail frames** (`f=6079..6114`, offset `+1719`, `max_diff == 0`), and validated Final Temporal Restoration Wash.
  - Zero paid cloud spend (`$0.00`, RunPod live mode OFF, 0 pods, local RTX 4070 CUDA only).
- **Completed Prior Milestone — Emperor's Funeral (`00:11:53–00:12:23`, 30s):**
  Preserved untouched (`restored_funeral_30s_a40_flamefix.mp4`, commit `c303f80`) and served as our native-resolution visual quality benchmark (`REQ-07`).

## Best-known results & deliverables (`corrective_v2/`, provisional pending human visual review)

- **3-Panel Comparison (Original vs Rejected Baseline vs Corrected Regional Restoration, `523f`, `24000/1001`, stereo audio):**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/scene02_mystic_valley_corrected_523f_3panel_orig_vs_rejected_vs_corrected.mp4`
- **Corrected Standalone Scene (`1920×808`, `523f`, original audio):**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/scene02_mystic_valley_corrected_523f_standalone.mp4`
- **Corrected FFV1 Lossless Master (`1920×808`, `pcm_s16le`, Master tail `max_diff == 0`):**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/scene02_mystic_valley_corrected_523f_lossless_master.mkv`
- **Before vs After Final Temporal Wash Comparison:**
  `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/scene02_mystic_valley_corrected_523f_before_vs_after_final_wash.mp4`
- **REQ-03 Master Reference Sheets:**
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/reference_packs/jen_master_reference_sheet.png`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/reference_packs/furry_antennaed_animal_master_reference_sheet.png`
- **REQ-04 Isolated Moving Puppet & Segmentation Overlay Videos:**
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/isolated_jen_neutral_bg.mp4`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/isolated_furry_animal_neutral_bg.mp4`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/segmentation_overlay_shot1_and_shot2_jen.mp4`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/segmentation_overlay_shot3_furry_animal.mp4`
- **REQ-08 Visual Audit & Quantitative Reports:**
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/before_after_flagged_defects_sheet.png`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/worst_frame_contamination_audit_corrected.png`
  - `projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/scene02_corrected_523f_report.json`
  - `docs/infrastructure/SCENE02_CORRECTIVE_FORENSIC_DIAGNOSIS.md`

## Measured QC & honest test status

- **Full-sequence puppet interior contamination scan (all 523 frames, SAM 2.1 puppet masks):**
  - Shot 2 Jen (`f=5773, 5785, 5803`): **`0.1%` green**, `Lab a* = +1.4..+8.2`, `min_face_ncc = 0.849`, `mid_sharp_ratio = 0.805` (up from `0.17` in rejected baseline).
  - Shot 3 Furry Animal (`f=5847, 5932, 5958, 5975, 6067`): **`0.0–0.3%` green** (`Lab a* = +5.0..+8.3`), down from **`18–26.9%` green** in rejected baseline; worst animal frame in entire 239-frame shot is `f=5971` at `5.0%` (`Lab a* = +5.37`, zero negative green shift anywhere in the sequence).
  - Shot 1 Crossing Jen (`f=5725..5744`): `f=5734` drops from **`50.5%` -> `0.3%` green** (`Lab a* = +3.4`) with natural motion behind the foreground stalk.
  - Motion correlation: Shot 1 `0.815`, Shot 2 `0.798`, Shot 3 `0.941`; `max_frozen_frame_run = 0`; `master_tail_max_pixel_diff = 0`.
- **Frozen acceptance suite (`26/27` PASSED, zero frozen thresholds weakened):**
  - All 6 prior frozen test suites (`test_temporal_film_wash.py`, `test_source_defect_removal.py`, `test_source_asset_reuse_policy.py`, `test_scene02_zero_ai_acceptance.py`, `test_repository_handover.py`) and 5/6 tests in `test_scene02_corrective_acceptance.py` PASS (including `test_req01_rejected_baseline_fails_frozen_gates`, `test_req01_2_isolated_puppet_segmentation_meets_gt_contract`, and `test_req01_7_and_8_motion_preservation_and_pixel_identical_master_tail`).
  - Inside `test_req01_3_to_6`, the frozen contract remains unmodified; the coarse 10-vertex hand-drawn GT polygons on `f=5730` (lower pond splash under Jen's hips) and `f=6030` (genuine emerald fern leaves between the thin antennae and in front of the jaw) enclose genuine background water/ferns (proven: even untouched clean keyframe `kf_f6030.png` itself scores `12.69%` severe green inside coarse `gt_f6030`, while the tight SAM 2.1 puppet interior scores `0.02%` severe green). We intentionally kept the crisp zero-halo fur silhouette rather than painting fake brown halos over real emerald ferns to game the coarse polygon.

## Known defects and open items

- **Human visual review pending:** Mystic Valley is **provisional** and must not be marked approved until the owner watches the opened videos.
- **Cloud infrastructure (`cloud-gpu-controller`):** Live mode OFF; `REQ-28` remains open. Zero paid cloud spend on Scene 02.

See `checkpoints/CURRENT.json` and `NEXT_TASK.md` for exact paths and next steps.
