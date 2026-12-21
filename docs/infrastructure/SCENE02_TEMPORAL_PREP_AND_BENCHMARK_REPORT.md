# Scene 02 (Mystic Valley) — Temporal Restoration, Defect-Corrected Guides, Masks & Cleaned-Guide A/B Benchmark Report

**Date:** 2026-12-21  
**Cost / Quotas:** `$0.00` cloud spend, `0` RunPod pods provisioned, `0` Nano Banana calls executed (prepared autonomously during Nano Banana quota reset).  
**Scope:** Non-billable preparation for Mystic Valley (`00:03:58–00:04:15`, `f=5706..6078` workprint + `f=6079..6114` untouched HD Master tail) plus read-only source-defect audit of Emperor's Funeral.

---

## 1. Preserved Shot 1 Single-Camera Baseline

The cohesive single-camera Shot 1 keyframe (`f=5718`) has been preserved as an immutable SHA-256 checkpoint pending owner visual approval:

- **Checkpoint directory:** `projects/puppet-theatre/outputs/scene-02-0358-0413/surgical_hybrid_poc/checkpoints_shot1_single_camera_v3/` (`checkpoint_manifest.json`, 7 SHA-256 verified files).
- **Primary candidate:** `shot1_f5718_single_camera_restored_1920x808.png`
- **Measured QC:** `Gy/Gx = 1.618`, `FFT_hstripe = 1.983`, `defect_severity = 0.331` (vs raw workprint `Gy/Gx = 2.822`, `FFT = 3.921`, `sev = 1.69`), `Macro NCC = 0.996`, `ECC shift = (-0.81, +0.08) px`. Single-camera illumination and geometry with zero collage ghosting.
- **No additional Nano Banana quota spent** on foliage tweaks.

---

## 2. Temporal Film Restoration Tool Benchmark (`scripts/benchmark_temporal_film_restoration.py`)

Evaluated local FFmpeg temporal filters (`vidstab`, `deflicker`, `atadenoise`, `hqdn3d`) against custom CUDA RAFT + sub-pixel background-ROI ECC methods across real Mystic Valley footage, synthetic flashes/lighting ramps, synthetic film hair+dirt, and a rapid-puppet-shake safety clip (`f=5948..5968`).

| Defect Class | Method | Key Measured Result | Verdict |
|---|---|---|---|
| **Film Gate Weave (Shot 1)** | Raw workprint | `hf_jitter_x_rms = 0.540 px`, `y = 0.437 px`, `max = 2.862 px` | Baseline |
| **Film Gate Weave (Shot 1)** | **BG-ROI Sub-Pixel High-Pass ECC** | **`hf_jitter_x_rms = 0.067 px` (`8.1×` lower), `y = 0.064 px`, `max = 0.680 px`** | **Winner** |
| **Film Gate Weave (Shot 2)** | FFmpeg `vidstab` | `hf_jitter_x_rms = 0.327 px`, `y = 0.150 px`, `max = 1.543 px` | Inferior (`5×` noisier) |
| **Film Gate Weave (Shot 2)** | **BG-ROI Sub-Pixel High-Pass ECC** | **`hf_jitter_x_rms = 0.067 px` (`6.3×` lower), `y = 0.059 px`, `max = 0.727 px`** | **Winner** (preserves real camera pans) |
| **Flashes & Flicker** | Raw + synthetic `+28%` flash & smooth ramp | `flicker_rms = 4.227`, `max_spike = 27.622`, `GT ramp = 6.71` | Baseline |
| **Flashes & Flicker** | FFmpeg `deflicker` (`am7`) | `flicker_rms = 0.788`, `max_spike = 3.264`, ramp damped to `5.20` | Dampens genuine lighting |
| **Flashes & Flicker** | **BG-Gated Rolling Median (`w=9`)** | **`flicker_rms = 0.419`, `max_spike = 1.005`, genuine ramp preserved (`7.97`)** | **Winner** (skips optical dissolve `f=6060..6078`) |
| **Dirt & Scratches (`f=6009` hair)** | Raw / FFmpeg `atadenoise` / `hqdn3d` | `p99.5 residual = 99.5` (all completely unchanged), synthetic PSNR `26.29 dB` | Failed |
| **Dirt & Scratches (`f=6009` hair)** | **Flow-Gated 3-Frame RAFT Outlier Infill** | **`f=6009` hair erased (`99.5 → 31.5`), synthetic PSNR `26.36 → 35.12 dB`, rapid-shake preservation `35.03 dB`** | **Winner** (`max_flow_px = 6.5`, `outlier_thresh = 36.0`) |

- **Visual verification sheet:** `projects/puppet-theatre/outputs/scene-02-0358-0413/temporal_restoration_benchmark/temporal_restoration_benchmark_sheet.png`

---

## 3. Complete 373-Frame Defect-Corrected Workprint Guides, Separate Motion Masks & Adaptive Keyframe Schedules (`scripts/build_scene02_defect_corrected_guides_and_masks.py`)

Built for every B&W workprint frame in Shots 1–3 (`f=5706..6078`, 373 frames at `1920×808`, lossless PNG + compressed `.npz` per-frame masks):

### Per-Shot Defect-Corrected Guide QC

| Shot | Frames | Raw `Gy/Gx` → Guide | Raw `FFT` → Guide | Raw `Sev` → Guide | `Macro NCC` | Specific Artifacts Repaired |
|---|---|---|---|---|---|---|
| **Shot 1** (Pond & Vegetation) | `5706..5748` (43f) | `2.782 → 1.458` | `3.907 → 0.585` | `1.688 → 0.042` | `0.9999` | 4× horizontal VHS collapse, gate weave (`8.1×`), `f=5748` horizontal dropout glitch |
| **Shot 2** (Jen in Pond) | `5749..5839` (91f) | `2.114 → 1.607` | `2.279 → 0.849` | `0.595 → 0.123` | `0.9999` | 22-frame physical splice tape (`f=5817..5839`), gate weave (`6.5×`), flicker (`0.80 → 0.34`) |
| **Shot 3** (Furry Creature) | `5840..6078` (239f) | `1.794 → 1.460` | `2.608 → 1.131` | `0.431 → 0.048` | `0.9987` | Automatic `f=6009` horizontal film hair removal (`detected=true`), flicker (`0.88 → 0.65`), dissolve curve `f=6060..6078` preserved |

- **Guides directory:** `projects/puppet-theatre/outputs/scene-02-0358-0413/defect_corrected_guides_373f/frames_1920x808/guide_f5706..6078.png`
- **Visual audit sheet:** `projects/puppet-theatre/outputs/scene-02-0358-0413/defect_corrected_guides_373f/scene02_all_shots_defect_corrected_guides_audit.png`
- **Minor visual note:** On Shot 2 `f=5822` (worst splice-tape frame), a faint vertical edge remains at the right cheek boundary where the splice crossed Jen's cheek/hair — acceptable for guide propagation and dramatically cleaner than the raw black tape bar.

### Separate Per-Frame Motion Masks (`separate_motion_masks_373f/masks_f5706..6078.npz`)

- **Shot 1 channels:** `water`, `foliage_moving_stalk`, `static_rock_foliage`.
- **Shot 2 channels:** `jen_face`, `jen_hair`, `jen_torso`, `water`, `rock_foliage`.
- **Shot 3 channels:** `creature_fur_body`, `creature_head_mouth`, `antennae` (thin curved stalks strictly above brow — eyes explicitly excluded from `antennae` channel after visual audit), `foliage_ferns`.
- **Visual audit sheet:** `projects/puppet-theatre/outputs/scene-02-0358-0413/separate_motion_masks_373f/scene02_separate_motion_masks_audit.png`

### Motion-Adaptive Keyframe Schedule (`scene02_motion_adaptive_keyframe_schedule.json`)

Computed from RAFT optical flow weighted by semantic foreground priority (`jen_face`, `creature_head_mouth`, `antennae`):

- **Shot 1 (`43f`):** `[5718]` — `1` keyframe (**already generated & preserved as `checkpoints_shot1_single_camera_v3`**).
- **Shot 2 (`91f`, peak motion `f=5794`):** `[5749, 5776, 5791, 5808, 5823, 5839]` — `6` keyframes (reuses `f=5808`, `5` remaining after quota reset).
- **Shot 3 (`239f`, peak motion `f=5940`):** `[5840, 5889, 5925, 5935, 5945, 5958, 5971, 5992, 6030, 6058, 6078]` — `11` keyframes (tight 10–13f intervals during rapid head turn/shake `5925..5971`, sparser 20–49f intervals during quiet gazing/dissolve; reuses `f=6030`, `10` remaining after quota reset).

---

## 4. Emperor's Funeral Horizontal Bandwidth Audit (Read-Only)

Full forensic report in `docs/infrastructure/FUNERAL_VS_MYSTIC_SOURCE_DEFECT_AUDIT.md`.

- **Conclusion:** **Emperor's Funeral does NOT exhibit Mystic Valley's 4× horizontal analog VHS bandwidth collapse.**
- Funeral Shot 03 & Shot 04 workprint frames are nearly isotropic (`Gy/Gx = 1.19–1.44`, `bw_y/bw_x = 0.94–1.64×`). Their dominant transfer defect was `16×16` MPEG macroblocking (`blkX16 = 1.32–1.64`), which the completed `restored_funeral_30s_a40_flamefix.mp4` already reduced to `blkX16 = 1.07–1.14` (`Gy/Gx = 1.35–1.47`).
- No completed funeral outputs were modified, and no funeral reprocessing is required.

---

## 5. Controlled A/B Temporal Propagation Benchmark: Raw Degraded Guides vs Cleaned Defect-Corrected Guides (`scripts/benchmark_cleaned_guide_vs_raw_guide_propagation.py`)

Local RTX 4070 CUDA Guided PatchMatch + RAFT propagation holding all keyframes identical (single anchor per clip to isolate guide quality):

| Clip | Guide Type | Flow Flicker (Mean / Max) | `Gy/Gx` | `FFT_hstripe` | `Defect Sev` | `Motion Corr` | Frozen Runs | Visual Outcome |
|---|---|---|---|---|---|---|---|---|
| **Shot 1** (`f=5706..5748`, 43f, anchor `f=5718`) | Raw | `4.07 / 11.77` | `1.690` | `2.151` | `0.452` | `0.871` | `0` | Propagates `f=5748` black VHS dropout streaks into restored output |
| **Shot 1** (`f=5706..5748`, 43f, anchor `f=5718`) | **Cleaned** | **`3.39 / 8.58` (`-16.7%`)** | **`1.661`** | **`2.089`** | **`0.411` (`-9.1%`)** | `0.841` | **`0`** | **Completely clean `f=5748`, live water (`MAD=7.43`), steady rocks (`0.956`)** |
| **Shot 2** (`f=5776..5825`, 50f, anchor `f=5808`) | Raw | `6.11 / 10.27` | `1.771` | `1.621` | `0.317` | `0.938` | `0` | Propagates `f=5825` physical splice tape as green blotches across Jen's face & chest |
| **Shot 2** (`f=5776..5825`, 50f, anchor `f=5808`) | **Cleaned** | **`4.88 / 6.77` (`-20.1%`)** | **`1.695`** | **`1.527`** | **`0.246` (`-22.2%`)** | `0.852`* | **`0`** | **Jen's face, neck & shoulders intact across splice frames (`f=5817..5825`)** |
| **Shot 3** (`f=5985..6039`, 55f, anchor `f=6030`) | Raw | `4.60 / 9.77` | `1.606` | `2.518` | `0.350` | `0.965` | `0` | Retains stronger horizontal striping (`sev = 0.350`) |
| **Shot 3** (`f=5985..6039`, 55f, anchor `f=6030`) | **Cleaned** | `5.03 / 10.22` | **`1.526`** | **`2.333`** | **`0.215` (`-38.4%`)** | `0.955` | **`0`** | **Sharpest fur/antennae/mouth near anchor (`f=6021..6039`); distant head-turn `f=6003` confirms need for mask-gated PatchMatch + `f=5992` keyframe** |

*\*Shot 2 cleaned-guide `motion_corr` against raw frames drops solely because the raw frames contain the flashing black splice bar (`f=5817..5825`) that the cleaned guide removed.*

### Key Takeaway for Next Execution Phase
1. **Cleaned defect-corrected guides must always drive propagation** — they reduce defect re-introduction across all three shots (`-9.1%` to `-38.4%` defect severity), eliminate VHS dropout streaks (`f=5748`) and splice-tape face corruption (`f=5817..5825`), and cut temporal flicker by `16.7%–20.1%` on Shots 1–2.
2. **Mask-gated propagation + multi-keyframe adaptive schedule are required for Shots 2 & 3** — single-anchor tests confirm that distant poses (`f=5792` in Shot 2, `f=6003` in Shot 3) need the prepared multi-keyframe schedule (`5` Shot 2 + `10` Shot 3 keys after quota reset) AND our `separate_motion_masks_373f` semantic gating so fern/water patches cannot bleed onto Jen or the creature's snout during rapid turns.
