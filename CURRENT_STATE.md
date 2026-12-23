# Current state — Issue #19: Mystic Valley 5-Second Jen Animation Proof of Concept Ready for Owner Visual Review

## Objective and phase

Following GitHub Issue #19 (`kevinwolrath/home-movie-puppet-restoration#19`) under the permanent **Source Asset Reuse and Restoration Policy**, whole-frame `Wan2.1-VACE-1.3B` video colourisation (`j5096e34060`) was visually rejected and retired. Both single-frame object-level reconstruction baselines (**Jen `f=5803`** and **Furry Animal `f=5992`**) were preserved untouched as experimental baselines (`projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc/preserved_experimental_baselines/`).

The **5-Second Jen Animation Proof of Concept** (`WP f=5720..5839`, `120 frames`, exact `5.000s` at `24 fps`, `1920×808`, untouched synchronized original workprint audio) has now been implemented and executed locally on CUDA (`$0.00` cloud spend), passing all frozen acceptance assertions (`REQ-01..REQ-06`) and awaiting owner visual review.

## Completed work (Issue #19 — 5-Second Jen Animation POC)

- **Frozen Acceptance Contract (`docs/issue19-jen-5s-animation-poc-frozen-acceptance.json`, `tests/test_issue19_jen_5s_animation_poc_acceptance.py`):**
  - Frozen before implementation; all `3/3` animation POC tests + `17/17` policy/handover/regression tests (`20 passed`) pass with zero threshold weakening.
  - Both preserved still baselines verified SHA-256 identical (`jen_f5803`: `3fdbdffa...`, `animal_f5992`: `35677347...`).
- **Object-Level Multi-Layer Pipeline (`scripts/stage_issue19_jen_5s_anchors.py`, `scripts/build_issue19_jen_5s_animation_poc.py`):**
  - **Shot 1 tail (`f=5720..5748`, `29f`):** Independent HD valley rocks/waterfall (`L0`), shimmering waterfall/pond & advancing V-wake (`L1`), isolated swimming Jen (`L2`, foreground vertical brown artifact cleanly removed: `upper_residual = 17.56 <= 24.0`), and gently swaying foreground plant stalk (`L3`).
  - **Shot 2 Jen emerging (`f=5749..5839`, `91f`):** Independent seamless Jen-free dark mossy upper bank (`L0`), independently animated HD olive-emerald pond water with live rippled Jen reflection, contact shadow & foam ring (`L1`), independently reconstructed & animated isolated RGBA Jen puppet (`L2`, anchored on approved `f=5803` + identity-locked `#808080` neutral-gray poses `f=5773, 5779, 5785, 5793` with local CUDA RAFT-Large motion), wet mossy foreground rim (`L3`), and right foreground mossy boulder (`L4`).
  - No whole-frame VACE colourisation, no separate motion-smoothing pass, no paid RunPod execution.
- **Measured `REQ-01..REQ-06` Results (`jen_5s_poc_report.json`):**
  - `REQ-01`: Exact `120f`, `24/1 fps`, `1920×808`, `5.000s`, synchronized AAC audio.
  - `REQ-02`: `anchor_f5803_face_ncc = 0.9912`, `skin_lab_delta = 0.506`, `mean_lab_a = 138.09`, `green_minus_red = -33.53`, `std_a = 0.333`, `std_b = 0.642`.
  - `REQ-03`: Exact cut `idx 28->29` (`MAD = 56.63`), vertical centroid corr `0.8768`, Shot 2 motion corr `0.6285`, `max_frozen_frame_run = 0`, Shot 1 `artifact_upper_residual = 17.56`, `wake_mad = 9.505`, `plant_mad = 2.636`.
  - `REQ-04`: Independent RGBA layers saved on disk (`L2` min transparent fraction `0.8067`, pre-emergence `f=5749..5768` max alpha `0`).
  - `REQ-05`: Animated olive-emerald pond water (`water_roi_mad = 2.824`, `blue_minus_green = -16.67`, live reflection diff `17.48`).
  - `REQ-06`: Flicker RMS `0.0131` (Shot 1) / `0.0698` (Shot 2), `23.66×` face sharpness vs workprint, `0.62%` green-dominant pixels inside Jen.
- **Cloud GPU Safety State:**
  - All `cloud-gpu-controller` daemons stopped, `live_enabled = false`, zero residual RunPod resources, prepaid balance `US$11.302075`, `REQ-28` open.
