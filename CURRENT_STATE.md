# Current state — Issue #20: Mystic Valley Horizontal Damage Correction Pilot Complete (Awaiting Owner Pilot Visual Approval)

## Objective and phase

Under GitHub Issue #20 (`kevinwolrath/home-movie-puppet-restoration#20`, linked to paused #19 and blocked #21) and the permanent **Source Asset Reuse and Restoration Policy**, work is focused exclusively on **horizontal recording damage correction ONLY** at native `1280×720` resolution (no colourisation, no upscaling, no texture replacement, no generative fill, no paid GPU spend).

Gate 1 forensic audit was approved by the owner. The frozen `REQ-01..REQ-07` executable acceptance contract (`14e1091`), reusable local preprocessing module (`src/puppet_restore/horizontal_damage_correction.py`), and short real-footage pilot (`Shot 1: f=5710..5748`, `Shot 2: f=5800..5839`) are now complete and awaiting **owner visual review of the pilot** before applying to the full 523-frame Mystic Valley sequence (`f=5592..6114`).

## Completed work (Issue #20 — Frozen Tests + Reusable Module + Short Pilot)

- **Frozen Acceptance Contract (`docs/issue20-horizontal-damage-frozen-acceptance.json`, `tests/test_issue20_horizontal_damage_acceptance.py`):**
  - Frozen on `main` at `14e1091` BEFORE implementation. All `7/7` Issue #20 tests (`REQ-01..REQ-07`) + `14/14` policy & handover tests (`21 passed`) pass with zero threshold weakening.
  - Verified source immutability (`original-workprint.mp4` & `good-quality-master.mp4` SHA-256 unchanged).
- **Reusable Native-Resolution Preprocessing (`src/puppet_restore/horizontal_damage_correction.py`, `scripts/run_issue20_horizontal_damage_correction.py`):**
  - Detects and repairs travelling vertical workprint bars (`Shot 1 R->L f=5726..5747`, `Shot 2 L->R f=5813..5837`) using monotonic Theil-Sen trajectory outlier rejection + strictly same-shot bar-free donors (`0` invalid donor samples out of `10,034,287` lookups; `0` cross-shot donor samples; `0` invalid shift samples out of `163,145,389`).
  - Corrects global horizontal displacement `dx(t)` and row-dependent time-base wobble `dx(y, t)` using un-bent lowest-wobble static reference frames (`Shot 1` global `dx` std `0.9836 -> 0.2595 px`, row wobble `0.626 -> 0.394 px`; `Shot 2` global `dx` std `0.5083 -> 0.1752 px`, row wobble `0.591 -> 0.455 px`), plus 1-frame full-width horizontal scratch repair (`f=5839`).
  - Explicitly flags dynamic occluded regions under opaque tape bars in per-frame `confidence_maps.npz` / `validity_maps`.
  - Preserves exact native `1280×720` resolution, `24000/1001 fps`, exact frame counts (`39f` / `40f`), bit-exact decoded PCM audio, and keeps `issue20_pilot_baseline_manifest.json` strictly `approved: false` (verified rejected by `select_canonical_hybrid_template`).
- **Cloud GPU Safety State:** Zero RunPod spend (`$0.00`), all controller daemons stopped, `live_enabled = false`, zero residual resources, `REQ-28` open.
