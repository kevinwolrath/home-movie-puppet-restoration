# Current state — Issue #19: Mystic Valley Source-Guided Scene Reconstruction (Pilot Prepared, Awaiting RunPod Budget Approval)

## Objective and phase

Following GitHub Issue #19 (`kevinwolrath/home-movie-puppet-restoration#19`) under the permanent **Source Asset Reuse and Restoration Policy** (`asset-first` prioritization of verified high-quality theatrical Master assets), the project has pivoted from **hybrid restoration** (custom PatchMatch/warping of workprint pixels — formally retired as production approach, preserved as rejected comparators) to **source-guided scene reconstruction** using upstream specialist video models (**Wan2.1-VACE-14B** + **Depth Anything V2** + **SAM 2.1 Large** + temporal artifact removal) grounded in verified **1982 theatrical Master** photographic assets and executed on **RunPod** (never heavy GPU inference on the owner's local PC).

## Completed autonomous non-billable preparation (`REQ-01..REQ-03`, `REQ-05`, `REQ-07`, `REQ-08` prep)

- **REQ-01 Authoritative Shot-by-Shot Scene Graph (`docs/infrastructure/scene02-issue19-scene-graph.json`):**
  - Verified exact frame mapping across all `523` frames (`f=5592..6114`, `24000/1001 fps`, `1920×808`, exact cuts `5591→5592`, `5748→5749`, `5839→5840`, Master tail `f=6079..6114` = Master `f=7798..7833`, offset `+1719`).
  - **Shot 1 (`f=5592..5748`):** Located **real swimming Jen + splashing V-wake** (`f=5644..5748`, clearest `f=5672..5748`, peaking at clip `00:04.00 = f=5688`, swimming toward near shore at `x=0.38..0.55, y=0.58..0.86`, **PROTECTED**). Tracked the **unwanted blurred brown vertical foreground artifact** (`f=5723..5746`, peak sweep `f=5728..5745`, `vx = -78.8 px/f` right-to-left, **NEVER Jen**). Tracked swaying foreground plant (`x=0.31..0.40`).
  - **Shot 2 (`f=5749..5839`):** Jen emerging from pond (`f=5770..5839`), film splice defect `f=5821..5823` excluded.
  - **Shot 3 (`f=5840..6078`):** Legitimate `furry_antennaed_animal` (`is_urru_mystic: false`; canonical species name NOT assumed — `Teberfroc` from Bestiary noted only as unverified candidate) with optical cross-dissolve (`f=6060..6078`) into pixel-identical Master tail (`f=6079..6114`).
- **REQ-05 Quarantine & Audit (`quarantine_issue19_artifact_mislabelled_as_jen/QUARANTINE_MANIFEST.json`):**
  - Physically moved incorrect `isolated_jen_neutral_bg.mp4`, `segmentation_overlay_shot1_and_shot2_jen.mp4`, `audit_isolated_jen_boundaries.png`, `kf_f5730.png`, `kf_f6058.png`, and dependent Shot 1 caches into SHA-256-verified quarantine.
  - Audited `isolated_furry_animal_neutral_bg.mp4` across full Shot 3 span (`f=5840..6067`): zero Jen or foreground-artifact contamination.
- **REQ-02 Verified Master Reference Asset Library (`docs/infrastructure/scene02-issue19-master-asset-library.json`):**
  - Extracted & SHA-256-verified `12` clean photographic Master assets (`5` exact matches from `S07` waterfall/rocks/ferns and `S09` exact furry antennaed animal; `7` analogous replacements from `S08` valley vegetation, `S10` pond water/mossy boulder, and `S07/S11/S13/S20` Jen portraits; zero urRu/cave frames, zero artifact contamination) + `4` explicitly documented synthesis gaps.
- **REQ-03 Specialist Tool Evaluation (`docs/infrastructure/ISSUE19_SPECIALIST_TOOL_EVALUATION.md`, `docs/infrastructure/issue19-specialist-tool-matrix.json`):**
  - Selected **Wan2.1-VACE-14B** (`Wan-AI/Wan2.1-VACE-14B-diffusers`, Apache-2.0, ungated) as primary reference-conditioned source-guided video synthesizer + **Wan2.1-VACE-1.3B** (Apache-2.0) as pilot comparator + **Depth Anything V2 Small** (Apache-2.0) for zero-texture 3D layout/motion conditioning + Stage-1 temporal artifact removal (visually verified clean on `f=5728..5744`, zero artifact shadow, swimming Jen + stalk preserved).
  - Documented ProPainter / DiffuEraser / MatAnyone / CoTracker3 licenses (NTU S-Lab 1.0 / CC-BY-NC-4.0 non-commercial flagged clearly).
- **Frozen Test-First Contract (`docs/issue19-scene02-reconstruction-frozen-acceptance.json`, `tests/test_issue19_scene02_reconstruction_acceptance.py`):**
  - All `26` active frozen tests PASS (`5` Issue #19 pre-execution tests + `21` preserved prior tests); `2` RunPod output tests cleanly skipped until GPU pilot/full execution.
- **RunPod Pilot Bundle & Cost Estimate (`docs/infrastructure/issue19-runpod-pilot-plan.json`):**
  - Complete `work_bundle.tar` + `runpod_vace_pilot_worker.py` + `runpod_issue19_pilot_job.json` ready for 3 short representative excerpts (`Excerpt A` `77f`, `Excerpt B` `72f`, `Excerpt C` `121f`) on **1× NVIDIA A40 (48 GB Secure Cloud)** (`~$0.37` expected / `$0.95` worst-case reservation / `$1.25` proposed budget cap, `0 GB` persistent storage).
  - Dark Crystal `cloud-gpu-controller` `live_enabled` remains `false` (prior Funeral authorization expired `2026-12-20`; Batface authorization NOT used). Stopped cleanly before first billable RunPod operation.
