# Active technique — Source Asset Reuse & Film Restoration Workflow

Follows the permanent **Source Asset Reuse and Restoration Policy** in `AGENTS.md`.
This is a modest, authentic film restoration workflow designed to integrate
workprint footage naturally with the theatrical master — never a generative remake.

## Mandatory 6-step execution workflow

Before processing any new scene, create and validate its **Scene Restoration
Manifest** (`src/puppet_restore/scene_restoration_manifest.py`) covering shot
boundaries, exact master matching, audited photographic assets, workprint damage,
and per-region method selection.

1. **Direct exact master substitution:**
   - Search `good-quality-master.mp4` for exact matching footage (verified by
     constant single-frame offset and high NCC) and substitute untouched
     pixel-identical HD master frames (including mathematically matched optical
     cross-dissolves where workprint transitions into master footage).
2. **Photographic master asset extraction:**
   - Treat `good-quality-master.mp4` as a reusable photographic asset library.
   - Reuse existing audited character/environment catalogues (e.g., Smoke 07
     registry, Scene 02 verified Master asset bank) before extracting new crops.
   - Record frame index, timestamp, SHA-256 hash, viewing angle, mask strategy,
     and observed provenance for every asset. Never mix synthetic outputs into
     canonical observed libraries.
3. **Source defect recognition & defect-corrected workprint guide (before alignment/compositing):**
   - Forensically characterise actual workprint degradation (`src/puppet_restore/source_defect_qc.py`): horizontal directional blur/smearing (`Gy/Gx` gradient anisotropy), horizontal texture banding (`2D FFT` vertical-vs-horizontal HF needle), anisotropic horizontal bandwidth collapse (`bw_y / bw_x`), rectangular macroblocking, and interlacing/analog transfer artifacts.
   - Build a **defect-corrected workprint guide** (locked-off temporal fusion, regularized horizontal deconvolution, isotropic frequency/banding suppression, deblocking) **before** optical flow, segmentation, texture transfer, propagation, or generative reconstruction.
   - Preserve the original film content, not the defects introduced by recording, transfer, or compression — never interpret horizontally smeared or rectangular block patterns as authentic photographic foliage, rock, fur, or skin textures, and never simply sharpen transfer artifacts.
   - Clean localized transfer defects (e.g., Shot 2 physical film splice tape, Shot 3 `f=6009` film scratch) via clean flanking-frame CUDA RAFT-Large interpolation without computing flow on corrupted frames.
   - Align, warp, track and composite genuine Master photographic faces, organic textures and pure material palettes onto the defect-corrected workprint guide while adapting Master assets to the workprint performance (never overriding source expressions or timing).
4. **Conventional restoration & workprint recovery:**
   - Apply occlusion-aware motion-compensated temporal denoising, Master-matched
     luminance/contrast curves, restrained unsharp detail recovery, and
     1982-matched 35mm fine film grain while keeping workprint geometry,
     movement and audio authoritative.
5. **Source-guided texture and appearance propagation:**
   - Where sparse photographic texture/appearance exemplars need dense temporal
     propagation across a shot, use source-frame-guided PatchMatch / optical-flow
     propagation (`src/puppet_restore/ebsynth_propagator.py`,
     `src/puppet_restore/cloud_a40_worker.py` v2 CUDA RAFT + Guided PatchMatch).
   - Never use generated-endpoint interpolation or rigid extrapolation.
6. **Selective generative AI (supplementary only, for remaining deficiencies):**
   - Only invoke Nano Banana or other generative models for specific masked,
     localised regions where steps 1–5 are demonstrably insufficient and explicit
     written justification is recorded in the scene restoration manifest.
   - Require explicit authorization before any external upload or paid cloud GPU
     run. Check per-layer spatial registration before propagating any exemplar.

## Active scripts and verified workflows

- **Scene 02 (Mystic Valley `00:03:58–00:04:15`) — Active Asset-First Baseline:**
  - `scripts/run_scene02_zero_ai_master_restore.py` (local CUDA RAFT-Large
    splice cleanup, motion-compensated denoising, tracked semantic Master asset
    warping/compositing, exact untouched HD Master dissolve tail, `$0.00`, zero AI)
  - `scripts/run_scene02_poc_comparison.py` (4-way policy PoC comparison:
    Original vs Conventional Restoration vs Direct Master Asset Reuse vs
    Selective Generative Gap Assessment)
  - `src/puppet_restore/scene_restoration_manifest.py` (manifest schema & validator)
  - `docs/infrastructure/SCENE02_MYSTIC_VALLEY_RESTORATION_PLAN.md`
  - `docs/infrastructure/scene02-mystic-valley-restoration-manifest.json`
- **Completed Funeral Sequence (`00:11:53–00:12:23`) — Preserved Reference Tooling:**
  - `scripts/run_shot03_and_30s_ebsynth.py`, `scripts/run_ebsynth_5s_benchmark.py`,
    `scripts/run_video_qc.py`, `scripts/assemble_hybrid_30s.py`
  - `scripts/prepare_cloud_a40_20s_workprint.py` (v2 CUDA A40 propagation +
    local workprint-seeded EbSynth practical flames; `restored_funeral_30s_a40_flamefix.mp4`)

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_scene02_zero_ai_master_restore.py
.\.venv\Scripts\python.exe scripts\run_scene02_poc_comparison.py
.\.venv\Scripts\pytest.exe tests\test_source_asset_reuse_policy.py tests\test_scene02_zero_ai_acceptance.py -v
```

## Quality limits and safeguards

Evaluate every candidate against both the original workprint and the high-quality master. A visually sharp output that alters puppet movement, expression, framing or timing is a regression and must be rejected. Also inspect full-resolution 1:1 crops for compositing coherence, ghosting, overlapping photographic layers, artificial haze, visible seam boundaries, and inconsistent illumination: every restored frame must look like one photograph captured by one camera, not multiple photographs blended together. Where direct asset registration cannot achieve single-camera photographic coherence, use the defect-corrected workprint guide + genuine Master reference sheets to generate a cohesive photographic keyframe rather than forcing a collage. Preserve frozen QC, original source hashes, original audio, and explicit authorization gates before any paid compute or external upload.
