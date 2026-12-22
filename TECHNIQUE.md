# Active technique — Source Asset Reuse & Film Restoration Workflow

Follows the permanent **Source Asset Reuse and Restoration Policy** in `AGENTS.md`.
This is a modest, authentic film restoration workflow designed to integrate
workprint footage naturally with the theatrical master — never a generative remake.

## Mandatory 9-step actor-first regional restoration workflow (REQ-09)

For every scene containing puppet actors, execute the following permanent workflow in strict order alongside the 6-step source asset reuse hierarchy below. **Character fidelity takes precedence over aggregate defect reduction metrics** — never accept a frame with background colour/texture bleeding onto a puppet even if whole-frame defect scores improve.

1. **Identify every puppet actor:** Audit every shot and frame range to catalogue every physical puppet actor (including brief wide-shot appearances such as Jen crossing the pond in Mystic Valley Shot 1). Never substitute or conflate distinct characters or species (e.g. Mystic Valley's furry antennaed animal is NOT a Mystic / urRu).
2. **Establish authentic character-specific references:** Build separate observed reference packs per puppet directly from `good-quality-master.mp4`, documenting facial structure, body structure, intrinsic CIE Lab colour range, surface materials (skin, hair, fur, antennae), viewing angles, and provenance (0% AI, 0% unrelated species).
3. **Separate actors from their environment:** Before attempting scene-wide restoration, extract each puppet actor as an isolated moving layer using manually initialized multi-frame prompts, Meta SAM 2.1 video tracking (`facebook/sam2.1-hiera-small`), fine-edge guided matting, and explicit uncertainty/occlusion maps (`scripts/extract_scene02_isolated_puppet_layers_sam2.py`).
4. **Validate moving character masks:** Visually inspect playable neutral-background isolated puppet videos and full-length segmentation overlays, and verify quantitative IoU/Dice against independently hand-labelled ground-truth masks before proceeding. Masks must never swallow chunks of forest, ferns, water, or rocks, and must preserve thin hair, fur, antennae, and shadowed facial interiors.
5. **Restore character and environmental regions independently:** Restore background plates with puppet regions erased (`bleed_masked_foreground_edges`) and restore each puppet actor at **full native 1920x808 effective resolution** inside its tracked tight ROI (`src/puppet_restore/regional_puppet_propagator.py`, Felix Kiner regional VFX methodology + Emperor's Funeral native-resolution benchmark).
6. **Prevent cross-region contamination:** Enforce **mathematical hard donor isolation** (`cost += 1e5` outside eroded keyframe puppet donor masks) after erasing 100% of background pixels from puppet keyframes. Background pixels must never act as texture or colour donors for puppet interiors. Use error-gated sharp softmax multi-keyframe fusion (`exp(-err / temp)`) to prevent mid-span double-exposure facial blur, and apply character-specific edge-only Lab despill (`despill_puppet_edges`) without overriding genuine environmental lighting.
7. **Composite the restored regions:** Composite isolated restored puppets non-destructively over independently restored background plates via validated fine-edge alpha mattes, preserving foreground occluders, measured optical cross-dissolves, and pixel-identical untouched HD Master frames (`max_diff == 0`).
8. **Perform final temporal restoration:** Apply the validated reusable **Final Temporal Restoration Wash** (`src/puppet_restore/temporal_film_wash.py`, `apply_final_temporal_wash`) strictly within editorial shot boundaries, preserving dissolves, rapid articulation, and pixel-identical Master tails.
9. **Audit the complete finished footage:** Scan **every frame** of the assembled footage (not only keyframes) for worst-frame character green/background contamination, mid-span facial sharpness collapse, temporal Lab stability, and performance fidelity; inspect actual rendered comparison videos and worst-frame contact sheets; never claim visual approval before human review.

## Mandatory 6-step source asset reuse hierarchy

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
3. **Source defect recognition & Initial Temporal Restoration Wash (before alignment/compositing):**
   - Forensically characterise actual workprint degradation (`src/puppet_restore/source_defect_qc.py`): horizontal directional blur/smearing (`Gy/Gx` gradient anisotropy), horizontal texture banding (`2D FFT` vertical-vs-horizontal HF needle), anisotropic horizontal bandwidth collapse (`bw_y / bw_x`), rectangular macroblocking, and interlacing/analog transfer artifacts.
   - Apply the reusable **Initial Temporal Restoration Wash** (`src/puppet_restore/temporal_film_wash.py`, `apply_initial_temporal_wash`) to build a **defect-corrected workprint guide** **before** optical flow, segmentation, texture transfer, propagation, or generative reconstruction:
     - Background-ROI sub-pixel high-pass gate-weave stabilization (`stabilize_gate_weave_ecc`) — removes high-frequency transfer weave while preserving intentional camera pans and puppet movement.
     - Background-gated rolling-median flash and AGC flicker suppression (`deflicker_bg_gated`) — eliminates transient 1-frame flashes while preserving genuine lighting ramps and skipping optical dissolves.
     - Flow-gated 3-frame optical-flow outlier infill (`remove_1frame_dirt_and_scratches`) — removes 1-frame dirt, dust, film hair, and VHS dropout streaks while gating on neighbor agreement and flow speed so rapid puppet articulation and water splashes are never eroded.
     - Per-shot calibrated anisotropic FFT horizontal-smear/banding correction (`apply_anisotropic_fft_correction`) tuned to each shot's measured `Gy/Gx` severity.
   - Preserve the original film content, not the defects introduced by recording, transfer, or compression — never interpret horizontally smeared or rectangular block patterns as authentic photographic foliage, rock, fur, or skin textures, and never simply sharpen transfer artifacts.
   - Clean localized multi-frame transfer defects (e.g., Shot 2 physical film splice tape) via clean flanking-frame CUDA RAFT-Large interpolation with feathered seamless blending without computing flow on corrupted frames.
   - Align, warp, track and composite genuine Master photographic faces, organic textures and pure material palettes onto the defect-corrected workprint guide while adapting Master assets to the workprint performance (never overriding source expressions or timing).
4. **Conventional restoration & workprint recovery:**
   - Apply occlusion-aware motion-compensated temporal denoising, Master-matched
     luminance/contrast curves, and restrained detail recovery while keeping
     workprint geometry, movement and audio authoritative.
5. **Semantic mask-gated source-guided texture and appearance propagation + Final Temporal Restoration Wash:**
   - Where sparse photographic texture/appearance exemplars need dense temporal
     propagation across a shot, drive propagation from the **defect-corrected
     workprint guides** (never raw degraded frames) using source-frame-guided
     PatchMatch / optical-flow propagation (`src/puppet_restore/ebsynth_propagator.py`,
     `src/puppet_restore/cloud_a40_worker.py` v2 CUDA RAFT + Guided PatchMatch)
     with **separate per-frame semantic motion masks** (water, foliage, puppet
     faces/hair/fur/antennae) to prevent cross-object texture bleeding and
     motion-adaptive keyframe spacing.
   - Never use generated-endpoint interpolation or rigid extrapolation.
   - After multi-shot assembly, apply the reusable **Final Temporal Restoration Wash**
     (`src/puppet_restore/temporal_film_wash.py`, `apply_final_temporal_wash`):
     - Guarantees pixel-identical pass-through (`max_diff == 0`) for all untouched
       theatrical Master frames (`untouched_master_indices`).
     - Operates strictly within editorial shot boundaries (`shot_ranges`) and
       preserves intentional lighting ramps and dissolves (`skip_deflicker_indices`).
     - Applies conservative luminance/chroma flicker stabilization, flow-gated
       micro-shimmer polish (protecting live water and rapid puppet articulation),
       and restrained 1982 35mm fine film grain unification matched to the Master.
6. **Selective generative AI (supplementary only, for remaining deficiencies):**
   - Only invoke Nano Banana or other generative models for specific masked,
     localised regions where steps 1–5 are demonstrably insufficient and explicit
     written justification is recorded in the scene restoration manifest.
   - Require explicit authorization before any external upload or paid cloud GPU
     run. Check per-layer spatial registration before propagating any exemplar.

## Active scripts and verified workflows

- **Scene 02 (Mystic Valley `00:03:58–00:04:15`) — Corrective Actor-First Regional Restoration (`REQ-01..REQ-09`):**
  - `src/puppet_restore/regional_puppet_propagator.py` (reusable full-native-res tight-ROI regional CUDA propagator with hard mathematical donor isolation `cost += 1e5`, sharp error-gated softmax fusion, edge-only Lab despill, non-destructive compositing)
  - `scripts/build_scene02_puppet_reference_packs.py` (separate observed Jen & furry antennaed animal Master reference sheets, 0% urRu)
  - `scripts/extract_scene02_isolated_puppet_layers_sam2.py` (Meta SAM 2.1 video tracking + fine-edge matting + playable neutral-bg & overlay videos)
  - `scripts/run_scene02_corrective_523f_production.py` (complete 523-frame independent BG + isolated native-res puppet restoration + Final Temporal Wash + full-sequence contamination audit)
  - `tests/test_scene02_corrective_acceptance.py` + `docs/scene02-corrective-frozen-acceptance.json` (frozen `REQ-01` acceptance gates)
  - `docs/infrastructure/SCENE02_CORRECTIVE_FORENSIC_DIAGNOSIS.md` (forensic root-cause diagnosis & Emperor's Funeral comparison)
- **Scene 02 (Mystic Valley `00:03:58–00:04:15`) — Preserved Earlier Asset-First Baseline:**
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
