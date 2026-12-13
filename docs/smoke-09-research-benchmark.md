# Smoke 09 (Issue #15) — Research-Led Reconstruction Benchmark Specification

## Purpose

Smoke 08 demonstrated that compositing a corrected 1080p master head (`skeksis_ritual_master_skekzok`) onto an unrestored VHS body and background produces a visually rejected "pasted sharp head on blurry costume/background" seam. Smoke 09 replaces ad hoc FLUX denoise tuning with a structured, fair, local-only benchmark across four research-backed restoration and reconstruction methods on the same Emperor's funeral benchmark interval.

All previous experiments (Smoke 01–08) and the corrected Smoke 07 canonical character catalogue (`schema_version >= 1.1`) are preserved unchanged. Full-film indexing (Issue #12) remains deferred.

## Standardized Benchmark Input (REQ-01)

- **Source video:** `projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4` (`1280x720`, `24/1` fps, `720` frames, `30.0s`, AAC `48000 Hz` stereo, covering Director's Cut `713.0s–743.0s`).
- **Target still frame:** Director's Cut `728.0s` (`00:12:08`), exact frame index `360` (`15.0s` offset inside `original-30s.mp4`), exact midpoint of the `2s` interval.
- **Contiguous `2s` interval:** Director's Cut `727.0s–729.0s` (`14.0s–16.0s` inside `original-30s.mp4`), exact rational frame indices `336..383` inclusive (`48` frames at `24/1` fps = `2/1` seconds exact).
  - Models requiring `4n+1` frame counts (SeedVR2, Wan2.1 VACE) sample `49` frames (`336..384`) or pad deterministically and trim back to the exact `48`-frame (`336..383`) interval before audio muxing so original audio alignment is preserved bit-for-bit.
- **Standardized comparison canvas:** `1920x808` (matching `good-quality-master.mp4` 2.38:1 theatrical aspect ratio) plus synchronized detail crops (complete `skekZok` head+neck+costume, funeral bier + open railing, brazier flame, and background stone corridor).

## Verified Upstream Methods & Local Feasibility (REQ-02)

| Method | Upstream Repo & Verified Commit | License | Local Hardware / 8 GB RTX 4070 Feasibility | Role in Benchmark |
|---|---|---|---|---|
| **TAPE (WACV 2024)** | `miccunifi/TAPE` (`fb97c608a173`, release `weights/checkpoint.pth`) | CC BY-NC 4.0 | Feasible via isolated venv (`work/TAPE`) with spatial resize/tiling (`patch_size=512`, `batch_size=1`) or CPU fallback; full 1080p un-tiled exceeds 8 GB VRAM. | Analogue restoration comparator: native CLIP `RN50x4` same-video neighbor retrieval vs. explicit experimental cross-scene master-reference adaptation. Not a standalone reconstruction. |
| **SeedVR2 (ICLR 2026)** | `IceClear/SeedVR2` (`dc248c05946b`), native ComfyUI (`35415ae`) | Apache-2.0 | **Native ComfyUI nodes already installed** (`SeedVR2Preprocess`, `SeedVR2TemporalChunk`, `SeedVR2Conditioning`, `SeedVR2TemporalMerge`, `SeedVR2PostProcessing`). `3B INT8` (`seedvr2_3b_int8_convrot.safetensors` + `seedvr2_ema_vae_fp16.safetensors`) feasible on 8 GB with `--lowvram` + temporal chunking; `7B INT8` experimental via heavy CPU offload. | Temporal diffusion restoration comparator (`3B INT8` low-memory vs. optional `7B INT8`). Restoration only; not identity-conditioned reconstruction. |
| **Layered Keyframe + EbSynth-Style Propagation (SIGGRAPH 2019)** | `jamriska/ebsynth` (`2f5c97c0c21a`, public domain + PatchMatch patent notice) + local pipeline | Public Domain (core) / Repo license (pipeline) | Runs locally on CPU/GPU; prebuilt `ebsynth.exe` optional (MSVC/CMake not installed on host). Local pipeline explicitly implements DIS optical-flow motion guides, edge guides, forward-backward occlusion masks, multi-scale patch synthesis, and bidirectional temporal blending. | Complete visible character keyframe (head + neck + costume + ornaments) + separate background/prop restoration + gated propagation. Upstream `ebsynth` core alone is NOT claimed to implement full video propagation. |
| **VACE (ICCV 2025)** | `ali-vilab/VACE` (`48eb44f1c4be`), native ComfyUI `WanVaceToVideo` + `ComfyUI-GGUF` (`6ea2651`) | Apache-2.0 | **Native ComfyUI nodes and `umt5-xxl-encoder-Q5_K_M.gguf` already installed.** `Wan2.1-VACE-1.3B` (`wan2.1_vace_1.3B_fp16.safetensors` + `wan_2.1_vae.safetensors`) feasible on 8 GB; `Wan2.1-VACE-14B` GGUF (`Q4_K_M`) experimental with `--lowvram` CPU offload. Uses non-human depth/edge/source-frame structural guidance (no human-only skeleton assumptions). | End-to-end reference-conditioned masked video reconstruction preserving original pose, count, composition, and prop geometry. |
| **MoCha (CVPR 2026)** | `Orange-3DV-Team/MoCha` (`aa503085c3b9`) | AGPL-3.0 | Deferred (`research_comparator_deferred`): 14B Wan2.1 backbone requires 16–24 GB VRAM natively and carries AGPL-3.0 licensing constraints. | Research comparator only unless runnable 8 GB availability and licensing are explicitly approved. |

## Gated Execution & Approval Workflow (REQ-04, REQ-05, REQ-06, REQ-07)

1. **Preparation / Dry-Run (CPU-only, safe while GPU is busy):**
   - Verifies baseline hashes, rational timing (`727–729s`, frames `336..383`), corrected Smoke 07 catalogue reference SHA-256s, ComfyUI native node presence, local weight availability, and writes `smoke09-readiness-report.json` / `.md` without invoking GPU inference or fabricating any benchmark results.
2. **Stage 1 — Still Keyframe & Restoration Diagnostic Clips (GPU required):**
   - Runs TAPE (native + master-adapted if installed), SeedVR2 (`3B INT8` + optional `7B INT8`), layered complete character keyframe builder (head + neck + costume + ornaments + separate background & props + preserved `unknown` rear pallbearer), and VACE single-frame/reference-conditioned still check.
   - Generates standardized full-frame & detail comparison sheets (Original DC, Good-Quality Master, rejected Smoke 06, prior Smoke 07, rejected Smoke 08, and Smoke 09 candidates), runtime/VRAM/RAM telemetry, method matrix, and clearly labelled restoration-only diagnostic clips.
   - **Stops at human approval gates** (`keyframe_approved_for_propagation = false`, `approved_for_2s_reconstruction = false`, `approved_for_5s_reconstruction = false`, `approved_for_30s_reconstruction = false`).
3. **Stage 2 — `2s` Reconstruction Comparison (requires explicit human approval):**
   - Runs EbSynth-style bidirectional propagation from the approved complete keyframe and VACE `2s` (`48`-frame) reconstruction comparison.
4. **Stage 3 — `5s` Extension (requires explicit human approval after `2s` review).**

## Single-Command Launch (When GPU Is Available)

```powershell
.\.venv\Scripts\python.exe scripts\run_smoke_09_benchmark.py --comfyui-dir work\ComfyUI --execute
```

Use `--check-deps` (default when `--execute` is omitted) for CPU-only readiness verification, or `--bootstrap-deps` to fetch missing open-source model weights and upstream TAPE/EbSynth dependencies before launching `--execute`.
