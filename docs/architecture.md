# Architecture

## Non-negotiable invariants
1. The earlier edit/workprint is the *timeline and audio authority*. Master footage is a visual source, not a narrative override.
2. The highest-quality footage can be used only after proven shot/partial-shot match and correct time remapping.
3. No destructive changes to source media. Source content hashes and provenance accompany all outputs.
4. Unmatched, alternate and storyboard segments are retained and explicitly marked; never silently replaced.
5. All decisions and human overrides are serialized and resumable.
6. No generative synthesis in the first milestone; local processing first.

## Intended components
- **Ingest**: ffprobe source streams and timing, SHA-256, read-only project manifest, analysis proxies with explicit timebase mapping.
- **Detect**: hard cuts, fades and representative shots, optionally storyboard candidate flags.
- **Match**: image fingerprints + local features + temporal sequences, candidate ranking, partial overlap/time warping, confidence and review classifications. Avoid treating same character/set as same take.
- **Timeline**: generate a versioned JSON reconstruction plan and a non-destructive preview retaining workprint audio; OTIO export later.
- **Review**: local browser application with paired playback, timestamps, frame stepping, accept/reject/replace and durable overrides.
- **Canonical Asset Catalogue & Identity Registry**: audited, SHA-256-verified observed master crops per named character, prop, and environment (`schema_version >= 1.1`) with explicit `confirmed`/`uncertain`/`unknown` identity review states and strict separation between observed master evidence and synthetic proxies.
- **Research-Led Reconstruction & Restoration Benchmark Architecture (Smoke 09 / Issue #15)**: replaces ad hoc single-model denoise tuning with structured, comparable, local-only (RTX 4070 8 GB) evaluation across four complementary method families, all consuming the same rational source interval (`727–729s`, frames `336–383` at `24/1` fps, midpoint `728.0s` / frame `360`) and the corrected canonical catalogue:
  1. **Analogue Reference Restoration (`TAPE`, WACV 2024 — `miccunifi/TAPE`, CC BY-NC 4.0):** evaluates native same-video CLIP neighboring reference retrieval alongside an explicitly documented cross-scene master-reference adaptation. Restoration comparator only; not a complete reconstruction by itself.
  2. **Temporal Diffusion Restoration (`SeedVR2`, ICLR 2026 — `IceClear/SeedVR2`, Apache-2.0):** native ComfyUI `SeedVR2Preprocess` -> `SeedVR2TemporalChunk` -> `SeedVR2Conditioning` -> `SeedVR2TemporalMerge` -> `SeedVR2PostProcessing` (`lab`/`wavelet` color transfer), benchmarking low-memory `3B INT8` and optional `7B INT8` configurations. Temporal restoration only; not identity-conditioned reconstruction.
  3. **Layered Complete Character Keyframe + EbSynth-Style Propagation (`jamriska/ebsynth`, SIGGRAPH 2019, Public Domain + PatchMatch patent notice):** eliminates "pasted head on blurry body/background" artifacts by separating (a) independent environment/background restoration, (b) complete visible character keyframe assembly (head, neck, shoulders/costume, headdress/ornaments from verified observed master assets with pose alignment, occlusion ordering, and unified relighting), (c) independent prop restoration, and (d) strict preservation of `unknown` regions. Requires explicit human keyframe approval before propagating across the `2s` interval via optical-flow motion guides, structural edge guides, forward-backward occlusion masks, and bidirectional temporal blending (using `ebsynth.exe` when available or native multi-scale patch synthesis).
  4. **Reference-Conditioned Video Reconstruction (`VACE`, ICCV 2025 — `ali-vilab/VACE` / `Wan2.1-VACE`, Apache-2.0):** native ComfyUI `WanVaceToVideo` + `TrimVideoLatent` conditioned on verified observed canonical references, source video, puppet/prop masks, and non-human structural guidance (depth/edges, avoiding human-only skeleton assumptions), comparing low-memory `1.3B` against quantized/offloaded `14B` GGUF where feasible.
  - **Deferred Research Comparator:** `MoCha` (CVPR 2026 — `Orange-3DV-Team/MoCha`, AGPL-3.0, 14B Wan2.1 backbone) is tracked as a research comparator only and is not executed unless runnable 8 GB feasibility and licensing terms are explicitly approved.
  - **Gated Execution Contract:** Still keyframe review and clearly labelled restoration-only diagnostic clips come first; all reconstruction video approval gates (`keyframe_approved_for_propagation`, `approved_for_2s_reconstruction`, `approved_for_5s_reconstruction`, `approved_for_30s_reconstruction`) persist default `false`. Unavailable methods or missing weights are recorded explicitly and never silently substituted or counted as passed.

## Suggested data layout
`projects/<project-id>/inputs/` are references or user-owned links, not copied sources.
`projects/<project-id>/manifests/` contain immutable input metadata and versioned analysis results.
`projects/<project-id>/cache/` contains regenerable proxies, thumbnails and fingerprints.
`projects/<project-id>/outputs/` contains editable timelines and preview exports.
`projects/<project-id>/reviews/` contains versioned human decisions.
All of `projects/` is gitignored.

## Processing
Use subprocess argument arrays, not shell strings. Capture ffmpeg/ffprobe version and command arguments; validate output paths against accidental input overwrite. Source fingerprints include size, hashes and stream time bases. Use integer or rational presentation timestamps rather than rounding frame indices. Preserve multiple audio streams and mark selection explicitly. Never infer synchronisation from duration alone.

## Operational constraints
Windows 11, 8 GB NVIDIA VRAM; CPU-only Phase 1. Future worker architecture has named backends (local-cpu, local-gpu, remote-gpu), explicit budgets and shutdown controls. Do not require cloud services for Phase 1. Use fixture generator scripts to avoid storing synthetic binary films in Git.
