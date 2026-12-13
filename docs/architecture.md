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
- **Reusable Reference-Sheet Packing & Hybrid Reconstruction**: deterministic, model-independent CPU tooling (`src/puppet_restore/reference_sheet_packer.py`, `scripts/pack_reference_sheets.py`) that packs audited observed master assets into aspect-preserving reference sheets and letterboxes/un-letterboxes widescreen frames with exact padding coordinates. Supports the emerging hybrid pipeline (`master asset library → packed reference sheets → cloud keyframe reconstruction → local motion-guided temporal propagation → original audio → final assembly`) alongside the retained local Smoke 09 benchmarks (TAPE, SeedVR2, EbSynth-style propagation, VACE) without automatic cloud uploads or automatic generation. See [hybrid-reconstruction-strategy.md](hybrid-reconstruction-strategy.md).
- **Restoration and generation (future)**: optional isolated local/remote workers, never invoked automatically.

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

## Current reconstruction direction — issue #18
For explicitly authorized reconstruction of existing footage, supersede generated-endpoint motion interpolation with source-frame-guided appearance transfer. Retain earlier implementations as baselines. Exact master matches first; conventional/SeedVR2 restoration floor; registered Nano Banana exemplars and layered EbSynth-class patch synthesis; dense source-conditioned VACE for difficult regions if supported. Source geometry, visibility and timing remain authoritative. No method is approved until measured on actual footage. Independent calibrated QC and bounded autonomous iteration are mandatory under AGENTS.md. Start with the five-second wide chamber benchmark, then automatically expand to the 30-second funeral sequence if gates support it. Phase 1 non-generative constraints remain intact; no new uploads or costs without approval.
