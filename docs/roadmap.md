# Roadmap

## Milestone A: non-generative watchable reconstruction
Execute each ticket sequentially; a ticket is complete only when its frozen assertions pass and its PR contains evidence.

1. [001 Media ingestion](../tasks/001-media-ingestion.md): validated sources and immutable metadata.
2. [002 Shot detection](../tasks/002-shot-detection.md): stable shot inventory with source time bases.
3. [003 Footage matching](../tasks/003-footage-matching.md): ranked exact, partial, alternate and unmatched candidates.
4. [004 Timeline reconstruction](../tasks/004-timeline-reconstruction.md): original-order preview with authoritative audio.
5. [005 Review interface](../tasks/005-review-interface.md): local human approval and overrides.

## Milestone B: restoration (not authorised for implementation yet)
Noise reduction, deinterlacing, colour match/colourisation, audio cleanup, upscaling. Each as separate, recoverable pipeline stages with original footage preserved.

## Milestone C: missing footage (not authorised yet)
Storyboard candidate classification, reference asset indexing, local ComfyUI-compatible GPU jobs, manually approved outputs and provenance. Optimize for 8 GB VRAM, permit opt-in remote GPUs with spending limits.

## Milestone D: finishing
Editorial review, colour consistency, film grain match, soundtrack mastering and final export.

## Creative defaults
The original edit and original languages are preserved. Do not rewrite dialogue, invent subtitles, substitute character performances or fabricate frames without explicit direction.
