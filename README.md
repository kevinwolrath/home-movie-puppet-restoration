# Kevin's Home Puppet Theatre

A local-first, source-preserving toolkit for comparing film/video edits and reconstructing a workprint-authoritative timeline from the highest-quality available source footage.

## Project status
Architecture and test-first implementation tickets are being prepared. Functional media processing is not yet implemented.

## Principles
- Workprint defines the timeline and original audio; the master provides replacement visuals only when matches are verified.
- No silent substitution, invention of performances, or unwanted dialogue changes.
- Processing is local by default, cloud GPU workers optional later.
- Inputs are immutable and never stored in Git; manifests record provenance and review decisions.
- Unmatched or storyboard material remains visible until explicitly approved for replacement.
- Respect the rights and terms applicable to source material and third-party services.

## Getting started
Read [CLAUDE.md](CLAUDE.md) and [docs/roadmap.md](docs/roadmap.md). Execute [tasks/001-media-ingestion.md](tasks/001-media-ingestion.md) first.

## Planned stack
Python 3.11+, FFmpeg/FFprobe, PySceneDetect, OpenCV, pytest and OpenTimelineIO. A local review interface and GPU restoration/generation workers are later phases.
