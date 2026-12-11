# Ticket 004 — Workprint-first preview reconstruction

## Freeze acceptance tests first
- **REQ-09:** Given known mapping of reordered master footage, generated preview preserves exact workprint sequence and segment durations while swapping only approved pictures.
- **REQ-10:** Synthetic workprint audio impulses stay at expected output timestamps; master soundtrack never replaces workprint audio.
- **REQ-11:** Interrupt and resume rendering; completed, unchanged segments are reused, invalidated caches are re-rendered.

## Implementation
Produce versioned reconstruction JSON and preview MP4. Include master visual replacement only for accepted matches; retain unmatched/alternative/storyboard ranges from the workprint with visible review metadata where appropriate. Respect VFR/PTS and audio stream choice. Ensure source file hashes are unchanged, no input overwrites, atomic intermediate files, deterministic cache keys, job logging, cancellation and resume. Document OpenTimelineIO extension/export where feasible.

## Verification
Probe/inspect actual rendered synthetic outputs and audio markers, with exact commands and measurable tolerances. Deliver focused PR.
