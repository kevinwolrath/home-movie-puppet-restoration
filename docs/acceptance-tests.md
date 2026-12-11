# Test-first acceptance contract

**Process:** Claude must materialize each requirement below as deterministic executable tests *before* implementation, then freeze those assertions. Use generated synthetic footage with identifiable timecodes, visual markers, colour patterns and audio impulses. Do not add prerecorded commercial media to the repository.

| ID | Test assertion |
|---|---|
| REQ-01 | Ingest two synthetic sources with different codec/resolution/frame rate; ffprobe-derived stream metadata correctly records rational timebase, PTS and audio information. |
| REQ-02 | SHA-256 hashes of every input remain identical after ingestion, analysis and reconstruction. |
| REQ-03 | Detect synthetic hard cuts within ±2 source frames, with source-time timestamps. |
| REQ-04 | Correctly match a source clip after resize, re-encoding, colour shift and aspect normalization. |
| REQ-05 | Identify correct shot mapping when the master sequences are deliberately reordered. |
| REQ-06 | Identify overlapping matching intervals within a longer shot, leaving extra frames unmatched. |
| REQ-07 | Return an unmatched classification for intentionally absent footage, preserving its full original time span. |
| REQ-08 | Do not classify similar-looking but different synthetic takes as exact matches. |
| REQ-09 | Preview output follows the workprint shot order and correct segment duration, using master pictures only for confirmed matches. |
| REQ-10 | Workprint audio impulses remain at expected presentation times after reconstruction; no master dialogue is substituted. |
| REQ-11 | Interrupted work resumes from persisted checkpoints without repeating valid completed jobs. |
| REQ-12 | Local review UI displays paired source segments, source timecodes, evidence and confidence. |
| REQ-13 | Synthetic storyboard placeholder sequences are flagged for review and retained in preview until approval. |
| REQ-14 | Review decisions survive restart and override automated proposals deterministically. |

## Evidence required
For each task: command lines, fixture generator seed/parameters, actual test outcomes, selected output manifests, relevant implementation diff and requirement mapping in the PR. Never claim a test passed without running it. Integration tests must test real processing, not mock the target operation.

## Ownership
001: REQ-01,02; 002: REQ-03,13; 003: REQ-04..08; 004: REQ-09..11; 005: REQ-12,14. Re-test cross-task invariants after each task.
