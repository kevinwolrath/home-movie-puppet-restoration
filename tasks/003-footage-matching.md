# Ticket 003 — Find equivalent and overlapping footage

## Freeze acceptance tests first
- **REQ-04:** Match identical underlying synthetic footage after re-encoding, resizing, colour grading and crop/aspect handling.
- **REQ-05:** Match correct shot IDs despite reorder.
- **REQ-06:** Discover exact subinterval overlap within a longer source shot without overwriting extra source duration.
- **REQ-07:** Mark deliberately unmatched synthetic footage as unmatched while preserving duration.
- **REQ-08:** Do not falsely mark two similar settings with different actor/object movement as exact matches.

## Implementation
Implement ranked candidates: perceptual fingerprints, geometric features, robust temporal alignment and optional audio evidence. Record each input range, candidate master range, time remapping, confidence, supporting evidence, competing hypotheses, version and provenance. Separate EXACT_MATCH, PARTIAL_MATCH, ALTERNATIVE_TAKE, WORKPRINT_EXCLUSIVE, AMBIGUOUS and MANUAL_REVIEW_REQUIRED. Thresholds must be justified by fixture results; uncertain matches never replace footage automatically. Respect rational timestamps.

## Verification
Report false positives, correct overlap endpoints and source identity invariants. Deliver one focused PR.
