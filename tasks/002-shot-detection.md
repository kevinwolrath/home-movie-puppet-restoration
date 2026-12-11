# Ticket 002 — Shot boundaries and storyboard candidates

## Freeze acceptance tests first
- **REQ-03:** Generated video contains known hard cuts plus one fade/dissolve. Detect hard-cut boundaries within ±2 source frames and express timestamps in source PTS/timebase.
- **REQ-13:** A generated storyboard-style still sequence is flagged as a candidate and not deleted; detect it as a candidate, not a certain storyboard, since genuine static shots can resemble drawings.

## Implementation
Use PySceneDetect/OpenCV as appropriate; preserve original source PTS/timebase and record boundaries, scores, representative thumbnails, tool/proxy mappings. Permit manual correction. Be conservative on fades, motionless frames and abrupt lighting changes. Write atomic, resumable shot inventories. Do not change workprint media.

## Verification
Use synthetic clips with known edit decision lists; report boundary error, false positives and candidate classification. Re-run source integrity assertions. Deliver one focused PR.
