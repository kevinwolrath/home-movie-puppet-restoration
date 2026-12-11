# Ticket 005 — Local review interface

## Freeze acceptance tests first
- **REQ-12:** Launch local interface against synthetic manifest; paired footage, aligned timecodes, confidence/evidence and manual frame-step navigation are functional.
- **REQ-14:** Accept/reject/replace actions persist, survive restart and deterministically override automatic match proposals.

## Implementation
Provide localhost-only review UI, paired video players, segment navigation, match categorisation and filtering, confirmation of replacements, and human override records with provenance. Validate input paths, prevent path traversal and unintended file modification. Use no public hosting or external tracking. Expose unmatched/storyboard candidate sequences prominently and protect unreviewed items from automatic replacement.

## Verification
Run automated UI/API checks and manual smoke test on generated fixture media, with logs and exact reproduction steps. Deliver focused PR.
