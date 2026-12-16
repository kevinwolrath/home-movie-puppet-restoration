# Next task — localise shot-04 keyframe discontinuity

## Objective

Improve the one known failing quality axis in the current Emperor's funeral
proof of concept: shot-04 keyframe discontinuity/flicker around the recorded
worst transition, while preserving its source-guided motion gains.

## Required inputs and scope

- Baseline: `cloud-exp-06-autonomous-30s/qc_final_review/shot04_r9/`.
- Use the exact source-aligned frames, retained observed references and existing
  EbSynth configuration.  Do not initiate Antigravity/Gemini/Flux requests,
  uploads or paid compute.
- Limit iteration to a localised 5-second window before regenerating a full
  shot; retain the r9 baseline unchanged.

## Acceptance criteria

- Compare the candidate against r9 with frozen QC/calibration and inspect
  full-rate consecutive filmstrips.
- Improve keyframe-jump continuity without regressing foreground motion,
  puppet identity, architecture stability, texture or source timing.
- Record configuration, artifact paths, QC numbers and visual defects in the
  checkpoint/run evidence.

## Completion condition

The task is complete only when a visually inspected local candidate improves
the discontinuity metric and passes the existing independent QC gate; otherwise
preserve r9 as best-known and record the attempted change as rejected.
