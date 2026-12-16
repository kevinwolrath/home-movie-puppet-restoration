# Agent instructions

## Required handover read order

Read `CURRENT_STATE.md`, `TECHNIQUE.md`, `NEXT_TASK.md`, and
`checkpoints/CURRENT.json` before starting work.  These files are the
authoritative current state.  Do not read archived experiments, tickets or
previous agent conversations unless a documented defect requires them. Preserve
approved checkpoints and update these files whenever meaningful progress
changes state.

Applies to every production and implementation agent. This is a creative restoration project, not a PR-driven software project. Work directly on main; commit meaningful checkpoints; no routine branches or PRs. Preserve existing work and functionality.

Read docs/architecture.md and the active numbered issue. Freeze deterministic acceptance tests before implementation; no weakening, stubs, fake evidence or silent substitutions. Record requirement-mapped evidence in issue/run manifests. Source media is immutable; verify hashes, preserve workprint order, timing, original audio and provenance. Keep media, weights and secrets out of Git. No paid services or new external uploads without explicit authorization.

## Source-performance reconstruction
For existing footage, every reconstructed frame must be guided by its corresponding source frame. Appearance comes from audited assets; geometry and performance come from source. Preserve exact master matches. Nano Banana keys are appearance exemplars, not motion ground truth: check registration per layer before use. Separate puppet/part, prop and background motion; use source-derived masks, tracks and visibility. Retire generated-endpoint interpolation and rigid extrapolation as primary motion reconstruction; retain old code for reproducibility. Prefer real source-guided EbSynth, restoration baselines and dense source-conditioned video methods as benchmarked in issue #18. Unknown evidence remains unknown.

## Autonomous quality control
Inspect actual outputs, full-rate consecutive source/candidate crops and full-shot contact sheets. Detect freeze/jump, gliding, articulation loss, morphing, tearing, duplicate edges, texture swimming, identity drift, camera/parallax and lighting discrepancies. Compare source and output with independent or independently validated tracking and segmentation. Do not equate encoding/tests with visual success.
Freeze evaluator, calibration data, thresholds and arbiter before candidate evaluation; record hashes and reject changes. Calibrate with authentic/degraded pairs and synthetic defects, separate held-out shots. Missing evidence is inconclusive, not pass. Production agents may not modify frozen QC. Independent blind reviewer context must inspect actual artifacts; no invented signoff. If unavailable record limitation.
Iterate autonomously: target defect, hypothesis, change, prediction, outcome. Two non-improving changes per axis then escalate method. Use bounded run budgets and localised regeneration followed by full-shot QC. Preserve meaningful baselines; reject regressions; label restoration-only fallback. Continue unaffected work if a method is unavailable. Do not stop after every experiment. Interrupt only for genuine blockers, exhausted budget, additional costs/uploads, irreversible decisions or final creative review. No claim of master-quality success without evidence and owner creative approval.
