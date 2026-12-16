# Current state — Emperor's funeral restoration

## Objective and phase

This is a proof-of-concept restoration of the Emperor's funeral sequence from
source-guided footage.  The active phase is **local CPU EbSynth-guided temporal
propagation with generated keyframe appearance**, not an approved final master.

## Best-known result

The current evidence-backed baseline is the `cloud-exp-06-autonomous-30s`
output under `projects/puppet-theatre/outputs/` (ignored from Git).  The latest
shot-04 r9 QC run uses `ebsynth_guided_patchmatch` at 640x269 working and
1920x808 output resolution, seven source-aligned keyframes, 5-pixel patches,
four PatchMatch iterations and temporal-consistency strength 0.52.  It ran
locally on CPU in 1764.05 seconds.

The output is promising but remains provisional: final QC says 13 of 14
metrics were closer to the good calibration group, while `max_kf_jump_ratio`
was closer to rejected.  It must not be described as master-quality or
approved for release.

## Confirmed functionality

- Smoke 07 asset registry and Smoke 08 still PoC preserve observed master
  references and source provenance.  Smoke 08 was explicitly not approved for
  video generation.
- `scripts/run_shot03_and_30s_ebsynth.py`,
  `scripts/run_ebsynth_5s_benchmark.py`,
  `scripts/run_video_qc.py`, and
  `scripts/assemble_hybrid_30s.py` implement the active bounded workflow.
- Source-guided patch propagation, QC reports and contact sheets are retained
  under `projects/puppet-theatre/outputs/`.

## Known defects

- Keyframe discontinuity remains the material failure axis in shot 04; visual
  review must check flicker, texture swimming, puppet identity drift, tears and
  motion continuity before any acceptance.
- The wider 30-second result remains provisional.  Existing reports identify
  generated/composite work as restoration-only until owner creative review.
- Earlier direct and endpoint-interpolation experiments are diagnostic
  baselines, not the active technique.

## Source, output and execution constraints

- Immutable sources, manifests and ignored outputs live under
  `projects/puppet-theatre/`.
- ComfyUI inputs/outputs are under `work/ComfyUI/`; they are local artifacts,
  not commit targets.
- Windows 11, 8 GB VRAM.  The current propagation result is CPU execution.
- No paid generation, cloud GPU rental or new external upload is authorized by
  this consolidation.  Existing Antigravity/Gemini/Flux-related artifacts are
  preserved as provenance, not invoked.

See `checkpoints/CURRENT.json` for exact paths and the current next action.
