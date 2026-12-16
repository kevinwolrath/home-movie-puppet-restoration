# Active technique — source-guided funeral restoration

## Active execution order

1. Keep the workprint timing/audio and source-frame geometry authoritative.
2. Use Smoke 07 observed master asset registry and Smoke 08 corrected still
   references as appearance evidence.  Unknown/rear figures remain source-only.
3. Register source-aligned keyframe appearance candidates; do not use generated
   endpoints as motion ground truth.
4. Propagate appearance with the local EbSynth-class PatchMatch pipeline in
   `src/puppet_restore/ebsynth_propagator.py` and
   `scripts/run_shot03_and_30s_ebsynth.py`.
5. Run `scripts/run_video_qc.py` and inspect full-rate consecutive filmstrips,
   motion/alignment sheets and the calibration comparison before accepting a
   change.
6. Preserve source composition/timing and original audio during assembly with
   `scripts/assemble_hybrid_30s.py`.

## Exact current configuration

The best-known shot-04 r9 run recorded:

- method: `ebsynth_guided_patchmatch`; device: CPU;
- work/output resolution: 640x269 / 1920x808;
- pyramid scales: 0.25, 0.5, 1.0; patch size: 5; iterations: 4;
- temporal consistency: 0.52; static architecture stabilization enabled;
- keyframes: 27, 54, 80, 106, 133, 186, 213; anchor: 133.

Workflow definitions retained for reproducibility include
`workflows/flux2_klein_4b_multi_ref_edit.json`,
`workflows/seedvr2_3b_int8_temporal.json`,
`workflows/wan21_vace_ref_control.json`, and `workflows/wan22_*`.  These are
not automatic execution choices.  Flux/ComfyUI and Gemini/Antigravity results
are proprietary-service-dependent or externally generated evidence; the active
propagation command does not upload or call them.

## Commands and evidence

Use the documented scripts and project config, for example:

```powershell
python scripts/run_ebsynth_5s_benchmark.py --help
python scripts/run_shot03_and_30s_ebsynth.py --help
python scripts/run_video_qc.py --help
```

Current baseline QC:
`projects/puppet-theatre/outputs/cloud-exp-06-autonomous-30s/qc_final_review/shot04_r9/shot04_r9_qc_report.json`.

## Quality limits

QC does not replace visual review. Reject regressions in temporal flicker,
identity, texture stability, tearing, duplicate edges, camera/parallax or
source timing.  No cloud compute, new paid service, or external upload is part
of the current technique.  Preserve original sources and never rewrite their
pixels.
