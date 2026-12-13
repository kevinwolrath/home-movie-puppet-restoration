# Hybrid Production Reconstruction Strategy

## Emerging Hybrid Pipeline

Experimental validation across local and cloud reconstruction tests (Smoke 06–09 and Cloud Experiments 01–02) establishes the following **model-independent hybrid pipeline** for restoring exclusive lower-quality workprint footage without silent character substitution, generic CGI reinterpretation, or isolated pasted-head artifacts:

```text
Original master asset library (audited, SHA-256-verified observed crops)
  → Deterministic packed reference sheets (model-independent, aspect-preserving, no AI)
  → Cloud keyframe reconstruction (sparse approved keyframes, e.g., Nano Banana 3-slot packing)
  → Local motion-guided temporal propagation (optical-flow / EbSynth-style / VACE / SeedVR2)
  → Authoritative original workprint audio (exact rational PTS alignment)
  → Final non-destructive assembly & human visual review
```

## Key Experimental Findings Preserved

1. **Cloud Experiment 01 (`cloud-exp-01-funeral-google`, `00:12:08` — Visually Approved Leading Keyframe Candidate):**
   - Built-in Nano Banana (`generate_image`) enforces a `3`-image maximum (`ImagePaths`) and `16:9` maximum aspect ratio.
   - Deterministically letterboxing the `2.38:1` (`1920×808`) workprint frame to `16:9` (`1920×1080`, `136 px` top/bottom black bars) in Slot 1, packing all 5 verified `skekZok` observed master crops (head profile, complete costume, spire, collar material, headdress ornaments) into Slot 2, and packing all 4 verified prop/environment crops into Slot 3 produced a cohesive, authentic 1982 35mm practical-puppet still reconstruction that substantially outperformed Smoke 08's local FLUX.2 pasted-head composite while preserving the shadowed unknown rear silhouette.
   - Unmodified raw output (`1344×756`) aligned with the recorded `136/1080` letterbox bounds within `1 px` (`y = 96..660` -> `1344×564` cropped `2.38:1`).
2. **Cloud Experiment 02 (`cloud-exp-02-temporal-consistency`, `00:12:07`, `00:12:08` reused, `00:12:09`):**
   - Verified all three timestamps belong to the same continuous shot (`0` detected hard cuts across `726–730s`) with exact geometric parity (`MAD = 0.000000` at `00:12:08`).
   - Macro identity (`skekZok`), costume silhouette, lighting, 35mm grain, open wrought-bronze railing reveal, flickering brazier flame shapes, and shadowed rear silhouette remained strongly consistent across independently generated frames.
   - Fine micro-geometry (embossed bier prow scrollwork, carved stone wall relief behind the spire, spire tip width, and carrying-pole grip boundary) exhibited independent frame-to-frame drift — confirming that **sparse cloud keyframes should drive local motion-guided temporal propagation** rather than direct frame-by-frame independent cloud generation.
   - A follow-up continuity-anchor experiment (`cloud-exp-03-continuity-anchor`, embedding the approved central `00:12:08` keyframe as a visual continuity anchor panel inside the reference sheet) is prepared for optional future testing and is not executed automatically.
3. **Retention of Smoke 09 Local Research Benchmarks (`feat/smoke-09-research-benchmark`, Issue #15):**
   - All local comparative benchmarks (**TAPE** reference restoration, **SeedVR2** temporal restoration, **complete keyframe + local EbSynth-style DIS-flow/edge/occlusion propagation**, and **Wan2.1 VACE** reference-conditioned masked video reconstruction) remain intact and complementary.
   - Specifically, Cloud Experiment 01–02 keyframes plug directly into Smoke 09's local motion-guided temporal propagation and VACE reference conditioning stages once local GPU capacity is available.

## Reusable Model-Independent Packing & 30-Second Assembly Tooling

- Packing module & CLI: [reference_sheet_packer.py](../src/puppet_restore/reference_sheet_packer.py), [pack_reference_sheets.py](../scripts/pack_reference_sheets.py), [reference-sheet-pack.example.json](../config/reference-sheet-pack.example.json)
- 30-second hybrid reconstruction & CPU propagation engine: [hybrid_reconstruct_30s.py](../src/puppet_restore/hybrid_reconstruct_30s.py), [assemble_hybrid_30s.py](../scripts/assemble_hybrid_30s.py)
- Frozen CPU tests: [test_reference_sheet_packer.py](../tests/test_reference_sheet_packer.py), [test_hybrid_reconstruct_30s.py](../tests/test_hybrid_reconstruct_30s.py), [test_ebsynth_motion_propagator.py](../tests/test_ebsynth_motion_propagator.py)
- Source-performance-driven CPU EbSynth-style PatchMatch engine & 5s benchmark CLI: [ebsynth_propagator.py](../src/puppet_restore/ebsynth_propagator.py), [run_ebsynth_5s_benchmark.py](../scripts/run_ebsynth_5s_benchmark.py)

### Cloud Experiment 05 — Shot 04 Wide Chamber 5-Second Motion-Fidelity Benchmark (`24.0s – 29.0s`, `f=576..695`)

- **Rejection of `v2` endpoint morphing:** Frame-by-frame motion auditing of `v2` on Shot 04 (`24.0s–29.0s`) proved that endpoint-to-endpoint keyframe morphing (`u(t) * F_{k0->k1}`) + `static_background_lock` discarded `60–94%` of real movement on the rear pallbearers (`ratio=0.20`, `cos=+0.21`), trailing Ornamentalist (`ratio=0.07`, `cos=+0.47`), and left brazier flame (`ratio=0.06`, `cos=+0.24`), and caused the ceremonial stone bier pedestal to smear/vanish during disocclusion at `28.0–28.7s`.
- **Source-performance-driven CPU EbSynth-style propagation (`ebsynth_propagator.py`):** Implements Jamriška et al. (SIGGRAPH 2019) multi-scale guided PatchMatch (CIELAB appearance + Sobel edge + sequential frame-to-frame workprint motion prior + temporal style coherence + `3×3` error-weighted patch voting + bidirectional patch-error fusion) driven directly by **every individual original workprint frame `T(t)`**, reusing the preserved Shot 04 Nano Banana keyframes (`f=560, 612, 666, 719`).
- **Measured Motion-Fidelity Recovery (`24.0s–29.0s`, `120` frames @ `24 fps`):**
  - `front_pallbearers`: `v2` (`ratio=0.85, cos=+0.53, corr=+0.90`) → **EbSynth (`ratio=0.92, cos=+0.85, corr=+0.99`)**
  - `rear_pallbearers`: `v2` (`ratio=0.20, cos=+0.21, corr=+0.87`) → **EbSynth (`ratio=0.90, cos=+0.83, corr=+0.99`)**
  - `trailing_attendant`: `v2` (`ratio=0.07, cos=+0.47, corr=+0.79`) → **EbSynth (`ratio=0.89, cos=+0.82, corr=+0.98`)**
  - `brazier_left`: `v2` (`ratio=0.06, cos=+0.24, corr=+0.75`) → **EbSynth (`ratio=0.89, cos=+0.82, corr=+0.99`)**
  - `static_bg_wall`: `v2` (`ratio=0.05, cos=+0.17, corr=+0.07`) → **EbSynth (`ratio=0.83, cos=+0.74, corr=+0.96`)** (faithfully tracks the real subtle camera movement around `28s`, while introducing mild `wall_d1=1.48` vs `0.10` background texture breathing from VHS grain that should be reviewed visually).
- **GPU Reference-Conditioned V2V Note:** Local GPU remains reserved for another project, so no local CUDA inference (Wan2.1 VACE / SeedVR2 / MoCha) was run in this benchmark; those workflows remain prepared in Smoke 09 for side-by-side comparison once the RTX 4070 is free.
- **Reusable 5-Second Wide-Shot Benchmark Command (CPU-only):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_ebsynth_5s_benchmark.py --work-width 640 --pm-iters 4
  ```

### 30-Second Funeral Sequence Execution Summary (`00:11:53 – 00:12:23`, `720` frames @ `24 fps`, `1920×808`)

- **Shot 01 (`f=0..179`, `exact_master_reuse`):** Exact 1080p master footage (`good-quality-master.mp4` starting at frame `17641`) with exact measured workprint fade-out over `f=136..179` (`0` cloud calls).
- **Shot 02 (`f=180..259`, `editorial_black_preserved`):** Intentional 80-frame pure-black transition preserved verbatim (`0` cloud calls).
- **Shot 03 (`f=260..505`, `cloud_keyframe_motion_propagated`):** Reuses approved Cloud Exp 01 (`f=360` anchor) and Cloud Exp 02 (`f=336`, `f=384`) plus `5` anchor-conditioned Nano Banana keyframes (`f=296, 420, 456, 480, 505`, adding Gourmand `skekAyuk` canonical references for `f>=420`), propagated via CPU CLAHE-normalized direct DIS optical flow + exact workprint fade-in (`f=260..300`).
- **Shot 04 (`f=506..719`, `cloud_keyframe_motion_propagated`):** Locked-off high-angle wide Crystal Chamber anchored at `f=612` plus `4` anchor-conditioned keyframes (`f=506, 560, 666, 719`), propagated with static-architecture lock + bidirectional foreground/flame optical flow.
- **Reusable CPU Assembly Command:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\assemble_hybrid_30s.py `
    --plan projects\puppet-theatre\outputs\cloud-exp-04-funeral-30s\shot_keyframe_manifest_30s.json `
    --workprint-30s projects\puppet-theatre\outputs\smoke-06-funeral\original-30s.mp4 `
    --master-video projects\puppet-theatre\sources\good-quality-master.mp4 `
    --smoke06-30s projects\puppet-theatre\outputs\smoke-06-funeral\reconstructed-30s.mp4 `
    --output-dir projects\puppet-theatre\outputs\cloud-exp-04-funeral-30s
  ```

All packing, letterboxing, un-letterboxing crop, SHA-256 manifest generation, temporal comparison grids, alternating-frame GIF previews, and CPU motion-guided 30-second assembly run deterministically on CPU with zero local GPU inference, zero modifications to source media, and zero model-vendor lock-in.
