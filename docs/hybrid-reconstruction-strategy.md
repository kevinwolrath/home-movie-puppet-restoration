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

## Reusable Model-Independent Packing Tooling

- Module: [reference_sheet_packer.py](../src/puppet_restore/reference_sheet_packer.py)
- CLI: [pack_reference_sheets.py](../scripts/pack_reference_sheets.py)
- Example spec: [reference-sheet-pack.example.json](../config/reference-sheet-pack.example.json)
- Frozen CPU tests: [test_reference_sheet_packer.py](../tests/test_reference_sheet_packer.py)

All packing, letterboxing, un-letterboxing crop, SHA-256 manifest generation, temporal comparison grids, and alternating-frame GIF previews run deterministically on CPU with zero AI inference, zero modifications to source media, and zero model-vendor lock-in.
