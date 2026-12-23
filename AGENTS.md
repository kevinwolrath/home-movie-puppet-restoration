# Agent instructions

## Required handover read order

Read `CURRENT_STATE.md`, `TECHNIQUE.md`, `NEXT_TASK.md`, and `checkpoints/CURRENT.json` before starting work. These files are the authoritative current state. Do not read archived experiments, tickets or previous agent conversations unless a documented defect requires them. Preserve approved checkpoints and update these files whenever meaningful progress changes state.

Applies to every production and implementation agent across all current and future restoration scenes. This is a creative restoration project, not a PR-driven software project. Work directly on main; commit meaningful checkpoints; no routine branches or PRs. Preserve existing work and functionality.

Read `docs/architecture.md` and the active numbered issue or scene plan. Freeze deterministic acceptance tests before implementation; no weakening, stubs, fake evidence or silent substitutions. Record requirement-mapped evidence in issue/run manifests. Source media is immutable; verify hashes, preserve workprint order, timing, original audio and provenance. Keep media, weights and secrets out of Git. No paid services or new external uploads without explicit authorization.

## Source Asset Reuse and Restoration Policy

Applies permanently to all agents and all scenes.

### Objective (REQ-01)
Improve the original workprint sufficiently to integrate naturally with the high-quality theatrical master. This is a film restoration project, not a generative remake, modernisation or reinterpretation. Accept modest improvements where more aggressive reconstruction would compromise authenticity.

### Mandatory source asset reuse hierarchy (REQ-02)
Apply the following methods in strict priority order; never skip directly to generative reconstruction for convenience:
1. Directly substitute exact matching footage from the high-quality master.
2. Extract and reuse genuine photographic assets from the master.
3. Align, warp, track and composite extracted assets into workprint frames.
4. Apply conventional restoration, colour recovery, denoising and detail enhancement.
5. Apply source-guided texture and appearance propagation.
6. Use generative AI only for remaining deficiencies that cannot adequately be resolved through the preceding methods.

### Master as an asset library (REQ-03)
Treat the high-quality master as a source of reusable photographic material, not merely visual references for generative AI. Extract and catalogue reusable assets (puppet faces, eyes, mouths, hair, body parts; skin, fur and costume textures; props, furniture and architectural elements; backgrounds, vegetation, rocks and environmental textures; authentic colour palettes, lighting and photographic characteristics). Reuse existing audited assets before creating new ones. Record source timestamps, frame indices, masks, provenance and applicable viewing angles.

### Source performance integrity (REQ-04)
For existing footage, the workprint remains authoritative for puppet movement and articulation, facial expressions and body poses, character geometry and proportions, camera movement and composition, environmental movement and object positions, shot order, editorial timing and original audio. Master assets must be adapted to the workprint performance, not the reverse. Do not replace unique performances with superficially similar footage from alternative takes. Every reconstructed frame must be guided by its corresponding source frame. Separate puppet/part, prop and background motion; use source-derived masks, tracks and visibility. Retire generated-endpoint interpolation and rigid extrapolation as primary motion reconstruction; retain old code for reproducibility. Unknown evidence remains unknown.

### Generative AI restrictions (REQ-05)
Nano Banana and other generative models are supplementary restoration tools. Use them selectively only where authentic photographic assets and conventional restoration are insufficient. Prefer masked, localised reconstruction over whole-frame regeneration. Generated assets must not silently replace genuine source assets in the canonical asset library, and Nano Banana keys are appearance exemplars, not motion ground truth (check registration per layer before use). Do not invent character anatomy, expressions, costumes, props or environmental details.

### Mandatory scene assessment (REQ-06)
Before restoring any new scene, record the following in the scene restoration manifest (`src/puppet_restore/scene_restoration_manifest.py`):
- Complete shot boundaries.
- Exact master footage match search results.
- Reusable photographic assets identified from the master.
- Workprint damage and restoration requirements.
- Regions restorable through direct asset reuse vs regions genuinely requiring generative assistance.
- The least invasive effective restoration technique selected per region, with explicit written justification for any generative step.

### Mandatory source defect recognition and removal (REQ-08)
Preserve the original film content, not the defects introduced by its recording, transfer, compression or degradation. Before optical flow, segmentation, texture transfer, propagation or generative reconstruction, forensically inspect the workprint for horizontal directional blur and smearing, rectangular compression macroblocking, anisotropic resolution loss, interlacing/deinterlacing combing, horizontal resampling artifacts, texture banding and analog transfer distortion. Build a defect-corrected workprint guide before restoration and prevent subsequent propagation from reintroducing source transfer defects. Do not interpret rectangular or horizontally smeared patterns as genuine foliage, bark, rocks, fur, skin or costume textures, and do not simply sharpen transfer artifacts. Existing NCC, ECC and sharpness metrics must not reward preserving transfer damage; evaluate candidates with defect-specific QC (`src/puppet_restore/source_defect_qc.py`) calibrated on authentic master frames and controlled synthetic degradation samples.

## Autonomous quality control (REQ-07)

Evaluate restoration quality against both the original workprint and the high-quality master. Prioritise authenticity, temporal consistency and preservation of the original performance over maximum sharpness or visual attractiveness. A visually impressive result that changes the original performance is a regression.

Inspect actual outputs, full-rate consecutive source/candidate crops and full-shot contact sheets. Detect freeze/jump, gliding, articulation loss, morphing, tearing, duplicate edges, texture swimming, identity drift, camera/parallax, lighting discrepancies, compositing incoherence, ghosting, overlapping photographic layers, artificial haze, visible compositing boundaries and inconsistent illumination (every frame must read as one photograph captured by one camera, not multiple photographs blended together). Compare source and output with independent or independently validated tracking and segmentation. Do not equate encoding/tests with visual success.

Freeze evaluator, calibration data, thresholds and arbiter before candidate evaluation; record hashes and reject changes. Calibrate with authentic/degraded pairs and synthetic defects, separate held-out shots. Missing evidence is inconclusive, not pass. Production agents may not modify frozen QC. Independent blind reviewer context must inspect actual artifacts; no invented signoff. If unavailable record limitation.

Iterate autonomously: target defect, hypothesis, change, prediction, outcome. Two non-improving changes per axis then escalate method. Use bounded run budgets and localised regeneration followed by full-shot QC. Preserve meaningful baselines; reject regressions; label restoration-only fallback. Continue unaffected work if a method is unavailable. Do not stop after every experiment. Interrupt only for genuine blockers, exhausted budget, additional costs/uploads, irreversible decisions or final creative review. No claim of master-quality success without evidence and owner creative approval.

## Persistent Reporting Protocol

Applies permanently to all agents and all numbered issues. GitHub is the authoritative record; keep chat responses concise and reference the relevant issue.

- Post implementation results directly to the relevant GitHub issue as comments.
- Include findings, decisions, failures, test results, commit references, and links/paths to visual deliverables.
- Record clarification responses and technical investigations in the relevant issue.
- Update ticket status as work progresses.
- Keep tickets open until explicitly approved by the owner.
