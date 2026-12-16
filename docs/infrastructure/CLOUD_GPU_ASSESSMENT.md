# Dark Crystal — Cloud GPU migration assessment

**Assessment date:** 2026-12-16.  This is a design assessment only: no Pod,
paid model, upload, benchmark or restoration workflow was invoked or changed.

## 1. Current technique and dependency inventory

The best-known provisional result is
`projects/puppet-theatre/outputs/cloud-exp-06-autonomous-30s/qc_final_review/shot04_r9/`.
It is source-guided CPU `ebsynth_guided_patchmatch`, not a cloud-generated
master.  Its r9 report recorded 640x269 work / 1920x808 output, pyramid
0.25/0.5/1.0, 5px patches, four PatchMatch iterations, seven keyframes
(27,54,80,106,133,186,213), temporal strength 0.52, and 1764.05s runtime.
It was closer to the good calibration group on 13/14 reported metrics; its
keyframe-jump metric remains closer to rejected.  It is therefore the current
quality baseline, not evidence that any alternative is equivalent.

| Stage | Actual implementation / inputs → outputs | dependency and version evidence | portability |
|---|---|---|---|
| Source ingest, alignment, audio | OpenCV/FFmpeg in `scripts/run_shot03_and_30s_ebsynth.py`; workprint frames + original audio → 1920x808 H.264/AAC MP4 | Python >=3.11; OpenCV; FFmpeg; `libx264`, CRF 17 | Directly portable; CPU/GPU choice does not alter inference. |
| Source-aligned keyframes | Retained Smoke 07/08 observed-master assets, masks and registered keyframes | Project manifests and ignored `projects/puppet-theatre/outputs`; no new model is run by current r9 propagation | Directly portable as files, subject to secure transfer/checksum verification. |
| Appearance propagation | `src/puppet_restore/ebsynth_propagator.py`, invoked by `scripts/run_shot03_and_30s_ebsynth.py` | local `ebsynth_guided_patchmatch`; CPU in r9; configuration above | Directly portable; GPU is not required by current code, although a GPU Pod can host the whole environment. |
| QC | `src/puppet_restore/video_qc_engine.py`, `scripts/run_video_qc.py`; source/candidate → JSON + sheets | NumPy/OpenCV; frozen calibration reports | Directly portable, CPU preferred. |
| Assembly | `scripts/assemble_hybrid_30s.py` | FFmpeg/OpenCV | Directly portable. |
| Still/keyframe generation evidence | Smoke 08 Flux/ComfyUI candidates and earlier Antigravity artifacts | Flux 2 Klein 4B workflow names; generated artifacts are retained evidence only | Flux workflow is portable with configuration; Antigravity result is not. |
| Candidate video repair workflows | `workflows/wan21_vace_ref_control.json`, `wan22_*`, `seedvr2_*` | Wan2.1 VACE 1.3B FP16; Wan2.2 5B variants; SeedVR2 3B INT8; exact local weight provenance must be re-verified | Portable with configuration, benchmark only; not selected as a replacement. |

### Proprietary dependency boundary

Antigravity is orchestration, not a model identity.  The checked-in/ignored
evidence identifies prior Gemini/Antigravity-associated results, but the
current checkpoint does **not** preserve an exact Gemini endpoint, model name,
version, prompt, seed or API configuration.  Consequently it is classified
**proprietary external service / insufficient configuration evidence**.  It
cannot be reproduced on RunPod, and its visual quality must be treated as a
comparison baseline only.  The current active r9 workflow does not call Gemini,
Antigravity, Flux, or any remote service.

## 2. Portability and open-weight alternatives

| Need | Existing evidence | Candidate alternative | compatibility / limitation |
|---|---|---|---|
| Selective masked repair with image/video/reference conditioning | Retained `wan21_vace_ref_control.json` already models video, mask and reference inputs | **Wan2.1 VACE 1.3B** for 480p selective repair; **VACE 14B** only after separate VRAM validation | Official Wan docs describe video, mask and reference-image conditioning. 1.3B is a bounded repair candidate, not proof of puppet identity fidelity. 14B adds 720p but needs substantially more VRAM/disk. [Wan2.1](https://github.com/Wan-Video/Wan2.1) |
| Reference-conditioned motion | Existing `wan22_ti2v_5b_gguf_8gb.json` / `wan22_fun_control_5b_temporal.json` | Retain Wan2.2 workflow as an experimental benchmark arm | Exact model/checkpoint provenance and quality have not been verified in this project; do not call it equivalent to Antigravity. |
| Keyframe/still appearance repair | `flux2_klein_4b_multi_ref_edit.json` | FLUX.2 Klein 4B FP8 multi-reference workflow | Locally executable according to the retained workflow metadata; must preserve source geometry/masks and be benchmarked before use. |
| Dense video alternative | Existing `wan21_vace_ref_control.json`; Hunyuan research only | HunyuanVideo/HunyuanVideo 1.5 | Open-weight candidate, but not integrated and likely exceeds the economical 24GB benchmark tier without offload/quantization. No quality-equivalence claim. [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) |

No alternative should replace the successful source-guided propagation by
default.  A generative model may repair a masked defect interval only after it
beats the r9 baseline under the frozen QC and visual review.

## 3. RunPod GPU assessment

### Measured versus estimated

Measured: r9 ran on local CPU in 1764.05s for its recorded 214-frame output;
the local RTX 4070 Laptop has 8GB VRAM.  No RunPod performance or cost has been
measured.  Prices below are indicative RunPod on-demand listings observed on
2026-12-16, exclude persistent disk, transfer, image pull and egress, and must
be checked in the Pod selector immediately before reservation.  Community Cloud
pricing/availability is variable and less suitable for irreplaceable data.

| GPU | VRAM | indicative Community / Secure USD per GPU-hour | 2-hour GPU charge | under $0.75/h cap? | assessment |
|---|---:|---:|---:|---|---|
| RTX 3090 | 24GB | about $0.22 / $0.50 | $0.44 / $1.00 | Yes | Lowest-cost 24GB trial; slower/older and only for bounded 1.3B or still work. |
| RTX 4090 | 24GB | about $0.34 / $0.89 | $0.68 / $1.78 | Community only | **Recommended initial benchmark GPU** if an eligible Community pod is available at or below the cap; enough headroom beyond local 8GB. |
| RTX A6000 | 48GB | availability-dependent; Secure list about $0.59 | $1.18 | Usually yes at cited Secure rate | Preferred 48GB option if actual selected rate is <=$0.75; enables less constrained VACE tests. |
| RTX 6000 Ada | 48GB | Secure list about $0.99 | $1.98 | No | Technically attractive but rejected by current guard. |
| RTX 5090 | 32GB | about $0.69 / $1.39 | $1.38 / $2.78 | Community only | Potentially fastest capped test, but use only if exact price <=$0.75 and a 2h reservation fits $1.50. |
| A100 80GB | 80GB | about $1.19 / $2.09 | $2.38 / $4.18 | No | Plenty of memory but prohibited by current rate/session limits. |

Price source: [RunPod pricing](https://www.runpod.io/pricing) (current page);
cross-check observed listing snapshot: [GPUfor RunPod index](https://gpufor.com/providers/runpod), checked 2026-12-16.  The budget guard must use the provider quote at reservation time, not this table.

**Minimum practical recommendation:** 24GB for a one-off 480p selective repair
or keyframe benchmark; 48GB preferred for 14B/longer-context experiments.  The
current $0.75/h cap excludes predictable secure 48GB/5090/A100 choices.  With
the stated $10 prepaid balance and $1.50/session cap, reserve no more than
`min(120 minutes, floor(1.50 / quoted_rate) minutes)` and reject a price above
$0.75/h.  A 4090 Community 5-second test is an estimate, not a measured
runtime: Wan reports a 5-second 480p T2V 1.3B example at about 4 minutes on a
4090, but VACE/masks/reference processing can differ materially.

Persistent volume storage, volume backups, upload/download and egress are
separate charges/risks.  Default to ephemeral storage for a small encrypted
benchmark bundle, upload checksummed proxies only, retrieve outputs promptly,
and terminate the Pod; do not assume GPU stop removes volume cost.

## 4. Shared `cloud-gpu-controller` design (proposal only)

The proposed controller is an agent-independent service at
`C:\dev-env\cloud-gpu-controller`, not a project-specific model runner.

```text
CLI/API client (Codex / Claude / Antigravity / human)
  -> policy broker + SQLite/Postgres budget ledger (single writer)
  -> provider adapter (RunPod API only; scoped credential in OS/secret store)
  -> deployment runner / signed job manifest / model-cache resolver
  -> object transfer adapter + immutable output manifest
  -> monitor + deadline supervisor + external termination reconciler
```

Job contract: `submit(job_manifest)` includes image digest, command array,
input manifest/checksums, requested GPU class, maximum quoted rate, deadline,
retry count, output contract and project-neutral labels. `status`, `cancel`,
`retrieve`, `reconcile`, and `close-session` are explicit operations.  Model
caches are keyed by repository/version/checksum and are read-only to jobs.
Project code supplies the container command and manifests; the controller never
contains Dark Crystal restoration or He-Man animation logic.

## 5. Financial protection design

| Control | enforcement location | requirement |
|---|---|---|
| Prepaid $10, no auto-topup/post-paid | RunPod account configuration, verified by human before enabling adapter | provider account limit; controller refuses unknown account mode. |
| one concurrent GPU / $0.75/h / $1.50 session | transactional central ledger before provider call | reserve projected maximum charge atomically; deny second reservation or excess quote. |
| 2h deadline / five-minute idle shutdown | controller supervisor **and** provider-side scheduled termination where available | job heartbeat is required; absence triggers independent provider API termination. |
| two retries | immutable job state machine | retries consume the same reserved budget; no agent bypass. |
| orphan reconciliation | periodic external supervisor using separate restricted credential | list tagged provider resources, compare ledger, terminate unknown/expired resources. |
| agent separation | agents receive only submit/status tokens, never deployment credential or policy-write authority | policy/limits require human-signed configuration change. |

RunPod’s normal Pod stop/terminate API can be used by an adapter, but provider
pricing/account controls alone are not a sufficient spend guard.  A local
watchdog dies with the laptop; the deadline/reconciliation service must run
outside the controlling agent and local computer (for example a minimal
provider-independent scheduler with its own restricted credential).  Verify
RunPod's exact prepaid/top-up, storage, stop-versus-terminate and API semantics
against its current account documentation before implementation.

## 6. Bounded benchmark plan

1. Freeze the r9 source, candidate, QC JSON, filmstrips, reference/mask
checksums and an architect-selected 3–5 second defective interval.
2. Run one 24GB 4090/3090/A6000-eligible Pod only, under the central $1.50
reservation.  Upload proxy/masks/references, not the whole project/library.
3. Generate one masked VACE 1.3B or retained local workflow candidate over the
defective frame range only.  Fix seed, prompt, resolution, steps and container
digest in the job manifest.
4. Retrieve, checksum and run the unchanged local QC and blind consecutive
filmstrip review against r9.  Compare character fidelity, flicker, texture,
motion, artifacts, composition, wall-clock GPU time and settled cost.
5. Accept only if keyframe-jump/flicker improves with no material regression in
foreground motion, silhouette/identity, architecture, composition or timing.
Quantitative QC gates are necessary but visual review remains mandatory.

Do not regenerate the 30-second sequence.  Reject and archive a non-improving
candidate; a successful localised repair must then be repeated before any
full-shot regeneration.

## 7. Open questions and recommended sequence

1. Recover exact Antigravity/Gemini model/version, request parameters, seed,
input hashes and license/retention terms if they exist outside the repository;
until then it is not reproducible.
2. Confirm actual RunPod account controls and the quoted GPU/storage/egress
rates at deployment time.  The stated cap rules may make secure-cloud work
impossible.
3. Establish the controller separately with a non-agent policy authority and
provider API adapter; do not create it as part of this assessment.
4. Build the frozen 3–5s benchmark bundle and execute one capped open-model
selective-repair comparison only after controller safeguards are independently
tested.
5. Keep r9 as baseline unless the candidate's measured QC and visual review
demonstrably improve it.
