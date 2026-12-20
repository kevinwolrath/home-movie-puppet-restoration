# Dark Crystal — 5-Second Cloud A40 Restoration Experiment Plan (`00:10–00:15`)

## 1. Verified Timeline & Restoration Scope (`REQ-01`–`REQ-04`)

Verified directly against `original-30s.mp4`, `smoke-06-funeral/reconstructed-30s.mp4`, and
`cloud-exp-06-autonomous-30s/funeral_reconstructed_30s_ebsynth_1920x808.mp4` (720 frames, 24/1 fps, 30.000 s, 48 kHz AAC):

| Segment | Frame Range (inclusive) | Time Range | Source / Action |
|---|---|---|---|
| Shot 01 (Deathbed lineup) | `f=0..178` | `00:00.00–00:07.42` | **Existing 1080p Master** (fade-out `f=136..178`). Preserve pixel-identically. |
| Shot 02 (Editorial black) | `f=179..259` | `00:07.46–00:10.79` | **Pure-black editorial silence**. Preserve pixel-identically. |
| **5s Cloud Experiment (`00:10–00:15`)** | `f=240..359` (120 frames) | `00:10.00–00:14.96` | `f=240..259` untouched editorial black; **`f=260..359` (100 active frames)** restored on NVIDIA A40 using right-hand anchor `f=360`. |
| **Transition Preview (`00:05–00:15`)** | `f=120..359` (240 frames) | `00:05.00–00:14.96` | 5 s untouched Master + fade-out + black seamlessly into 5 s A40 restored workprint (H.264 playable + FFV1 lossless verification). |
| Remaining Workprint (Phase 2 after approval) | `f=360..719` | `00:15.00–00:30.00` | Rest of Shot 03 (`f=360..505`) + Shot 04 (`f=506..719`). Deferred until 5s visual sign-off. |

## 2. Root-Cause Diagnosis of Existing Baselines

Measured empirically on `f=275..359` / `f=300..359` and verified by multimodal close-up inspection:

- **1982 Master Reference (`Shot 01 f=60..140` & approved `kf_360`):** `lab_L_mean = 38.09 / 41.35`, `gray_p50 = 24.0`, `hsv_S_mean = 127.2 (kf_360)`, `laplacian_var = 137.8 (Master) / 277.9 (kf_360)`. Crisp foam-latex texture, visible eye/beak detail, rich shadows without crushing faces.
- **Smoke 06 (`Wan2.2`):** Higher brightness/sharpness (`laplacian_var = 50.5`, `lab_L = 46.4`), **but** hallucinates skekZok into a pale grey-cyan CGI reptile (`fg_mean_edge_f1 = 0.638`, `fg_mean_flow_cosine = 0.469`, `temp_2nd_deriv = 17.03`, `6/14` calibration metrics).
- **CPU EbSynth (`640×269` PatchMatch):** Preserves authentic puppet identity & motion (`fg_mean_flow_cosine = 0.795`, `fg_mean_speed_corr = 0.936`), **but** 3× CPU downscaling destroyed 89% of keyframe sharpness (`laplacian_var = 32.1` vs `kf_360 = 277.9`) and its LAB harmonization + fire LUT crushed midtones (`gray_p50 = 14.0` vs Master `24.0`) and oversaturated dark areas into burnt orange (`hsv_S = 196.3` vs `kf_360 = 127.2`).

## 3. Selected NVIDIA A40 (48 GB VRAM) Restoration Pipeline

Executed by `src/puppet_restore/cloud_a40_worker.py` natively on CUDA inside the verified container:

1. **Stage 1 — CUDA `RAFT-Large` Bidirectional Neural Optical Flow (`torchvision.models.optical_flow.raft_large`, `Raft_Large_Weights.DEFAULT`):**
   - Computes 20-iteration forward + backward flow at `1024×432` and forward-backward consistency occlusion masks on GPU (replacing low-res CPU DIS flow).
2. **Stage 2 — Native Full-HD `1920×808` 4-Scale CUDA Guided PatchMatch:**
   - 9× more working pixels than CPU EbSynth (`1920×808` vs `640×269`), 4-scale pyramid (`0.125/0.25/0.5/1.0`), `7×7` patches, 6 iterations, RAFT-advected temporal priors.
   - Linear luminance harmonization of `kf_296` to master-matched `kf_336` + `kf_360` (`gray_p50 = 23–24`, `lab_L = 38.7–41.4`), completely removing the burnt-orange fire LUT crush.
3. **Stage 3 — CUDA 5-Frame RAFT Occlusion-Aware Temporal Detail Stabilization + Master-Matched 35mm Film Grain:**
   - Occlusion-gated neighbor warping (`F.grid_sample`), luminance-only frequency-separated micro-detail preservation, calibrated 1982 photochemical grain, and exact workprint fade-in envelope (`f=260..300`).
4. **Optional Escalation Arm (NOT run in Run 1):** If visual review of Run 1 shows micro-texture still needs neural diffusion enhancement, **`SeedVR2-3B` (BF16 on 48 GB A40, ~13.5 GB HuggingFace download, `container_disk_gb: 50`)** is the documented Stage 2 post-pass option. Avoided in Run 1 so we isolate full-HD CUDA RAFT + PatchMatch + Master-exposure correction with zero generative identity drift and zero 14 GB cold-download fragility.

## 4. Exact Cloud Workload Specification (`cloud-gpu-controller`)

| Field | Specification |
|---|---|
| Model identifiers & versions | `torchvision:raft_large:Raft_Large_Weights.DEFAULT` (~21 MB) + `cloud_a40_worker.py` (Full-HD `1920×808` CUDA 4-scale PatchMatch + RAFT temporal stabilization) |
| Container image (pinned digest) | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755` (already verified on live RunPod A40; zero `pip`/`apt` installs needed) |
| Input assets | `cloud_a40_worker.py` (~18 KB) + `work_bundle.tar` (**78.7 MB**, SHA-256 `6602a3bf...097f3`: 101 ECC-aligned `1920×808` workprint PNGs `f=260..360` + 3 approved `1920×808` keyframes `kf_296/336/360` + `bundle_meta.json`) |
| Model download size | **~21 MB** (`0.05 GB` declared in `model_cache.download_gb`) |
| Working storage | **25 GB ephemeral container disk**, **`temp_volume_gb: 0`**, **zero persistent storage** |
| Estimated VRAM usage | **~10–18 GB peak** (comfortably within 48 GB A40 VRAM) |
| Estimated timings | Provisioning + boot: ~1–2 min (proven ~13 s in smoke test); bundle upload + `raft_large` download: ~1 min; CUDA processing (100 frames @ 1920×808): ~3–6 min; output retrieval (~65–95 MB `restored_frames.tar` + `gpu_execution_report.json`): ~1 min |
| Expected vs worst-case cost | **Expected actual (6–9 min @ US\$0.59/hr): ~US\$0.06 – US\$0.09.** **Worst-case controller reservation (`estimate_job` @ US\$0.59/hr, 2,264 billable s + 20% margin): US\$0.447839** (**US\$0.568586** at US\$0.75/hr ceiling; strictly within **US\$1.00** budget cap) |
| Automatic termination & cleanup | Controller `DELETE /v2/pods/{id}` + read-back confirmation, `restarts: {policy: "NEVER", terminateOnExit: true}`, RunPod server-side `stopAt`, `max_create_attempts: 1`, local watchdog process (`watchdog.required: true`), and immediate live-mode disablement post-run |

## 5. Watchdog Exception Decision Required Before Live Launch

The previous `local_watchdog_exception` expired after the 2-hour smoke-test window and is **not** silently extended. Because this restoration job also uses **1 × NVIDIA A40, zero persistent storage (`temp_volume_gb: 0`), 0 retries, US\$1.00 budget ceiling, and `stopAt` + `terminateOnExit` + US\$15 prepaid / Auto-Pay-off cap**, launching without a separate cloud/LAN watchdog host requires an explicit, freshly time-bounded owner authorization of `local_watchdog_exception` (with the same accepted risk: laptop disconnect relies on RunPod's cloud-side backstops rather than an off-host watchdog, and `cloud-gpu-controller` `REQ-28` remains open).
