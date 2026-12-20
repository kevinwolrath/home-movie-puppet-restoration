# Cloud NVIDIA A40 5-Second Restoration Experiment — Execution Evidence

Date: `2026-12-20`
Scope: Emperor's funeral sequence `00:10–00:15` (`f=240..359`, active workprint `f=260..359` with right anchor `f=360`; Master Shot 01 `f=0..178` and editorial black `f=179..259` preserved pixel-identically).
Status: **Completed — awaiting owner visual review** (not claimed as final master quality).

## 1. Executed Cloud Job & Telemetry (`REQ-08`, `REQ-09`, `REQ-10`)
- **Controller job ID:** `jf7238a4717` (retained `local/live-benchmark/state/controller.db`, settled ledger `available_usd: US$0.888738` before submit, reservation `US$0.472565` inside `US$1.00` cap)
- **Provider pod ID:** `h2x64x92mfngjl` (`NVIDIA A40`, 48 GB VRAM, Secure Cloud, `US$0.59/hr`, zero persistent storage, 256 MB output transfer cap)
- **Container image:** `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755`
- **Model & pipeline:** `torchvision:raft_large:C_T_SKHT_V2:bundled+cuda_patchmatch_1920x808_4scale_7x7` (native `1920×808`, pure FP32 RAFT-Large, bundled offline weights, 4-scale CUDA PatchMatch, RAFT temporal stabilization + 35mm grain)
- **GPU execution proof (`gpu_execution_report.json`):**
  - `backend`: `cuda`, `device_name`: `NVIDIA A40`, `cuda_version`: `12.4`, `torch_version`: `2.5.1+cu124`
  - `peak_vram_allocated_mb`: `9440.3`, `peak_vram_reserved_mb`: `9798.0`
  - `runtime_seconds`: `297.822` (`load_bundle: 11.0s`, `raft_large_optical_flow: 18.9s`, `cuda_patchmatch_1920x808: 196.3s`, `raft_temporal_stabilize_grade: 0.4s`, `pack_outputs: 70.7s`)
  - `restored_frames.tar`: `157,276,160` bytes (`100` lossless `1920×808` PNGs, SHA-256 `5270a6f57bddf18f148439d94bfe9ef7a2edd857dd2b28e6b566208e8b51f583`)
- **Watchdog / safety:** Separate local watchdog (`127.0.0.1:8766`) + RunPod `stopAt` / `terminateOnExit` under explicit owner-approved `local_watchdog_exception`; **`REQ-28` remains open**.
- **Cleanup verified (`REQ-10`):**
  - `GET /v2/pods/h2x64x92mfngjl` → `404 Not Found` (`terminate_failures: 0`)
  - `GET /v2/pods` → `[]`, `GET /v2/queued-pods` → `[]`, `GET /v2/network-volumes` → `[]`
  - Local live mode disabled (`live_enabled: false`, `live_mode_enabled: false`), both daemons stopped, temporary agent token `dc-a40-5s-run3` revoked.
- **Actual RunPod cost:** Prepaid balance `US$14.888739` → `US$14.766155` (**`US$0.122584`** actual spend for this run; total prepaid spend across smoke test + two diagnosed `exit_code: 2` runs + successful run = `US$0.233845` out of `US$15.00`).

## 2. Frozen Acceptance & QC Results (`REQ-01`..`REQ-07`)
- **`REQ-01` & `REQ-02` (Master preservation & scope):** `master_pixel_identical: true`, `max_master_abs_diff: 0`, `outside_scope_modified: 0`, `modified_count_in_scope: 100` (verified on decoded 240-frame FFV1 lossless `transition_preview_lossless.mkv`).
- **`REQ-03`, `REQ-04`, `REQ-07` (Timing, audio, sync):** All 6 deliverables (`restored_workprint_5s.mp4`, `original_workprint_5s.mp4`, `smoke06_baseline_5s.mp4`, `ebsynth_baseline_5s.mp4`, `comparison_4panel_5s.mp4`, `transition_preview_master_to_restored.mp4`) verified `ok: true` (`24/1` fps, exact frame count, `48 kHz` AAC synced audio `start=0.0s`).
- **Photometric & sharpness comparison (`f=275..359`):**
  - Master Shot 01 reference: `lab_L=38.09`, `gray_p50=24.00`, `hsv_S=178.48`, `laplacian_var=137.8`
  - Original workprint: `lab_L=44.47`, `gray_p50=31.26`, `hsv_S=129.75`, `laplacian_var=2.9`
  - Smoke 06 (Wan2.2): `lab_L=43.35`, `gray_p50=19.36`, `hsv_S=136.55`, `laplacian_var=43.2`
  - CPU EbSynth (`640×269`): `lab_L=27.16`, `gray_p50=12.54`, `hsv_S=197.01`, `laplacian_var=28.2`
  - **New A40 CUDA (`1920×808`):** `lab_L=34.97`, `gray_p50=20.09`, `hsv_S=141.99`, `laplacian_var=65.7` (`2.33×` sharper than CPU EbSynth, `1.52×` sharper than Smoke 06, shadow midtone `+60%` closer to Master).
- **Motion & temporal QC (`REQ-05`, `REQ-06`):**
  - Primary puppet (`skekzok_and_bier`): `mean_flow_cosine=0.8614`, `temporal_speed_corr=0.9314`, `corr_x=0.9995`, `corr_y=0.9759`, `stationary_runs=[]`, `mean_edge_f1=0.8179`.
  - Global temporal stability: `mean_foldover_pct=0.0065%` (`82×` lower than CPU EbSynth `0.5313%`), `temp_2nd_deriv=4.954` (vs `8.239` EbSynth / `17.029` Smoke 06), `flow_warped_photometric_err=1.555` (vs `2.446` EbSynth / `6.108` Smoke 06), transition continuity `mean_d1=1.951`, `max_d1=6.733`.
  - **Known remaining defect (flagged candidly by frozen QC + visual inspection):** Frozen calibration scored `3 closer_to_good / 11 closer_to_rejected` (vs CPU EbSynth `9/5`), driven by under-animated motion in the dark low-contrast `rear_and_gourmand` ROI (`speed_ratio=0.267`, `stationary_max_run_frames=18`, `non_rigid_articulation_ratio=0.317`) and `stone_corridor_upper` (`speed_ratio=0.164`) where `w_temp=2.0` + final-level `rad=8` over-damped dark background/rear regions. Visual inspection of `f=312` also shows slight painterly softness midway between keyframes (`kf_296`/`kf_336`) and a ~4 px dark speck on the right flame edge at `f=359`.

## 3. Local Deliverable Paths (Ignored from Git)
- Four-panel comparison: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/deliverables/comparison_4panel_5s.mp4`
- Master-to-restored transition preview: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/deliverables/transition_preview_master_to_restored.mp4`
- Standalone native-res restored clip: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/deliverables/restored_workprint_5s.mp4`
- Lossless master-verification MKV: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/deliverables/transition_preview_lossless.mkv`
- Full QC & telemetry report: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/deliverables/experiment_quality_report.json`
