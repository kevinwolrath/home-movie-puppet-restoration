# Cloud NVIDIA A40 Complete 30-Second Restoration — Execution Evidence

Date: `2026-12-20`
Scope: Complete 30-second Emperor's funeral sequence (`00:00–00:30`, `720` frames at `24 fps`, `1920×808`):
- `f=0..178` (`00:00–00:07.42`): Existing Master Shot 01 preserved pixel-identically.
- `f=179..259` (`00:07.46–00:10.79`): Editorial black transition preserved pixel-identically.
- `f=260..719` (`00:10.83–00:30.00`, `460` frames): Consistent **v2 CUDA** restoration (`torchvision:raft_large:C_T_SKHT_V2:bundled+cuda_patchmatch_v2_1920x808_4scale_7x7_laplacian_fusion`) executed across 5 bounded zero-storage NVIDIA A40 chunks.
Status: **Completed — awaiting owner visual review** (not claimed as final approved master until owner creative sign-off).

## 1. Authorisations, Watchdog & Retained Ledger
- Implemented separate narrowly scoped `supervised_batch_watchdog_exception` (`cloud-gpu-controller` commit `b2cc7ec`) with frozen acceptance tests (`d1626cd`, `68 passed`): `US$3.00` aggregate cap, `US$1.00` per-job cap, `<= US$0.75/hr`, max `1` concurrent GPU, `0` persistent storage, `0` automatic retries, expiring time window restricted to the exact 4 prepared job names, preserving existing single-job exception and retained `local/live-benchmark/state/controller.db` untouched.
- **`REQ-28` remains open** (`independent_watchdog_confirmed: false`, `req_28_off_host_verified: false`).

## 2. Sequential A40 v2 Execution & Expenditure Ledger (`REQ-08`, `REQ-09`, `REQ-10`)

| Segment | Frames | Job ID | Pod ID | GPU Runtime | Peak VRAM | Tar Size | Pod Destroyed (`404`) | Actual Spend |
|---|---:|---|---|---:|---:|---:|---|---:|
| `s03_a` (5s v2) | `f=260..359` (100) | `j0c0097c39b` | `mjclpo129txwvi` | `248.8 s` | `9.57 GB` | `160.7 MB` | Confirmed (`404`) | `US$0.079654` |
| `s03_b1` | `f=360..455` (96) | `j1ae4b867b5` | `s7i238g0dz7qiv` | `302.2 s` | `10.67 GB` | `187.0 MB` | Confirmed (`404`) | `US$0.155183` |
| `s03_b2` | `f=456..505` (50) | `jb7e865c7ea` | `44xjuixu2fav0e` | `145.9 s` | `5.66 GB` | `102.7 MB` | Confirmed (`404`) | `US$0.094761` |
| `s04_a` | `f=506..612` (107) | `j1346ba516e` | `pckxpn13scr0n5` | `277.7 s` | `10.60 GB` | `193.4 MB` | Confirmed (`404`) | `US$0.143733` |
| `s04_b` | `f=613..719` (107) | `j8227c6c183` | `l9vm1r7xryl8nr` | `315.4 s` | `11.84 GB` | `197.1 MB` | Confirmed (`404`) | `US$0.190157` |

- **4-chunk batch spend (`00:15–00:30`):** **`US$0.583834`** (`US$14.651270` → `US$14.067436`).
- **All 5 v2 chunks combined (`00:10–00:30`):** **`US$0.663488`**.
- **Cumulative RunPod prepaid spend across entire project to date:** **`US$0.932564`** out of `US$15.00` (**`US$14.067436`** remaining).
- **Post-run cleanup verified:** `GET /v2/pods` → `[]`, `GET /v2/queued-pods` → `[]`, `GET /v2/network-volumes` → `[]`; live mode disabled (`live_enabled: false`, `live_mode_enabled: false`); policy restored to `US$1.00`; both daemons stopped; temporary agent token `dc-a40-batch-v2` revoked.

## 3. Frozen Acceptance & QC Verification (`REQ-01`..`REQ-07`)
- **`REQ-01` / `REQ-02` (Master preservation & scope):** `decoded_frames: 720`, `master_pixel_identical: true`, `max_master_abs_diff: 0`, `outside_scope_modified: 0`, `modified_count_in_scope: 460` (verified on decoded FFV1 lossless `restored_funeral_30s_lossless.mkv`).
- **`REQ-03` / `REQ-04` / `REQ-07` (Timing & audio):** Both `restored_funeral_30s_a40.mp4` (`1920×808`) and `comparison_4panel_30s_a40.mp4` (`1920×856`) verified `ok: true` (`24/1` fps, `30.0s`, `48 kHz` AAC, `start=0.0s`).
- **Shot 03 (`f=275..505`) QC & photometrics:**
  - `lab_L_mean: 37.31` (Master `39.01`), `gray_p50: 22.89` (Master `24.45`), `laplacian_var: 104.4` (`2.05×` CPU EbSynth `51.0`, `3.32×` Smoke 06 `31.4`).
  - `fg_mean_flow_cosine: 0.7125`, `fg_mean_edge_f1: 0.8124`, `mean_foldover_pct: 0.0315%`, `max_kf_jump_ratio: 1.3505`.
- **Shot 04 (`f=506..719`) QC & photometrics:**
  - `stationary_max_run_frames: 0`, `accel_excess_spike_count: 0`, `mean_foldover_pct: 0.0%`, `fg_mean_speed_corr: 0.9701`, `fg_mean_edge_f1: 0.8931`, `fg_mean_flow_cosine: 0.7746`, `temp_2nd_deriv: 1.8895`, `flow_warped_photometric_err: 1.062`, `max_kf_jump_ratio: 1.2966`, `laplacian_var: 93.5` (`2.07×` CPU EbSynth `45.2`, `3.15×` Smoke 06 `29.7`).
- **Chunk seam audit (`seams_overview_30s.png`):** `359→360 MAD=6.09`, `455→456 MAD=4.51`, `505→506` exact shot cut (`MAD=33.60`), `612→613 MAD=1.20` (invisible join). Candid visual note: `f=666` (midway across the 53-frame `kf_639↔kf_692` gap where hallucinated `kf_666` was omitted) shows mild softness on the foreground crimson robes compared to keyframe-adjacent frames, with zero tearing or hallucinations.

## 4. Local Deliverable Paths (Ignored from Git)
- Complete 30s native restored MP4: `projects/puppet-theatre/outputs/cloud-a40-20s-workprint/deliverables/restored_funeral_30s_a40.mp4`
- Complete 30s 4-panel comparison MP4: `projects/puppet-theatre/outputs/cloud-a40-20s-workprint/deliverables/comparison_4panel_30s_a40.mp4`
- Complete 30s lossless FFV1 master MKV: `projects/puppet-theatre/outputs/cloud-a40-20s-workprint/deliverables/restored_funeral_30s_lossless.mkv`
- 5s v1 vs v2 comparison MP4: `projects/puppet-theatre/outputs/cloud-a40-5s-experiment/v2/deliverables/comparison_v1_vs_v2_5s.mp4`
- Complete 30s QC report: `projects/puppet-theatre/outputs/cloud-a40-20s-workprint/deliverables/full_30s_quality_report.json`
