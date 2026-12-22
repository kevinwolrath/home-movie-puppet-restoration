# Next task — Issue #19: Owner Authorization & Execution of RunPod VACE Reconstruction Pilot

## Objective

Obtain owner authorization for the prepared **RunPod Short Representative Reconstruction Pilot** (`docs/infrastructure/issue19-runpod-pilot-plan.json`), then execute it via `cloud-gpu-controller` (Dark Crystal `live-benchmark` install — NEVER Batface), inspect visual outputs (Original vs Rejected Hybrid vs Wan2.1-VACE-14B vs Wan2.1-VACE-1.3B comparator), and obtain owner visual approval before extending to the full 523-frame scene (`REQ-08`).

## Ready-to-execute RunPod pilot configuration

- **JobSpec:** `projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_reconstruction/pilot_bundle/runpod_issue19_pilot_job.json`
- **Worker:** `src/puppet_restore/runpod_vace_pilot_worker.py`
- **Hardware:** `1× NVIDIA A40` (48 GB VRAM, Secure Cloud), `75 GB` ephemeral container disk, `0 GB` persistent storage, max hourly rate `US$0.75/hr` (verified rate `US$0.59/hr`).
- **Models (all Apache-2.0, ungated):** `Wan-AI/Wan2.1-VACE-14B-diffusers`, `Wan-AI/Wan2.1-VACE-1.3B-diffusers`, `depth-anything/Depth-Anything-V2-Small-hf`.
- **Excerpts:**
  1. `Excerpt A` (`f=5672..5748`, `77f` / `3.21s`): Shot 1 real swimming Jen + wake + `f=5723..5746` foreground artifact removal + swaying foreground plant.
  2. `Excerpt B` (`f=5768..5839`, `72f` / `3.00s`): Shot 2 Jen emerging (zero splice tape).
  3. `Excerpt C` (`f=5925..6045`, `121f` / `5.05s`): Shot 3 furry antennaed animal rearing, shaking, left profile with antennae, open-mouth vocalization.
- **Cost & safeguards:** Expected `~US$0.37` (~37 min), worst-case reservation `US$0.95`, proposed budget cap `US$1.25` (45-min runtime limit, zero retries, fresh narrowly scoped supervised local watchdog exception with `stopAt`/`terminateOnExit`, `REQ-28` open).

## Completion condition

1. Owner authorizes RunPod pilot spend (and optional A100 80 GB faster option if preferred).
2. Pilot executes on RunPod, pod terminates with zero residual resources, and `test_req04_req05_req06_pilot_reconstruction_correspondence_and_artifact_removal` passes.
3. Pilot comparison videos (Original vs Rejected Hybrid vs VACE-14B vs VACE-1.3B + overlays) are opened on owner's desktop for visual approval before running full 523-frame reconstruction.
