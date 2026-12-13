# Workflows

Versioned local ComfyUI workflow declarations (no remote execution or external uploads).

- `flux2_klein_4b_multi_ref_edit.json` — FLUX.2 Klein 4B multi-reference masked edit (Smoke 07/08).
- `wan22_fun_control_5b_temporal.json` — Wan2.2 Fun Control 5B temporal baseline (Smoke 06).
- `wan22_ti2v_5b_gguf_8gb.json` — Wan2.2 TI2V 5B GGUF 8 GB workflow.
- `seedvr2_3b_int8_temporal.json` — Native ComfyUI SeedVR2 temporal restoration (`SeedVR2Preprocess` -> `SeedVR2TemporalChunk` -> `SeedVR2Conditioning` -> `SeedVR2TemporalMerge` -> `SeedVR2PostProcessing`, Smoke 09 / Issue #15).
- `wan21_vace_ref_control.json` — Native ComfyUI Wan2.1 VACE reference + mask + non-human structural control workflow (`WanVaceToVideo` + `TrimVideoLatent`, Smoke 09 / Issue #15).

Do not add remote execution until explicitly approved; any future cloud worker must support budget limits, opt-in uploads and automatic shutdown.
