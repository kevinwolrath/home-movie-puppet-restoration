"""Smoke 06: 30-second multi-character funeral reconstruction pipeline (GitHub Issue #9).

Implements REQ-01 through REQ-07:
- Resolves Director's Cut as authoritative editorial source without substituting BGM Test Workprint.
- Reuses exact matching 1080p master shots where editorially identical (preserving DC fade curves).
- Preserves intentional editorial black transitions and untouched original Director's Cut audio.
- Reconstructs exclusive degraded shots via two-stage master-asset temporal reconstruction:
    1. Master-quality multi-reference keyframe reconstruction via FLUX.2 Klein 4B FP8
       (consuming actual mined Blu-ray character, costume, prop, and chamber assets).
    2. Temporal control-video video synthesis via Wan2.2-Fun-Control-5B
       (conditioned on BOTH the reconstructed keyframe and frame-by-frame structural motion
       extracted from the original degraded Director's Cut shot, chained across sub-segments).
- Checkpoints per shot and per sub-segment with fault isolation (`continue_on_shot_error`).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from puppet_restore.media import (
    compute_sha256,
    extract_bounded_cfr_clip,
    get_tool_version,
    probe_media,
    probe_to_dict,
    validate_output_path_not_source,
    verify_exact_cfr_output,
    verify_source_hashes,
)
from puppet_restore.reconstruct import (
    ComfyUILocalClient,
    _query_gpu_vram_mb,
    _round_to_multiple,
    _round_to_wan_length,
)
from puppet_restore.restore import (
    _audio_correlation,
    _checkpoint_valid,
    _extract_lossless_wav,
    _open_ffmpeg_writer,
    _write_checkpoint,
)
from puppet_restore.scene_rebuild import (
    Stage1Config,
    _add_subtle_35mm_grain,
    _crop_active_cinema_region,
    _match_lab_palette,
    _run_flux2_comfy_pass,
    _save_labeled_comparison,
)


@dataclass
class FuneralShotPlan:
    shot_id: str
    start_frame: int
    end_frame: int  # inclusive
    method: str  # "exact_master_reuse" | "editorial_black_preserved" | "multi_ref_temporal_reconstruction"
    description: str
    reference_asset_ids: list[str] = field(default_factory=list)
    master_start_seconds: float | None = None
    prompt: str = ""
    keyframe_offset_in_shot: int = 0
    preserve_fade_in_frames: int = 0
    preserve_fade_out_frames: int = 0
    master_comparison_asset_id: str | None = None

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass
class Smoke06Config:
    directors_cut_path: Path
    master_path: Path
    reference_manifest_path: Path
    output_dir: Path
    start_seconds: float
    duration_seconds: float = 30.0
    target_fps: int = 24
    output_width: int = 1920
    output_height: int = 808
    audio_sample_rate: int = 48000
    flux_gen_width: int = 1536
    flux_gen_height: int = 640
    flux_steps: int = 28
    wan_gen_width: int = 896
    wan_gen_height: int = 512
    wan_steps: int = 20
    wan_cfg: float = 5.0
    max_segment_frames: int = 81
    flux_unet: str = "flux-2-klein-base-4b-fp8.safetensors"
    flux_clip: str = "qwen_3_4b_fp8_mixed.safetensors"
    flux_vae: str = "full_encoder_small_decoder.safetensors"
    wan_control_unet: str = "wan2.2_fun_control_5B_bf16.safetensors"
    wan_clip: str = "umt5-xxl-encoder-Q5_K_M.gguf"
    wan_vae: str = "wan2.2_vae.safetensors"
    comfyui_dir: Path | None = None
    comfyui_url: str = "http://127.0.0.1:8188"
    shots: list[FuneralShotPlan] = field(default_factory=list)
    base_seed: int = 20260601
    continue_on_shot_error: bool = True
    baseline_outputs_to_verify: dict[str, dict[str, Any]] | None = None
    crf: int = 16


TemporalRunnerFn = Callable[
    [FuneralShotPlan, Path, list[Path], Path, Path, int, int],
    dict[str, Any],
]


def _cfg_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def build_smoke06_source_resolution(
    *,
    project_id: str,
    directors_cut_path: Path,
    master_path: Path,
    start_seconds: float,
    duration_seconds: float = 30.0,
    nominal_label: str = "00:11:53-00:12:23",
    target_fps: int = 24,
    bgm_workprint_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Resolve Director's Cut editorial interval and record source hashes (REQ-01)."""
    dc_probe = probe_media(directors_cut_path)
    ms_probe = probe_media(master_path)
    dc_fps = 24.0
    if dc_probe.video is not None:
        num, den = dc_probe.video.avg_frame_rate.split("/")
        dc_fps = float(num) / max(1.0, float(den))

    start_frame_idx = round(start_seconds * dc_fps)
    end_seconds = round(start_seconds + duration_seconds, 6)
    end_frame_idx = round(end_seconds * dc_fps)

    sources: dict[str, dict[str, Any]] = {
        "directors_cut": {
            "path": str(directors_cut_path.resolve()),
            "role": "authoritative_editorial_source",
            "size_bytes": dc_probe.size_bytes,
            "sha256": compute_sha256(directors_cut_path),
            "probe": probe_to_dict(dc_probe),
        },
        "good_quality_master": {
            "path": str(master_path.resolve()),
            "role": "authoritative_visual_source",
            "size_bytes": ms_probe.size_bytes,
            "sha256": compute_sha256(master_path),
            "probe": probe_to_dict(ms_probe),
        },
    }
    if bgm_workprint_path is not None and bgm_workprint_path.exists():
        sources["archive_bgm_workprint"] = {
            "path": str(bgm_workprint_path.resolve()),
            "role": "supplementary_only_not_substituted",
            "sha256": compute_sha256(bgm_workprint_path),
        }

    payload = {
        "schema_version": "1.0",
        "resolved_at_utc": datetime.now(UTC).isoformat(),
        "project_id": project_id,
        "authoritative_editorial_source": "directors_cut",
        "bgm_workprint_substituted": False,
        "nominal_interval_label": nominal_label,
        "interval": {
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "duration_seconds": duration_seconds,
            "target_fps": target_fps,
            "expected_frames": round(duration_seconds * target_fps),
            "source_start_frame_index": start_frame_idx,
            "source_end_frame_index": end_frame_idx,
        },
        "sources": sources,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_wan22_fun_control_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    ref_image_name: str,
    control_video_path: str,
    positive_prompt: str,
    negative_prompt: str,
    width: int = 896,
    height: int = 512,
    length_frames: int = 81,
    steps: int = 20,
    cfg: float = 5.0,
    seed: int = 20260601,
    filename_prefix: str = "smoke06_ctrl",
    control_video_frames_prefix: str = "",
    canny_low: float = 0.08,
    canny_high: float = 0.28,
) -> dict[str, Any]:
    """Build ComfyUI API workflow for Wan2.2-Fun-Control-5B conditioned on ref_image + control_video."""
    _ = control_video_frames_prefix
    w = _round_to_multiple(width, 16)
    h = _round_to_multiple(height, 16)
    length = _round_to_wan_length(length_frames)

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "fp8_e4m3fn"},
        },
        "2": {
            "class_type": "ModelSamplingSD3",
            "inputs": {"model": ["1", 0], "shift": 8.0},
        },
        "3": {
            "class_type": "CLIPLoaderGGUF",
            "inputs": {"clip_name": clip_name, "type": "wan"},
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "5": {
            "class_type": "LoadImage",
            "inputs": {"image": ref_image_name},
        },
        "6": {
            "class_type": "LoadVideo",
            "inputs": {"file": control_video_path},
        },
        "7": {
            "class_type": "GetVideoComponents",
            "inputs": {"video": ["6", 0]},
        },
        "8": {
            "class_type": "Canny",
            "inputs": {
                "image": ["7", 0],
                "low_threshold": float(canny_low),
                "high_threshold": float(canny_high),
            },
        },
        "9": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["3", 0], "text": positive_prompt},
        },
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["3", 0], "text": negative_prompt},
        },
        "11": {
            "class_type": "Wan22FunControlToVideo",
            "inputs": {
                "positive": ["9", 0],
                "negative": ["10", 0],
                "vae": ["4", 0],
                "width": w,
                "height": h,
                "length": length,
                "batch_size": 1,
                "ref_image": ["5", 0],
                "control_video": ["8", 0],
            },
        },
        "12": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["11", 0],
                "negative": ["11", 1],
                "latent_image": ["11", 2],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "13": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["12", 0],
                "vae": ["4", 0],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        },
        "14": {
            "class_type": "SaveImage",
            "inputs": {"images": ["13", 0], "filename_prefix": filename_prefix},
        },
    }


def _extract_shot_slice_from_video(
    src_video: Path,
    out_video: Path,
    *,
    start_frame: int,
    num_frames: int,
    fps: int,
    crop_active: bool = True,
    target_w: int = 1920,
    target_h: int = 808,
) -> list[float]:
    """Slice exact [start_frame, start_frame+num_frames) from Stage 0 clip and return per-frame lumas."""
    cap = cv2.VideoCapture(str(src_video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    writer = _open_ffmpeg_writer(out_video, width=target_w, height=target_h, fps=fps, crf=14, preset="fast")
    assert writer.stdin is not None
    lumas: list[float] = []
    # Probe crop box on a bright frame inside the slice so dark fade-in frames use the same crop!
    crop_box: tuple[int, int, int, int] | None = None
    buf: list[np.ndarray] = []
    for _ in range(num_frames):
        ok, f = cap.read()
        if not ok:
            break
        buf.append(f)
    cap.release()

    if crop_active and buf:
        brightest = max(buf, key=lambda im: float(im.mean()))
        if float(brightest.mean()) > 10.0:
            bh, bw, _ = brightest.shape
            gray = cv2.cvtColor(brightest, cv2.COLOR_BGR2GRAY)
            ar = np.where(gray.mean(axis=1) > 10.0)[0]
            ac = np.where(gray.mean(axis=0) > 10.0)[0]
            y0 = int(ar[0]) if len(ar) > bh // 4 else 0
            y1 = int(ar[-1]) + 1 if len(ar) > bh // 4 else bh
            x0 = int(ac[0]) if len(ac) > bw // 4 else 0
            x1 = int(ac[-1]) + 1 if len(ac) > bw // 4 else bw
            ix = max(0, round(0.02 * (x1 - x0)))
            iy = max(0, round(0.015 * (y1 - y0)))
            crop_box = (x0 + ix, y0 + iy, x1 - ix, y1 - iy)

    for f in buf:
        lumas.append(float(f.mean()))
        sub = f[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]] if crop_box else f
        resized = cv2.resize(sub, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        writer.stdin.write(resized.tobytes())
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError(f"Failed slicing shot video {out_video}")
    return lumas


def _apply_fade_envelope(
    video_in: Path,
    video_out: Path,
    *,
    ref_lumas: list[float],
    fps: int,
    fade_in_frames: int = 0,
    fade_out_frames: int = 0,
) -> None:
    """Match original Director's Cut fade-in/fade-out luminance ramp cleanly onto reconstructed/master shot."""
    if fade_in_frames <= 0 and fade_out_frames <= 0:
        if video_in.resolve() != video_out.resolve():
            video_out.write_bytes(video_in.read_bytes())
        return

    cap = cv2.VideoCapture(str(video_in))
    frames: list[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames in {video_in}")

    h, w, _ = frames[0].shape
    n = len(frames)
    stable_in_luma = max(15.0, float(np.median(ref_lumas[min(n - 1, fade_in_frames) : min(n, fade_in_frames + 15)]))) if fade_in_frames > 0 else 25.0
    stable_out_luma = max(15.0, float(np.median(ref_lumas[max(0, n - fade_out_frames - 15) : max(1, n - fade_out_frames)]))) if fade_out_frames > 0 else 25.0

    writer = _open_ffmpeg_writer(video_out, width=w, height=h, fps=fps, crf=15, preset="medium")
    assert writer.stdin is not None
    for i, f in enumerate(frames):
        gain = 1.0
        if fade_in_frames > 0 and i < fade_in_frames and i < len(ref_lumas):
            gain = float(np.clip(ref_lumas[i] / stable_in_luma, 0.0, 1.0))
        if fade_out_frames > 0 and i >= n - fade_out_frames and i < len(ref_lumas):
            gain = min(gain, float(np.clip(ref_lumas[i] / stable_out_luma, 0.0, 1.0)))
        out_f = np.clip(f.astype(np.float32) * gain, 0, 255).astype(np.uint8) if gain < 0.995 else f
        writer.stdin.write(out_f.tobytes())
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError(f"Fade envelope apply failed on {video_out}")


def _run_exact_master_reuse_shot(
    *,
    shot: FuneralShotPlan,
    master_path: Path,
    dc_shot_lumas: list[float],
    out_mp4: Path,
    fps: int,
    out_w: int,
    out_h: int,
) -> dict[str, Any]:
    """Extract exact matching 1080p master shot and apply Director's Cut fade envelope (REQ-05)."""
    t0 = time.perf_counter()
    if shot.master_start_seconds is None:
        raise ValueError(f"exact_master_reuse shot {shot.shot_id} missing master_start_seconds")
    raw_ms = out_mp4.with_suffix(".raw_master.mp4")
    dur = shot.num_frames / float(fps)
    pre_seek = max(0.0, shot.master_start_seconds - 2.0) if shot.master_start_seconds >= 3.0 else 0.0
    fine_seek = shot.master_start_seconds - pre_seek
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if pre_seek > 0.0:
        cmd.extend(["-ss", f"{pre_seek:.6f}"])
    cmd.extend(["-i", str(master_path)])
    if fine_seek > 0.0:
        cmd.extend(["-ss", f"{fine_seek:.6f}"])
    cmd.extend(
        [
            "-t",
            f"{dur:.6f}",
            "-vf",
            f"fps={fps},scale={out_w}:{out_h}:flags=lanczos",
            "-frames:v",
            str(shot.num_frames),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "cfr",
            "-r",
            str(fps),
            str(raw_ms),
        ]
    )
    subprocess.run(cmd, check=True)
    _apply_fade_envelope(
        raw_ms,
        out_mp4,
        ref_lumas=dc_shot_lumas,
        fps=fps,
        fade_in_frames=shot.preserve_fade_in_frames,
        fade_out_frames=shot.preserve_fade_out_frames,
    )
    raw_ms.unlink(missing_ok=True)
    return {
        "backend": "exact_master_reuse_ffmpeg",
        "master_start_seconds": shot.master_start_seconds,
        "frames_reused": shot.num_frames,
        "fade_out_frames_matched": shot.preserve_fade_out_frames,
        "peak_vram_mb": 0.0,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "command": cmd,
    }


def _run_editorial_black_shot(
    *,
    shot: FuneralShotPlan,
    out_mp4: Path,
    fps: int,
    out_w: int,
    out_h: int,
) -> dict[str, Any]:
    """Preserve intentional editorial black transition verbatim."""
    t0 = time.perf_counter()
    writer = _open_ffmpeg_writer(out_mp4, width=out_w, height=out_h, fps=fps, crf=18, preset="fast")
    assert writer.stdin is not None
    black = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    raw = black.tobytes()
    for _ in range(shot.num_frames):
        writer.stdin.write(raw)
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError(f"Failed generating editorial black shot {shot.shot_id}")
    return {
        "backend": "editorial_black_preserved",
        "frames_preserved": shot.num_frames,
        "peak_vram_mb": 0.0,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def _run_live_wan22_fun_control_segment(
    *,
    client: ComfyUILocalClient,
    seg_id: str,
    ref_image_path: Path,
    control_mp4_path: Path,
    num_frames: int,
    prompt: str,
    cfg: Smoke06Config,
    seed: int,
    out_mp4: Path,
    workflow_save_path: Path,
    timeout_seconds: float = 1800.0,
) -> dict[str, Any]:
    """Run one Wan2.2-Fun-Control-5B segment in ComfyUI conditioned on ref_image + control_video."""
    t0 = time.perf_counter()
    input_dir = client.comfyui_dir / "input"
    output_dir = client.comfyui_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Fit 2.38:1 ref image cleanly onto 16:9 canvas with dark padding OR center-fit -> crop back after decode
    # so 100% of frame geometry aligns 1:1 with control_video!
    wan_w = _round_to_multiple(cfg.wan_gen_width, 16)
    wan_h = _round_to_multiple(cfg.wan_gen_height, 16)
    active_h = min(wan_h, _round_to_multiple(round(wan_w * cfg.output_height / float(cfg.output_width)), 2))
    pad_top = (wan_h - active_h) // 2

    ref_im = cv2.imread(str(ref_image_path))
    if ref_im is None:
        raise FileNotFoundError(f"Missing ref image: {ref_image_path}")
    ref_canvas = np.zeros((wan_h, wan_w, 3), dtype=np.uint8)
    ref_canvas[pad_top : pad_top + active_h, :, :] = cv2.resize(
        ref_im, (wan_w, active_h), interpolation=cv2.INTER_LANCZOS4
    )
    staged_ref_name = f"s06_{seg_id}_ref.png"
    cv2.imwrite(str(input_dir / staged_ref_name), ref_canvas)

    # Stage matching control video on identical letterboxed 896x512 canvas with light bilateral denoise
    # so Canny picks up clean puppet/bier/torch edges instead of VHS static!
    staged_ctrl_name = f"s06_{seg_id}_ctrl.mp4"
    staged_ctrl_path = input_dir / staged_ctrl_name
    cap_c = cv2.VideoCapture(str(control_mp4_path))
    ctrl_frames: list[np.ndarray] = []
    while True:
        ok, f = cap_c.read()
        if not ok:
            break
        ctrl_frames.append(f)
    cap_c.release()
    wan_len = _round_to_wan_length(num_frames)

    w_ctrl = _open_ffmpeg_writer(staged_ctrl_path, width=wan_w, height=wan_h, fps=cfg.target_fps, crf=16, preset="fast")
    assert w_ctrl.stdin is not None
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    for idx in range(wan_len):
        src_f = ctrl_frames[min(idx, len(ctrl_frames) - 1)]
        # Mild adaptive brightness lift + CLAHE ONLY for the Canny structural control signal
        # so dark VHS/fade-in silhouettes still yield clean puppet/bier/torch edges.
        mean_luma = float(src_f.mean())
        if 2.0 < mean_luma < 36.0:
            gain = min(3.5, 40.0 / max(mean_luma, 1.0))
            src_f = np.clip(src_f.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
        lab = cv2.cvtColor(src_f, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enh = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        smooth = cv2.bilateralFilter(enh, 7, 50, 50)
        canvas = np.zeros((wan_h, wan_w, 3), dtype=np.uint8)
        canvas[pad_top : pad_top + active_h, :, :] = cv2.resize(
            smooth, (wan_w, active_h), interpolation=cv2.INTER_AREA
        )
        w_ctrl.stdin.write(canvas.tobytes())
    w_ctrl.stdin.close()
    if w_ctrl.wait() != 0:
        raise RuntimeError(f"Failed staging control video for {seg_id}")

    neg = (
        "modern cgi, smooth 3d animation, generic monster, morphing faces, missing characters, "
        "flicker, overexposed flash, neon colors, text, watermark, blurry, static frozen frame"
    )
    wf = build_wan22_fun_control_workflow(
        unet_name=cfg.wan_control_unet,
        clip_name=cfg.wan_clip,
        vae_name=cfg.wan_vae,
        ref_image_name=staged_ref_name,
        control_video_path=staged_ctrl_name,
        positive_prompt=prompt,
        negative_prompt=neg,
        width=wan_w,
        height=wan_h,
        length_frames=wan_len,
        steps=cfg.wan_steps,
        cfg=cfg.wan_cfg,
        seed=seed,
        filename_prefix=f"s06_{seg_id}_{seed}",
    )
    workflow_save_path.parent.mkdir(parents=True, exist_ok=True)
    workflow_save_path.write_text(json.dumps(wf, indent=2), encoding="utf-8")

    resp = requests.post(f"{client.base_url}/prompt", json={"prompt": wf}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected Wan2.2 Fun Control ({resp.status_code}): {resp.text}")
    prompt_id = resp.json()["prompt_id"]

    peak_vram = _query_gpu_vram_mb()
    deadline = time.perf_counter() + timeout_seconds
    entry: dict[str, Any] | None = None
    while time.perf_counter() < deadline:
        peak_vram = max(peak_vram, _query_gpu_vram_mb())
        hr = requests.get(f"{client.base_url}/history/{prompt_id}", timeout=15)
        if hr.status_code == 200:
            hj = hr.json()
            if prompt_id in hj:
                entry = hj[prompt_id]
                st = entry.get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI Wan2.2 Fun Control error ({seg_id}): {st}")
                if st.get("completed", False) or entry.get("outputs"):
                    break
        time.sleep(2.0)

    if entry is None:
        raise TimeoutError(f"ComfyUI Wan2.2 Fun Control timed out on {seg_id}")

    imgs_meta = entry.get("outputs", {}).get("14", {}).get("images", [])
    if not imgs_meta:
        raise RuntimeError(f"ComfyUI produced no frames for {seg_id}: {entry.get('outputs')}")
    frame_paths = [
        (output_dir / it.get("subfolder", "") / it["filename"]) if it.get("subfolder") else (output_dir / it["filename"])
        for it in imgs_meta
    ]

    # Crop active 2.38:1 cinema region back out, scale cleanly to 1920x808, and add subtle 35mm grain!
    writer = _open_ffmpeg_writer(
        out_mp4, width=cfg.output_width, height=cfg.output_height, fps=cfg.target_fps, crf=cfg.crf, preset="medium"
    )
    assert writer.stdin is not None
    for i in range(num_frames):
        im = cv2.imread(str(frame_paths[min(i, len(frame_paths) - 1)]))
        if im is None:
            raise RuntimeError(f"Missing decoded frame {frame_paths[min(i, len(frame_paths) - 1)]}")
        active = im[pad_top : pad_top + active_h, :, :]
        upscaled = cv2.resize(active, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4)
        grained = _add_subtle_35mm_grain(upscaled, sigma=2.0, seed=seed + i)
        writer.stdin.write(grained.tobytes())
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError(f"FFmpeg encode failed on {seg_id}")

    client.free_vram()
    return {
        "backend": "comfyui_wan22_fun_control_5b_fp8",
        "prompt_id": prompt_id,
        "frames_generated_raw": len(frame_paths),
        "frames_encoded": num_frames,
        "peak_vram_mb": round(peak_vram, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "workflow_path": str(workflow_save_path.resolve()),
    }


def _run_live_multi_ref_temporal_shot(
    *,
    shot: FuneralShotPlan,
    dc_shot_mp4: Path,
    dc_shot_lumas: list[float],
    ref_paths: list[Path],
    out_mp4: Path,
    out_keyframe_png: Path,
    shot_dir: Path,
    cfg: Smoke06Config,
    seed: int,
) -> dict[str, Any]:
    """Two-stage live shot reconstruction: FLUX.2 Klein master keyframe -> chained Wan2.2 Fun Control 5B."""
    if cfg.comfyui_dir is None:
        raise ValueError("comfyui_dir required for live Smoke 06 reconstruction")
    t0 = time.perf_counter()
    segs_dir = shot_dir / "segments"
    segs_dir.mkdir(parents=True, exist_ok=True)

    # Extract anchor frame from degraded DC shot for FLUX.2 master-quality keyframe reconstruction.
    cap = cv2.VideoCapture(str(dc_shot_mp4))
    kf_idx = min(max(0, shot.keyframe_offset_in_shot), max(0, shot.num_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, kf_idx)
    ok, kf_raw = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed reading keyframe {kf_idx} from {dc_shot_mp4}")

    master_palette_im = cv2.imread(str(ref_paths[0]))
    kf_neutral = _match_lab_palette(kf_raw, master_palette_im, strength=0.45) if master_palette_im is not None else kf_raw
    kf_anchor_png = shot_dir / "target_keyframe_anchor.png"
    cv2.imwrite(str(kf_anchor_png), kf_neutral)

    client = ComfyUILocalClient(comfyui_dir=cfg.comfyui_dir, base_url=cfg.comfyui_url, lowvram=True)
    peak_vram = 0.0
    consumed_inputs: list[dict[str, str]] = []
    seg_reports: list[dict[str, Any]] = []

    try:
        client.ensure_running(cfg.output_dir / "comfyui_smoke06.log")

        # 1. Checkpointed FLUX.2 Klein 4B multi-reference master-quality keyframe reconstruction.
        kf_ckpt = shot_dir / "keyframe_flux2_checkpoint.json"
        flux_refs = [kf_anchor_png, *ref_paths[:3]]
        kf_key = _cfg_hash(
            {
                "shot_id": shot.shot_id,
                "refs": [compute_sha256(p)[:16] for p in flux_refs],
                "prompt": shot.prompt,
                "seed": seed,
            }
        )
        existing_kf = _checkpoint_valid(kf_ckpt, out_keyframe_png, kf_key)
        if existing_kf is not None:
            kf_meta = {**existing_kf, "resumed_from_checkpoint": True}
        else:
            s1_cfg = Stage1Config(
                target_frame_path=kf_anchor_png,
                reference_manifest_path=cfg.reference_manifest_path,
                master_comparison_frame_path=ref_paths[0],
                output_dir=shot_dir,
                output_width=cfg.output_width,
                output_height=cfg.output_height,
                gen_width=cfg.flux_gen_width,
                gen_height=cfg.flux_gen_height,
                unet_name=cfg.flux_unet,
                clip_name=cfg.flux_clip,
                vae_name=cfg.flux_vae,
                comfyui_dir=cfg.comfyui_dir,
            )
            flux_prompt = (
                f"Reconstruct image 1 at razor-sharp 1982 35mm Blu-ray cinema quality matching the exact "
                f"practical sculpted puppets, ornate costumes, props, and dark gothic stone chamber lighting "
                f"of images 2, 3, and 4. {shot.prompt}. Preserve the exact composition, character count, "
                f"positions, and occlusion of image 1. Completely remove VHS blur, colour cast, and haze. "
                f"Strictly authentic 1980s physical practical puppetry on 35mm Eastman film."
            )
            kf_exec = _run_flux2_comfy_pass(
                client=client,
                mode=f"{shot.shot_id}_keyframe",
                ref_paths=flux_refs,
                positive_prompt=flux_prompt,
                out_png=out_keyframe_png,
                workflow_save_path=shot_dir / "keyframe_flux2_workflow.json",
                cfg=s1_cfg,
                steps=cfg.flux_steps,
                seed=seed,
            )
            kf_meta = {"status": "completed", "cache_key": kf_key, **kf_exec, "resumed_from_checkpoint": False}
            _write_checkpoint(kf_ckpt, kf_meta)

        peak_vram = max(peak_vram, float(kf_meta.get("peak_vram_mb", 0.0)))
        consumed_inputs.extend(kf_meta.get("consumed_inputs", []))

        # 2. Split shot into temporally chained Wan2.2-Fun-Control-5B sub-segments (<= max_segment_frames).
        n_segs = max(1, math.ceil(shot.num_frames / float(cfg.max_segment_frames)))
        base_len = shot.num_frames // n_segs
        rem = shot.num_frames % n_segs

        cursor = 0
        seg_mp4s: list[Path] = []
        current_ref_png = out_keyframe_png

        for s_idx in range(n_segs):
            seg_len = base_len + (1 if s_idx < rem else 0)
            seg_id = f"{shot.shot_id}_seg{s_idx:02d}"
            seg_folder = segs_dir / f"seg_{s_idx:02d}"
            seg_folder.mkdir(parents=True, exist_ok=True)
            seg_ctrl_mp4 = seg_folder / "control_slice.mp4"
            seg_out_mp4 = seg_folder / "reconstructed_seg.mp4"
            seg_ckpt = seg_folder / "checkpoint.json"

            _extract_shot_slice_from_video(
                dc_shot_mp4,
                seg_ctrl_mp4,
                start_frame=cursor,
                num_frames=seg_len,
                fps=cfg.target_fps,
                crop_active=False,
                target_w=cfg.output_width,
                target_h=cfg.output_height,
            )

            seg_key = _cfg_hash(
                {
                    "seg_id": seg_id,
                    "len": seg_len,
                    "ref_sha": compute_sha256(current_ref_png)[:16],
                    "ctrl_sha": compute_sha256(seg_ctrl_mp4)[:16],
                    "seed": seed + s_idx * 53,
                    "steps": cfg.wan_steps,
                }
            )
            existing_seg = _checkpoint_valid(seg_ckpt, seg_out_mp4, seg_key)
            if existing_seg is not None:
                seg_reports.append({**existing_seg, "resumed_from_checkpoint": True})
            else:
                seg_exec = _run_live_wan22_fun_control_segment(
                    client=client,
                    seg_id=seg_id,
                    ref_image_path=current_ref_png,
                    control_mp4_path=seg_ctrl_mp4,
                    num_frames=seg_len,
                    prompt=shot.prompt,
                    cfg=cfg,
                    seed=seed + s_idx * 53,
                    out_mp4=seg_out_mp4,
                    workflow_save_path=seg_folder / "wan22_fun_control_workflow.json",
                )
                seg_payload = {"status": "completed", "cache_key": seg_key, "seg_id": seg_id, **seg_exec}
                _write_checkpoint(seg_ckpt, seg_payload)
                seg_reports.append({**seg_payload, "resumed_from_checkpoint": False})

            peak_vram = max(peak_vram, float(seg_reports[-1].get("peak_vram_mb", 0.0)))
            seg_mp4s.append(seg_out_mp4)

            # Chain last generated frame as visual reference for the next sub-segment!
            cap_last = cv2.VideoCapture(str(seg_out_mp4))
            tot_l = int(cap_last.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
            cap_last.set(cv2.CAP_PROP_POS_FRAMES, max(0, tot_l - 1))
            ok_l, last_f = cap_last.read()
            cap_last.release()
            if ok_l:
                next_ref = seg_folder / "last_frame_chain.png"
                cv2.imwrite(str(next_ref), last_f)
                current_ref_png = next_ref
            cursor += seg_len
    finally:
        client.close()

    # Concatenate sub-segments cleanly and apply any original DC fade-in/fade-out curve!
    raw_concat = shot_dir / "shot_concat_raw.mp4"
    concat_txt = shot_dir / "concat_segs.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in seg_mp4s) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(raw_concat)],
        check=True,
    )
    _apply_fade_envelope(
        raw_concat,
        out_mp4,
        ref_lumas=dc_shot_lumas,
        fps=cfg.target_fps,
        fade_in_frames=shot.preserve_fade_in_frames,
        fade_out_frames=shot.preserve_fade_out_frames,
    )
    raw_concat.unlink(missing_ok=True)

    return {
        "backend": "flux2_klein_4b_plus_wan22_fun_control_5b",
        "keyframe_path": str(out_keyframe_png.resolve()),
        "keyframe_meta": kf_meta,
        "segments": seg_reports,
        "consumed_inputs": consumed_inputs,
        "peak_vram_mb": round(peak_vram, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def _build_side_by_side_30s(
    *,
    orig_mp4: Path,
    recon_mp4: Path,
    out_mp4: Path,
    fps: int,
    duration_seconds: float,
    panel_w: int = 960,
    panel_h: int = 404,
) -> Path:
    tmp_vid = out_mp4.with_suffix(".video_only.mp4")
    cap_o = cv2.VideoCapture(str(orig_mp4))
    cap_r = cv2.VideoCapture(str(recon_mp4))
    writer = _open_ffmpeg_writer(tmp_vid, width=panel_w * 2, height=panel_h, fps=fps, crf=17, preset="fast")
    assert writer.stdin is not None
    expected = round(duration_seconds * fps)
    for _ in range(expected):
        ok1, fo = cap_o.read()
        ok2, fr = cap_r.read()
        if not ok1 or not ok2:
            break
        lo = cv2.resize(_crop_active_cinema_region(fo) if float(fo.mean()) > 10.0 else fo, (panel_w, panel_h))
        lr = cv2.resize(fr, (panel_w, panel_h))
        cv2.rectangle(lo, (8, 8), (410, 42), (0, 0, 0), -1)
        cv2.putText(lo, "ORIGINAL: DIRECTOR'S CUT (30s)", (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.rectangle(lr, (8, 8), (430, 42), (0, 0, 0), -1)
        cv2.putText(lr, "RECONSTRUCTED: SMOKE 06 (30s)", (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (130, 255, 160), 2, cv2.LINE_AA)
        writer.stdin.write(np.hstack([lo, lr]).tobytes())
    cap_o.release()
    cap_r.release()
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError("Side-by-side 30s encode failed")

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(tmp_vid),
            "-i",
            str(recon_mp4),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)
    return out_mp4


def run_smoke06_pipeline(
    cfg: Smoke06Config,
    *,
    temporal_runner: TemporalRunnerFn | None = None,
) -> dict[str, Any]:
    """Execute full 30-second Smoke 06 reconstruction with per-shot checkpoints and fault isolation."""
    t_total = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    shots_root = cfg.output_dir / "shots"
    cmp_dir = cfg.output_dir / "comparisons"
    shots_root.mkdir(parents=True, exist_ok=True)
    cmp_dir.mkdir(parents=True, exist_ok=True)

    original_30s = cfg.output_dir / "original-30s.mp4"
    original_audio_wav = cfg.output_dir / "original-30s-audio.wav"
    reconstructed_30s = cfg.output_dir / "reconstructed-30s.mp4"
    side_by_side_30s = cfg.output_dir / "side-by-side-30s.mp4"
    shot_manifest_path = cfg.output_dir / "shot-manifest.json"
    exec_report_path = cfg.output_dir / "execution-report.md"

    for p in (original_30s, reconstructed_30s, side_by_side_30s):
        validate_output_path_not_source(p, [cfg.directors_cut_path, cfg.master_path])

    # 1. Extract exact 30.000s CFR original-30s.mp4 + untouched lossless WAV audio from Director's Cut.
    s0_ckpt = cfg.output_dir / "stage0_original_30s.json"
    s0_key = _cfg_hash(
        {
            "dc_sha": compute_sha256(cfg.directors_cut_path)[:16],
            "start": cfg.start_seconds,
            "dur": cfg.duration_seconds,
            "fps": cfg.target_fps,
        }
    )
    if _checkpoint_valid(s0_ckpt, original_30s, s0_key) is None or not original_audio_wav.exists():
        extract_bounded_cfr_clip(
            source_path=cfg.directors_cut_path,
            output_path=original_30s,
            start_seconds=cfg.start_seconds,
            duration_seconds=cfg.duration_seconds,
            target_fps=cfg.target_fps,
            audio_sample_rate=cfg.audio_sample_rate,
            crf=14,
        )
        _extract_lossless_wav(original_30s, original_audio_wav, cfg.audio_sample_rate)
        _write_checkpoint(s0_ckpt, {"status": "completed", "cache_key": s0_key})

    ref_manifest = json.loads(cfg.reference_manifest_path.read_text(encoding="utf-8"))
    assets_by_id = {a["asset_id"]: a for a in ref_manifest["assets"]}
    manifest_hash_to_id = {a["frame_sha256"]: a["asset_id"] for a in ref_manifest["assets"]}

    shot_reports: list[dict[str, Any]] = []
    shot_mp4s: list[Path] = []
    consumed_asset_ids: set[str] = set()
    untraced_refs: list[str] = []
    comparison_stills: list[str] = []

    for idx, shot in enumerate(cfg.shots):
        s_dir = shots_root / shot.shot_id
        s_dir.mkdir(parents=True, exist_ok=True)
        dc_slice_mp4 = s_dir / "dc_source_slice.mp4"
        shot_out_mp4 = s_dir / "reconstructed_shot.mp4"
        shot_kf_png = s_dir / "reconstructed_keyframe.png"
        shot_ckpt = s_dir / "checkpoint.json"

        dc_lumas = _extract_shot_slice_from_video(
            original_30s,
            dc_slice_mp4,
            start_frame=shot.start_frame,
            num_frames=shot.num_frames,
            fps=cfg.target_fps,
            crop_active=shot.method != "editorial_black_preserved",
            target_w=cfg.output_width,
            target_h=cfg.output_height,
        )

        ref_paths = [Path(assets_by_id[aid]["frame_path"]) for aid in shot.reference_asset_ids if aid in assets_by_id]
        shot_key = _cfg_hash(
            {
                "shot_id": shot.shot_id,
                "method": shot.method,
                "frames": [shot.start_frame, shot.end_frame],
                "master_start": shot.master_start_seconds,
                "refs": [compute_sha256(p)[:16] for p in ref_paths],
                "prompt": shot.prompt,
                "seed": cfg.base_seed + idx * 101,
            }
        )

        existing = _checkpoint_valid(shot_ckpt, shot_out_mp4, shot_key)
        if existing is not None:
            shot_reports.append({**existing, "resumed_from_checkpoint": True})
            for item in existing.get("consumed_inputs", []):
                if item.get("sha256") in manifest_hash_to_id:
                    consumed_asset_ids.add(manifest_hash_to_id[item["sha256"]])
            shot_mp4s.append(shot_out_mp4)
            continue

        try:
            if shot.method == "exact_master_reuse":
                meta = _run_exact_master_reuse_shot(
                    shot=shot,
                    master_path=cfg.master_path,
                    dc_shot_lumas=dc_lumas,
                    out_mp4=shot_out_mp4,
                    fps=cfg.target_fps,
                    out_w=cfg.output_width,
                    out_h=cfg.output_height,
                )
                for aid in shot.reference_asset_ids:
                    if aid in assets_by_id:
                        consumed_asset_ids.add(aid)
            elif shot.method == "editorial_black_preserved":
                meta = _run_editorial_black_shot(
                    shot=shot,
                    out_mp4=shot_out_mp4,
                    fps=cfg.target_fps,
                    out_w=cfg.output_width,
                    out_h=cfg.output_height,
                )
            elif shot.method == "multi_ref_temporal_reconstruction":
                if not ref_paths:
                    raise ValueError(f"Shot {shot.shot_id} requires master reference_asset_ids")
                if temporal_runner is not None:
                    meta = temporal_runner(
                        shot,
                        dc_slice_mp4,
                        ref_paths,
                        shot_out_mp4,
                        shot_kf_png,
                        cfg.output_width,
                        cfg.output_height,
                    )
                else:
                    meta = _run_live_multi_ref_temporal_shot(
                        shot=shot,
                        dc_shot_mp4=dc_slice_mp4,
                        dc_shot_lumas=dc_lumas,
                        ref_paths=ref_paths,
                        out_mp4=shot_out_mp4,
                        out_keyframe_png=shot_kf_png,
                        shot_dir=s_dir,
                        cfg=cfg,
                        seed=cfg.base_seed + idx * 101,
                    )
                for item in meta.get("consumed_inputs", []):
                    sha = item.get("sha256", "")
                    if sha in manifest_hash_to_id:
                        consumed_asset_ids.add(manifest_hash_to_id[sha])
                    elif not Path(item.get("path", "")).name.startswith("target_keyframe_anchor"):
                        untraced_refs.append(item.get("path", ""))
            else:
                raise ValueError(f"Unknown shot method: {shot.method}")

            payload = {
                "status": "completed",
                "cache_key": shot_key,
                "shot_id": shot.shot_id,
                "method": shot.method,
                "start_frame": shot.start_frame,
                "end_frame": shot.end_frame,
                "num_frames": shot.num_frames,
                "description": shot.description,
                "reference_asset_ids": shot.reference_asset_ids,
                "shot_mp4": str(shot_out_mp4.resolve()),
                **meta,
            }
            _write_checkpoint(shot_ckpt, payload)
            shot_reports.append({**payload, "resumed_from_checkpoint": False})
            shot_mp4s.append(shot_out_mp4)
        except Exception as exc:
            if not cfg.continue_on_shot_error:
                raise
            # REQ-06 fault isolation: retain degraded slice as explicit fallback, log error, continue unaffected shots!
            shot_out_mp4.write_bytes(dc_slice_mp4.read_bytes())
            fail_payload = {
                "status": "failed_fallback_retained",
                "shot_id": shot.shot_id,
                "method": shot.method,
                "start_frame": shot.start_frame,
                "end_frame": shot.end_frame,
                "num_frames": shot.num_frames,
                "error": str(exc),
                "shot_mp4": str(shot_out_mp4.resolve()),
                "resumed_from_checkpoint": False,
                "peak_vram_mb": 0.0,
                "runtime_seconds": 0.0,
            }
            shot_reports.append(fail_payload)
            shot_mp4s.append(shot_out_mp4)

    # Assemble all shots in exact editorial order through one uniform CFR H.264 encode
    # so differing shot codecs/timebases never drift timestamps or drop frames.
    expected_frames = round(cfg.duration_seconds * cfg.target_fps)
    expected_samples = round(cfg.duration_seconds * cfg.audio_sample_rate)
    concat_vid = cfg.output_dir / "reconstructed_video_only.mp4"
    writer = _open_ffmpeg_writer(
        concat_vid,
        width=cfg.output_width,
        height=cfg.output_height,
        fps=cfg.target_fps,
        crf=cfg.crf,
        preset="medium",
    )
    assert writer.stdin is not None
    written_frames = 0
    for shot, sp in zip(cfg.shots, shot_mp4s, strict=True):
        cap_s = cv2.VideoCapture(str(sp))
        last_frame: np.ndarray | None = None
        for _ in range(shot.num_frames):
            ok_f, fr = cap_s.read()
            if ok_f and fr is not None:
                if fr.shape[1] != cfg.output_width or fr.shape[0] != cfg.output_height:
                    fr = cv2.resize(fr, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4)
                last_frame = fr
            elif last_frame is None:
                last_frame = np.zeros((cfg.output_height, cfg.output_width, 3), dtype=np.uint8)
            writer.stdin.write(last_frame.tobytes())
            written_frames += 1
        cap_s.release()
    writer.stdin.close()
    if writer.wait() != 0 or written_frames != expected_frames:
        raise RuntimeError(f"Final 30s video assembly failed (written={written_frames}, expected={expected_frames})")

    mux_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(concat_vid),
        "-i",
        str(original_audio_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-frames:v",
        str(expected_frames),
        "-af",
        f"apad=whole_len={expected_samples},atrim=start_sample=0:end_sample={expected_samples},asetpts=PTS-STARTPTS",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        str(cfg.audio_sample_rate),
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(reconstructed_30s),
    ]
    subprocess.run(mux_cmd, check=True)
    concat_vid.unlink(missing_ok=True)

    # Verify exact 30.000s CFR output & untouched original audio preservation (REQ-02 & REQ-03).
    cfr_verify = verify_exact_cfr_output(
        reconstructed_30s,
        expected_duration_seconds=cfg.duration_seconds,
        expected_fps=cfg.target_fps,
        audio_tolerance_seconds=0.05,
    )
    recon_audio_wav = cfg.output_dir / "reconstructed-30s-audio-verify.wav"
    _extract_lossless_wav(reconstructed_30s, recon_audio_wav, cfg.audio_sample_rate)
    audio_verify = _audio_correlation(original_audio_wav, recon_audio_wav)

    # Build side-by-side 30s comparison video (REQ-07).
    panel_w = min(960, cfg.output_width)
    panel_h = round(panel_w * cfg.output_height / float(cfg.output_width) / 2.0) * 2
    _build_side_by_side_30s(
        orig_mp4=original_30s,
        recon_mp4=reconstructed_30s,
        out_mp4=side_by_side_30s,
        fps=cfg.target_fps,
        duration_seconds=cfg.duration_seconds,
        panel_w=panel_w,
        panel_h=panel_h,
    )

    # Generate equal-display-size master-quality comparison stills for every non-black shot (REQ-07).
    cap_rec = cv2.VideoCapture(str(reconstructed_30s))
    for shot in cfg.shots:
        if shot.method == "editorial_black_preserved":
            continue
        mid_f = shot.start_frame + min(shot.num_frames // 2, max(0, shot.keyframe_offset_in_shot + 12))
        cap_rec.set(cv2.CAP_PROP_POS_FRAMES, mid_f)
        ok_r, fr = cap_rec.read()
        if not ok_r:
            continue
        cmp_aid = shot.master_comparison_asset_id or (shot.reference_asset_ids[0] if shot.reference_asset_ids else None)
        if cmp_aid and cmp_aid in assets_by_id:
            ms_im = cv2.imread(assets_by_id[cmp_aid]["frame_path"])
            if ms_im is not None:
                ms_eq = cv2.resize(ms_im, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4)
                out_still = cmp_dir / f"master_comparison_{shot.shot_id}.png"
                _save_labeled_comparison(
                    ms_eq,
                    fr,
                    left_label=f"GOOD-QUALITY MASTER ({cmp_aid})",
                    right_label=f"SMOKE 06 RECONSTRUCTED ({shot.shot_id})",
                    out_path=out_still,
                )
                comparison_stills.append(str(out_still.resolve()))
    cap_rec.release()

    baseline_check = (
        verify_source_hashes(cfg.baseline_outputs_to_verify)
        if cfg.baseline_outputs_to_verify
        else {"all_unchanged": True, "entries": {}}
    )
    peak_vram = max((float(s.get("peak_vram_mb", 0.0)) for s in shot_reports), default=0.0)
    total_runtime_s = round(time.perf_counter() - t_total, 3)

    manifest_out: dict[str, Any] = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "ffmpeg_version": get_tool_version("ffmpeg"),
        "config": asdict(cfg),
        "shots": shot_reports,
        "cfr_verification": cfr_verify,
        "audio_verification": audio_verify,
        "reference_traceability": {
            "reference_manifest_path": str(cfg.reference_manifest_path.resolve()),
            "consumed_manifest_asset_ids": sorted(consumed_asset_ids),
            "untraced_refs": untraced_refs,
            "all_traced_to_manifest": len(untraced_refs) == 0 and len(consumed_asset_ids) > 0,
        },
        "telemetry": {
            "local_only": True,
            "external_uploads": False,
            "peak_vram_mb": round(peak_vram, 2),
            "total_runtime_seconds": total_runtime_s,
        },
        "baseline_regression_check": baseline_check,
        "human_visual_review_required": True,
        "artifacts": {
            "original_30s": str(original_30s.resolve()),
            "reconstructed_30s": str(reconstructed_30s.resolve()),
            "side_by_side_30s": str(side_by_side_30s.resolve()),
            "master_comparison_stills": comparison_stills,
            "reference_contact_sheet": ref_manifest.get("contact_sheet_path"),
            "shot_manifest": str(shot_manifest_path.resolve()),
            "execution_report": str(exec_report_path.resolve()),
        },
    }
    shot_manifest_path.write_text(json.dumps(manifest_out, indent=2, default=str), encoding="utf-8")

    # Concise human-review execution report (REQ-07).
    md = [
        "# Smoke 06 Execution Report — 30-Second Multi-Character Funeral Reconstruction",
        "",
        f"- **Completed (UTC):** {manifest_out['completed_at_utc']}",
        f"- **Duration / CFR:** {cfr_verify['video_frames']} frames ({cfr_verify['video_duration_seconds']:.3f}s video / {cfr_verify['audio_duration_seconds']:.3f}s audio) at `{cfg.target_fps}/1` CFR",
        f"- **Audio Preservation:** Decoded waveform correlation = `{audio_verify['correlation']}`",
        f"- **Local RTX 4070 Telemetry:** Peak VRAM = `{round(peak_vram, 2)} MB`, Runtime = `{total_runtime_s}s`, `local_only=True`",
        "- **Visual Acceptance:** Human review required — automated metrics do not claim master quality.",
        "",
        "## Per-Shot Breakdown",
        "",
        "| Shot ID | Frames | Method | Status | Peak VRAM (MB) | Runtime (s) |",
        "|---|---|---|---|---|---|",
    ]
    for s in shot_reports:
        md.append(
            f"| `{s['shot_id']}` | `{s['start_frame']}..{s['end_frame']}` ({s['num_frames']}f) | `{s['method']}` | `{s['status']}` | {s.get('peak_vram_mb', 0.0)} | {s.get('runtime_seconds', 0.0)} |"
        )
    md.extend(
        [
            "",
            "## Deliverables",
            f"- `original-30s.mp4`: `{original_30s.resolve()}`",
            f"- `reconstructed-30s.mp4`: `{reconstructed_30s.resolve()}`",
            f"- `side-by-side-30s.mp4`: `{side_by_side_30s.resolve()}`",
            f"- Reference contact sheet: `{ref_manifest.get('contact_sheet_path')}`",
            "",
        ]
    )
    exec_report_path.write_text("\n".join(md), encoding="utf-8")
    return manifest_out
