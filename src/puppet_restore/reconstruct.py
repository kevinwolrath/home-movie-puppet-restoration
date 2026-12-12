"""Local ComfyUI reference-conditioned missing-interval reconstruction for Smoke 03 (SMK-04/05).

Preserves all usable original workprint footage and untouched workprint audio; generates
actual moving imagery ONLY inside verified missing intervals using an 8 GB VRAM-compatible
local video diffusion model (Wan2.2-TI2V-5B GGUF + tiled 3D VAE via ComfyUI).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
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
    validate_output_path_not_source,
    verify_exact_cfr_output,
)
from puppet_restore.restore import (
    _audio_correlation,
    _checkpoint_valid,
    _extract_lossless_wav,
    _open_ffmpeg_writer,
    _write_checkpoint,
)


@dataclass
class ShotSpec:
    shot_id: str
    gap_id: str
    start_frame: int
    end_frame: int  # inclusive
    num_frames: int
    fps: int
    gen_width: int
    gen_height: int
    wan_length: int
    seed: int
    start_image_path: Path
    prompt: str
    negative_prompt: str
    chain_from_previous_shot: bool = False


@dataclass
class ReconstructionConfig:
    source_path: Path
    output_dir: Path
    start_seconds: float
    duration_seconds: float
    missing_intervals: list[dict[str, Any]]
    reference_frame_paths: list[Path]
    target_fps: int = 24
    target_width: int = 1920
    target_height: int = 1080
    audio_sample_rate: int = 48000
    gen_width: int = 896
    gen_height: int = 512
    max_shot_seconds: float = 3.7
    steps: int = 20
    cfg_scale: float = 5.0
    base_seed: int = 202612
    unet_name: str = "Wan2.2-TI2V-5B-Q5_K_M.gguf"
    clip_name: str = "umt5-xxl-encoder-Q5_K_M.gguf"
    vae_name: str = "wan2.2_vae.safetensors"
    comfyui_dir: Path | None = None
    comfyui_url: str = "http://127.0.0.1:8188"
    shot_prompts: list[str] = field(default_factory=list)
    shot_reference_overrides: list[Path] = field(default_factory=list)
    negative_prompt: str = (
        "modern cgi, smooth 3d animation, text, watermark, subtitle, static photo, "
        "frozen frame, deformed extra limbs, bright neon, daylight, sharp digital look, "
        "speaking mouth closeup, modern clothing"
    )
    crf: int = 16


ShotGeneratorFn = Callable[[ShotSpec, Path], dict[str, Any]]


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _round_to_wan_length(num_frames: int) -> int:
    """Round frame count up to Wan2.2's required 4k + 1 sequence length."""
    n = max(17, num_frames)
    rem = (n - 1) % 4
    return n if rem == 0 else n + (4 - rem)


def _round_to_multiple(val: int, mult: int) -> int:
    return max(mult, round(val / mult) * mult)


def _query_gpu_vram_mb() -> float:
    """Query current NVIDIA GPU memory usage in MiB via nvidia-smi (0.0 if unavailable)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        first = res.stdout.strip().splitlines()[0].strip()
        return float(first)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


def build_wan22_comfyui_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    start_image_name: str,
    positive_prompt: str,
    negative_prompt: str,
    width: int = 896,
    height: int = 512,
    length_frames: int = 81,
    steps: int = 20,
    cfg: float = 5.0,
    seed: int = 202612,
    filename_prefix: str = "smoke_b_shot",
) -> dict[str, Any]:
    """Build a valid ComfyUI API prompt graph for 8 GB VRAM Wan2.2-TI2V-5B GGUF I2V."""
    w = _round_to_multiple(width, 32)
    h = _round_to_multiple(height, 32)
    length = _round_to_wan_length(length_frames)

    return {
        "1": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {"unet_name": unet_name},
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
            "inputs": {"image": start_image_name},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["3", 0], "text": positive_prompt},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["3", 0], "text": negative_prompt},
        },
        "8": {
            "class_type": "Wan22ImageToVideoLatent",
            "inputs": {
                "vae": ["4", 0],
                "width": w,
                "height": h,
                "length": length,
                "batch_size": 1,
                "start_image": ["5", 0],
            },
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["8", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "10": {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["4", 0],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
        },
        "11": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["10", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }


def validate_generated_moving_imagery(video_path: Path) -> dict[str, Any]:
    """Verify generated shot contains genuine non-rigid moving imagery (SMK-04).

    Rejects static/blank placeholders and rigid 2D still-image pans (Ken Burns).
    """
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA))
    cap.release()

    if len(frames) < 6:
        return {
            "passed": False,
            "reason": "too_few_frames",
            "frame_count": len(frames),
            "mean_luma": 0.0,
            "mean_abs_diff": 0.0,
            "residual_ratio": 0.0,
            "is_still_pan": False,
        }

    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    mean_luma = float(np.mean([g.mean() for g in grays]))

    raw_diffs: list[float] = []
    residual_ratios: list[float] = []
    step = max(1, len(grays) // 20)

    for i in range(0, len(grays) - 2, step):
        g0 = grays[i]
        g1 = grays[i + 2]
        raw = float(np.mean(np.abs(g1 - g0)))
        raw_diffs.append(raw)
        if raw < 0.25:
            residual_ratios.append(0.0)
            continue

        # Estimate rigid 2D shift (dx, dy) via phase correlation.
        (dx, dy), _resp = cv2.phaseCorrelate(g0, g1)
        h, w = g0.shape
        shift_m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        warped = cv2.warpAffine(g0, shift_m, (w, h), flags=cv2.INTER_LINEAR)

        # Evaluate residual strictly on interior overlapping pixels to ignore border fill.
        mx = min(w // 4, math.ceil(abs(dx)) + 4)
        my = min(h // 4, math.ceil(abs(dy)) + 4)
        interior_raw = float(np.mean(np.abs(g1[my : h - my, mx : w - mx] - g0[my : h - my, mx : w - mx])))
        interior_res = float(
            np.mean(np.abs(g1[my : h - my, mx : w - mx] - warped[my : h - my, mx : w - mx]))
        )
        ratio = interior_res / max(interior_raw, 1e-4)
        residual_ratios.append(ratio)

    mean_abs_diff = float(np.mean(raw_diffs)) if raw_diffs else 0.0
    mean_residual_ratio = float(np.mean(residual_ratios)) if residual_ratios else 0.0

    is_blank = mean_luma < 10.0
    is_static = mean_abs_diff < 0.6
    # A rigid translation of a single still image has very low post-warp residual (<0.30).
    is_still_pan = (not is_static) and (mean_residual_ratio < 0.30)

    passed = (not is_blank) and (not is_static) and (not is_still_pan)
    return {
        "passed": passed,
        "frame_count": len(frames),
        "mean_luma": round(mean_luma, 3),
        "mean_abs_diff": round(mean_abs_diff, 3),
        "residual_ratio": round(mean_residual_ratio, 4),
        "is_blank": is_blank,
        "is_static": is_static,
        "is_still_pan": is_still_pan,
    }


def _detect_active_letterbox_band(video_path: Path, sample_frames: int = 24) -> tuple[int, int]:
    """Detect top/bottom active content rows (y0, y1) across non-black frames."""
    cap = cv2.VideoCapture(str(video_path))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max(1, sample_frames))
    row_profiles: list[np.ndarray] = []
    idx = 0
    while idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        if float(frame.mean()) > 10.0:
            row_profiles.append(frame.mean(axis=(1, 2)))
        idx += step
    cap.release()

    if not row_profiles:
        return (0, h)
    avg_row = np.mean(row_profiles, axis=0)
    active_rows = np.where(avg_row > 6.0)[0]
    if len(active_rows) < h // 3:
        return (0, h)
    y0 = int(active_rows[0])
    y1 = int(active_rows[-1]) + 1
    # Only treat as letterboxed if bars are meaningful (>= 4% of height).
    if y0 < int(0.04 * h) and (h - y1) < int(0.04 * h):
        return (0, h)
    return (y0, y1)


def _crop_letterbox_image(src_png: Path, dst_png: Path, target_w: int, target_h: int) -> Path:
    """Crop black letterbox bars and center-crop proportionally to Wan2.2 dimensions without distortion."""
    img = cv2.imread(str(src_png))
    if img is None:
        raise FileNotFoundError(f"Could not read reference PNG: {src_png}")
    h, w, _ = img.shape
    row_means = img.mean(axis=(1, 2))
    active = np.where(row_means > 6.0)[0]
    if len(active) >= h // 3:
        y0, y1 = int(active[0]), int(active[-1]) + 1
        if y0 >= int(0.04 * h) or (h - y1) >= int(0.04 * h):
            img = img[y0:y1, :, :]
            h, w, _ = img.shape
    # Center-crop to match target aspect ratio cleanly (avoiding aspect squash/stretch).
    target_ar = target_w / float(target_h)
    cur_ar = w / float(h)
    if cur_ar > target_ar * 1.02:
        new_w = round(h * target_ar)
        x0 = max(0, (w - new_w) // 2)
        img = img[:, x0 : x0 + new_w, :]
    elif cur_ar < target_ar * 0.98:
        new_h = round(w / target_ar)
        y0_c = max(0, (h - new_h) // 2)
        img = img[y0_c : y0_c + new_h, :, :]
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_png), resized)
    return dst_png


class ComfyUILocalClient:
    """Manages a local ComfyUI server and executes Wan2.2 I2V shots with VRAM monitoring."""

    def __init__(
        self,
        *,
        comfyui_dir: Path,
        base_url: str = "http://127.0.0.1:8188",
        lowvram: bool = True,
    ) -> None:
        self.comfyui_dir = comfyui_dir.resolve()
        self.base_url = base_url.rstrip("/")
        self.lowvram = lowvram
        self._proc: subprocess.Popen[str] | None = None
        self._started_by_us = False
        self._log_file: Any = None

    def _is_alive(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def ensure_running(self, log_path: Path, startup_timeout_s: float = 120.0) -> None:
        if self._is_alive():
            return
        port = int(self.base_url.rsplit(":", 1)[-1])
        cmd = [
            sys.executable,
            str(self.comfyui_dir / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--disable-auto-launch",
            "--reserve-vram",
            "1.0",
        ]
        if self.lowvram:
            cmd.append("--lowvram")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = log_path.open("w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.comfyui_dir),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._started_by_us = True
        deadline = time.perf_counter() + startup_timeout_s
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"ComfyUI exited prematurely with code {self._proc.returncode}; see {log_path}"
                )
            if self._is_alive():
                return
            time.sleep(1.5)
        raise TimeoutError(f"ComfyUI did not become ready within {startup_timeout_s}s")

    def free_vram(self) -> None:
        try:
            requests.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=15,
            )
        except requests.RequestException:
            return

    def close(self) -> None:
        if self._started_by_us and self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def run_wan22_shot(
        self,
        *,
        shot: ShotSpec,
        out_mp4: Path,
        unet_name: str,
        clip_name: str,
        vae_name: str,
        steps: int,
        cfg_scale: float,
        workflow_save_path: Path,
        timeout_seconds: float = 1800.0,
    ) -> dict[str, Any]:
        """Submit a Wan2.2-TI2V-5B I2V shot to local ComfyUI, monitor VRAM, and encode CFR MP4."""
        t0 = time.perf_counter()
        input_dir = self.comfyui_dir / "input"
        output_dir = self.comfyui_dir / "output"
        input_dir.mkdir(parents=True, exist_ok=True)

        # Prepare letterbox-free conditioning image in ComfyUI input directory.
        staged_name = f"smoke_{shot.shot_id}_start.png"
        staged_path = input_dir / staged_name
        _crop_letterbox_image(shot.start_image_path, staged_path, shot.gen_width, shot.gen_height)

        prefix = f"smoke_{shot.shot_id}_{shot.seed}"
        workflow = build_wan22_comfyui_workflow(
            unet_name=unet_name,
            clip_name=clip_name,
            vae_name=vae_name,
            start_image_name=staged_name,
            positive_prompt=shot.prompt,
            negative_prompt=shot.negative_prompt,
            width=shot.gen_width,
            height=shot.gen_height,
            length_frames=shot.wan_length,
            steps=steps,
            cfg=cfg_scale,
            seed=shot.seed,
            filename_prefix=prefix,
        )
        workflow_save_path.parent.mkdir(parents=True, exist_ok=True)
        workflow_save_path.write_text(json.dumps(workflow, indent=2), encoding="utf-8")

        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"ComfyUI /prompt rejected workflow ({resp.status_code}): {resp.text}")
        prompt_id = resp.json()["prompt_id"]

        peak_vram = _query_gpu_vram_mb()
        deadline = time.perf_counter() + timeout_seconds
        history_entry: dict[str, Any] | None = None

        while time.perf_counter() < deadline:
            peak_vram = max(peak_vram, _query_gpu_vram_mb())
            hist_r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=15)
            if hist_r.status_code == 200:
                hist_json = hist_r.json()
                if prompt_id in hist_json:
                    history_entry = hist_json[prompt_id]
                    status = history_entry.get("status", {})
                    if status.get("status_str") == "error":
                        raise RuntimeError(
                            f"ComfyUI execution error on shot {shot.shot_id}: {status}"
                        )
                    if status.get("completed", False) or history_entry.get("outputs"):
                        break
            time.sleep(2.0)

        if history_entry is None:
            raise TimeoutError(f"ComfyUI timed out on shot {shot.shot_id} after {timeout_seconds}s")

        # Collect saved PNG frames in order from SaveImage node "11".
        outputs = history_entry.get("outputs", {})
        images_meta = outputs.get("11", {}).get("images", [])
        if not images_meta:
            raise RuntimeError(f"ComfyUI produced no images for shot {shot.shot_id}: {outputs}")

        frame_paths: list[Path] = []
        for item in images_meta:
            sub = item.get("subfolder", "")
            fname = item["filename"]
            fpath = output_dir / sub / fname if sub else output_dir / fname
            if fpath.exists():
                frame_paths.append(fpath)

        if not frame_paths:
            raise FileNotFoundError(f"Expected ComfyUI output frames not found on disk: {images_meta}")

        # Encode frames into exact target shot length at target CFR.
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        first_im = cv2.imread(str(frame_paths[0]))
        if first_im is None:
            raise RuntimeError(f"Failed to read generated frame: {frame_paths[0]}")
        fh, fw, _ = first_im.shape

        writer = _open_ffmpeg_writer(
            out_mp4,
            width=fw,
            height=fh,
            fps=shot.fps,
            crf=15,
            preset="medium",
        )
        assert writer.stdin is not None
        # Trim or pad by at most 1-3 frames to match exact gap frame budget.
        for idx in range(shot.num_frames):
            src_idx = min(idx, len(frame_paths) - 1)
            im = cv2.imread(str(frame_paths[src_idx]))
            if im is None:
                im = first_im
            if im.shape[1] != fw or im.shape[0] != fh:
                im = cv2.resize(im, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
            writer.stdin.write(im.tobytes())
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg shot encode failed for {shot.shot_id} (rc={rc})")

        self.free_vram()
        return {
            "backend": "comfyui_wan22_ti2v_5b_gguf",
            "unet_name": unet_name,
            "clip_name": clip_name,
            "vae_name": vae_name,
            "prompt_id": prompt_id,
            "frames_generated_raw": len(frame_paths),
            "frames_encoded": shot.num_frames,
            "peak_vram_mb": round(peak_vram, 2),
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "workflow_path": str(workflow_save_path.resolve()),
        }


def plan_gap_shots(cfg: ReconstructionConfig) -> list[ShotSpec]:
    """Split verified missing intervals into short 2–4 second Wan2.2-compatible shots."""
    if not cfg.reference_frame_paths:
        raise ValueError("At least one reference frame path is required for conditioning")

    shots: list[ShotSpec] = []
    max_shot_frames = max(24, round(cfg.max_shot_seconds * cfg.target_fps))
    shot_global_idx = 0

    default_prompts = [
        (
            "1980s practical puppetry fantasy film on 35mm film grain, rustic handcrafted felt and "
            "foam-latex village puppets in red hoods and woven tunics swaying joyfully and clapping "
            "in a dimly lit warm amber earthen cavern tavern, glowing hanging lanterns, gentle rising "
            "hearth smoke, shallow depth of field, authentic practical miniature set lighting, natural "
            "subtle handheld camera drift, no dialogue"
        ),
        (
            "1980s practical puppet cinema on 35mm film, cozy underground rustic tavern celebration, "
            "small handcrafted woodland villager puppets dancing rhythmically past wooden tables with "
            "clay mugs and drifting warm hearth smoke, flickering golden candlelight against carved "
            "earthen walls and woven roots, organic practical puppet movement, warm cinematic tone"
        ),
        (
            "1980s practical fantasy puppet film on 35mm film, wide warm interior of an earthen cavern "
            "village tavern with twisted wooden roots and glowing hanging lamps, rustic village puppets "
            "cheering and swaying happily in warm amber firelight, rich textured shadows, authentic "
            "practical cinematography"
        ),
        (
            "1980s practical puppetry fantasy cinema on 35mm film, over-the-shoulder shot across a "
            "rustic wooden tavern table with clay goblets and a curved drinking horn, a cheerful shaggy "
            "red-haired villager puppet bobbing and gesturing warmly while hearth smoke drifts in "
            "golden lantern light behind, authentic practical craft, no lip sync"
        ),
        (
            "1980s practical puppetry cinema on 35mm film, warm candlelit medium shot of two gentle "
            "long-haired young fantasy puppets seated side by side at a rustic wooden tavern table, "
            "soft subtle head turn and eyes glancing warmly while red-hooded villagers sway softly in "
            "the warm out-of-focus background, soft 35mm grain, no invented dialogue"
        ),
    ]

    for gap in cfg.missing_intervals:
        g_start = round(float(gap["start_offset_seconds"]) * cfg.target_fps)
        g_end = round(float(gap["end_offset_seconds"]) * cfg.target_fps) - 1
        g_total = max(1, g_end - g_start + 1)

        n_splits = max(1, math.ceil(g_total / max_shot_frames))
        base_len = g_total // n_splits
        rem = g_total % n_splits

        cursor = g_start
        for split_i in range(n_splits):
            length = base_len + (1 if split_i < rem else 0)
            s_end = cursor + length - 1

            if shot_global_idx < len(cfg.shot_prompts):
                prompt = cfg.shot_prompts[shot_global_idx]
            else:
                prompt = default_prompts[shot_global_idx % len(default_prompts)]

            if shot_global_idx < len(cfg.shot_reference_overrides):
                ref_path = cfg.shot_reference_overrides[shot_global_idx]
            else:
                ref_path = cfg.reference_frame_paths[shot_global_idx % len(cfg.reference_frame_paths)]

            # Chain continuity within multi-shot gaps when no explicit override was provided.
            chain_prev = split_i > 0 and shot_global_idx >= len(cfg.shot_reference_overrides)

            shots.append(
                ShotSpec(
                    shot_id=f"{gap['id']}_shot_{split_i + 1:02d}",
                    gap_id=str(gap["id"]),
                    start_frame=cursor,
                    end_frame=s_end,
                    num_frames=length,
                    fps=cfg.target_fps,
                    gen_width=_round_to_multiple(cfg.gen_width, 32),
                    gen_height=_round_to_multiple(cfg.gen_height, 32),
                    wan_length=_round_to_wan_length(length),
                    seed=cfg.base_seed + shot_global_idx * 137,
                    start_image_path=ref_path,
                    prompt=prompt,
                    negative_prompt=cfg.negative_prompt,
                    chain_from_previous_shot=chain_prev,
                )
            )
            cursor = s_end + 1
            shot_global_idx += 1

    return shots


def _extract_last_frame_png(video_path: Path, out_png: Path) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not extract last frame from {video_path}")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), frame)
    return out_png


def _place_shot_frame_into_canvas(
    shot_frame: np.ndarray,
    *,
    target_w: int,
    target_h: int,
    letterbox_band: tuple[int, int],
) -> np.ndarray:
    """Place a generated 16:9 frame cleanly into the exact workprint letterbox canvas without distortion."""
    y0, y1 = letterbox_band
    active_h = max(16, y1 - y0)
    if y0 == 0 and y1 == target_h:
        return cv2.resize(shot_frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    # Center-crop vertically to match active cinema aspect ratio before scaling into letterbox band.
    sh, sw, _ = shot_frame.shape
    band_ar = target_w / float(active_h)
    src_ar = sw / float(sh)
    cropped = shot_frame
    if src_ar < band_ar * 0.98:
        crop_h = max(16, round(sw / band_ar))
        cy0 = max(0, (sh - crop_h) // 2)
        cropped = shot_frame[cy0 : cy0 + crop_h, :, :]
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    resized = cv2.resize(cropped, (target_w, active_h), interpolation=cv2.INTER_LANCZOS4)
    canvas[y0:y1, :, :] = resized
    return canvas


def _generate_b_comparison(
    *,
    before_video: Path,
    after_video: Path,
    comparison_mp4: Path,
    keyframes_dir: Path,
    missing_intervals: list[dict[str, Any]],
    duration_seconds: float,
    target_fps: int,
    panel_width: int = 960,
    panel_height: int = 540,
) -> dict[str, Any]:
    """Build separate side-by-side comparison for Sequence B highlighting missing-interval fills."""
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    comparison_mp4.parent.mkdir(parents=True, exist_ok=True)

    gap_ranges = [
        (
            round(float(g["start_offset_seconds"]) * target_fps),
            round(float(g["end_offset_seconds"]) * target_fps),
        )
        for g in missing_intervals
    ]
    keyframe_indices: set[int] = set()
    for gs, ge in gap_ranges:
        mid = (gs + ge) // 2
        keyframe_indices.add(mid)
        if ge - gs > target_fps * 3:
            keyframe_indices.add(gs + (ge - gs) // 4)
            keyframe_indices.add(gs + 3 * (ge - gs) // 4)

    cap_b = cv2.VideoCapture(str(before_video))
    cap_a = cv2.VideoCapture(str(after_video))
    tmp_video = comparison_mp4.with_suffix(".video_only.mp4")
    writer = _open_ffmpeg_writer(
        tmp_video,
        width=panel_width * 2,
        height=panel_height,
        fps=target_fps,
        crf=18,
        preset="fast",
    )
    assert writer.stdin is not None
    expected_frames = round(duration_seconds * target_fps)
    saved_keyframes: list[str] = []

    idx = 0
    try:
        while idx < expected_frames:
            ok_b, fb = cap_b.read()
            ok_a, fa = cap_a.read()
            if not ok_b or not ok_a:
                break
            rb = cv2.resize(fb, (panel_width, panel_height), interpolation=cv2.INTER_LANCZOS4)
            ra = cv2.resize(fa, (panel_width, panel_height), interpolation=cv2.INTER_LANCZOS4)
            in_gap = any(gs <= idx < ge for gs, ge in gap_ranges)
            left_lbl = "BEFORE: MISSING BLACK GAP" if in_gap else "BEFORE: WORKPRINT (USABLE)"
            right_lbl = "AFTER: AI RECONSTRUCTED" if in_gap else "AFTER: ORIGINAL PRESERVED"
            right_col = (100, 230, 255) if in_gap else (140, 255, 160)

            cv2.rectangle(rb, (10, 10), (360, 46), (0, 0, 0), -1)
            cv2.putText(
                rb, left_lbl, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 2, cv2.LINE_AA
            )
            cv2.rectangle(ra, (10, 10), (360, 46), (0, 0, 0), -1)
            cv2.putText(
                ra, right_lbl, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, right_col, 2, cv2.LINE_AA
            )
            side = np.hstack([rb, ra])
            writer.stdin.write(side.tobytes())
            if idx in keyframe_indices:
                kf_path = keyframes_dir / f"B_compare_frame_{idx:04d}.png"
                cv2.imwrite(str(kf_path), side)
                saved_keyframes.append(str(kf_path.resolve()))
            idx += 1
    finally:
        cap_b.release()
        cap_a.release()
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg B comparison writer failed (rc={rc})")

    mux_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(tmp_video),
        "-i",
        str(after_video),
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
        str(comparison_mp4),
    ]
    subprocess.run(mux_cmd, check=True)
    tmp_video.unlink(missing_ok=True)
    return {
        "comparison_mp4": str(comparison_mp4.resolve()),
        "keyframes": saved_keyframes,
        "frames": idx,
    }


def run_reconstruction_pipeline(
    cfg: ReconstructionConfig,
    *,
    shot_generator: ShotGeneratorFn | None = None,
) -> dict[str, Any]:
    """Execute checkpointed missing-interval reconstruction for Sequence B (SMK-04/05)."""
    pipeline_start = time.perf_counter()
    stages_dir = cfg.output_dir / "stages"
    shots_dir = cfg.output_dir / "shots"
    ckpt_dir = cfg.output_dir / "checkpoints"
    cmp_dir = cfg.output_dir / "comparisons"
    for d in (stages_dir, shots_dir, ckpt_dir, cmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    stage0_video = stages_dir / "stage0_source.mp4"
    stage0_audio = stages_dir / "stage0_audio.wav"
    spliced_video = stages_dir / "stage2_spliced_video.mp4"
    final_video = cfg.output_dir / "B-reconstructed.mp4"
    comparison_mp4 = cmp_dir / "B-before-after-side-by-side.mp4"

    for p in (stage0_video, stage0_audio, spliced_video, final_video, comparison_mp4):
        validate_output_path_not_source(p, [cfg.source_path])

    src_hash_prefix = compute_sha256(cfg.source_path)[:16]
    s0_key = _config_hash(
        {
            "src": src_hash_prefix,
            "start": cfg.start_seconds,
            "dur": cfg.duration_seconds,
            "fps": cfg.target_fps,
            "ar": cfg.audio_sample_rate,
        }
    )
    s0_ckpt = ckpt_dir / "stage0.json"
    if _checkpoint_valid(s0_ckpt, stage0_video, s0_key) is None or not stage0_audio.exists():
        extract_bounded_cfr_clip(
            source_path=cfg.source_path,
            output_path=stage0_video,
            start_seconds=cfg.start_seconds,
            duration_seconds=cfg.duration_seconds,
            target_fps=cfg.target_fps,
            audio_sample_rate=cfg.audio_sample_rate,
            crf=14,
        )
        _extract_lossless_wav(stage0_video, stage0_audio, cfg.audio_sample_rate)
        _write_checkpoint(s0_ckpt, {"status": "completed", "cache_key": s0_key})

    # Detect letterbox geometry from Stage 0 usable frames and scale proportionally to target_h.
    cap_probe = cv2.VideoCapture(str(stage0_video))
    src_h = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or cfg.target_height)
    cap_probe.release()
    raw_y0, raw_y1 = _detect_active_letterbox_band(stage0_video)
    scale_y = cfg.target_height / float(max(1, src_h))
    target_band = (round(raw_y0 * scale_y), round(raw_y1 * scale_y))

    shots = plan_gap_shots(cfg)
    comfy_client: ComfyUILocalClient | None = None
    if shot_generator is None:
        if cfg.comfyui_dir is None:
            raise ValueError("comfyui_dir is required when using the live ComfyUI backend")
        comfy_client = ComfyUILocalClient(
            comfyui_dir=cfg.comfyui_dir,
            base_url=cfg.comfyui_url,
            lowvram=True,
        )

    shot_reports: list[dict[str, Any]] = []
    shot_video_map: dict[str, tuple[ShotSpec, Path]] = {}
    ref_hashes: dict[str, str] = {}
    for rp in cfg.reference_frame_paths:
        if rp.exists():
            ref_hashes[str(rp.resolve())] = compute_sha256(rp)

    prev_shot_mp4: Path | None = None
    prev_gap_id: str | None = None

    try:
        for shot in shots:
            shot_folder = shots_dir / shot.shot_id
            shot_mp4 = shot_folder / "shot.mp4"
            shot_ckpt = shot_folder / "checkpoint.json"
            shot_wf_path = shot_folder / "comfyui_workflow.json"

            # Optional visual chaining within a multi-shot gap.
            if shot.chain_from_previous_shot and prev_shot_mp4 is not None and prev_gap_id == shot.gap_id:
                chained_png = shot_folder / "chained_start_frame.png"
                _extract_last_frame_png(prev_shot_mp4, chained_png)
                shot.start_image_path = chained_png

            ref_sha = compute_sha256(shot.start_image_path)
            ref_hashes[str(shot.start_image_path.resolve())] = ref_sha

            shot_key = _config_hash(
                {
                    "shot_id": shot.shot_id,
                    "frames": shot.num_frames,
                    "size": [shot.gen_width, shot.gen_height],
                    "seed": shot.seed,
                    "prompt": shot.prompt,
                    "ref_sha": ref_sha[:16],
                    "unet": cfg.unet_name,
                    "steps": cfg.steps,
                    "cfg": cfg.cfg_scale,
                }
            )
            existing = _checkpoint_valid(shot_ckpt, shot_mp4, shot_key)
            if existing is not None:
                shot_reports.append({**existing, "resumed_from_checkpoint": True})
                shot_video_map[shot.shot_id] = (shot, shot_mp4)
                prev_shot_mp4 = shot_mp4
                prev_gap_id = shot.gap_id
                continue

            if shot_generator is not None:
                gen_meta = shot_generator(shot, shot_mp4)
            else:
                assert comfy_client is not None
                comfy_client.ensure_running(cfg.output_dir / "comfyui_server.log")
                gen_meta = comfy_client.run_wan22_shot(
                    shot=shot,
                    out_mp4=shot_mp4,
                    unet_name=cfg.unet_name,
                    clip_name=cfg.clip_name,
                    vae_name=cfg.vae_name,
                    steps=cfg.steps,
                    cfg_scale=cfg.cfg_scale,
                    workflow_save_path=shot_wf_path,
                )

            motion_check = validate_generated_moving_imagery(shot_mp4)
            if not motion_check["passed"]:
                raise RuntimeError(
                    f"Generated shot {shot.shot_id} failed SMK-04 moving imagery validation: "
                    f"{motion_check}"
                )

            ckpt_payload = {
                "status": "completed",
                "cache_key": shot_key,
                "shot_id": shot.shot_id,
                "gap_id": shot.gap_id,
                "start_frame": shot.start_frame,
                "end_frame": shot.end_frame,
                "num_frames": shot.num_frames,
                "start_offset_seconds": round(shot.start_frame / cfg.target_fps, 4),
                "end_offset_seconds": round((shot.end_frame + 1) / cfg.target_fps, 4),
                "seed": shot.seed,
                "prompt": shot.prompt,
                "start_image_path": str(shot.start_image_path.resolve()),
                "start_image_sha256": ref_sha,
                "shot_mp4": str(shot_mp4.resolve()),
                "checkpoint_path": str(shot_ckpt.resolve()),
                "motion_validation": motion_check,
                **gen_meta,
            }
            _write_checkpoint(shot_ckpt, ckpt_payload)
            shot_reports.append({**ckpt_payload, "resumed_from_checkpoint": False})
            shot_video_map[shot.shot_id] = (shot, shot_mp4)
            prev_shot_mp4 = shot_mp4
            prev_gap_id = shot.gap_id
    finally:
        if comfy_client is not None:
            comfy_client.close()

    # Build frame lookup table: frame_idx -> (shot_mp4, local_frame_idx) ONLY for missing intervals.
    # Load generated shots sequentially as we stream the 60s output so RAM stays bounded.
    expected_frames = round(cfg.duration_seconds * cfg.target_fps)
    ordered_shots = sorted(shot_video_map.values(), key=lambda pair: pair[0].start_frame)
    shot_caps = {spec.shot_id: cv2.VideoCapture(str(mp4)) for spec, mp4 in ordered_shots}

    cap_src = cv2.VideoCapture(str(stage0_video))
    writer = _open_ffmpeg_writer(
        spliced_video,
        width=cfg.target_width,
        height=cfg.target_height,
        fps=cfg.target_fps,
        crf=cfg.crf,
        preset="medium",
    )
    assert writer.stdin is not None

    usable_frames_kept = 0
    generated_frames_spliced = 0
    try:
        for f_idx in range(expected_frames):
            ok_src, src_frame = cap_src.read()
            if not ok_src:
                break

            active_shot: ShotSpec | None = None
            for spec, _mp4 in ordered_shots:
                if spec.start_frame <= f_idx <= spec.end_frame:
                    active_shot = spec
                    break

            if active_shot is None:
                # Preserve original usable workprint footage verbatim (scaled cleanly to target size).
                if src_frame.shape[1] != cfg.target_width or src_frame.shape[0] != cfg.target_height:
                    out_frame = cv2.resize(
                        src_frame,
                        (cfg.target_width, cfg.target_height),
                        interpolation=cv2.INTER_LANCZOS4,
                    )
                else:
                    out_frame = src_frame
                usable_frames_kept += 1
            else:
                cap_shot = shot_caps[active_shot.shot_id]
                ok_g, g_frame = cap_shot.read()
                if not ok_g:
                    raise RuntimeError(
                        f"Generated shot {active_shot.shot_id} ran short at frame {f_idx}"
                    )
                out_frame = _place_shot_frame_into_canvas(
                    g_frame,
                    target_w=cfg.target_width,
                    target_h=cfg.target_height,
                    letterbox_band=target_band,
                )
                generated_frames_spliced += 1

            writer.stdin.write(out_frame.tobytes())
    finally:
        cap_src.release()
        for c in shot_caps.values():
            c.release()
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg splice writer failed (rc={rc})")

    # Mux with untouched original Stage 0 workprint audio.
    expected_samples = round(cfg.duration_seconds * cfg.audio_sample_rate)
    mux_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(spliced_video),
        "-i",
        str(stage0_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-frames:v",
        str(expected_frames),
        "-af",
        f"apad=whole_len={expected_samples},atrim=0:{expected_samples}s",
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
        str(final_video),
    ]
    subprocess.run(mux_cmd, check=True)

    cfr_verify = verify_exact_cfr_output(
        final_video,
        expected_duration_seconds=cfg.duration_seconds,
        expected_fps=cfg.target_fps,
        audio_tolerance_seconds=0.05,
    )
    final_audio_wav = stages_dir / "final_audio_verify.wav"
    _extract_lossless_wav(final_video, final_audio_wav, cfg.audio_sample_rate)
    audio_verify = _audio_correlation(stage0_audio, final_audio_wav)

    cmp_panel_w = min(960, max(640, cfg.target_width // 2))
    cmp_panel_h = round(cmp_panel_w * cfg.target_height / cfg.target_width / 2.0) * 2
    comparison_info = _generate_b_comparison(
        before_video=stage0_video,
        after_video=final_video,
        comparison_mp4=comparison_mp4,
        keyframes_dir=cmp_dir / "keyframes_b",
        missing_intervals=cfg.missing_intervals,
        duration_seconds=cfg.duration_seconds,
        target_fps=cfg.target_fps,
        panel_width=cmp_panel_w,
        panel_height=cmp_panel_h,
    )

    peak_vram_overall = max((float(s.get("peak_vram_mb", 0.0)) for s in shot_reports), default=0.0)
    report = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "ffmpeg_version": get_tool_version("ffmpeg"),
        "config": asdict(cfg),
        "letterbox_band": list(target_band),
        "usable_frames_preserved": usable_frames_kept,
        "generated_frames_spliced": generated_frames_spliced,
        "generated_shots": shot_reports,
        "reference_hashes": ref_hashes,
        "peak_vram_mb": round(peak_vram_overall, 2),
        "cfr_verification": cfr_verify,
        "audio_verification": audio_verify,
        "comparison": comparison_info,
        "artifacts": {
            "stage0_source": str(stage0_video.resolve()),
            "stage0_audio_wav": str(stage0_audio.resolve()),
            "stage2_spliced_video": str(spliced_video.resolve()),
            "final_reconstructed": str(final_video.resolve()),
            "before_after_comparison": str(comparison_mp4.resolve()),
        },
        "total_runtime_seconds": round(time.perf_counter() - pipeline_start, 3),
    }
    report_path = cfg.output_dir / "reconstruction-report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
