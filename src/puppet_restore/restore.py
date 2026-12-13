"""Reversible multi-stage video restoration pipeline for Smoke 02 (SMK-03).

Stages are persisted and checkpointed independently so any stage can be inspected,
reverted, or resumed without repeating completed work:
  - Stage 0: Bounded CFR extraction + lossless original workprint audio extraction
  - Stage 1: Conditional deinterlacing (only if idet confirms interlacing) + denoise/deblock
  - Stage 2: Local AI super-resolution via Spandrel (RealESRGAN_x4plus, CUDA FP16 tiled
             with CPU fallback) + chunked checkpointing
  - Stage 3: Separate reversible reference-guided CIELAB colour & dehaze restoration
  - Stage 4: Final mux with untouched original workprint audio + separate before/after comparison
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
import wave
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.media import (
    compute_sha256,
    detect_interlacing,
    extract_bounded_cfr_clip,
    get_tool_version,
    validate_output_path_not_source,
    verify_exact_cfr_output,
)


@dataclass
class RestorationConfig:
    source_path: Path
    output_dir: Path
    start_seconds: float
    duration_seconds: float
    target_fps: int = 24
    target_width: int = 1920
    target_height: int = 1080
    audio_sample_rate: int = 48000
    reference_frame_paths: list[Path] = field(default_factory=list)
    enable_color_restore: bool = True
    color_strength: float = 0.72
    dehaze_strength: float = 0.55
    upscale_backend: str = "spandrel"  # "spandrel" or "lanczos_fallback"
    upscale_weights_path: Path | None = None
    pre_upscale_width: int | None = 960
    tile_size: int = 320
    tile_overlap: int = 24
    chunk_frames: int = 120
    crf: int = 16


def _config_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _checkpoint_valid(ckpt_path: Path, artifact_path: Path, expected_key: str) -> dict[str, Any] | None:
    if not ckpt_path.exists() or not artifact_path.exists() or artifact_path.stat().st_size == 0:
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("cache_key") != expected_key:
        return None
    if data.get("status") != "completed":
        return None
    return data


def _write_checkpoint(ckpt_path: Path, payload: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(ckpt_path)


class SpandrelTileUpscaler:
    """Local PyTorch/Spandrel tiled image super-resolution with automatic 8 GB VRAM management."""

    def __init__(
        self,
        *,
        weights_path: Path,
        tile_size: int = 320,
        tile_overlap: int = 24,
        prefer_cuda: bool = True,
    ) -> None:
        import spandrel  # type: ignore[import-untyped]
        import torch

        self._torch = torch
        self.weights_path = weights_path.resolve()
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.use_cuda = bool(prefer_cuda and torch.cuda.is_available())
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.use_half = self.use_cuda
        if self.use_cuda:
            torch.backends.cudnn.benchmark = True

        descriptor = spandrel.ModelLoader(device=self.device).load_from_file(str(self.weights_path))
        self.scale = int(getattr(descriptor, "scale", 4))
        self.model = descriptor.model.eval().to(self.device)
        if self.use_half:
            self.model = self.model.half()
        self.peak_vram_mb = 0.0
        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def upscale_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        """Upscale a single uint8 BGR image using overlapping tiles to cap VRAM usage."""
        torch = self._torch
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape
        out_h, out_w = h * self.scale, w * self.scale

        # If image fits within a single tile, run directly.
        if h <= self.tile_size and w <= self.tile_size:
            tensor = (
                torch.from_numpy(img_rgb)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.float16 if self.use_half else torch.float32)
                / 255.0
            )
            with torch.inference_mode():
                out = self.model(tensor).clamp(0.0, 1.0)
            out_np = (
                out.squeeze(0).permute(1, 2, 0).float().cpu().numpy() * 255.0 + 0.5
            ).astype(np.uint8)
            self._update_peak_vram()
            return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        output = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w, 1), dtype=np.float32)

        step = max(16, self.tile_size - self.tile_overlap * 2)
        ys = list(range(0, h, step))
        xs = list(range(0, w, step))

        with torch.inference_mode():
            for y0 in ys:
                y1 = min(h, y0 + self.tile_size)
                y0_adj = max(0, y1 - self.tile_size)
                for x0 in xs:
                    x1 = min(w, x0 + self.tile_size)
                    x0_adj = max(0, x1 - self.tile_size)

                    tile = img_rgb[y0_adj:y1, x0_adj:x1]
                    tensor = (
                        torch.from_numpy(tile)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(
                            device=self.device,
                            dtype=torch.float16 if self.use_half else torch.float32,
                        )
                        / 255.0
                    )
                    pred = self.model(tensor).clamp(0.0, 1.0)
                    pred_np = pred.squeeze(0).permute(1, 2, 0).float().cpu().numpy()

                    oy0, oy1 = y0_adj * self.scale, y1 * self.scale
                    ox0, ox1 = x0_adj * self.scale, x1 * self.scale

                    # Smooth feather mask at overlaps to avoid any tile seam.
                    th, tw = oy1 - oy0, ox1 - ox0
                    mask_y = np.ones((th, 1), dtype=np.float32)
                    mask_x = np.ones((1, tw), dtype=np.float32)
                    ov = self.tile_overlap * self.scale
                    if ov > 1:
                        ramp = np.linspace(0.05, 1.0, min(ov, th // 2), dtype=np.float32)
                        if y0_adj > 0:
                            mask_y[: len(ramp), 0] = ramp
                        if y1 < h:
                            mask_y[-len(ramp) :, 0] = ramp[::-1]
                        ramp_x = np.linspace(0.05, 1.0, min(ov, tw // 2), dtype=np.float32)
                        if x0_adj > 0:
                            mask_x[0, : len(ramp_x)] = ramp_x
                        if x1 < w:
                            mask_x[0, -len(ramp_x) :] = ramp_x[::-1]
                    tile_mask = (mask_y * mask_x)[:, :, None]

                    output[oy0:oy1, ox0:ox1] += pred_np * tile_mask
                    weight[oy0:oy1, ox0:ox1] += tile_mask

        self._update_peak_vram()
        merged = np.clip(output / np.maximum(weight, 1e-6), 0.0, 1.0)
        merged_u8 = (merged * 255.0 + 0.5).astype(np.uint8)
        return cv2.cvtColor(merged_u8, cv2.COLOR_RGB2BGR)

    def _update_peak_vram(self) -> None:
        if self.use_cuda:
            peak_bytes = float(self._torch.cuda.max_memory_allocated(self.device))
            self.peak_vram_mb = max(self.peak_vram_mb, peak_bytes / (1024.0 * 1024.0))

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.use_cuda:
            self._torch.cuda.empty_cache()


def _extract_lossless_wav(video_path: Path, wav_path: Path, sample_rate: int = 48000) -> list[str]:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)
    return cmd


def _audio_correlation(wav_a: Path, wav_b: Path) -> dict[str, float]:
    """Verify workprint audio preservation via normalized waveform correlation."""
    def _read_mono(p: Path) -> np.ndarray:
        with wave.open(str(p), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            nch = wf.getnchannels()
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        return arr

    a = _read_mono(wav_a)
    b = _read_mono(wav_b)
    n = min(len(a), len(b))
    if n < 100:
        return {"correlation": 0.0, "sample_delta": float(abs(len(a) - len(b)))}
    a_seg = a[:n] - a[:n].mean()
    b_seg = b[:n] - b[:n].mean()
    denom = float(np.linalg.norm(a_seg) * np.linalg.norm(b_seg))
    corr = float(np.dot(a_seg, b_seg) / denom) if denom > 1e-6 else 1.0
    return {
        "correlation": round(corr, 6),
        "samples_a": len(a),
        "samples_b": len(b),
        "sample_delta": int(abs(len(a) - len(b))),
    }


def _compute_reference_lab_stats(ref_paths: list[Path]) -> dict[str, np.ndarray]:
    """Compute CIELAB mean and std over active (non-black-bar) pixels across master references."""
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for p in ref_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        mask = lab[:, :, 0] > 8.0
        if int(mask.sum()) < 200:
            mask = np.ones(lab.shape[:2], dtype=bool)
        pixels = lab[mask]
        means.append(pixels.mean(axis=0))
        stds.append(np.maximum(pixels.std(axis=0), 1.0))

    if not means:
        raise ValueError("No valid reference frames could be loaded for colour restoration")

    return {
        "mean": np.mean(means, axis=0).astype(np.float32),
        "std": np.mean(stds, axis=0).astype(np.float32),
    }


def _apply_reference_color_grade(
    frame_bgr: np.ndarray,
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    ema_mean: np.ndarray | None,
    ema_std: np.ndarray | None,
    ema_p2: float | None,
    ema_p98: float | None,
    *,
    color_strength: float,
    dehaze_strength: float,
    ema_alpha: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Apply smooth, temporally-stable dehaze + reference-guided CIELAB colour restoration."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]

    # Mask active content (avoid black pillarbox/letterbox margins polluting statistics).
    active = l_chan > 10.0
    if int(active.sum()) < 500:
        active = np.ones_like(l_chan, dtype=bool)

    pixels = lab[active]
    cur_mean = pixels.mean(axis=0)
    cur_std = np.maximum(pixels.std(axis=0), 1.0)
    cur_p2 = float(np.percentile(pixels[:, 0], 2.0))
    cur_p98 = float(np.percentile(pixels[:, 0], 98.0))

    if ema_mean is None or ema_std is None or ema_p2 is None or ema_p98 is None:
        sm_mean, sm_std, sm_p2, sm_p98 = cur_mean, cur_std, cur_p2, cur_p98
    else:
        sm_mean = (1.0 - ema_alpha) * ema_mean + ema_alpha * cur_mean
        sm_std = (1.0 - ema_alpha) * ema_std + ema_alpha * cur_std
        sm_p2 = (1.0 - ema_alpha) * ema_p2 + ema_alpha * cur_p2
        sm_p98 = (1.0 - ema_alpha) * ema_p98 + ema_alpha * cur_p98

    # 1. Gentle black-level dehaze (pulls lifted VHS haze down toward deep cinema shadows).
    span = max(25.0, sm_p98 - sm_p2)
    target_low = max(4.0, float(ref_mean[0]) - 1.75 * float(ref_std[0]))
    target_high = min(245.0, float(ref_mean[0]) + 2.0 * float(ref_std[0]))
    dehazed_l = (l_chan - sm_p2) / span * (target_high - target_low) + target_low
    dehazed_l = np.clip(dehazed_l, 0.0, 255.0)
    blended_l = (1.0 - dehaze_strength) * l_chan + dehaze_strength * dehazed_l

    # 2. Reference-guided CIELAB chromaticity transfer (neutralizes yellow-green haze cast).
    graded = lab.copy()
    graded[:, :, 0] = blended_l
    for c in (1, 2):
        ratio = np.clip(ref_std[c] / max(float(sm_std[c]), 1.0), 0.45, 1.85)
        transferred = (lab[:, :, c] - sm_mean[c]) * ratio + ref_mean[c]
        graded[:, :, c] = (1.0 - color_strength) * lab[:, :, c] + color_strength * transferred

    # Also nudge luminance distribution gently toward reference without crushing performance detail.
    l_ratio = np.clip(ref_std[0] / max(float(sm_std[0]), 1.0), 0.70, 1.45)
    l_ref_matched = (graded[:, :, 0] - sm_mean[0]) * l_ratio + ref_mean[0]
    graded[:, :, 0] = (1.0 - color_strength * 0.35) * graded[:, :, 0] + (
        color_strength * 0.35
    ) * l_ref_matched

    graded = np.clip(graded, 0.0, 255.0)

    # Keep true black pillarbox margins clean black.
    pillar_mask = l_chan <= 6.0
    graded[pillar_mask, 0] = l_chan[pillar_mask]
    graded[pillar_mask, 1] = 128.0
    graded[pillar_mask, 2] = 128.0

    out_bgr = cv2.cvtColor(graded.astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out_bgr, sm_mean, sm_std, sm_p2, sm_p98


def _open_ffmpeg_writer(
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: int,
    crf: int,
    preset: str = "medium",
) -> subprocess.Popen[bytes]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _run_stage2_upscale_chunked(
    *,
    input_video: Path,
    output_video: Path,
    chunks_dir: Path,
    cfg: RestorationConfig,
) -> dict[str, Any]:
    """Run Stage 2 upscaling in resumable frame chunks with peak VRAM telemetry."""
    t0 = time.perf_counter()
    chunks_dir.mkdir(parents=True, exist_ok=True)
    expected_frames = round(cfg.duration_seconds * cfg.target_fps)

    if cfg.upscale_backend == "lanczos_fallback":
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(input_video),
            "-vf",
            f"scale={cfg.target_width}:{cfg.target_height}:flags=lanczos,unsharp=3:3:0.35:3:3:0.0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(cfg.crf),
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "cfr",
            "-r",
            str(cfg.target_fps),
            str(output_video),
        ]
        subprocess.run(cmd, check=True)
        return {
            "backend": "lanczos_fallback",
            "frames_processed": expected_frames,
            "peak_vram_mb": 0.0,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "command": cmd,
        }

    if cfg.upscale_weights_path is None or not cfg.upscale_weights_path.exists():
        raise FileNotFoundError(
            f"Spandrel upscale weights not found: {cfg.upscale_weights_path}"
        )

    upscaler = SpandrelTileUpscaler(
        weights_path=cfg.upscale_weights_path,
        tile_size=cfg.tile_size,
        tile_overlap=cfg.tile_overlap,
        prefer_cuda=True,
    )

    cap = cv2.VideoCapture(str(input_video))
    chunk_paths: list[Path] = []
    chunk_idx = 0
    frame_cursor = 0
    chunks_resumed = 0
    chunks_computed = 0

    try:
        while frame_cursor < expected_frames:
            chunk_len = min(cfg.chunk_frames, expected_frames - frame_cursor)
            chunk_mp4 = chunks_dir / f"upscale_chunk_{chunk_idx:03d}.mp4"
            chunk_ckpt = chunks_dir / f"upscale_chunk_{chunk_idx:03d}.json"
            chunk_key = _config_hash(
                {
                    "input_sha": compute_sha256(input_video)[:16],
                    "weights": str(cfg.upscale_weights_path.name),
                    "chunk_idx": chunk_idx,
                    "chunk_len": chunk_len,
                    "pre_w": cfg.pre_upscale_width,
                    "target": [cfg.target_width, cfg.target_height],
                }
            )
            if _checkpoint_valid(chunk_ckpt, chunk_mp4, chunk_key) is not None:
                # Skip forward in VideoCapture to keep aligned with completed chunk.
                for _ in range(chunk_len):
                    cap.read()
                chunk_paths.append(chunk_mp4)
                chunks_resumed += 1
                frame_cursor += chunk_len
                chunk_idx += 1
                continue

            c_start = time.perf_counter()
            writer = _open_ffmpeg_writer(
                chunk_mp4,
                width=cfg.target_width,
                height=cfg.target_height,
                fps=cfg.target_fps,
                crf=cfg.crf,
                preset="medium",
            )
            assert writer.stdin is not None
            written = 0
            for _ in range(chunk_len):
                ok, frame = cap.read()
                if not ok:
                    break
                if cfg.pre_upscale_width is not None and frame.shape[1] > cfg.pre_upscale_width:
                    scale_r = cfg.pre_upscale_width / float(frame.shape[1])
                    pre_h = round(frame.shape[0] * scale_r / 2.0) * 2
                    work_frame = cv2.resize(
                        frame,
                        (cfg.pre_upscale_width, pre_h),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    work_frame = frame

                ai_up = upscaler.upscale_bgr(work_frame)
                ai_resized = cv2.resize(
                    ai_up,
                    (cfg.target_width, cfg.target_height),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                # Subtle 8% blend with Lanczos original preserves organic practical puppet texture.
                orig_resized = cv2.resize(
                    frame,
                    (cfg.target_width, cfg.target_height),
                    interpolation=cv2.INTER_LANCZOS4,
                )
                blended = cv2.addWeighted(ai_resized, 0.92, orig_resized, 0.08, 0.0)
                writer.stdin.write(blended.tobytes())
                written += 1

            writer.stdin.close()
            rc = writer.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg writer failed on upscale chunk {chunk_idx} (rc={rc})")

            _write_checkpoint(
                chunk_ckpt,
                {
                    "status": "completed",
                    "cache_key": chunk_key,
                    "chunk_idx": chunk_idx,
                    "frames": written,
                    "runtime_seconds": round(time.perf_counter() - c_start, 3),
                    "peak_vram_mb": round(upscaler.peak_vram_mb, 2),
                },
            )
            chunk_paths.append(chunk_mp4)
            chunks_computed += 1
            frame_cursor += written
            chunk_idx += 1
            if written < chunk_len:
                break
    finally:
        cap.release()
        peak_vram = round(upscaler.peak_vram_mb, 2)
        device_str = str(upscaler.device)
        upscaler.close()

    # Concatenate completed chunks losslessly (stream copy).
    concat_list = chunks_dir / "concat_chunks.txt"
    concat_lines = [f"file '{p.resolve().as_posix()}'" for p in chunk_paths]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    concat_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(output_video),
    ]
    subprocess.run(concat_cmd, check=True)

    return {
        "backend": "spandrel",
        "weights": cfg.upscale_weights_path.name,
        "device": device_str,
        "frames_processed": frame_cursor,
        "chunks_total": len(chunk_paths),
        "chunks_computed": chunks_computed,
        "chunks_resumed": chunks_resumed,
        "peak_vram_mb": peak_vram,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def _generate_before_after_comparison(
    *,
    before_video: Path,
    after_video: Path,
    comparison_mp4: Path,
    keyframes_dir: Path,
    duration_seconds: float,
    target_fps: int,
    panel_width: int = 960,
    panel_height: int = 540,
) -> dict[str, Any]:
    """Generate separate side-by-side before/after comparison video and PNG keyframe pairs."""
    keyframes_dir.mkdir(parents=True, exist_ok=True)
    comparison_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Use Pillow-drawn header strip baked via OpenCV -> FFmpeg so labels never depend on fontconfig.
    cap_b = cv2.VideoCapture(str(before_video))
    cap_a = cv2.VideoCapture(str(after_video))
    out_w = panel_width * 2
    out_h = panel_height
    tmp_video = comparison_mp4.with_suffix(".video_only.mp4")
    writer = _open_ffmpeg_writer(
        tmp_video,
        width=out_w,
        height=out_h,
        fps=target_fps,
        crf=18,
        preset="fast",
    )
    assert writer.stdin is not None

    expected_frames = round(duration_seconds * target_fps)
    keyframe_indices = {
        min(expected_frames - 1, round(frac * expected_frames))
        for frac in (0.08, 0.30, 0.55, 0.80)
    }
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
            cv2.rectangle(rb, (10, 10), (310, 46), (0, 0, 0), -1)
            cv2.putText(
                rb,
                "BEFORE: ORIGINAL WORKPRINT",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(ra, (10, 10), (305, 46), (0, 0, 0), -1)
            cv2.putText(
                ra,
                "AFTER: AI RESTORED (A)",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (120, 255, 160),
                2,
                cv2.LINE_AA,
            )
            side = np.hstack([rb, ra])
            writer.stdin.write(side.tobytes())
            if idx in keyframe_indices:
                kf_path = keyframes_dir / f"A_compare_frame_{idx:04d}.png"
                cv2.imwrite(str(kf_path), side)
                saved_keyframes.append(str(kf_path.resolve()))
            idx += 1
    finally:
        cap_b.release()
        cap_a.release()
        writer.stdin.close()
        rc = writer.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg comparison writer failed (rc={rc})")

    # Mux with original audio from after_video so reviewer can hear workprint audio too.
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


def run_restoration_pipeline(cfg: RestorationConfig) -> dict[str, Any]:
    """Execute all reversible restoration stages for Sequence A with checkpoint/resume."""
    pipeline_start = time.perf_counter()
    stages_dir = cfg.output_dir / "stages"
    ckpt_dir = cfg.output_dir / "checkpoints"
    cmp_dir = cfg.output_dir / "comparisons"
    stages_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stage0_video = stages_dir / "stage0_source.mp4"
    stage0_audio = stages_dir / "stage0_audio.wav"
    stage1_video = stages_dir / "stage1_denoised.mp4"
    stage2_video = stages_dir / "stage2_upscaled.mp4"
    stage3_video = stages_dir / "stage3_color_restored.mp4"
    final_video = cfg.output_dir / "A-restored.mp4"
    comparison_mp4 = cmp_dir / "A-before-after-side-by-side.mp4"

    for out_p in (
        stage0_video,
        stage0_audio,
        stage1_video,
        stage2_video,
        stage3_video,
        final_video,
        comparison_mp4,
    ):
        validate_output_path_not_source(out_p, [cfg.source_path])

    source_hash_prefix = compute_sha256(cfg.source_path)[:16]
    stage_reports: dict[str, Any] = {}

    # --- Stage 0: Bounded CFR extraction + lossless original workprint audio ---
    s0_key = _config_hash(
        {
            "src": source_hash_prefix,
            "start": cfg.start_seconds,
            "dur": cfg.duration_seconds,
            "fps": cfg.target_fps,
            "ar": cfg.audio_sample_rate,
        }
    )
    s0_ckpt = ckpt_dir / "stage0.json"
    existing_s0 = _checkpoint_valid(s0_ckpt, stage0_video, s0_key)
    if existing_s0 is not None and stage0_audio.exists():
        stage_reports["stage0_extract"] = {**existing_s0, "resumed_from_checkpoint": True}
    else:
        t0 = time.perf_counter()
        extract_rec = extract_bounded_cfr_clip(
            source_path=cfg.source_path,
            output_path=stage0_video,
            start_seconds=cfg.start_seconds,
            duration_seconds=cfg.duration_seconds,
            target_fps=cfg.target_fps,
            audio_sample_rate=cfg.audio_sample_rate,
            crf=14,
        )
        wav_cmd = _extract_lossless_wav(stage0_video, stage0_audio, cfg.audio_sample_rate)
        s0_data = {
            "status": "completed",
            "cache_key": s0_key,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
            "extract_record": extract_rec,
            "wav_command": wav_cmd,
        }
        _write_checkpoint(s0_ckpt, s0_data)
        stage_reports["stage0_extract"] = {**s0_data, "resumed_from_checkpoint": False}

    # --- Stage 1: Conditional deinterlace + gentle temporal/spatial denoise ---
    s1_key = _config_hash({"s0": s0_key, "stage": "denoise_v1"})
    s1_ckpt = ckpt_dir / "stage1.json"
    existing_s1 = _checkpoint_valid(s1_ckpt, stage1_video, s1_key)
    if existing_s1 is not None:
        stage_reports["stage1_denoise"] = {**existing_s1, "resumed_from_checkpoint": True}
    else:
        t0 = time.perf_counter()
        idet = detect_interlacing(
            cfg.source_path,
            start_seconds=cfg.start_seconds,
            duration_seconds=min(10.0, cfg.duration_seconds),
        )
        filters: list[str] = []
        if idet["is_interlaced"]:
            filters.append("bwdif=mode=send_frame:parity=auto:deint=interlaced")
        filters.extend(
            [
                "deblock=filter=weak:block=8",
                "atadenoise=0a=0.02:0b=0.04:1a=0.02:1b=0.04:2a=0.02:2b=0.04:s=5",
                "hqdn3d=1.6:1.4:3.2:2.8",
            ]
        )
        vf = ",".join(filters)
        cmd_s1 = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(stage0_video),
            "-vf",
            vf,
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
            str(cfg.target_fps),
            str(stage1_video),
        ]
        subprocess.run(cmd_s1, check=True)
        s1_data = {
            "status": "completed",
            "cache_key": s1_key,
            "deinterlace_applied": bool(idet["is_interlaced"]),
            "idet": idet,
            "filter_chain": vf,
            "command": cmd_s1,
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        }
        _write_checkpoint(s1_ckpt, s1_data)
        stage_reports["stage1_denoise"] = {**s1_data, "resumed_from_checkpoint": False}

    # --- Stage 2: Local AI super-resolution (chunked + checkpointed) ---
    s2_key = _config_hash(
        {
            "s1": s1_key,
            "backend": cfg.upscale_backend,
            "weights": cfg.upscale_weights_path.name if cfg.upscale_weights_path else None,
            "pre_w": cfg.pre_upscale_width,
            "size": [cfg.target_width, cfg.target_height],
        }
    )
    s2_ckpt = ckpt_dir / "stage2.json"
    existing_s2 = _checkpoint_valid(s2_ckpt, stage2_video, s2_key)
    if existing_s2 is not None:
        stage_reports["stage2_upscale"] = {**existing_s2, "resumed_from_checkpoint": True}
    else:
        s2_metrics = _run_stage2_upscale_chunked(
            input_video=stage1_video,
            output_video=stage2_video,
            chunks_dir=stages_dir / "stage2_chunks",
            cfg=cfg,
        )
        s2_data = {"status": "completed", "cache_key": s2_key, **s2_metrics}
        _write_checkpoint(s2_ckpt, s2_data)
        stage_reports["stage2_upscale"] = {**s2_data, "resumed_from_checkpoint": False}

    # --- Stage 3: Separate reversible reference-guided colour restoration ---
    active_video_for_mux = stage2_video
    if cfg.enable_color_restore and cfg.reference_frame_paths:
        ref_hashes = [compute_sha256(p)[:12] for p in cfg.reference_frame_paths if p.exists()]
        s3_key = _config_hash(
            {
                "s2": s2_key,
                "refs": ref_hashes,
                "color_strength": cfg.color_strength,
                "dehaze_strength": cfg.dehaze_strength,
            }
        )
        s3_ckpt = ckpt_dir / "stage3.json"
        existing_s3 = _checkpoint_valid(s3_ckpt, stage3_video, s3_key)
        if existing_s3 is not None:
            stage_reports["stage3_color_restore"] = {**existing_s3, "resumed_from_checkpoint": True}
        else:
            t0 = time.perf_counter()
            ref_stats = _compute_reference_lab_stats(cfg.reference_frame_paths)
            ref_mean = ref_stats["mean"]
            ref_std = ref_stats["std"]

            cap = cv2.VideoCapture(str(stage2_video))
            writer = _open_ffmpeg_writer(
                stage3_video,
                width=cfg.target_width,
                height=cfg.target_height,
                fps=cfg.target_fps,
                crf=cfg.crf,
                preset="medium",
            )
            assert writer.stdin is not None
            ema_mean: np.ndarray | None = None
            ema_std: np.ndarray | None = None
            ema_p2: float | None = None
            ema_p98: float | None = None
            count = 0
            expected_frames = round(cfg.duration_seconds * cfg.target_fps)
            try:
                while count < expected_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    graded, ema_mean, ema_std, ema_p2, ema_p98 = _apply_reference_color_grade(
                        frame,
                        ref_mean,
                        ref_std,
                        ema_mean,
                        ema_std,
                        ema_p2,
                        ema_p98,
                        color_strength=cfg.color_strength,
                        dehaze_strength=cfg.dehaze_strength,
                    )
                    writer.stdin.write(graded.tobytes())
                    count += 1
            finally:
                cap.release()
                writer.stdin.close()
                rc = writer.wait()
                if rc != 0:
                    raise RuntimeError(f"FFmpeg writer failed in Stage 3 colour restore (rc={rc})")

            s3_data = {
                "status": "completed",
                "cache_key": s3_key,
                "frames_graded": count,
                "reference_frames": [str(p.resolve()) for p in cfg.reference_frame_paths],
                "reference_lab_mean": [round(float(x), 3) for x in ref_mean],
                "reference_lab_std": [round(float(x), 3) for x in ref_std],
                "color_strength": cfg.color_strength,
                "dehaze_strength": cfg.dehaze_strength,
                "runtime_seconds": round(time.perf_counter() - t0, 3),
            }
            _write_checkpoint(s3_ckpt, s3_data)
            stage_reports["stage3_color_restore"] = {**s3_data, "resumed_from_checkpoint": False}
        active_video_for_mux = stage3_video
    else:
        stage_reports["stage3_color_restore"] = {"status": "skipped", "enabled": False}

    # --- Stage 4: Final mux with untouched original workprint audio + separate comparison ---
    expected_samples = round(cfg.duration_seconds * cfg.audio_sample_rate)
    expected_frames = round(cfg.duration_seconds * cfg.target_fps)
    mux_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(active_video_for_mux),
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

    # Verify exact CFR output and audio preservation against Stage 0 original workprint audio.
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
    comparison_info = _generate_before_after_comparison(
        before_video=stage0_video,
        after_video=final_video,
        comparison_mp4=comparison_mp4,
        keyframes_dir=cmp_dir / "keyframes_a",
        duration_seconds=cfg.duration_seconds,
        target_fps=cfg.target_fps,
        panel_width=cmp_panel_w,
        panel_height=cmp_panel_h,
    )

    report = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "ffmpeg_version": get_tool_version("ffmpeg"),
        "config": asdict(cfg),
        "stages": stage_reports,
        "mux_command": mux_cmd,
        "cfr_verification": cfr_verify,
        "audio_verification": audio_verify,
        "comparison": comparison_info,
        "artifacts": {
            "stage0_source": str(stage0_video.resolve()),
            "stage0_audio_wav": str(stage0_audio.resolve()),
            "stage1_denoised": str(stage1_video.resolve()),
            "stage2_upscaled": str(stage2_video.resolve()),
            "stage3_color_restored": str(stage3_video.resolve()),
            "final_restored": str(final_video.resolve()),
            "before_after_comparison": str(comparison_mp4.resolve()),
        },
        "total_runtime_seconds": round(time.perf_counter() - pipeline_start, 3),
    }
    report_path = cfg.output_dir / "restoration-report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report
