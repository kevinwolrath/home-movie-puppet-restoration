"""Smoke 09 (Issue #15): Research-led reconstruction benchmark architecture and runners.

Implements the revised multi-method comparative benchmark on the Emperor's funeral
sequence (Director's Cut 727-729s, midpoint 728.0s / frame 360):
- TAPE (WACV 2024): native same-video reference retrieval vs experimental cross-scene master adaptation.
- SeedVR2 (ICLR 2026): native ComfyUI temporal restoration (3B INT8 low-memory + optional 7B INT8 offload).
- Complete Character Keyframe + Local EbSynth-Style Propagation: layered background/character/prop
  assembly from SHA-256-verified corrected catalogue assets, preserved unknown regions, human keyframe
  approval gate, DIS optical flow motion guides, Sobel structural edge guides, forward-backward
  occlusion masks, and bidirectional temporal blending.
- VACE (ICCV 2025): native ComfyUI WanVaceToVideo conditioned on verified references, source video,
  puppet/prop masks, and non-human structural guidance (1.3B low-memory + 14B GGUF CPU offload).
- MoCha (CVPR 2026): explicitly tracked as deferred research comparator (AGPL-3.0, 14B Wan2.1).

Strictly local-only (Windows RTX 4070 8 GB), no paid APIs, no external media uploads, and never
fabricates GPU rendering/inference results when prepared in CPU-only readiness mode.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.media import (
    compute_sha256,
    count_video_frames_ffprobe,
    probe_media,
    validate_output_path_not_source,
)

DEFAULT_CANVAS_SIZE: tuple[int, int] = (1920, 808)

DEFAULT_APPROVAL_GATES: dict[str, Any] = {
    "keyframe_approved_for_propagation": False,
    "approved_for_2s_reconstruction": False,
    "approved_for_5s_reconstruction": False,
    "approved_for_30s_reconstruction": False,
    "restoration_diagnostic_clips_permitted": True,
    "automated_metrics_are_screening_only": True,
    "human_visual_review_required": True,
    "approved_method_id": None,
    "reviewer_notes": "",
}


@dataclass(frozen=True)
class BenchmarkIntervalSpec:
    """Exact rational timing specification for the Smoke 09 benchmark interval (REQ-01)."""

    target_dc_timestamp_seconds: Fraction = Fraction(728, 1)
    interval_start_dc_seconds: Fraction = Fraction(727, 1)
    interval_end_dc_seconds: Fraction = Fraction(729, 1)
    clip_start_dc_seconds: Fraction = Fraction(713, 1)
    fps: Fraction = Fraction(24, 1)

    @property
    def target_frame_index(self) -> int:
        val = (self.target_dc_timestamp_seconds - self.clip_start_dc_seconds) * self.fps
        if val.denominator != 1:
            raise ValueError(f"Non-integer target frame index: {val}")
        return int(val)

    @property
    def interval_start_frame(self) -> int:
        val = (self.interval_start_dc_seconds - self.clip_start_dc_seconds) * self.fps
        if val.denominator != 1:
            raise ValueError(f"Non-integer interval start frame: {val}")
        return int(val)

    @property
    def exact_duration_seconds(self) -> Fraction:
        return self.interval_end_dc_seconds - self.interval_start_dc_seconds

    @property
    def exact_frame_count(self) -> int:
        val = self.exact_duration_seconds * self.fps
        if val.denominator != 1:
            raise ValueError(f"Non-integer exact frame count: {val}")
        return int(val)

    @property
    def interval_end_frame_inclusive(self) -> int:
        return self.interval_start_frame + self.exact_frame_count - 1

    @property
    def midpoint_relative_index(self) -> int:
        return self.target_frame_index - self.interval_start_frame

    @property
    def padded_4n_plus_1_frame_count(self) -> int:
        n = self.exact_frame_count
        if n <= 1:
            return 1
        rem = (n - 1) % 4
        return n if rem == 0 else n + (4 - rem)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_dc_timestamp_seconds": f"{self.target_dc_timestamp_seconds.numerator}/{self.target_dc_timestamp_seconds.denominator}",
            "interval_start_dc_seconds": f"{self.interval_start_dc_seconds.numerator}/{self.interval_start_dc_seconds.denominator}",
            "interval_end_dc_seconds": f"{self.interval_end_dc_seconds.numerator}/{self.interval_end_dc_seconds.denominator}",
            "clip_start_dc_seconds": f"{self.clip_start_dc_seconds.numerator}/{self.clip_start_dc_seconds.denominator}",
            "fps_rational": f"{self.fps.numerator}/{self.fps.denominator}",
            "target_frame_index": self.target_frame_index,
            "interval_start_frame": self.interval_start_frame,
            "interval_end_frame_inclusive": self.interval_end_frame_inclusive,
            "exact_frame_count": self.exact_frame_count,
            "exact_duration_rational": f"{self.exact_duration_seconds.numerator}/{self.exact_duration_seconds.denominator}",
            "midpoint_relative_index": self.midpoint_relative_index,
            "padded_4n_plus_1_frame_count": self.padded_4n_plus_1_frame_count,
        }


def snapshot_smoke09_baselines(paths_by_key: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Record SHA-256 digests and sizes of immutable source media and prior experiment baselines."""
    snapshot: dict[str, dict[str, Any]] = {}
    for key, path in sorted(paths_by_key.items()):
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Baseline artifact missing for key '{key}': {resolved}")
        snapshot[key] = {
            "path": str(resolved),
            "sha256": compute_sha256(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    return snapshot


def assert_smoke09_baselines_unchanged(snapshot: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify every recorded source and prior baseline artifact remains bit-for-bit unchanged."""
    results: dict[str, Any] = {}
    mismatches: list[str] = []
    for key, expected in sorted(snapshot.items()):
        path = Path(expected["path"])
        if not path.exists():
            mismatches.append(f"{key}: missing at {path}")
            results[key] = {"unchanged": False, "error": "missing"}
            continue
        actual_sha = compute_sha256(path)
        ok = actual_sha == expected["sha256"]
        results[key] = {
            "path": str(path),
            "expected_sha256": expected["sha256"],
            "actual_sha256": actual_sha,
            "unchanged": ok,
        }
        if not ok:
            mismatches.append(f"{key}: hash mismatch (expected {expected['sha256']}, got {actual_sha})")
    if mismatches:
        raise ValueError("Source or baseline integrity check failed (modified/tampered): " + "; ".join(mismatches))
    return {"all_unchanged": True, "checked_count": len(results), "artifacts": results}


def extract_benchmark_interval_with_audio(
    *,
    source_video: Path,
    interval_spec: BenchmarkIntervalSpec,
    output_dir: Path,
    target_canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE,
) -> dict[str, Any]:
    """Extract the exact contiguous 2s benchmark interval, frames, target midpoint still, and aligned original audio (REQ-01)."""
    source_video = Path(source_video).resolve()
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")

    output_dir = Path(output_dir).resolve()
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    interval_clip = output_dir / "interval_727_729_2s.mp4"
    target_frame_path = output_dir / f"target_frame_{interval_spec.target_frame_index:04d}.png"
    validate_output_path_not_source(interval_clip, [source_video])
    validate_output_path_not_source(target_frame_path, [source_video])

    clip_offset_s = float(interval_spec.interval_start_dc_seconds - interval_spec.clip_start_dc_seconds)
    duration_s = float(interval_spec.exact_duration_seconds)
    fps_str = f"{interval_spec.fps.numerator}/{interval_spec.fps.denominator}"

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{clip_offset_s:.6f}",
        "-i",
        str(source_video),
        "-t",
        f"{duration_s:.6f}",
        "-r",
        fps_str,
        "-frames:v",
        str(interval_spec.exact_frame_count),
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(interval_clip),
    ]
    subprocess.run(cmd, check=True)

    probed = probe_media(interval_clip)
    actual_frame_count = count_video_frames_ffprobe(interval_clip)
    if actual_frame_count != interval_spec.exact_frame_count:
        raise RuntimeError(
            f"Extracted interval frame count mismatch: expected {interval_spec.exact_frame_count}, got {actual_frame_count}"
        )

    # Decode exact frames resized to standardized comparison canvas
    cap = cv2.VideoCapture(str(interval_clip))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open extracted interval clip: {interval_clip}")
    frame_paths: list[str] = []
    target_w, target_h = target_canvas_size
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != target_w or frame.shape[0] != target_h:
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            abs_idx = interval_spec.interval_start_frame + idx
            fp = frames_dir / f"frame_{abs_idx:04d}.png"
            cv2.imwrite(str(fp), frame)
            frame_paths.append(str(fp))
            if idx == interval_spec.midpoint_relative_index:
                cv2.imwrite(str(target_frame_path), frame)
            idx += 1
    finally:
        cap.release()

    if len(frame_paths) != interval_spec.exact_frame_count:
        raise RuntimeError(f"Decoded {len(frame_paths)} frames, expected {interval_spec.exact_frame_count}")
    if not target_frame_path.exists():
        raise RuntimeError(f"Target midpoint frame was not written: {target_frame_path}")

    has_audio = len(probed.audio_streams) > 0
    audio_sr = probed.audio_streams[0].sample_rate if has_audio else None
    manifest = {
        "source_video": str(source_video),
        "source_sha256": compute_sha256(source_video),
        "interval_spec": interval_spec.to_dict(),
        "interval_clip_path": str(interval_clip),
        "interval_clip_sha256": compute_sha256(interval_clip),
        "target_frame_path": str(target_frame_path),
        "target_frame_sha256": compute_sha256(target_frame_path),
        "canvas_width": target_w,
        "canvas_height": target_h,
        "exact_frame_count": actual_frame_count,
        "fps_rational": fps_str,
        "duration_rational": f"{interval_spec.exact_duration_seconds.numerator}/{interval_spec.exact_duration_seconds.denominator}",
        "has_original_audio": has_audio,
        "audio_sample_rate": audio_sr,
        "frame_paths": frame_paths,
    }
    (output_dir / "interval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_default_method_registry() -> dict[str, Any]:
    """Build the verified upstream provenance, license, weights, and 8 GB feasibility registry (REQ-02)."""
    return {
        "schema_version": "1.0",
        "target_hardware": "Windows 11, NVIDIA RTX 4070 Laptop GPU (8 GB VRAM), local-only execution",
        "methods": {
            "tape": {
                "method_id": "tape",
                "display_name": "TAPE (WACV 2024 — Analogue Reference Restoration)",
                "upstream_repo": "https://github.com/miccunifi/TAPE",
                "upstream_branch": "main",
                "upstream_commit": "fb97c608a173",
                "license": "CC-BY-NC-4.0",
                "role": "restoration_comparator",
                "is_complete_reconstruction": False,
                "counts_as_runnable": True,
                "status": "registered",
                "modes": [
                    "tape_native_neighbors",
                    "tape_master_adapted",
                ],
                "required_weights": [
                    {
                        "name": "checkpoint.pth",
                        "relative_path": "TAPE/weights/checkpoint.pth",
                        "search_root": "work",
                        "url": "https://github.com/miccunifi/TAPE/releases/download/weights/checkpoint.pth",
                        "approx_size_mb": 361,
                    }
                ],
                "required_repo_dir": "TAPE",
                "hardware_feasibility_rtx4070_8gb": (
                    "Feasible via isolated Python env with spatial resize/tiling (patch_size=512, batch_size=1) "
                    "or CPU fallback; native full 1920x808 SwinUNet+CLIP exceeds 8 GB VRAM without tiling."
                ),
                "notes": (
                    "Original method retrieves clean reference frames from the same digitized videotape via CLIP RN50x4. "
                    "Cross-scene master reference adaptation is explicitly labelled experimental."
                ),
            },
            "seedvr2": {
                "method_id": "seedvr2",
                "display_name": "SeedVR2 (ICLR 2026 — Temporal Diffusion Restoration)",
                "upstream_repo": "https://github.com/IceClear/SeedVR2",
                "upstream_branch": "main",
                "upstream_commit": "dc248c05946b",
                "comfyui_native_commit": "35415ae",
                "license": "Apache-2.0",
                "role": "temporal_restoration_comparator",
                "is_complete_reconstruction": False,
                "counts_as_runnable": True,
                "status": "registered",
                "variants": ["3b_int8", "7b_int8"],
                "required_comfyui_files": ["comfy_extras/nodes_seedvr.py"],
                "required_weights": [
                    {
                        "name": "seedvr2_3b_int8_convrot.safetensors",
                        "relative_path": "hf_cache/split_files/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
                        "search_root": "models",
                        "url": "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
                        "approx_size_mb": 3400,
                        "required_for_min_run": True,
                    },
                    {
                        "name": "seedvr2_ema_vae_fp16.safetensors",
                        "relative_path": "hf_cache/split_files/vae/seedvr2_ema_vae_fp16.safetensors",
                        "search_root": "models",
                        "url": "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors",
                        "approx_size_mb": 490,
                        "required_for_min_run": True,
                    },
                    {
                        "name": "seedvr2_7b_int8_convrot.safetensors",
                        "relative_path": "hf_cache/split_files/diffusion_models/seedvr2_7b_int8_convrot.safetensors",
                        "search_root": "models",
                        "url": "https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors",
                        "approx_size_mb": 7300,
                        "required_for_min_run": False,
                    },
                ],
                "hardware_feasibility_rtx4070_8gb": (
                    "Native ComfyUI nodes (SeedVR2Preprocess, SeedVR2TemporalChunk, SeedVR2Conditioning, "
                    "SeedVR2TemporalMerge, SeedVR2PostProcessing) are already installed. 3B INT8 + --lowvram "
                    "+ temporal chunking fits 8 GB; 7B INT8 is experimental via heavy CPU offload."
                ),
                "notes": "Temporal restoration only; not identity-conditioned reconstruction.",
            },
            "keyframe_ebsynth": {
                "method_id": "keyframe_ebsynth",
                "display_name": "Complete Character Keyframe + Local EbSynth-Style Propagation (SIGGRAPH 2019)",
                "upstream_repo": "https://github.com/jamriska/ebsynth",
                "upstream_branch": "master",
                "upstream_commit": "2f5c97c0c21a",
                "license": "Public Domain (upstream core, Adobe PatchMatch patent US8861869 notice)",
                "role": "layered_keyframe_and_propagation",
                "is_complete_reconstruction": True,
                "counts_as_runnable": True,
                "status": "registered",
                "upstream_core_is_full_video_pipeline": False,
                "optional_binary": "ebsynth/ebsynth.exe",
                "required_weights": [],
                "hardware_feasibility_rtx4070_8gb": (
                    "Runs locally on CPU/GPU without large model weights. Upstream ebsynth.exe binary is optional "
                    "(MSVC/CMake not installed on host); native DIS optical-flow + Sobel edge + occlusion-aware "
                    "bidirectional patch-guided propagation pipeline runs natively in Python/OpenCV."
                ),
                "notes": (
                    "Builds complete visible character keyframe (head + neck + costume + ornaments) with independent "
                    "background and prop layers and preserved unknown regions. Requires human keyframe approval "
                    "before propagating across the 2s interval."
                ),
            },
            "vace": {
                "method_id": "vace",
                "display_name": "VACE (ICCV 2025 — Wan2.1 Reference-Conditioned Masked Video Reconstruction)",
                "upstream_repo": "https://github.com/ali-vilab/VACE",
                "upstream_branch": "main",
                "upstream_commit": "48eb44f1c4be",
                "comfyui_native_commit": "35415ae",
                "comfyui_gguf_commit": "6ea2651",
                "license": "Apache-2.0",
                "role": "reference_conditioned_reconstruction",
                "is_complete_reconstruction": True,
                "counts_as_runnable": True,
                "status": "registered",
                "variants": ["wan21_vace_1.3b_fp16", "wan21_vace_14b_gguf_offload"],
                "uses_human_skeleton_assumption": False,
                "required_comfyui_files": [
                    "comfy_extras/nodes_wan.py",
                    "custom_nodes/ComfyUI-GGUF",
                ],
                "required_weights": [
                    {
                        "name": "wan2.1_vace_1.3B_fp16.safetensors",
                        "relative_path": "hf_cache/split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors",
                        "search_root": "models",
                        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors",
                        "approx_size_mb": 2850,
                        "required_for_min_run": True,
                    },
                    {
                        "name": "wan_2.1_vae.safetensors",
                        "relative_path": "hf_cache/split_files/vae/wan_2.1_vae.safetensors",
                        "search_root": "models",
                        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
                        "approx_size_mb": 254,
                        "required_for_min_run": True,
                    },
                    {
                        "name": "umt5-xxl-encoder-Q5_K_M.gguf",
                        "relative_path": "hf_cache/umt5-xxl-encoder-Q5_K_M.gguf",
                        "search_root": "models",
                        "url": "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q5_K_M.gguf",
                        "approx_size_mb": 3954,
                        "required_for_min_run": True,
                    },
                    {
                        "name": "Wan2.1_14B_VACE-Q4_K_M.gguf",
                        "relative_path": "hf_cache/split_files/diffusion_models/Wan2.1_14B_VACE-Q4_K_M.gguf",
                        "search_root": "models",
                        "url": "https://huggingface.co/QuantStack/Wan2.1_14B_VACE-GGUF/resolve/main/Wan2.1_14B_VACE-Q4_K_M.gguf",
                        "approx_size_mb": 9800,
                        "required_for_min_run": False,
                    },
                ],
                "hardware_feasibility_rtx4070_8gb": (
                    "Native ComfyUI WanVaceToVideo + TrimVideoLatent, ComfyUI-GGUF, and umt5-xxl-encoder-Q5_K_M.gguf "
                    "are already installed. Wan2.1-VACE-1.3B fits comfortably in 8 GB VRAM with --lowvram; "
                    "14B GGUF Q4_K_M is experimental with heavy CPU offload."
                ),
                "notes": "Uses non-human edge/luminance structural guidance, puppet masks, and verified skekZok references.",
            },
            "mocha": {
                "method_id": "mocha",
                "display_name": "MoCha (CVPR 2026 — End-to-End Video Character Replacement)",
                "upstream_repo": "https://github.com/Orange-3DV-Team/MoCha",
                "upstream_branch": "main",
                "upstream_commit": "aa503085c3b9",
                "license": "AGPL-3.0",
                "role": "research_comparator_only",
                "is_complete_reconstruction": True,
                "counts_as_runnable": False,
                "status": "research_comparator_deferred",
                "required_weights": [],
                "hardware_feasibility_rtx4070_8gb": (
                    "Deferred: built on 14B Wan2.1-T2V backbone (16-24 GB VRAM native) and licensed under AGPL-3.0. "
                    "Tracked strictly as a research comparator per Issue #15 until core benchmarks complete."
                ),
                "notes": "Never silently substituted or counted as runnable/passed.",
            },
        },
    }


def validate_method_registry(registry: dict[str, Any]) -> dict[str, Any]:
    """Validate REQ-02 method registry schema and provenance requirements."""
    errors: list[str] = []
    methods = registry.get("methods")
    if not isinstance(methods, dict) or not methods:
        return {"valid": False, "errors": ["Missing or empty 'methods' dictionary"]}

    required_keys = {"tape", "seedvr2", "keyframe_ebsynth", "vace", "mocha"}
    missing = sorted(required_keys - set(methods.keys()))
    if missing:
        errors.append(f"Missing required benchmark methods: {missing}")

    required_fields = (
        "method_id",
        "upstream_repo",
        "upstream_commit",
        "license",
        "hardware_feasibility_rtx4070_8gb",
        "status",
    )
    for mid, m in methods.items():
        for field in required_fields:
            if not m.get(field):
                errors.append(f"Method '{mid}' missing required provenance field '{field}'")
    if "mocha" in methods and methods["mocha"].get("counts_as_runnable") is not False:
        errors.append("MoCha must remain counts_as_runnable=False unless runnable 8GB availability is explicitly approved")

    return {"valid": len(errors) == 0, "errors": errors, "method_count": len(methods)}


def _find_weight_file(name: str, search_root: Path, preferred_rel: str) -> Path | None:
    preferred = search_root / preferred_rel
    if preferred.exists():
        return preferred
    if search_root.exists():
        for candidate in search_root.rglob(name):
            if candidate.is_file():
                return candidate
    return None


def audit_local_dependencies(
    *,
    comfyui_dir: Path,
    models_dir: Path,
    work_dir: Path,
    method_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU-only audit of installed ComfyUI nodes, downloaded model weights, repos, and optional binaries (REQ-02)."""
    registry = method_registry or build_default_method_registry()
    comfyui_dir = Path(comfyui_dir)
    models_dir = Path(models_dir)
    work_dir = Path(work_dir)

    method_reports: dict[str, Any] = {}
    for mid, spec in registry["methods"].items():
        if mid == "mocha":
            method_reports[mid] = {
                "method_id": mid,
                "status": "research_comparator_deferred",
                "available_for_gpu_run": False,
                "counts_as_runnable": False,
                "missing_items": [],
                "present_items": [],
                "reason": spec["hardware_feasibility_rtx4070_8gb"],
            }
            continue

        present_items: list[dict[str, Any]] = []
        missing_items: list[dict[str, Any]] = []
        optional_missing: list[dict[str, Any]] = []

        # Check ComfyUI files/nodes
        for rel in spec.get("required_comfyui_files", []):
            p = comfyui_dir / rel
            if p.exists():
                present_items.append({"kind": "comfyui_component", "path": str(p)})
            else:
                missing_items.append({"kind": "comfyui_component", "expected_path": str(p)})

        # Check required repo dir (TAPE)
        if spec.get("required_repo_dir"):
            repo_p = work_dir / spec["required_repo_dir"]
            if (repo_p / "real_world_inference.py").exists():
                present_items.append({"kind": "upstream_repo", "path": str(repo_p)})
            else:
                missing_items.append(
                    {
                        "kind": "upstream_repo",
                        "expected_path": str(repo_p),
                        "url": spec["upstream_repo"],
                        "commit": spec["upstream_commit"],
                    }
                )

        # Check model weights
        for w in spec.get("required_weights", []):
            root = work_dir if w.get("search_root") == "work" else models_dir
            found = _find_weight_file(w["name"], root, w["relative_path"])
            req_min = bool(w.get("required_for_min_run", True))
            if found is not None:
                size_mb = round(found.stat().st_size / (1024 * 1024), 1)
                present_items.append(
                    {
                        "kind": "weight",
                        "name": w["name"],
                        "path": str(found),
                        "size_mb": size_mb,
                    }
                )
            else:
                entry = {
                    "kind": "weight",
                    "name": w["name"],
                    "expected_path": str(root / w["relative_path"]),
                    "url": w.get("url", ""),
                    "approx_size_mb": w.get("approx_size_mb"),
                    "required_for_min_run": req_min,
                }
                if req_min:
                    missing_items.append(entry)
                else:
                    optional_missing.append(entry)

        if mid == "keyframe_ebsynth":
            opt_bin = work_dir / spec["optional_binary"]
            bin_present = opt_bin.exists()
            if bin_present:
                present_items.append({"kind": "optional_binary", "name": "ebsynth.exe", "path": str(opt_bin)})
            else:
                optional_missing.append(
                    {
                        "kind": "optional_binary",
                        "name": "ebsynth.exe",
                        "expected_path": str(opt_bin),
                        "url": "https://ebsynth.com/",
                        "note": "Optional upstream PatchMatch binary; native Python/OpenCV DIS-flow patch propagation runs without it.",
                    }
                )
            method_reports[mid] = {
                "method_id": mid,
                "status": "ready_cpu_or_gpu",
                "available_for_gpu_run": True,
                "native_pipeline_ready": True,
                "external_ebsynth_binary_present": bin_present,
                "upstream_core_is_full_video_pipeline": False,
                "present_items": present_items,
                "missing_items": missing_items,
                "optional_missing_items": optional_missing,
            }
            continue

        available = len(missing_items) == 0
        method_reports[mid] = {
            "method_id": mid,
            "status": "ready_for_gpu_run" if available else "unavailable_missing_dependencies",
            "available_for_gpu_run": available,
            "present_items": present_items,
            "missing_items": missing_items,
            "optional_missing_items": optional_missing,
        }

    return {
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "comfyui_dir": str(comfyui_dir),
        "models_dir": str(models_dir),
        "work_dir": str(work_dir),
        "methods": method_reports,
    }


def build_tape_execution_plans(
    *,
    interval_clip_path: Path,
    frame_paths: list[Path],
    master_reference_paths: list[Path],
    tape_repo_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    patch_size: int = 512,
    num_input_frames: int = 5,
    num_reference_frames: int = 5,
) -> dict[str, Any]:
    """Prepare TAPE native neighboring-frame retrieval and experimental cross-scene master adaptation plans (REQ-03)."""
    if not frame_paths:
        raise ValueError("frame_paths must be non-empty for TAPE execution plan")
    if not master_reference_paths:
        raise ValueError("master_reference_paths must be non-empty for TAPE master-adapted plan")

    output_dir = Path(output_dir).resolve()
    native_dir = output_dir / "tape_native_neighbors"
    adapted_dir = output_dir / "tape_master_adapted"
    adapted_frames_dir = adapted_dir / "input_frames"
    adapted_refs_dir = adapted_dir / "master_references"
    native_dir.mkdir(parents=True, exist_ok=True)
    adapted_frames_dir.mkdir(parents=True, exist_ok=True)
    adapted_refs_dir.mkdir(parents=True, exist_ok=True)

    # Verify and hash master references, staging deterministic letterboxed copies for TAPE's RealWorldVideoDataset
    master_hashes: list[str] = []
    staged_ref_names: list[str] = []
    sample_frame = cv2.imread(str(frame_paths[0]))
    if sample_frame is None:
        raise RuntimeError(f"Failed to read first interval frame: {frame_paths[0]}")
    fh, fw = sample_frame.shape[:2]

    for idx, ref_p in enumerate(master_reference_paths):
        ref_resolved = Path(ref_p).resolve()
        if not ref_resolved.exists():
            raise FileNotFoundError(f"Master reference missing for TAPE adaptation: {ref_resolved}")
        master_hashes.append(compute_sha256(ref_resolved))
        ref_img = cv2.imread(str(ref_resolved))
        if ref_img is None:
            raise RuntimeError(f"Failed to read master reference image: {ref_resolved}")
        # Resize preserving aspect into matched frame canvas (pad with dark stone tone)
        scale = min(fw / float(ref_img.shape[1]), fh / float(ref_img.shape[0]))
        nw = max(1, round(ref_img.shape[1] * scale))
        nh = max(1, round(ref_img.shape[0] * scale))
        resized = cv2.resize(ref_img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
        canvas = np.full((fh, fw, 3), (18, 20, 22), dtype=np.uint8)
        ox = (fw - nw) // 2
        oy = (fh - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        ref_name = f"master_ref_{idx:02d}.png"
        cv2.imwrite(str(adapted_refs_dir / ref_name), canvas)
        # Also place inside input_frames_dir with prefix so TAPE's RealWorldVideoDataset can resolve relative names
        cv2.imwrite(str(adapted_frames_dir / ref_name), canvas)
        staged_ref_names.append(ref_name)

    # Pad staged reference list to num_reference_frames deterministically (matching TAPE real_world_inference.py)
    ref_list_padded = list(staged_ref_names)
    while len(ref_list_padded) < num_reference_frames:
        ref_list_padded.append(staged_ref_names[len(ref_list_padded) % len(staged_ref_names)])
    ref_list_padded = ref_list_padded[:num_reference_frames]

    # Write references.json mapping every target frame name to the pose-matched master references
    references_map: dict[str, list[str]] = {}
    for i, fp in enumerate(frame_paths):
        fname = f"{i:04d}.png"
        references_map[fname] = ref_list_padded
    adapted_refs_json = adapted_dir / "references.json"
    adapted_refs_json.write_text(json.dumps(references_map, indent=2), encoding="utf-8")

    tape_python = Path(tape_repo_dir) / ".venv" / "Scripts" / "python.exe"
    python_exec = str(tape_python) if tape_python.exists() else "python"
    native_cmd = [
        python_exec,
        str(Path(tape_repo_dir) / "real_world_inference.py"),
        "--input-path",
        str(Path(interval_clip_path).resolve()),
        "--output-path",
        str(native_dir),
        "--checkpoint-path",
        str(Path(checkpoint_path).resolve()),
        "--num-input-frames",
        str(num_input_frames),
        "--num-reference-frames",
        str(num_reference_frames),
        "--preprocess-mode",
        "resize",
        "--patch-size",
        str(patch_size),
        "--batch-size",
        "1",
        "--num-workers",
        "0",
    ]

    plans = {
        "tape_native_neighbors": {
            "method_id": "tape",
            "mode_id": "tape_native_neighbors",
            "reference_mode": "native_same_video_neighbors",
            "is_complete_reconstruction": False,
            "category": "restoration_diagnostic_only",
            "input_clip_path": str(Path(interval_clip_path).resolve()),
            "output_dir": str(native_dir),
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "command": native_cmd,
            "patch_size": patch_size,
            "num_input_frames": num_input_frames,
            "num_reference_frames": num_reference_frames,
        },
        "tape_master_adapted": {
            "method_id": "tape",
            "mode_id": "tape_master_adapted",
            "reference_mode": "experimental_cross_scene_master_references",
            "is_complete_reconstruction": False,
            "category": "restoration_diagnostic_only",
            "experimental_adaptation_note": (
                "Upstream TAPE retrieves same-video clean neighbors via CLIP RN50x4; this experimental mode "
                "supplies SHA-256-verified pose-matched master references via references.json to compare "
                "cross-scene reference fusion against native neighbor retrieval."
            ),
            "input_clip_path": str(Path(interval_clip_path).resolve()),
            "output_dir": str(adapted_dir),
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "adapted_references_json": str(adapted_refs_json),
            "master_reference_paths": [str(Path(p).resolve()) for p in master_reference_paths],
            "master_reference_hashes": master_hashes,
            "patch_size": patch_size,
            "num_input_frames": num_input_frames,
            "num_reference_frames": num_reference_frames,
        },
    }
    (output_dir / "tape_plans.json").write_text(json.dumps(plans, indent=2), encoding="utf-8")
    return plans


def build_seedvr2_comfyui_workflow(
    *,
    variant: str,
    input_image_name: str,
    output_prefix: str,
    color_correction_method: str = "lab",
    frames_per_chunk: int = 9,
    temporal_overlap: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Build native ComfyUI SeedVR2 workflow JSON matching local work/ComfyUI/comfy_extras/nodes_seedvr.py (REQ-03)."""
    variant_weights = {
        "3b_int8": {
            "unet_name": "seedvr2_3b_int8_convrot.safetensors",
            "vae_name": "seedvr2_ema_vae_fp16.safetensors",
            "vram_profile": "8gb_lowvram_primary",
            "cpu_offload_expected": True,
        },
        "7b_int8": {
            "unet_name": "seedvr2_7b_int8_convrot.safetensors",
            "vae_name": "seedvr2_ema_vae_fp16.safetensors",
            "vram_profile": "8gb_heavy_cpu_offload_experimental",
            "cpu_offload_expected": True,
        },
    }
    if variant not in variant_weights:
        raise ValueError(f"Unsupported SeedVR2 variant '{variant}'; expected one of {sorted(variant_weights)}")
    if color_correction_method not in ("lab", "wavelet", "adain", "none"):
        raise ValueError(f"Invalid SeedVR2 color_correction_method: {color_correction_method}")
    if frames_per_chunk < 1 or (frames_per_chunk - 1) % 4 != 0:
        raise ValueError(f"SeedVR2 frames_per_chunk must be 4n+1 (1, 5, 9, ...); got {frames_per_chunk}")

    vw = variant_weights[variant]
    prompt: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": vw["unet_name"],
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": vw["vae_name"],
            },
        },
        "3": {
            "class_type": "LoadImage",
            "inputs": {
                "image": input_image_name,
            },
        },
        "4": {
            "class_type": "SeedVR2Preprocess",
            "inputs": {
                "resized_images": ["3", 0],
            },
        },
        "5": {
            "class_type": "VAEEncode",
            "inputs": {
                "pixels": ["4", 0],
                "vae": ["2", 0],
            },
        },
        "6": {
            "class_type": "SeedVR2TemporalChunk",
            "inputs": {
                "latent": ["5", 0],
                "temporal_overlap": temporal_overlap,
                "chunking_mode": {
                    "chunking_mode": "manual",
                    "frames_per_chunk": frames_per_chunk,
                },
            },
        },
        "7": {
            "class_type": "SeedVR2Conditioning",
            "inputs": {
                "model": ["1", 0],
                "vae_conditioning": ["6", 0],
            },
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["7", 0],
                "negative": ["7", 1],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": 1,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "9": {
            "class_type": "SeedVR2TemporalMerge",
            "inputs": {
                "latents": ["8", 0],
                "temporal_overlap": ["6", 1],
            },
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["2", 0],
            },
        },
        "11": {
            "class_type": "SeedVR2PostProcessing",
            "inputs": {
                "images": ["10", 0],
                "original_resized_images": ["3", 0],
                "color_correction_method": color_correction_method,
            },
        },
        "12": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["11", 0],
                "filename_prefix": output_prefix,
            },
        },
    }
    return {
        "meta": {
            "method_id": "seedvr2",
            "variant": variant,
            "is_complete_reconstruction": False,
            "category": "restoration_diagnostic_only",
            "unet_name": vw["unet_name"],
            "vae_name": vw["vae_name"],
            "vram_profile": vw["vram_profile"],
            "cpu_offload_expected": vw["cpu_offload_expected"],
            "color_correction_method": color_correction_method,
            "frames_per_chunk": frames_per_chunk,
            "temporal_overlap": temporal_overlap,
        },
        "prompt": prompt,
    }


def _load_verified_catalogue_index(asset_registry_path: Path) -> dict[str, dict[str, Any]]:
    reg_path = Path(asset_registry_path).resolve()
    if not reg_path.exists():
        raise FileNotFoundError(f"Asset registry not found: {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    ver = str(reg.get("schema_version", "0.0"))
    parts = [int(p) for p in ver.split(".") if p.isdigit()]
    if not parts or (parts[0], parts[1] if len(parts) > 1 else 0) < (1, 1):
        raise ValueError(f"Asset registry must be corrected schema >= 1.1; got {ver}")
    index: dict[str, dict[str, Any]] = {}
    for asset in reg.get("assets", []):
        aid = asset.get("asset_id")
        if aid:
            index[str(aid)] = asset
    return index


def verify_catalogue_asset(
    *,
    asset_id: str,
    expected_entity_id: str | None,
    catalogue_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Verify an asset exists in the corrected catalogue, is observed master media, and matches its SHA-256."""
    entry = catalogue_index.get(asset_id)
    if entry is None:
        raise ValueError(f"Asset '{asset_id}' not found in corrected observed catalogue")
    src_type = str(entry.get("source_type", "observed_master"))
    if src_type not in ("observed_master", "observed"):
        raise ValueError(f"Asset '{asset_id}' is not an observed master asset (source_type={src_type!r})")
    if expected_entity_id is not None and entry.get("entity_id") != expected_entity_id:
        raise ValueError(
            f"Asset '{asset_id}' entity mismatch: expected {expected_entity_id!r}, got {entry.get('entity_id')!r}"
        )
    crop_path = Path(entry["derived_crop_path"])
    if not crop_path.exists():
        raise FileNotFoundError(f"Verified crop file missing on disk for '{asset_id}': {crop_path}")
    actual_sha = compute_sha256(crop_path)
    expected_sha = str(entry.get("derived_crop_sha256", ""))
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for observed asset '{asset_id}': expected {expected_sha}, got {actual_sha}")
    return {
        "asset_id": asset_id,
        "entity_id": entry.get("entity_id"),
        "view": entry.get("view"),
        "timestamp_seconds": entry.get("timestamp_seconds"),
        "derived_crop_path": str(crop_path),
        "derived_crop_sha256": actual_sha,
    }


def _match_lab_lighting(
    src_bgr: np.ndarray,
    dst_bgr: np.ndarray,
    mask_bool: np.ndarray,
    chroma_strength: float = 0.72,
    luma_strength: float = 0.80,
) -> np.ndarray:
    """Match source master texture to target funeral warm torchlight in CIELAB space inside mask."""
    if not np.any(mask_bool):
        return src_bgr.copy()
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = src_lab.copy()
    for ch, strength in ((0, luma_strength), (1, chroma_strength), (2, chroma_strength)):
        s_vals = src_lab[:, :, ch][mask_bool]
        d_vals = dst_lab[:, :, ch][mask_bool]
        s_mean, s_std = float(np.mean(s_vals)), max(float(np.std(s_vals)), 3.0)
        d_mean, d_std = float(np.mean(d_vals)), max(float(np.std(d_vals)), 3.0)
        ratio = min(1.35, max(0.55, d_std / s_std))
        transferred = (src_lab[:, :, ch] - s_mean) * ratio + d_mean
        out_lab[:, :, ch] = (1.0 - strength) * src_lab[:, :, ch] + strength * transferred
    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def _feather_mask(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return (mask_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)
    k = radius * 2 + 1
    blurred = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (k, k), radius * 0.45)
    return np.clip(blurred, 0.0, 1.0)


def _warp_or_fit_asset_into_mask(
    asset_bgr: np.ndarray,
    canvas_shape: tuple[int, int],
    mask_u8: np.ndarray,
    pose_alignment: dict[str, Any] | None = None,
) -> np.ndarray:
    """Align observed master asset onto target canvas using affine landmarks when supplied or mask-bbox fitting."""
    h, w = canvas_shape
    if pose_alignment and pose_alignment.get("src_landmarks") and pose_alignment.get("dst_landmarks"):
        src_pts = np.asarray(pose_alignment["src_landmarks"], dtype=np.float32)
        dst_pts = np.asarray(pose_alignment["dst_landmarks"], dtype=np.float32)
        if src_pts.shape == (3, 2) and dst_pts.shape == (3, 2):
            m_aff = cv2.getAffineTransform(src_pts, dst_pts)
            return np.asarray(
                cv2.warpAffine(
                    asset_bgr,
                    m_aff,
                    (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                ),
                dtype=np.uint8,
            )

    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0 or len(ys) == 0:
        return cv2.resize(asset_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    fitted = cv2.resize(asset_bgr, (bw, bh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[y0:y1, x0:x1] = fitted
    return canvas


def build_complete_character_keyframe(
    *,
    source_frame_bgr: np.ndarray,
    keyframe_spec: dict[str, Any],
    asset_registry_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build layered complete visible character keyframe (background + head/neck/costume/ornaments + props) preserving unknown regions (REQ-04)."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    catalogue_index = _load_verified_catalogue_index(asset_registry_path)
    h, w = source_frame_bgr.shape[:2]
    consumed_refs: list[dict[str, Any]] = []

    # Step 1: Independent background restoration (eliminates Smoke 08's blurry VHS backdrop)
    bg_asset_id = keyframe_spec.get("background_asset_id")
    if not bg_asset_id:
        raise ValueError("keyframe_spec must declare 'background_asset_id' for independent background restoration")
    bg_ref = verify_catalogue_asset(
        asset_id=str(bg_asset_id),
        expected_entity_id=None,
        catalogue_index=catalogue_index,
    )
    consumed_refs.append({"layer": "background", **bg_ref})
    bg_master = cv2.imread(bg_ref["derived_crop_path"])
    if bg_master is None:
        raise RuntimeError(f"Failed to read background master asset: {bg_ref['derived_crop_path']}")
    bg_master_resized = cv2.resize(bg_master, (w, h), interpolation=cv2.INTER_CUBIC)
    bg_master_lit = _match_lab_lighting(
        bg_master_resized,
        source_frame_bgr,
        np.ones((h, w), dtype=bool),
        chroma_strength=0.88,
        luma_strength=0.90,
    )
    # Restore structure in source background via edge-preserving unsharp + subtle master stone texture transfer
    smooth_src = cv2.bilateralFilter(source_frame_bgr, d=7, sigmaColor=30, sigmaSpace=30)
    detail_src = np.clip(
        source_frame_bgr.astype(np.float32) + 0.65 * (source_frame_bgr.astype(np.float32) - smooth_src.astype(np.float32)),
        0.0,
        255.0,
    ).astype(np.uint8)
    master_high_freq = bg_master_lit.astype(np.float32) - cv2.GaussianBlur(bg_master_lit, (15, 15), 4.0).astype(np.float32)
    working = np.clip(detail_src.astype(np.float32) + 0.45 * master_high_freq, 0.0, 255.0).astype(np.uint8)
    bg_layer_path = output_dir / "layer_01_background_restored.png"
    cv2.imwrite(str(bg_layer_path), working)

    # Step 2: Combine character layers + prop layers sorted by z_order for proper occlusion (bier occludes lower neck/chest)
    all_layers: list[tuple[int, str, dict[str, Any]]] = []
    character_parts: list[str] = []
    for layer in keyframe_spec.get("character_layers", []):
        all_layers.append((int(layer.get("z_order", 10)), "character", layer))
        character_parts.append(str(layer.get("part", layer.get("layer_id", "character"))))
    for layer in keyframe_spec.get("prop_layers", []):
        all_layers.append((int(layer.get("z_order", 30)), "prop", layer))
    all_layers.sort(key=lambda item: item[0])

    layer_manifest: list[dict[str, Any]] = []
    for z_order, kind, layer in all_layers:
        lid = str(layer["layer_id"])
        aid = str(layer["asset_id"])
        expected_eid = layer.get("entity_id")
        ref = verify_catalogue_asset(
            asset_id=aid,
            expected_entity_id=str(expected_eid) if expected_eid else None,
            catalogue_index=catalogue_index,
        )
        consumed_refs.append({"layer": lid, "layer_kind": kind, **ref})

        mask_path = Path(layer["mask_path"])
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask missing for layer '{lid}': {mask_path}")
        mask_u8 = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_u8 is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")
        if mask_u8.shape != (h, w):
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

        asset_bgr = cv2.imread(ref["derived_crop_path"])
        if asset_bgr is None:
            raise RuntimeError(f"Failed to read observed crop: {ref['derived_crop_path']}")
        warped = _warp_or_fit_asset_into_mask(
            asset_bgr,
            (h, w),
            mask_u8,
            pose_alignment=layer.get("pose_alignment"),
        )
        relit = _match_lab_lighting(
            warped,
            source_frame_bgr,
            mask_u8 > 127,
            chroma_strength=0.78 if kind == "character" else 0.82,
            luma_strength=0.82 if kind == "character" else 0.86,
        )
        feather_px = int(layer.get("feather_px", 5 if min(h, w) < 400 else 14))
        alpha = _feather_mask(mask_u8, feather_px)[:, :, None]
        blend_strength = float(layer.get("blend_strength", 0.92 if kind == "character" else 0.78))
        eff_alpha = alpha * blend_strength
        working = np.clip(
            working.astype(np.float32) * (1.0 - eff_alpha) + relit.astype(np.float32) * eff_alpha,
            0.0,
            255.0,
        ).astype(np.uint8)
        layer_manifest.append(
            {
                "layer_id": lid,
                "layer_kind": kind,
                "z_order": z_order,
                "asset_id": aid,
                "entity_id": ref["entity_id"],
                "occludes_character": bool(layer.get("occludes_character", False)),
            }
        )

    # Step 3: Strict bit-for-bit preservation of all unknown regions
    unknown_union = np.zeros((h, w), dtype=np.uint8)
    for ureg in keyframe_spec.get("unknown_regions", []):
        if ureg.get("identity_status") != "unknown" or not ureg.get("preserve_source_only", False):
            raise ValueError(f"Unknown region '{ureg.get('region_id')}' must set identity_status='unknown' and preserve_source_only=True")
        um_path = Path(ureg["mask_path"])
        if not um_path.exists():
            raise FileNotFoundError(f"Unknown region mask missing: {um_path}")
        um = cv2.imread(str(um_path), cv2.IMREAD_GRAYSCALE)
        if um is None:
            raise RuntimeError(f"Failed to read unknown mask: {um_path}")
        if um.shape != (h, w):
            um = cv2.resize(um, (w, h), interpolation=cv2.INTER_NEAREST)
        unknown_union = np.maximum(unknown_union, (um > 0).astype(np.uint8) * 255)

    unknown_bool = unknown_union > 0
    if np.any(unknown_bool):
        working[unknown_bool] = source_frame_bgr[unknown_bool]
        max_abs_unknown = int(
            np.max(np.abs(working[unknown_bool].astype(np.int16) - source_frame_bgr[unknown_bool].astype(np.int16)))
        )
    else:
        max_abs_unknown = 0
    if max_abs_unknown != 0:
        raise AssertionError(f"Unknown region pixels were modified: max_abs_diff={max_abs_unknown}")

    keyframe_path = output_dir / "complete_character_keyframe.png"
    cv2.imwrite(str(keyframe_path), working)

    result = {
        "keyframe_path": str(keyframe_path),
        "keyframe_sha256": compute_sha256(keyframe_path),
        "background_layer_path": str(bg_layer_path),
        "character_entity_id": keyframe_spec.get("character_entity_id"),
        "includes_complete_character_parts": sorted(set(character_parts)),
        "background_restored_independently": True,
        "layers_applied": layer_manifest,
        "reference_verification": {
            "all_verified": True,
            "registry_path": str(Path(asset_registry_path).resolve()),
            "consumed_references": consumed_refs,
        },
        "unknown_region_preservation": {
            "passed": True,
            "unknown_pixel_count": int(np.sum(unknown_bool)),
            "max_abs_diff": max_abs_unknown,
        },
    }
    (output_dir / "complete_keyframe_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _compute_edge_guide(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    p99 = max(float(np.percentile(mag, 99.0)), 1.0)
    return np.clip((mag / p99) * 255.0, 0.0, 255.0).astype(np.uint8)


def _warp_with_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Warp img using backward flow map (target pixel (x,y) samples source pixel (x+dx, y+dy))."""
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
    map_y = (grid_y + flow[:, :, 1]).astype(np.float32)
    return np.asarray(
        cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE),
        dtype=img.dtype,
    )


def _compute_dis_flow_and_occlusion(
    src_bgr: np.ndarray,
    dst_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DIS dense optical flow (dst -> src for backward warping) and forward-backward occlusion confidence mask [0..1]."""
    src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
    dst_gray = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2GRAY)
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = dst_gray.shape[:2]
    flow_dst_to_src = np.asarray(dis.calc(dst_gray, src_gray, np.zeros((h, w, 2), dtype=np.float32)), dtype=np.float32)
    flow_src_to_dst = np.asarray(dis.calc(src_gray, dst_gray, np.zeros((h, w, 2), dtype=np.float32)), dtype=np.float32)

    # Forward-backward consistency error on dst grid
    warped_fwd = _warp_with_flow(flow_src_to_dst, flow_dst_to_src)
    fb_err = np.linalg.norm(flow_dst_to_src + warped_fwd, axis=2)
    flow_mag = np.linalg.norm(flow_dst_to_src, axis=2)
    thresh = 1.5 + 0.05 * flow_mag
    confidence = np.exp(-np.maximum(0.0, fb_err - thresh) / 2.5).astype(np.float32)
    confidence = cv2.GaussianBlur(confidence, (5, 5), 1.0)
    return flow_dst_to_src, np.clip(confidence, 0.05, 1.0)


def _guided_patch_refine(
    warped_style_bgr: np.ndarray,
    target_source_bgr: np.ndarray,
    style_edge: np.ndarray,
    target_edge: np.ndarray,
    occlusion_conf: np.ndarray,
) -> np.ndarray:
    """Multi-guide local patch-consistency refinement blending warped keyframe style with target structure/lighting."""
    # Match local luminance gently so flickering torchlight follows target video while retaining keyframe high-frequency puppet detail
    style_f = warped_style_bgr.astype(np.float32)
    src_f = target_source_bgr.astype(np.float32)
    style_low = cv2.GaussianBlur(style_f, (15, 15), 4.0)
    src_low = cv2.GaussianBlur(src_f, (15, 15), 4.0)
    style_high = style_f - style_low

    # Edge-alignment confidence boosts style retention where silhouette edges match
    edge_diff = np.abs(style_edge.astype(np.float32) - target_edge.astype(np.float32)) / 255.0
    edge_conf = np.clip(1.0 - 0.55 * edge_diff, 0.25, 1.0)
    total_conf = np.clip(occlusion_conf * edge_conf, 0.15, 1.0)[:, :, None]

    # Reconstruct with target low-frequency lighting adaptation + keyframe high-frequency detail
    reconstructed = (0.78 * style_low + 0.22 * src_low) + style_high
    blended = total_conf * reconstructed + (1.0 - total_conf) * src_f
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def propagate_keyframe_ebsynth_style(
    *,
    source_frames_bgr: list[np.ndarray],
    keyframe_bgr: np.ndarray,
    keyframe_index: int,
    unknown_mask: np.ndarray | None,
    output_dir: Path,
    external_ebsynth_bin: Path | None = None,
) -> dict[str, Any]:
    """Propagate an approved keyframe across a clip using DIS optical flow, edge guides, occlusion masks & bidirectional blending (REQ-04)."""
    if not source_frames_bgr:
        raise ValueError("source_frames_bgr must be non-empty")
    if not (0 <= keyframe_index < len(source_frames_bgr)):
        raise ValueError(f"keyframe_index {keyframe_index} out of bounds for {len(source_frames_bgr)} frames")

    output_dir = Path(output_dir).resolve()
    frames_out_dir = output_dir / "propagated_frames"
    guides_dir = output_dir / "guides"
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    guides_dir.mkdir(parents=True, exist_ok=True)

    n = len(source_frames_bgr)
    h, w = keyframe_bgr.shape[:2]
    use_external = external_ebsynth_bin is not None and Path(external_ebsynth_bin).exists()
    engine_used = "external_ebsynth_with_flow_guides" if use_external else "native_dis_flow_patch_guided_blender"

    edge_guides = [_compute_edge_guide(f) for f in source_frames_bgr]
    key_edge = _compute_edge_guide(keyframe_bgr)

    # Sequential bidirectional propagation from anchor keyframe_index -> forward and backward
    propagated: list[np.ndarray | None] = [None] * n
    propagated[keyframe_index] = keyframe_bgr.copy()

    # Forward pass: keyframe_index + 1 .. n - 1
    prev_style = keyframe_bgr.copy()
    prev_src = source_frames_bgr[keyframe_index]
    for i in range(keyframe_index + 1, n):
        flow, occ_conf = _compute_dis_flow_and_occlusion(prev_src, source_frames_bgr[i])
        warped = _warp_with_flow(prev_style, flow)
        warped_edge = _warp_with_flow(key_edge if i == keyframe_index + 1 else edge_guides[i - 1], flow)
        if use_external and external_ebsynth_bin is not None:
            # Invoke upstream ebsynth.exe using prepared color + edge + warped guides
            style_p = guides_dir / f"style_fwd_{i:04d}.png"
            s_guide_p = guides_dir / f"sguide_fwd_{i:04d}.png"
            t_guide_p = guides_dir / f"tguide_fwd_{i:04d}.png"
            e_s_p = guides_dir / f"sedge_fwd_{i:04d}.png"
            e_t_p = guides_dir / f"tedge_fwd_{i:04d}.png"
            out_p = guides_dir / f"eb_fwd_{i:04d}.png"
            cv2.imwrite(str(style_p), prev_style)
            cv2.imwrite(str(s_guide_p), prev_src)
            cv2.imwrite(str(t_guide_p), source_frames_bgr[i])
            cv2.imwrite(str(e_s_p), edge_guides[i - 1])
            cv2.imwrite(str(e_t_p), edge_guides[i])
            subprocess.run(
                [
                    str(external_ebsynth_bin),
                    "-style",
                    str(style_p),
                    "-guide",
                    str(s_guide_p),
                    str(t_guide_p),
                    "-weight",
                    "1.0",
                    "-guide",
                    str(e_s_p),
                    str(e_t_p),
                    "-weight",
                    "0.5",
                    "-output",
                    str(out_p),
                ],
                check=True,
            )
            eb_img = cv2.imread(str(out_p))
            step_out = eb_img if eb_img is not None else _guided_patch_refine(warped, source_frames_bgr[i], warped_edge, edge_guides[i], occ_conf)
        else:
            step_out = _guided_patch_refine(warped, source_frames_bgr[i], warped_edge, edge_guides[i], occ_conf)
        # Mild temporal stability anchor with warped previous frame
        propagated[i] = np.clip(0.85 * step_out.astype(np.float32) + 0.15 * warped.astype(np.float32), 0.0, 255.0).astype(np.uint8)
        prev_style = propagated[i]  # type: ignore[assignment]
        prev_src = source_frames_bgr[i]

    # Backward pass: keyframe_index - 1 .. 0
    next_style = keyframe_bgr.copy()
    next_src = source_frames_bgr[keyframe_index]
    for i in range(keyframe_index - 1, -1, -1):
        flow, occ_conf = _compute_dis_flow_and_occlusion(next_src, source_frames_bgr[i])
        warped = _warp_with_flow(next_style, flow)
        warped_edge = _warp_with_flow(key_edge if i == keyframe_index - 1 else edge_guides[i + 1], flow)
        step_out = _guided_patch_refine(warped, source_frames_bgr[i], warped_edge, edge_guides[i], occ_conf)
        propagated[i] = np.clip(0.85 * step_out.astype(np.float32) + 0.15 * warped.astype(np.float32), 0.0, 255.0).astype(np.uint8)
        next_style = propagated[i]  # type: ignore[assignment]
        next_src = source_frames_bgr[i]

    # Bidirectional temporal deflicker smoothing (3-tap optical-flow-aligned temporal blend)
    final_frames: list[np.ndarray] = []
    unknown_bool = (
        cv2.resize(unknown_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if unknown_mask is not None
        else np.zeros((h, w), dtype=bool)
    )
    all_unknown_preserved = True
    output_frame_paths: list[str] = []

    for i in range(n):
        cur = propagated[i]
        assert cur is not None
        if i == keyframe_index or n < 3:
            blended = cur.copy()
        else:
            acc = cur.astype(np.float32) * 0.70
            weight_sum = 0.70
            if i > 0 and propagated[i - 1] is not None:
                f_prev, c_prev = _compute_dis_flow_and_occlusion(source_frames_bgr[i - 1], source_frames_bgr[i])
                w_prev = _warp_with_flow(propagated[i - 1], f_prev).astype(np.float32)  # type: ignore[arg-type]
                acc += w_prev * (0.15 * c_prev[:, :, None])
                weight_sum_map = weight_sum + 0.15 * c_prev[:, :, None]
            else:
                weight_sum_map = np.full((h, w, 1), weight_sum, dtype=np.float32)
            if i < n - 1 and propagated[i + 1] is not None:
                f_next, c_next = _compute_dis_flow_and_occlusion(source_frames_bgr[i + 1], source_frames_bgr[i])
                w_next = _warp_with_flow(propagated[i + 1], f_next).astype(np.float32)  # type: ignore[arg-type]
                acc += w_next * (0.15 * c_next[:, :, None])
                weight_sum_map = weight_sum_map + 0.15 * c_next[:, :, None]
            blended = np.clip(acc / np.maximum(weight_sum_map, 1e-4), 0.0, 255.0).astype(np.uint8)

        if np.any(unknown_bool):
            blended[unknown_bool] = source_frames_bgr[i][unknown_bool]
            diff = int(
                np.max(np.abs(blended[unknown_bool].astype(np.int16) - source_frames_bgr[i][unknown_bool].astype(np.int16)))
            )
            if diff != 0:
                all_unknown_preserved = False

        out_fp = frames_out_dir / f"prop_{i:04d}.png"
        cv2.imwrite(str(out_fp), blended)
        output_frame_paths.append(str(out_fp))
        final_frames.append(blended)

    manifest = {
        "method_id": "keyframe_ebsynth",
        "engine_used": engine_used,
        "upstream_core_is_full_video_pipeline": False,
        "external_ebsynth_binary_used": use_external,
        "frame_count": len(final_frames),
        "keyframe_index": keyframe_index,
        "uses_motion_guides": True,
        "uses_edge_guides": True,
        "uses_occlusion_masks": True,
        "uses_bidirectional_temporal_blending": True,
        "unknown_region_preserved_all_frames": all_unknown_preserved,
        "output_frame_paths": output_frame_paths,
    }
    (output_dir / "propagation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_non_human_structural_guides(
    *,
    source_frames_bgr: list[np.ndarray],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate non-human structural guidance frames (CLAHE luminance + Sobel edge silhouette; zero skeleton bias) for VACE (REQ-05)."""
    if not source_frames_bgr:
        raise ValueError("source_frames_bgr must be non-empty")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    guide_paths: list[str] = []
    for i, frame in enumerate(source_frames_bgr):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eq = clahe.apply(gray)
        edge = _compute_edge_guide(frame)
        # Combine balanced non-human structural silhouette + luminance map (3-channel RGB-compatible)
        struct = cv2.addWeighted(eq, 0.65, edge, 0.55, 0)
        struct_bgr = cv2.cvtColor(struct, cv2.COLOR_GRAY2BGR)
        p = output_dir / f"struct_guide_{i:04d}.png"
        cv2.imwrite(str(p), struct_bgr)
        guide_paths.append(str(p))

    manifest = {
        "guide_type": "non_human_structure_edge_luminance",
        "uses_human_skeleton_assumption": False,
        "frame_count": len(guide_paths),
        "guide_frame_paths": guide_paths,
    }
    (output_dir / "structural_guides_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_vace_comfyui_workflow(
    *,
    variant: str,
    reference_image_name: str,
    control_video_name: str,
    control_mask_name: str,
    prompt: str,
    width: int = 832,
    height: int = 352,
    frame_length: int = 49,
    trim_to_exact_frames: int = 48,
    strength: float = 1.0,
    steps: int = 20,
    cfg: float = 5.0,
    shift: float = 6.0,
    output_prefix: str = "smoke09_vace",
    seed: int = 109,
) -> dict[str, Any]:
    """Build native ComfyUI WanVaceToVideo workflow JSON matching local work/ComfyUI/comfy_extras/nodes_wan.py (REQ-05)."""
    variants = {
        "wan21_vace_1.3b_fp16": {
            "loader_class": "UNETLoader",
            "loader_inputs": {
                "unet_name": "wan2.1_vace_1.3B_fp16.safetensors",
                "weight_dtype": "default",
            },
            "cpu_offload_required_8gb": False,
            "vram_profile": "8gb_lowvram_primary",
        },
        "wan21_vace_14b_gguf_offload": {
            "loader_class": "UnetLoaderGGUF",
            "loader_inputs": {
                "unet_name": "Wan2.1_14B_VACE-Q4_K_M.gguf",
            },
            "cpu_offload_required_8gb": True,
            "vram_profile": "8gb_heavy_cpu_offload_experimental",
        },
    }
    if variant not in variants:
        raise ValueError(f"Unsupported VACE variant '{variant}'; expected one of {sorted(variants)}")
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"WanVaceToVideo requires width/height divisible by 16; got {width}x{height}")
    if frame_length < 1 or (frame_length - 1) % 4 != 0:
        raise ValueError(f"WanVaceToVideo requires 4n+1 frame_length; got {frame_length}")

    vspec = variants[variant]
    neg_prompt = (
        "generic CGI monster, plastic 3D render, cartoon bird, human face, blurred VHS smear, "
        "invented extra characters, distorted prop geometry, floating medallions, watermark, text"
    )
    graph: dict[str, Any] = {
        "1": {
            "class_type": vspec["loader_class"],
            "inputs": vspec["loader_inputs"],
        },
        "2": {
            "class_type": "ModelSamplingSD3",
            "inputs": {
                "model": ["1", 0],
                "shift": shift,
            },
        },
        "3": {
            "class_type": "CLIPLoaderGGUF",
            "inputs": {
                "clip_name": "umt5-xxl-encoder-Q5_K_M.gguf",
                "type": "wan",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "wan_2.1_vae.safetensors",
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": prompt,
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["3", 0],
                "text": neg_prompt,
            },
        },
        "7": {
            "class_type": "LoadImage",
            "inputs": {
                "image": reference_image_name,
            },
        },
        "8": {
            "class_type": "LoadVideo",
            "inputs": {
                "file": control_video_name,
            },
        },
        "9": {
            "class_type": "GetVideoComponents",
            "inputs": {
                "video": ["8", 0],
            },
        },
        "10": {
            "class_type": "LoadVideo",
            "inputs": {
                "file": control_mask_name,
            },
        },
        "11": {
            "class_type": "GetVideoComponents",
            "inputs": {
                "video": ["10", 0],
            },
        },
        "12": {
            "class_type": "ImageToMask",
            "inputs": {
                "image": ["11", 0],
                "channel": "red",
            },
        },
        "13": {
            "class_type": "WanVaceToVideo",
            "inputs": {
                "positive": ["5", 0],
                "negative": ["6", 0],
                "vae": ["4", 0],
                "width": width,
                "height": height,
                "length": frame_length,
                "batch_size": 1,
                "strength": strength,
                "control_video": ["9", 0],
                "control_masks": ["12", 0],
                "reference_image": ["7", 0],
            },
        },
        "14": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["13", 2],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "uni_pc",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "15": {
            "class_type": "TrimVideoLatent",
            "inputs": {
                "samples": ["14", 0],
                "trim_amount": ["13", 3],
            },
        },
        "16": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["15", 0],
                "vae": ["4", 0],
            },
        },
        "17": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["16", 0],
                "filename_prefix": output_prefix,
            },
        },
    }
    return {
        "meta": {
            "method_id": "vace",
            "variant": variant,
            "is_complete_reconstruction": True,
            "uses_human_skeleton_assumption": False,
            "cpu_offload_required_8gb": vspec["cpu_offload_required_8gb"],
            "vram_profile": vspec["vram_profile"],
            "width": width,
            "height": height,
            "sampled_frame_length": frame_length,
            "trim_to_exact_frames": trim_to_exact_frames,
            "reference_image_name": reference_image_name,
            "control_video_name": control_video_name,
            "control_mask_name": control_mask_name,
        },
        "prompt": graph,
    }


def check_stage_gate_or_raise(approval_gates: dict[str, Any], *, stage: str) -> None:
    """Enforce sequential human approval gates (REQ-04, REQ-06). Restoration-only diagnostic clips are permitted if flagged."""
    if stage == "restoration_diagnostic_only":
        if not approval_gates.get("restoration_diagnostic_clips_permitted", True):
            raise PermissionError("Restoration diagnostic clips disabled in approval gates")
        return

    gate_map = {
        "keyframe_propagation": ("keyframe_approved_for_propagation",),
        "reconstruction_2s": ("keyframe_approved_for_propagation", "approved_for_2s_reconstruction"),
        "reconstruction_5s": (
            "keyframe_approved_for_propagation",
            "approved_for_2s_reconstruction",
            "approved_for_5s_reconstruction",
        ),
        "reconstruction_30s": (
            "keyframe_approved_for_propagation",
            "approved_for_2s_reconstruction",
            "approved_for_5s_reconstruction",
            "approved_for_30s_reconstruction",
        ),
    }
    if stage not in gate_map:
        raise ValueError(f"Unknown Smoke 09 gated stage: {stage!r}")
    missing_gates = [key for key in gate_map[stage] if not bool(approval_gates.get(key, False))]
    if missing_gates:
        raise PermissionError(
            f"Stage '{stage}' blocked: approval gate(s) {missing_gates} are False. Human visual approval is required first."
        )


def _draw_panel_with_header(img_bgr: np.ndarray, title: str, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA if img_bgr.shape[1] > w else cv2.INTER_CUBIC)
    header_h = max(24, round(h * 0.10))
    panel = np.zeros((h + header_h, w, 3), dtype=np.uint8)
    panel[header_h:, :] = resized
    scale = max(0.45, min(0.85, w / 900.0))
    cv2.putText(
        panel,
        title,
        (10, int(header_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (230, 235, 240),
        1 if scale < 0.6 else 2,
        cv2.LINE_AA,
    )
    return panel


def build_smoke09_comparison_artifacts(
    *,
    standard_canvas_size: tuple[int, int],
    panels: list[tuple[str, np.ndarray]],
    detail_crops: dict[str, tuple[int, int, int, int]],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate standardized full-frame and synchronized detail-crop comparison sheets (REQ-06)."""
    if not panels:
        raise ValueError("panels must be non-empty")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cw, ch = standard_canvas_size
    cols = 2 if len(panels) > 1 else 1
    rows = math.ceil(len(panels) / cols)
    rendered_panels = [_draw_panel_with_header(img, label, (cw, ch)) for label, img in panels]
    ph, pw = rendered_panels[0].shape[:2]
    grid = np.zeros((rows * ph, cols * pw, 3), dtype=np.uint8)
    for idx, p in enumerate(rendered_panels):
        r, c = divmod(idx, cols)
        grid[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = p
    full_path = output_dir / "comparison_full_frame_grid.png"
    cv2.imwrite(str(full_path), grid)

    # Synchronized detail crop matrix: rows = crop regions, cols = methods/panels
    crop_rows: list[np.ndarray] = []
    crop_tile_w, crop_tile_h = min(480, max(160, cw // 2)), min(360, max(120, ch // 2))
    for crop_name, (x, y, bw, bh) in detail_crops.items():
        row_tiles: list[np.ndarray] = []
        for label, img in panels:
            std = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_CUBIC)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(cw, x0 + bw), min(ch, y0 + bh)
            crop = std[y0:y1, x0:x1]
            row_tiles.append(_draw_panel_with_header(crop, f"{crop_name}: {label}", (crop_tile_w, crop_tile_h)))
        crop_rows.append(np.concatenate(row_tiles, axis=1))
    detail_sheet = np.concatenate(crop_rows, axis=0) if crop_rows else grid
    detail_path = output_dir / "comparison_detail_crops.png"
    cv2.imwrite(str(detail_path), detail_sheet)

    return {
        "standard_canvas_size": [cw, ch],
        "full_frame_sheet_path": str(full_path),
        "full_frame_sheet_sha256": compute_sha256(full_path),
        "detail_crops_sheet_path": str(detail_path),
        "detail_crops_sheet_sha256": compute_sha256(detail_path),
        "panel_labels": [label for label, _ in panels],
        "detail_crop_names": list(detail_crops.keys()),
    }


def verify_git_exclusions(repo_root: Path) -> dict[str, Any]:
    """Verify .gitignore excludes media, models, work, outputs, cache, and projects directories (REQ-07)."""
    gitignore = Path(repo_root) / ".gitignore"
    if not gitignore.exists():
        return {"valid": False, "missing_patterns": [".gitignore missing"]}
    lines = {line.strip() for line in gitignore.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")}
    required = ["projects/", "models/", "work/", "outputs/", "cache/", "*.mp4", "*.mov", "*.mkv"]
    missing = [pat for pat in required if pat not in lines]
    return {"valid": len(missing) == 0, "missing_patterns": missing, "gitignore_path": str(gitignore)}


def create_smoke09_readiness_report(
    *,
    comfyui_dir: Path,
    models_dir: Path,
    work_dir: Path,
    output_dir: Path,
    baseline_hashes: dict[str, Any],
    verified_catalogue_sha256: str,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Generate CPU-only Smoke 09 readiness, dependency, and method-matrix report without running GPU inference or fabricating results."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    registry = build_default_method_registry()
    dep_audit = audit_local_dependencies(
        comfyui_dir=comfyui_dir,
        models_dir=models_dir,
        work_dir=work_dir,
        method_registry=registry,
    )
    gates = dict(DEFAULT_APPROVAL_GATES)
    gates_path = output_dir / "smoke09-approval-gates.json"
    if not gates_path.exists():
        gates_path.write_text(json.dumps(gates, indent=2), encoding="utf-8")
    else:
        gates = json.loads(gates_path.read_text(encoding="utf-8"))

    # Explicitly distinguish CPU-verified preparation vs rendering-dependent requirements (NEVER fabricate pass!)
    rendering_dependent_requirements = {
        "REQ-03_tape_gpu_execution": {
            "status": "pending_gpu_execution",
            "dependency_ready": dep_audit["methods"]["tape"]["available_for_gpu_run"],
        },
        "REQ-03_seedvr2_gpu_execution": {
            "status": "pending_gpu_execution",
            "dependency_ready": dep_audit["methods"]["seedvr2"]["available_for_gpu_run"],
        },
        "REQ-04_complete_keyframe_visual_review": {
            "status": "pending_gpu_execution",
            "dependency_ready": dep_audit["methods"]["keyframe_ebsynth"]["available_for_gpu_run"],
        },
        "REQ-04_ebsynth_2s_propagation_after_approval": {
            "status": "pending_gpu_execution",
            "dependency_ready": dep_audit["methods"]["keyframe_ebsynth"]["available_for_gpu_run"],
        },
        "REQ-05_vace_gpu_execution": {
            "status": "pending_gpu_execution",
            "dependency_ready": dep_audit["methods"]["vace"]["available_for_gpu_run"],
        },
        "REQ-06_visual_comparison_and_ranking": {
            "status": "pending_gpu_execution",
            "dependency_ready": False,
        },
    }

    method_matrix = {
        "schema_version": "1.0",
        "execution_state": "prepared_not_executed_gpu_reserved",
        "methods": {
            mid: {
                "display_name": registry["methods"][mid]["display_name"],
                "upstream_commit": registry["methods"][mid]["upstream_commit"],
                "license": registry["methods"][mid]["license"],
                "is_complete_reconstruction": registry["methods"][mid]["is_complete_reconstruction"],
                "dependency_status": dep_audit["methods"][mid]["status"],
                "benchmark_run_status": "not_executed",
                "runtime_s": None,
                "peak_vram_mb": None,
                "peak_ram_mb": None,
                "human_visual_review_status": "pending",
            }
            for mid in registry["methods"]
        },
    }
    matrix_path = output_dir / "smoke09-method-matrix.json"
    matrix_path.write_text(json.dumps(method_matrix, indent=2), encoding="utf-8")

    git_excl = verify_git_exclusions(repo_root) if repo_root is not None else {"valid": True, "missing_patterns": []}
    launch_cmd = r".\.venv\Scripts\python.exe scripts\run_smoke_09_benchmark.py --comfyui-dir work\ComfyUI --execute"
    bootstrap_cmd = r".\.venv\Scripts\python.exe scripts\run_smoke_09_benchmark.py --comfyui-dir work\ComfyUI --bootstrap-deps"

    report = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "execution_state": "prepared_not_executed_gpu_reserved",
        "gpu_execution_performed": False,
        "local_only": True,
        "external_uploads": False,
        "paid_apis": False,
        "automated_metrics_are_screening_only": True,
        "human_visual_review_required": True,
        "interval_spec": BenchmarkIntervalSpec().to_dict(),
        "baseline_hashes": baseline_hashes,
        "verified_catalogue_sha256": verified_catalogue_sha256,
        "git_exclusions": git_excl,
        "approval_gates": gates,
        "method_registry": registry,
        "dependency_audit": dep_audit,
        "rendering_dependent_requirements": rendering_dependent_requirements,
        "method_matrix_path": str(matrix_path),
        "approval_gates_path": str(gates_path),
        "bootstrap_command": bootstrap_cmd,
        "launch_command": launch_cmd,
    }

    json_path = output_dir / "smoke09-readiness-report.json"
    md_path = output_dir / "smoke09-readiness-report.md"
    report["report_json_path"] = str(json_path)
    report["report_md_path"] = str(md_path)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Smoke 09 (Issue #15) — Readiness & Dependency Audit Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        "- **Execution State:** `prepared_not_executed_gpu_reserved` (`gpu_execution_performed = False`)",
        "- **Target Interval (REQ-01):** DC `727–729s` (frames `336..383`, exact `48` frames at `24/1` fps, midpoint `728.0s` / frame `360`)",
        f"- **Corrected Catalogue SHA-256:** `{verified_catalogue_sha256}`",
        "- **Approval Gates (REQ-06):** all reconstruction gates default `False`",
        "",
        "## Method Dependency Readiness (REQ-02)",
    ]
    for mid, mrep in dep_audit["methods"].items():
        missing_names = [x.get("name") or x.get("expected_path") for x in mrep.get("missing_items", [])]
        md_lines.append(
            f"- **{mid}:** `{mrep['status']}` | present={len(mrep.get('present_items', []))} | missing={missing_names}"
        )
    md_lines.extend(
        [
            "",
            "## Commands (Run Only When GPU Is Available)",
            f"- **Fetch missing weights/repos (optional CPU/network step):** `{bootstrap_cmd}`",
            f"- **Single-command benchmark launch:** `{launch_cmd}`",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report


def bootstrap_smoke09_dependencies(
    *,
    comfyui_dir: Path,
    models_dir: Path,
    work_dir: Path,
    include_optional_large_weights: bool = False,
) -> dict[str, Any]:
    """Download missing open-source Smoke 09 weights and clone pinned TAPE repo into gitignored models/ and work/ dirs (CPU/network only)."""
    registry = build_default_method_registry()
    audit = audit_local_dependencies(
        comfyui_dir=comfyui_dir,
        models_dir=models_dir,
        work_dir=work_dir,
        method_registry=registry,
    )
    downloaded: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for mid, mrep in audit["methods"].items():
        items = list(mrep.get("missing_items", []))
        if include_optional_large_weights:
            items.extend(mrep.get("optional_missing_items", []))
        for item in items:
            kind = item.get("kind")
            url = item.get("url", "")
            expected_path = Path(item["expected_path"])
            if kind == "upstream_repo" and url:
                expected_path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["git", "clone", url, str(expected_path)], check=True)
                commit = item.get("commit")
                if commit:
                    subprocess.run(["git", "-C", str(expected_path), "checkout", commit], check=True)
                downloaded.append({"method_id": mid, "kind": kind, "path": str(expected_path)})
            elif kind == "weight" and url:
                expected_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_dl = expected_path.with_suffix(expected_path.suffix + ".part")
                urllib.request.urlretrieve(url, tmp_dl)
                tmp_dl.replace(expected_path)
                downloaded.append(
                    {
                        "method_id": mid,
                        "kind": kind,
                        "name": item.get("name"),
                        "path": str(expected_path),
                        "sha256": compute_sha256(expected_path),
                    }
                )
            else:
                skipped.append({"method_id": mid, **item})

    return {
        "bootstrapped_at_utc": datetime.now(UTC).isoformat(),
        "downloaded": downloaded,
        "skipped": skipped,
    }


def _encode_bgr_frames_to_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 24) -> Path:
    """Encode BGR numpy frames deterministically to an H.264 MP4 via ffmpeg subprocess array."""
    if not frames:
        raise ValueError("frames must be non-empty")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "14",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed encoding {out_path}")
    return out_path


def _submit_and_wait_comfyui_prompt(
    base_url: str,
    prompt: dict[str, Any],
    *,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Queue a ComfyUI API prompt and wait for completion via HTTP /prompt and /history."""
    import requests

    resp = requests.post(f"{base_url}/prompt", json={"prompt": prompt}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text}")
    prompt_id = str(resp.json()["prompt_id"])
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        hist = requests.get(f"{base_url}/history/{prompt_id}", timeout=15)
        if hist.status_code == 200:
            payload = hist.json()
            if prompt_id in payload:
                entry: dict[str, Any] = payload[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error ({prompt_id}): {status}")
                if entry.get("outputs"):
                    return entry
        time.sleep(1.5)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_s}s")


def execute_smoke09_benchmark(
    *,
    config_path: Path,
    comfyui_dir: Path,
    models_dir: Path,
    work_dir: Path,
    output_dir: Path,
    comfyui_url: str = "http://127.0.0.1:8188",
    stage: str = "still_and_diagnostics",
) -> dict[str, Any]:
    """Execute Smoke 09 comparative benchmark sequentially on local RTX 4070 8 GB (called ONLY with --execute when GPU is free)."""
    import psutil  # type: ignore[import-untyped]

    from puppet_restore.reconstruct import ComfyUILocalClient

    t0 = time.perf_counter()
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # REQ-01: Baseline snapshot + exact 727-729s interval extraction
    baseline_paths = {k: Path(v) for k, v in cfg["baselines"].items()}
    baseline_snap = snapshot_smoke09_baselines(baseline_paths)
    interval_spec = BenchmarkIntervalSpec(
        target_dc_timestamp_seconds=Fraction(cfg["interval"]["target_dc_timestamp_seconds"]),
        interval_start_dc_seconds=Fraction(cfg["interval"]["interval_start_dc_seconds"]),
        interval_end_dc_seconds=Fraction(cfg["interval"]["interval_end_dc_seconds"]),
        clip_start_dc_seconds=Fraction(cfg["interval"]["clip_start_dc_seconds"]),
        fps=Fraction(cfg["interval"]["fps"]),
    )
    canvas_w, canvas_h = int(cfg["canvas_size"][0]), int(cfg["canvas_size"][1])
    extracted = extract_benchmark_interval_with_audio(
        source_video=Path(cfg["baselines"]["source_original_30s"]),
        interval_spec=interval_spec,
        output_dir=output_dir / "interval_727_729",
        target_canvas_size=(canvas_w, canvas_h),
    )

    # Load or initialize approval gates (default all False)
    gates_path = output_dir / "smoke09-approval-gates.json"
    if gates_path.exists():
        gates = json.loads(gates_path.read_text(encoding="utf-8"))
    else:
        gates = dict(DEFAULT_APPROVAL_GATES)
        gates_path.write_text(json.dumps(gates, indent=2), encoding="utf-8")

    if stage != "still_and_diagnostics":
        check_stage_gate_or_raise(gates, stage=stage)

    registry = build_default_method_registry()
    dep_audit = audit_local_dependencies(
        comfyui_dir=comfyui_dir,
        models_dir=models_dir,
        work_dir=work_dir,
        method_registry=registry,
    )

    target_frame = cv2.imread(extracted["target_frame_path"])
    assert target_frame is not None
    seq_frames = [f for p in extracted["frame_paths"] if (f := cv2.imread(p)) is not None]
    method_results: dict[str, Any] = {}
    panels: list[tuple[str, np.ndarray]] = [("1. ORIGINAL DC 728s", target_frame)]

    # Load prior baselines for side-by-side visual comparison (Smoke 06, Smoke 07, Smoke 08, Master)
    for key, label in (
        ("master_comparison_crop", "2. MASTER 1080p REF (skekZok)"),
        ("smoke07_still", "3. PRIOR SMOKE 07"),
        ("smoke08_cand_b", "4. REJECTED SMOKE 08 (Cand B)"),
    ):
        if key in baseline_paths and baseline_paths[key].exists():
            im = cv2.imread(str(baseline_paths[key]))
            if im is not None:
                panels.append((label, im))

    # REQ-04 Stage 1: Layered Complete Character Keyframe (runs locally; preserves unknown regions)
    kf_t0 = time.perf_counter()
    kf_res = build_complete_character_keyframe(
        source_frame_bgr=target_frame,
        keyframe_spec=cfg["keyframe_spec"],
        asset_registry_path=Path(cfg["asset_registry_path"]),
        output_dir=output_dir / "method_keyframe_ebsynth" / "keyframe",
    )
    kf_img = cv2.imread(kf_res["keyframe_path"])
    assert kf_img is not None
    panels.append(("5. SMOKE 09 COMPLETE KEYFRAME (REQ-04)", kf_img))
    method_results["keyframe_complete"] = {
        "status": "completed_awaiting_human_approval",
        "runtime_s": round(time.perf_counter() - kf_t0, 3),
        "peak_ram_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
        "result": kf_res,
    }

    # REQ-04 Stage 2 (only if keyframe_approved_for_propagation=True and stage requests propagation)
    if stage in ("keyframe_propagation", "reconstruction_2s"):
        prop_t0 = time.perf_counter()
        u_mask = None
        if cfg["keyframe_spec"].get("unknown_regions"):
            u_mask = cv2.imread(cfg["keyframe_spec"]["unknown_regions"][0]["mask_path"], cv2.IMREAD_GRAYSCALE)
        opt_eb = Path(work_dir) / "ebsynth" / "ebsynth.exe"
        prop_res = propagate_keyframe_ebsynth_style(
            source_frames_bgr=seq_frames,
            keyframe_bgr=kf_img,
            keyframe_index=interval_spec.midpoint_relative_index,
            unknown_mask=u_mask,
            output_dir=output_dir / "method_keyframe_ebsynth" / "propagation_2s",
            external_ebsynth_bin=opt_eb if opt_eb.exists() else None,
        )
        method_results["keyframe_ebsynth_2s"] = {
            "status": "completed",
            "runtime_s": round(time.perf_counter() - prop_t0, 3),
            "result": prop_res,
        }

    # REQ-03: TAPE (native + experimental master-adapted) if available
    tape_info = dep_audit["methods"]["tape"]
    if tape_info["available_for_gpu_run"]:
        t_t0 = time.perf_counter()
        tape_plans = build_tape_execution_plans(
            interval_clip_path=Path(extracted["interval_clip_path"]),
            frame_paths=[Path(p) for p in extracted["frame_paths"]],
            master_reference_paths=[Path(p) for p in cfg["tape_master_reference_paths"]],
            tape_repo_dir=Path(work_dir) / "TAPE",
            checkpoint_path=Path(work_dir) / "TAPE" / "weights" / "checkpoint.pth",
            output_dir=output_dir / "method_tape",
        )
        proc = subprocess.run(tape_plans["tape_native_neighbors"]["command"], check=False, capture_output=True, text=True)
        method_results["tape"] = {
            "status": "completed" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "runtime_s": round(time.perf_counter() - t_t0, 3),
            "plans": tape_plans,
            "stderr_tail": proc.stderr[-1000:] if proc.stderr else "",
        }
    else:
        method_results["tape"] = {
            "status": "unavailable_missing_dependencies",
            "missing_items": tape_info["missing_items"],
        }

    # REQ-03 & REQ-05: SeedVR2 & VACE via local ComfyUI sequential execution (only when weights available)
    need_comfy = dep_audit["methods"]["seedvr2"]["available_for_gpu_run"] or dep_audit["methods"]["vace"]["available_for_gpu_run"]
    if need_comfy:
        client = ComfyUILocalClient(comfyui_dir=Path(comfyui_dir), base_url=comfyui_url, lowvram=True)
        client.ensure_running(output_dir / "comfyui_smoke09.log")
        try:
            comfy_input = Path(comfyui_dir) / "input"
            comfy_output = Path(comfyui_dir) / "output"
            if dep_audit["methods"]["seedvr2"]["available_for_gpu_run"]:
                s_t0 = time.perf_counter()
                in_name = "smoke09_target_728s.png"
                cv2.imwrite(str(comfy_input / in_name), target_frame)
                wf = build_seedvr2_comfyui_workflow(
                    variant="3b_int8",
                    input_image_name=in_name,
                    output_prefix="smoke09_seedvr2_3b",
                    frames_per_chunk=1,
                    temporal_overlap=0,
                )
                entry = _submit_and_wait_comfyui_prompt(client.base_url, wf["prompt"], timeout_s=900)
                client.free_vram()
                saved_files = [
                    str(comfy_output / img["filename"])
                    for out in entry.get("outputs", {}).values()
                    for img in out.get("images", [])
                ]
                if saved_files and Path(saved_files[0]).exists():
                    s_img = cv2.imread(saved_files[0])
                    if s_img is not None:
                        panels.append(("6. SMOKE 09 SEEDVR2 3B (RESTORATION)", s_img))
                method_results["seedvr2_3b"] = {
                    "status": "completed" if saved_files else "failed",
                    "runtime_s": round(time.perf_counter() - s_t0, 3),
                    "outputs": saved_files,
                    "meta": wf["meta"],
                }
            else:
                method_results["seedvr2_3b"] = {
                    "status": "unavailable_missing_dependencies",
                    "missing_items": dep_audit["methods"]["seedvr2"]["missing_items"],
                }

            if dep_audit["methods"]["vace"]["available_for_gpu_run"]:
                v_t0 = time.perf_counter()
                guides = build_non_human_structural_guides(
                    source_frames_bgr=seq_frames,
                    output_dir=output_dir / "method_vace" / "structural_guides",
                )
                ref_name = "smoke09_vace_ref_skekzok.png"
                ctrl_vid_name = "smoke09_vace_struct_2s.mp4"
                mask_vid_name = "smoke09_vace_mask_2s.mp4"
                cv2.imwrite(str(comfy_input / ref_name), kf_img)

                # Encode structural guides + union active foreground mask into ComfyUI input mp4s
                guide_frames = [g for p in guides["guide_frame_paths"] if (g := cv2.imread(p)) is not None]
                _encode_bgr_frames_to_mp4(guide_frames, comfy_input / ctrl_vid_name, fps=int(interval_spec.fps))

                union_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
                for lyr in list(cfg["keyframe_spec"].get("character_layers", [])) + list(cfg["keyframe_spec"].get("prop_layers", [])):
                    mp = Path(lyr["mask_path"])
                    if mp.exists():
                        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                        if m is not None:
                            if m.shape != (canvas_h, canvas_w):
                                m = cv2.resize(m, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
                            union_mask = np.maximum(union_mask, m)
                for ureg in cfg["keyframe_spec"].get("unknown_regions", []):
                    ump = Path(ureg["mask_path"])
                    if ump.exists():
                        um = cv2.imread(str(ump), cv2.IMREAD_GRAYSCALE)
                        if um is not None:
                            if um.shape != (canvas_h, canvas_w):
                                um = cv2.resize(um, (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST)
                            union_mask[um > 0] = 0
                mask_bgr = cv2.cvtColor(union_mask, cv2.COLOR_GRAY2BGR)
                _encode_bgr_frames_to_mp4([mask_bgr] * len(seq_frames), comfy_input / mask_vid_name, fps=int(interval_spec.fps))

                wf_v = build_vace_comfyui_workflow(
                    variant="wan21_vace_1.3b_fp16",
                    reference_image_name=ref_name,
                    control_video_name=ctrl_vid_name,
                    control_mask_name=mask_vid_name,
                    prompt=cfg["vace_prompt"],
                    frame_length=1 if stage == "still_and_diagnostics" else interval_spec.padded_4n_plus_1_frame_count,
                    trim_to_exact_frames=1 if stage == "still_and_diagnostics" else interval_spec.exact_frame_count,
                )
                entry_v = _submit_and_wait_comfyui_prompt(client.base_url, wf_v["prompt"], timeout_s=1800)
                client.free_vram()
                vace_files = [
                    str(comfy_output / img["filename"])
                    for out in entry_v.get("outputs", {}).values()
                    for img in out.get("images", [])
                ]
                if vace_files and Path(vace_files[0]).exists():
                    v_img = cv2.imread(vace_files[0])
                    if v_img is not None:
                        panels.append(("7. SMOKE 09 VACE 1.3B (REF+MASK)", v_img))
                method_results["vace_1_3b"] = {
                    "status": "completed" if vace_files else "failed",
                    "runtime_s": round(time.perf_counter() - v_t0, 3),
                    "outputs": vace_files,
                    "guides": guides,
                    "workflow_meta": wf_v["meta"],
                }
            else:
                method_results["vace_1_3b"] = {
                    "status": "unavailable_missing_dependencies",
                    "missing_items": dep_audit["methods"]["vace"]["missing_items"],
                }
        finally:
            client.free_vram()
            client.close()
    else:
        method_results["seedvr2_3b"] = {
            "status": "unavailable_missing_dependencies",
            "missing_items": dep_audit["methods"]["seedvr2"]["missing_items"],
        }
        method_results["vace_1_3b"] = {
            "status": "unavailable_missing_dependencies",
            "missing_items": dep_audit["methods"]["vace"]["missing_items"],
        }

    method_results["mocha"] = {
        "status": "research_comparator_deferred",
        "counts_as_runnable": False,
    }

    # REQ-06: Standardized comparison sheets
    detail_crops = {k: tuple(v) for k, v in cfg["detail_crops"].items()}
    comp_res = build_smoke09_comparison_artifacts(
        standard_canvas_size=(canvas_w, canvas_h),
        panels=panels,
        detail_crops=detail_crops,
        output_dir=output_dir / "comparisons",
    )

    # REQ-01 & REQ-07: Verify immutable source & prior baselines remained bit-for-bit unchanged
    baseline_verify = assert_smoke09_baselines_unchanged(baseline_snap)
    report = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stage": stage,
        "runtime_total_s": round(time.perf_counter() - t0, 3),
        "local_only": True,
        "external_uploads": False,
        "paid_apis": False,
        "interval": extracted,
        "baseline_integrity": baseline_verify,
        "approval_gates": gates,
        "method_results": method_results,
        "comparisons": comp_res,
    }
    report_path = output_dir / "smoke09-benchmark-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
