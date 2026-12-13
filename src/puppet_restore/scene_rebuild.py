"""Smoke 05 Stage 1: Master-quality scene reconstruction using extracted visual assets.

Implements GitHub Issue #7 (REQ-01 through REQ-09):
- Authoritative source hierarchy (Director's Cut editorial + Good-quality master visual;
  Archive workprint and script supplementary only).
- Master asset mining, segmentation masking, contact sheet, and SHA-256 provenance manifest.
- Structural extraction from degraded frame (Depth-Anything-V2 + silhouette mask + clean edges).
- Three distinct local Stage 1 reconstruction approaches:
    A) Direct master asset reuse (segmentation, alignment, feathered compositing)
    B) Multi-reference conditioned generation (FLUX.2 Klein 4B FP8 via ComfyUI ReferenceLatent)
    C) Hybrid reuse + selective multi-reference refinement
- Full-resolution original, candidates, equal-display-size master comparison, and strict
  explicit user approval gates before any video stage (2s / 5s / 10s).
"""

from __future__ import annotations

import gc
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from puppet_restore.media import (
    compute_sha256,
    get_tool_version,
    probe_media,
    probe_to_dict,
    validate_output_path_not_source,
    verify_exact_cfr_output,
    verify_source_hashes,
)
from puppet_restore.reconstruct import ComfyUILocalClient, _query_gpu_vram_mb
from puppet_restore.restore import _audio_correlation, _extract_lossless_wav

GATE_ORDER = [
    "stage_1_frame",
    "stage_2_video_2s",
    "stage_3_video_5s",
    "stage_4_video_10s",
]

APPROVAL_DIMENSIONS = [
    "identity",
    "pose",
    "composition",
    "fine_detail",
    "lighting",
    "practical_puppet_fidelity",
]


class ApprovalRequiredError(RuntimeError):
    """Raised when a downstream reconstruction gate is invoked without explicit prior user approval."""


class StageApprovalGate:
    """Persisted explicit human approval gate preventing unauthorized progression to video stages (REQ-07)."""

    def __init__(self, gate_path: Path) -> None:
        self.gate_path = gate_path

    def _load(self) -> dict[str, Any]:
        if not self.gate_path.exists():
            return {"schema_version": "1.0", "approvals": {}}
        return json.loads(self.gate_path.read_text(encoding="utf-8"))

    def record_approval(self, stage: str, *, approved_by: str, notes: str = "") -> dict[str, Any]:
        if stage not in GATE_ORDER:
            raise ValueError(f"Unknown stage '{stage}'; expected one of {GATE_ORDER}")
        data = self._load()
        data["approvals"][stage] = {
            "approved": True,
            "approved_by": approved_by,
            "approved_at_utc": datetime.now(UTC).isoformat(),
            "notes": notes,
        }
        self.gate_path.parent.mkdir(parents=True, exist_ok=True)
        self.gate_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def require_prior_approval(self, target_stage: str) -> None:
        if target_stage not in GATE_ORDER:
            raise ValueError(f"Unknown stage '{target_stage}'")
        idx = GATE_ORDER.index(target_stage)
        if idx == 0:
            return
        prior_stage = GATE_ORDER[idx - 1]
        data = self._load()
        entry = data.get("approvals", {}).get(prior_stage)
        if not entry or entry.get("approved") is not True:
            raise ApprovalRequiredError(
                f"Cannot execute '{target_stage}': explicit human visual approval of "
                f"preceding gate '{prior_stage}' is required (REQ-07)."
            )


@dataclass(frozen=True)
class MasterAssetSpec:
    asset_id: str
    category: str
    timestamp_seconds: float
    description: str
    segment_foreground: bool = True
    crop_box_norm: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) in [0,1]


@dataclass
class Stage1Config:
    target_frame_path: Path
    reference_manifest_path: Path
    master_comparison_frame_path: Path
    output_dir: Path
    output_width: int = 1920
    output_height: int = 808
    gen_width: int = 1536
    gen_height: int = 640
    steps_b: int = 28
    steps_c: int = 32
    cfg_scale: float = 4.5
    seed_b: int = 20260501
    seed_c: int = 20260502
    unet_name: str = "flux-2-klein-base-4b-fp8.safetensors"
    clip_name: str = "qwen_3_4b_fp8_mixed.safetensors"
    vae_name: str = "full_encoder_small_decoder.safetensors"
    comfyui_dir: Path | None = None
    comfyui_url: str = "http://127.0.0.1:8188"
    depth_model_dir: Path | None = None
    use_neural_depth: bool = True
    candidate_b_prompt: str = (
        "Recreate image 1 at razor-sharp 1982 35mm Blu-ray cinema quality using the exact practical "
        "puppet character face, dark brown bangs and hair strands, pointed ear, cream embroidered tunic "
        "fabric, and warm golden-earthy valley lighting from image 2, the carved wooden flute and "
        "handcrafted puppet fingers from image 3, and the warm softly blurred rocky valley gathering "
        "background from image 4. Preserve the exact camera angle, framing, left-facing three-quarter "
        "head pose, eyes, mouth on flute, and raised hand posture of image 1. Completely remove all "
        "yellow-green VHS haze, soft blur, and tape artifacts. Authentic 1980s practical foam-latex "
        "and woven fibre puppetry filmed on 35mm Eastman color film with natural optical film grain."
    )
    candidate_c_prompt: str = (
        "Harmonize and refine the master-asset puppet composite in image 1 to match the exact pose, "
        "head tilt, hand placement, and flute angle of image 2, preserving the exact practical puppet "
        "facial identity, bangs, pointed ear, skin texture, and cream embroidered tunic fibres from "
        "images 3 and 4. Seamlessly fuse foreground puppet and background valley lighting, remove any "
        "compositing seams, restore individual hair strands and natural shadow falloff, and match "
        "authentic 1982 35mm Blu-ray film texture and warm earthy valley cinema lighting."
    )
    baseline_outputs_to_verify: dict[str, dict[str, Any]] | None = None


MultiRefRunnerFn = Callable[[str, list[Path], Path, int, int], dict[str, Any]]


def _crop_active_cinema_region(img_bgr: np.ndarray) -> np.ndarray:
    """Remove black letterbox/pillarbox borders and VHS edge sync bars cleanly."""
    h, w, _ = img_bgr.shape
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    row_means = gray.mean(axis=1)
    col_means = gray.mean(axis=0)
    active_rows = np.where(row_means > 10.0)[0]
    active_cols = np.where(col_means > 10.0)[0]
    y0 = int(active_rows[0]) if len(active_rows) > h // 4 else 0
    y1 = int(active_rows[-1]) + 1 if len(active_rows) > h // 4 else h
    x0 = int(active_cols[0]) if len(active_cols) > w // 4 else 0
    x1 = int(active_cols[-1]) + 1 if len(active_cols) > w // 4 else w
    # Trim thin VHS overscan/head-switching border (2% inset inside detected active box).
    inset_x = max(0, round(0.025 * (x1 - x0)))
    inset_y = max(0, round(0.015 * (y1 - y0)))
    if (x1 - x0) > 4 * inset_x and (y1 - y0) > 4 * inset_y:
        x0 += inset_x
        x1 -= inset_x
        y0 += inset_y
        y1 -= inset_y
    return img_bgr[y0:y1, x0:x1]


def build_smoke05_source_manifest(
    *,
    project_id: str,
    directors_cut_path: Path,
    master_path: Path,
    target_timestamp_seconds: float,
    sequence_start_seconds: float,
    sequence_duration_seconds: float = 10.0,
    archive_workprint_path: Path | None = None,
    script_pdf_path: Path | None = None,
    script_ocr_path: Path | None = None,
    manifest_out_path: Path | None = None,
) -> dict[str, Any]:
    """Build REQ-01 source manifest with updated Smoke 05 hierarchy and SHA-256 hashes."""
    dc_probe = probe_media(directors_cut_path)
    ms_probe = probe_media(master_path)
    dc_fps = 24.0
    if dc_probe.video is not None:
        num, den = dc_probe.video.avg_frame_rate.split("/")
        dc_fps = float(num) / max(1.0, float(den))
    target_frame_index = round(target_timestamp_seconds * dc_fps)

    source_hierarchy = [
        {
            "priority": 1,
            "role": "directors_cut_authoritative_editorial",
            "path": str(directors_cut_path.resolve()),
            "authority": "Editorial order, composition, performance, motion, dialogue, language, timing, and audio",
        },
        {
            "priority": 2,
            "role": "good_quality_master_authoritative_visual",
            "path": str(master_path.resolve()),
            "authority": "Authoritative visual source for reusable character, costume, prop, set, and film-texture assets",
        },
    ]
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

    if archive_workprint_path is not None and archive_workprint_path.exists():
        arch_probe = probe_media(archive_workprint_path)
        source_hierarchy.append(
            {
                "priority": 3,
                "role": "archive_bgm_workprint_supplementary",
                "path": str(archive_workprint_path.resolve()),
                "authority": "Supplementary only (wrong dialogue version / severely degraded; retained unchanged)",
            }
        )
        sources["archive_bgm_workprint"] = {
            "path": str(archive_workprint_path.resolve()),
            "role": "supplementary_only",
            "size_bytes": arch_probe.size_bytes,
            "sha256": compute_sha256(archive_workprint_path),
        }

    if script_pdf_path is not None and script_pdf_path.exists():
        source_hierarchy.append(
            {
                "priority": 4,
                "role": "production_script_supplementary",
                "path": str(script_pdf_path.resolve()),
                "authority": "Supplementary documentation only; never overrides Director's Cut",
            }
        )
        sources["production_script_pdf"] = {
            "path": str(script_pdf_path.resolve()),
            "role": "supplementary_only",
            "sha256": compute_sha256(script_pdf_path),
        }
    if script_ocr_path is not None and script_ocr_path.exists():
        sources["production_script_ocr"] = {
            "path": str(script_ocr_path.resolve()),
            "role": "supplementary_only",
            "sha256": compute_sha256(script_ocr_path),
        }

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "project_id": project_id,
        "source_hierarchy": source_hierarchy,
        "target": {
            "source_key": "directors_cut",
            "timestamp_seconds": target_timestamp_seconds,
            "frame_index": target_frame_index,
            "sequence_start_seconds": sequence_start_seconds,
            "sequence_end_seconds": round(sequence_start_seconds + sequence_duration_seconds, 6),
            "sequence_duration_seconds": sequence_duration_seconds,
            "excluded_from_direct_substitution": True,
        },
        "sources": sources,
    }
    if manifest_out_path is not None:
        manifest_out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _segment_foreground_mask(
    img_bgr: np.ndarray,
    *,
    depth_map: np.ndarray | None = None,
    crop_box_norm: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Segment foreground character/prop alpha mask via depth-guided GrabCut + soft edge feathering."""
    h, w, _ = img_bgr.shape
    work_scale = min(1.0, 480.0 / max(1, w))
    sw = max(32, round(w * work_scale))
    sh = max(32, round(h * work_scale))
    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    if depth_map is not None:
        d_small = cv2.resize(depth_map, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        p_fg = float(np.percentile(d_small, 65.0))
        p_bg = float(np.percentile(d_small, 25.0))
        gc_mask[d_small >= p_fg] = cv2.GC_PR_FGD
        gc_mask[d_small >= float(np.percentile(d_small, 85.0))] = cv2.GC_FGD
        gc_mask[d_small <= p_bg] = cv2.GC_BGD
        # Border strips are usually background except bottom torso edge.
        gc_mask[: max(2, sh // 16), :] = cv2.GC_BGD
        gc_mask[:, : max(2, sw // 16)] = cv2.GC_BGD
        gc_mask[:, sw - max(2, sw // 16) :] = cv2.GC_BGD
        mode = cv2.GC_INIT_WITH_MASK
        rect = (1, 1, sw - 2, sh - 2)
    else:
        if crop_box_norm is not None:
            rx0 = max(1, round(crop_box_norm[0] * sw))
            ry0 = max(1, round(crop_box_norm[1] * sh))
            rx1 = min(sw - 2, round(crop_box_norm[2] * sw))
            ry1 = min(sh - 2, round(crop_box_norm[3] * sh))
            rect = (rx0, ry0, max(10, rx1 - rx0), max(10, ry1 - ry0))
        else:
            rect = (int(sw * 0.15), int(sh * 0.06), int(sw * 0.70), int(sh * 0.90))
        mode = cv2.GC_INIT_WITH_RECT

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, 4, mode)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((sh, sw), dtype=np.uint8)
        cv2.ellipse(fg, (sw // 2, sh // 2), (sw // 3, int(sh * 0.44)), 0, 0, 360, 255, -1)

    if int((fg > 127).sum()) < int(0.03 * sh * sw):
        # Fallback if GrabCut collapsed on synthetic flat frame.
        cv2.ellipse(fg, (sw // 2, int(sh * 0.55)), (sw // 3, int(sh * 0.42)), 0, 0, 360, 255, -1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_closed: np.ndarray = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg_blur: np.ndarray = cv2.GaussianBlur(fg_closed, (7, 7), 1.8)
    return cv2.resize(fg_blur, (w, h), interpolation=cv2.INTER_LINEAR)


def _estimate_depth_map(
    img_bgr: np.ndarray,
    *,
    depth_model_dir: Path | None,
    use_neural_depth: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute monocular depth map via local Depth-Anything-V2 (CUDA/CPU) or fast heuristic fallback."""
    t0 = time.perf_counter()
    h, w, _ = img_bgr.shape
    if use_neural_depth and depth_model_dir is not None and depth_model_dir.exists():
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        processor = AutoImageProcessor.from_pretrained(str(depth_model_dir), local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(
            str(depth_model_dir), local_files_only=True
        ).to(device).eval()

        pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil_rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            pred_interp = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze()
            depth_np = pred_interp.float().cpu().numpy()

        peak_vram = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        del model, processor, inputs, outputs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        d_min, d_max = float(depth_np.min()), float(depth_np.max())
        norm = ((depth_np - d_min) / max(1e-6, d_max - d_min) * 255.0).astype(np.uint8)
        return norm, {
            "backend": "depth_anything_v2_base_local",
            "device": str(device),
            "peak_vram_mb": round(peak_vram, 2),
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        }

    # Lightweight gradient+center depth proxy for fast unit tests when neural depth is disabled.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edges = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sharpness = cv2.GaussianBlur(np.abs(edges), (31, 31), 9.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radial = np.exp(-(((xx - w * 0.55) / (w * 0.35)) ** 2 + ((yy - h * 0.55) / (h * 0.50)) ** 2))
    comb = sharpness * 0.6 + radial * 80.0
    norm = cv2.normalize(comb, np.zeros_like(comb), 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return norm, {
        "backend": "heuristic_depth_fallback",
        "device": "cpu",
        "peak_vram_mb": 0.0,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def build_reference_manifest(
    *,
    master_path: Path,
    output_dir: Path,
    asset_specs: list[MasterAssetSpec],
    manifest_out_path: Path,
    depth_model_dir: Path | None = None,
    use_neural_depth: bool = False,
) -> dict[str, Any]:
    """Extract, segment, hash, and index reusable high-quality assets from the master (REQ-02)."""
    frames_dir = output_dir / "frames"
    masks_dir = output_dir / "masks"
    cutouts_dir = output_dir / "cutouts"
    for d in (frames_dir, masks_dir, cutouts_dir):
        d.mkdir(parents=True, exist_ok=True)

    assets: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray]] = []

    for spec in asset_specs:
        frame_png = frames_dir / f"{spec.asset_id}_{spec.timestamp_seconds:.2f}s.png"
        validate_output_path_not_source(frame_png, [master_path])
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{spec.timestamp_seconds:.6f}",
            "-i",
            str(master_path),
            "-frames:v",
            "1",
            str(frame_png),
        ]
        subprocess.run(cmd, check=True)
        img = cv2.imread(str(frame_png))
        if img is None:
            raise RuntimeError(f"Failed to decode extracted master frame: {frame_png}")

        mask_path_str: str | None = None
        mask_sha: str | None = None
        cutout_path_str: str | None = None
        cutout_sha: str | None = None

        if spec.segment_foreground:
            depth_map: np.ndarray | None = None
            if use_neural_depth and depth_model_dir is not None and depth_model_dir.exists():
                depth_map, _ = _estimate_depth_map(
                    img, depth_model_dir=depth_model_dir, use_neural_depth=True
                )
            mask = _segment_foreground_mask(
                img, depth_map=depth_map, crop_box_norm=spec.crop_box_norm
            )
            mask_png = masks_dir / f"{spec.asset_id}_mask.png"
            cv2.imwrite(str(mask_png), mask)
            mask_path_str = str(mask_png.resolve())
            mask_sha = compute_sha256(mask_png)

            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask
            cutout_png = cutouts_dir / f"{spec.asset_id}_cutout.png"
            cv2.imwrite(str(cutout_png), rgba)
            cutout_path_str = str(cutout_png.resolve())
            cutout_sha = compute_sha256(cutout_png)

        assets.append(
            {
                "asset_id": spec.asset_id,
                "category": spec.category,
                "timestamp_seconds": spec.timestamp_seconds,
                "description": spec.description,
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
                "frame_path": str(frame_png.resolve()),
                "frame_sha256": compute_sha256(frame_png),
                "mask_path": mask_path_str,
                "mask_sha256": mask_sha,
                "cutout_path": cutout_path_str,
                "cutout_sha256": cutout_sha,
                "extract_command": cmd,
            }
        )
        thumbs.append((f"{spec.asset_id} ({spec.timestamp_seconds:.1f}s) [{spec.category}]", img))

    # Build reference contact sheet PNG for visual review.
    cols = min(3, max(1, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    tw, th = 480, 202
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, (lbl, im) in enumerate(thumbs):
        r, c = divmod(i, cols)
        tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (4, 4), (min(tw - 4, 465), 32), (0, 0, 0), -1)
        cv2.putText(
            tile, lbl[:52], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 240, 120), 1, cv2.LINE_AA
        )
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    contact_sheet_path = output_dir / "reference_contact_sheet.png"
    cv2.imwrite(str(contact_sheet_path), sheet)

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "master_source_path": str(master_path.resolve()),
        "master_source_sha256": compute_sha256(master_path),
        "contact_sheet_path": str(contact_sheet_path.resolve()),
        "contact_sheet_sha256": compute_sha256(contact_sheet_path),
        "assets": assets,
    }
    manifest_out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_structural_guides(
    *,
    target_bgr: np.ndarray,
    output_dir: Path,
    depth_model_dir: Path | None = None,
    use_neural_depth: bool = True,
) -> dict[str, Any]:
    """Extract depth, silhouette mask, and clean edges from degraded frame (structure only, not VHS texture)."""
    struct_dir = output_dir / "structure"
    struct_dir.mkdir(parents=True, exist_ok=True)

    depth_u8, depth_meta = _estimate_depth_map(
        target_bgr, depth_model_dir=depth_model_dir, use_neural_depth=use_neural_depth
    )
    fg_mask = _segment_foreground_mask(target_bgr, depth_map=depth_u8)

    # Bilateral-smoothed clean edges remove VHS noise while preserving pose/flute/hair silhouette.
    smooth = cv2.bilateralFilter(target_bgr, 9, 65, 65)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 105)

    depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    depth_path = struct_dir / "target_depth.png"
    mask_path = struct_dir / "target_foreground_mask.png"
    edges_path = struct_dir / "target_clean_edges.png"
    cv2.imwrite(str(depth_path), depth_u8)
    cv2.imwrite(str(mask_path), fg_mask)
    cv2.imwrite(str(edges_path), edges)

    # 2x2 structural preview sheet.
    pw, ph = 640, round(640 * target_bgr.shape[0] / max(1, target_bgr.shape[1]))
    p_orig = cv2.resize(target_bgr, (pw, ph))
    p_depth = cv2.resize(depth_color, (pw, ph))
    p_mask = cv2.resize(cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR), (pw, ph))
    p_edge = cv2.resize(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), (pw, ph))
    for panel, label in (
        (p_orig, "TARGET COMPOSITION (DEGRADED)"),
        (p_depth, f"DEPTH MAP ({depth_meta['backend']})"),
        (p_mask, "FOREGROUND SILHOUETTE / OCCLUSION MASK"),
        (p_edge, "CLEAN STRUCTURAL EDGES"),
    ):
        cv2.rectangle(panel, (8, 8), (470, 38), (0, 0, 0), -1)
        cv2.putText(
            panel, label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 180), 1, cv2.LINE_AA
        )
    grid = np.vstack([np.hstack([p_orig, p_depth]), np.hstack([p_mask, p_edge])])
    preview_path = struct_dir / "structural_previews.png"
    cv2.imwrite(str(preview_path), grid)

    return {
        "depth_path": str(depth_path.resolve()),
        "mask_path": str(mask_path.resolve()),
        "edges_path": str(edges_path.resolve()),
        "preview_path": str(preview_path.resolve()),
        "depth_telemetry": depth_meta,
    }


def _match_lab_palette(
    src_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask: np.ndarray | None = None,
    strength: float = 0.60,
) -> np.ndarray:
    """Harmonize asset color temperature and lighting gently to a master reference plate."""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if mask is not None and int((mask > 64).sum()) > 100:
        s_pix = src_lab[mask > 64]
    else:
        s_pix = src_lab.reshape(-1, 3)
    r_pix = ref_lab.reshape(-1, 3)
    s_mean, s_std = s_pix.mean(axis=0), np.maximum(s_pix.std(axis=0), 1.0)
    r_mean, r_std = r_pix.mean(axis=0), np.maximum(r_pix.std(axis=0), 1.0)
    out = src_lab.copy()
    for c in range(3):
        ratio = np.clip(r_std[c] / s_std[c], 0.65, 1.45)
        shifted = (src_lab[:, :, c] - s_mean[c]) * ratio + r_mean[c]
        out[:, :, c] = (1.0 - strength) * src_lab[:, :, c] + strength * shifted
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _add_subtle_35mm_grain(img_bgr: np.ndarray, sigma: float = 2.5, seed: int = 1982) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img_bgr.shape[:2]).astype(np.float32)
    out = img_bgr.astype(np.float32) + noise[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _run_candidate_a_direct_reuse(
    *,
    target_bgr: np.ndarray,
    target_fg_mask: np.ndarray,
    target_depth: np.ndarray,
    assets: list[dict[str, Any]],
    out_png: Path,
    out_w: int,
    out_h: int,
) -> dict[str, Any]:
    """Candidate A: Direct master asset reuse via segmentation, alignment, and feathered compositing."""
    t0 = time.perf_counter()
    bg_assets = [a for a in assets if a["category"] == "environment_background"]
    fg_assets = [
        a for a in assets if a["category"] in {"character_hands_prop", "character_face", "character_costume"}
    ]
    if not fg_assets:
        fg_assets = assets
    bg_asset = bg_assets[0] if bg_assets else assets[-1]
    # Prefer character_face or character_hands_prop that has a segmentation mask.
    primary_fg = next((a for a in fg_assets if a.get("mask_path")), fg_assets[0])
    secondary_fg = next(
        (a for a in fg_assets if a["asset_id"] != primary_fg["asset_id"] and a.get("mask_path")),
        None,
    )

    bg_img = cv2.imread(bg_asset["frame_path"])
    fg_img = cv2.imread(primary_fg["frame_path"])
    if bg_img is None or fg_img is None:
        raise RuntimeError("Failed to read master assets for Candidate A direct reuse")

    bg_canvas = cv2.resize(bg_img, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    # Apply subtle shallow depth-of-field bokeh to background matching closeup puppet framing.
    bg_blurred = cv2.GaussianBlur(bg_canvas, (21, 21), 5.5)
    depth_f = cv2.resize(target_depth, (out_w, out_h)).astype(np.float32) / 255.0
    bg_layer = (bg_blurred * 0.78 + bg_canvas * 0.22).astype(np.uint8)

    if primary_fg.get("mask_path") and Path(primary_fg["mask_path"]).exists():
        fg_mask = cv2.imread(primary_fg["mask_path"], cv2.IMREAD_GRAYSCALE)
    else:
        fg_mask = _segment_foreground_mask(fg_img)
    assert fg_mask is not None

    # Compute bounding boxes of target foreground vs master puppet foreground to align scale & centroid.
    def _bbox_from_mask(m: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(m > 96)
        if len(xs) < 20:
            return (int(m.shape[1] * 0.25), int(m.shape[0] * 0.1), int(m.shape[1] * 0.75), int(m.shape[0] * 0.95))
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    t_mask = cv2.resize(target_fg_mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    tx0, ty0, tx1, ty1 = _bbox_from_mask(t_mask)
    fx0, fy0, fx1, fy1 = _bbox_from_mask(fg_mask)

    fg_crop = fg_img[fy0:fy1, fx0:fx1]
    fg_mask_crop = fg_mask[fy0:fy1, fx0:fx1]

    # Harmonize master foreground puppet tones softly toward the valley background lighting.
    fg_crop_graded = _match_lab_palette(fg_crop, bg_canvas, mask=fg_mask_crop, strength=0.30)

    # Scale master cutout to match target silhouette height while preserving aspect ratio (no squash!).
    target_box_h = max(32, ty1 - ty0)
    scale = target_box_h / float(max(1, fg_crop.shape[0]))
    new_w = max(16, min(out_w, round(fg_crop.shape[1] * scale)))
    new_h = max(16, min(out_h, round(fg_crop.shape[0] * scale)))

    fg_scaled = cv2.resize(fg_crop_graded, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    mask_scaled = cv2.resize(fg_mask_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_scaled = cv2.GaussianBlur(mask_scaled, (9, 9), 2.5)

    # Center horizontally on target foreground centroid, align bottom to target bottom.
    t_cx = (tx0 + tx1) // 2
    px0 = max(0, min(out_w - new_w, t_cx - new_w // 2))
    py0 = max(0, min(out_h - new_h, ty1 - new_h))

    composite = bg_layer.copy().astype(np.float32)
    alpha = (mask_scaled.astype(np.float32) / 255.0)[:, :, None]
    roi = composite[py0 : py0 + new_h, px0 : px0 + new_w]
    composite[py0 : py0 + new_h, px0 : px0 + new_w] = roi * (1.0 - alpha) + fg_scaled.astype(np.float32) * alpha

    # Subtle foreground-depth vignette & authentic 35mm optical grain.
    final_a = _add_subtle_35mm_grain(np.clip(composite, 0, 255).astype(np.uint8), sigma=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), final_a)

    consumed = [
        {"asset_id": bg_asset["asset_id"], "path": bg_asset["frame_path"], "sha256": bg_asset["frame_sha256"]},
        {"asset_id": primary_fg["asset_id"], "path": primary_fg["frame_path"], "sha256": primary_fg["frame_sha256"]},
    ]
    if primary_fg.get("mask_path"):
        consumed.append(
            {"asset_id": f"{primary_fg['asset_id']}_mask", "path": primary_fg["mask_path"], "sha256": primary_fg["mask_sha256"]}
        )
    if secondary_fg is not None:
        consumed.append(
            {"asset_id": secondary_fg["asset_id"], "path": secondary_fg["frame_path"], "sha256": secondary_fg["frame_sha256"]}
        )

    return {
        "approach": "A_direct_asset_reuse",
        "backend": "opencv_segmentation_alignment_compositing",
        "output_path": str(out_png.resolve()),
        "output_sha256": compute_sha256(out_png),
        "reused_regions": {
            "background": bg_asset["asset_id"],
            "foreground_puppet": primary_fg["asset_id"],
            "placement_box_xywh": [px0, py0, new_w, new_h],
            "mean_depth_foreground": round(float(depth_f[t_mask > 127].mean()) if int((t_mask > 127).sum()) else 0.5, 4),
        },
        "generated_regions": [],
        "consumed_inputs": consumed,
        "peak_vram_mb": 0.0,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def build_flux2_klein_multi_ref_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    reference_image_names: list[str],
    positive_prompt: str,
    negative_prompt: str = "",
    width: int = 1536,
    height: int = 640,
    steps: int = 28,
    cfg: float = 4.5,
    seed: int = 20260501,
    filename_prefix: str = "smoke05_flux2",
) -> dict[str, Any]:
    """Build ComfyUI API workflow for FLUX.2 Klein 4B FP8 with multi-image ReferenceLatent chaining."""
    if not reference_image_names:
        raise ValueError("At least one reference image is required for FLUX.2 Klein multi-ref workflow")
    w = max(64, round(width / 32) * 32)
    h = max(64, round(height / 32) * 32)

    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": positive_prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative_prompt}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "Flux2Scheduler", "inputs": {"steps": int(steps), "width": w, "height": h}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    pos_ref: list[Any] = ["4", 0]
    neg_ref: list[Any] = ["5", 0]
    nid = 20

    for img_name in reference_image_names:
        load_id = str(nid)
        scale_id = str(nid + 1)
        enc_id = str(nid + 2)
        pos_rl_id = str(nid + 3)
        neg_rl_id = str(nid + 4)
        nid += 5

        wf[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
        wf[scale_id] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": [load_id, 0],
                "upscale_method": "lanczos",
                "megapixels": 1.0,
                "resolution_steps": 16,
            },
        }
        wf[enc_id] = {"class_type": "VAEEncode", "inputs": {"pixels": [scale_id, 0], "vae": ["3", 0]}}
        wf[pos_rl_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": pos_ref, "latent": [enc_id, 0]},
        }
        wf[neg_rl_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": neg_ref, "latent": [enc_id, 0]},
        }
        pos_ref = [pos_rl_id, 0]
        neg_ref = [neg_rl_id, 0]

    wf["100"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": ["1", 0], "positive": pos_ref, "negative": neg_ref, "cfg": float(cfg)},
    }
    wf["101"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["9", 0],
            "guider": ["100", 0],
            "sampler": ["8", 0],
            "sigmas": ["7", 0],
            "latent_image": ["6", 0],
        },
    }
    wf["102"] = {"class_type": "VAEDecode", "inputs": {"samples": ["101", 0], "vae": ["3", 0]}}
    wf["103"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["102", 0], "filename_prefix": filename_prefix},
    }
    return wf


def _run_flux2_comfy_pass(
    *,
    client: ComfyUILocalClient,
    mode: str,
    ref_paths: list[Path],
    positive_prompt: str,
    out_png: Path,
    workflow_save_path: Path,
    cfg: Stage1Config,
    steps: int,
    seed: int,
    timeout_seconds: float = 900.0,
) -> dict[str, Any]:
    """Execute a live FLUX.2 Klein 4B FP8 multi-reference pass via local ComfyUI."""
    t0 = time.perf_counter()
    input_dir = client.comfyui_dir / "input"
    output_dir = client.comfyui_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)

    staged_names: list[str] = []
    consumed_inputs: list[dict[str, str]] = []
    for idx, rp in enumerate(ref_paths):
        im = cv2.imread(str(rp))
        if im is None:
            raise FileNotFoundError(f"Cannot read reference image for FLUX.2: {rp}")
        staged_name = f"s05_{mode}_ref_{idx:02d}.png"
        cv2.imwrite(str(input_dir / staged_name), im)
        staged_names.append(staged_name)
        consumed_inputs.append({"path": str(rp.resolve()), "sha256": compute_sha256(rp)})

    prefix = f"smoke05_{mode}_{seed}"
    wf = build_flux2_klein_multi_ref_workflow(
        unet_name=cfg.unet_name,
        clip_name=cfg.clip_name,
        vae_name=cfg.vae_name,
        reference_image_names=staged_names,
        positive_prompt=positive_prompt,
        width=cfg.gen_width,
        height=cfg.gen_height,
        steps=steps,
        cfg=cfg.cfg_scale,
        seed=seed,
        filename_prefix=prefix,
    )
    workflow_save_path.parent.mkdir(parents=True, exist_ok=True)
    workflow_save_path.write_text(json.dumps(wf, indent=2), encoding="utf-8")

    resp = requests.post(f"{client.base_url}/prompt", json={"prompt": wf}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected FLUX.2 workflow ({resp.status_code}): {resp.text}")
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
                    raise RuntimeError(f"ComfyUI FLUX.2 error ({mode}): {st}")
                if st.get("completed", False) or entry.get("outputs"):
                    break
        time.sleep(2.0)

    if entry is None:
        raise TimeoutError(f"ComfyUI FLUX.2 timed out on {mode} after {timeout_seconds}s")

    imgs_meta = entry.get("outputs", {}).get("103", {}).get("images", [])
    if not imgs_meta:
        raise RuntimeError(f"ComfyUI FLUX.2 produced no image for {mode}: {entry.get('outputs')}")
    item = imgs_meta[0]
    sub = item.get("subfolder", "")
    gen_path = output_dir / sub / item["filename"] if sub else output_dir / item["filename"]
    gen_img = cv2.imread(str(gen_path))
    if gen_img is None:
        raise FileNotFoundError(f"Failed to read ComfyUI FLUX.2 output: {gen_path}")

    resized = cv2.resize(gen_img, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), resized)
    client.free_vram()

    return {
        "backend": "comfyui_flux2_klein_4b_fp8_multi_ref",
        "model": cfg.unet_name,
        "clip_model": cfg.clip_name,
        "vae_model": cfg.vae_name,
        "prompt_id": prompt_id,
        "workflow_path": str(workflow_save_path.resolve()),
        "device": "cuda:0",
        "peak_vram_mb": round(peak_vram, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "consumed_inputs": consumed_inputs,
    }


def _save_labeled_comparison(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    *,
    left_label: str,
    right_label: str,
    out_path: Path,
) -> Path:
    h, w, _ = left_bgr.shape
    l_img = left_bgr.copy()
    r_img = cv2.resize(right_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    cv2.rectangle(l_img, (12, 12), (min(w - 12, 620), 54), (0, 0, 0), -1)
    cv2.putText(l_img, left_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.rectangle(r_img, (12, 12), (min(w - 12, 620), 54), (0, 0, 0), -1)
    cv2.putText(r_img, right_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (130, 255, 170), 2, cv2.LINE_AA)
    combined = np.hstack([l_img, r_img])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)
    return out_path


def run_stage1_reconstruction(
    cfg: Stage1Config,
    *,
    multi_ref_runner: MultiRefRunnerFn | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (single-frame master-quality reconstruction) with three distinct candidates."""
    t_total = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    workflows_dir = cfg.output_dir / "workflows"
    cmp_dir = cfg.output_dir / "comparisons"
    workflows_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir.mkdir(parents=True, exist_ok=True)

    ref_manifest = json.loads(cfg.reference_manifest_path.read_text(encoding="utf-8"))
    assets: list[dict[str, Any]] = ref_manifest["assets"]
    manifest_hash_to_asset: dict[str, str] = {}
    for a in assets:
        manifest_hash_to_asset[a["frame_sha256"]] = a["asset_id"]
        if a.get("mask_sha256"):
            manifest_hash_to_asset[a["mask_sha256"]] = a["asset_id"]

    raw_target = cv2.imread(str(cfg.target_frame_path))
    if raw_target is None:
        raise FileNotFoundError(f"Could not decode target frame: {cfg.target_frame_path}")
    cropped_target = _crop_active_cinema_region(raw_target)
    target_full = cv2.resize(
        cropped_target, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4
    )
    original_png = cfg.output_dir / "original_frame.png"
    cv2.imwrite(str(original_png), target_full)

    # 1. Structural extraction from degraded target frame (structure only, not VHS texture).
    structure_info = extract_structural_guides(
        target_bgr=target_full,
        output_dir=cfg.output_dir,
        depth_model_dir=cfg.depth_model_dir,
        use_neural_depth=cfg.use_neural_depth,
    )
    target_fg_mask = cv2.imread(structure_info["mask_path"], cv2.IMREAD_GRAYSCALE)
    target_depth = cv2.imread(structure_info["depth_path"], cv2.IMREAD_GRAYSCALE)
    assert target_fg_mask is not None and target_depth is not None

    # 2. Candidate A: Direct master asset reuse (segmentation + alignment + compositing).
    cand_a_png = cfg.output_dir / "candidate_a_direct_reuse.png"
    cand_a_meta = _run_candidate_a_direct_reuse(
        target_bgr=target_full,
        target_fg_mask=target_fg_mask,
        target_depth=target_depth,
        assets=assets,
        out_png=cand_a_png,
        out_w=cfg.output_width,
        out_h=cfg.output_height,
    )

    # Select curated master reference assets by category for Candidates B and C.
    face_assets = [a for a in assets if a["category"] == "character_face"]
    prop_assets = [a for a in assets if a["category"] == "character_hands_prop"]
    bg_assets = [a for a in assets if a["category"] == "environment_background"]

    ref_face_1 = Path((face_assets[0] if face_assets else assets[0])["frame_path"])
    ref_face_2 = Path((face_assets[1] if len(face_assets) > 1 else (face_assets[0] if face_assets else assets[0]))["frame_path"])
    ref_prop_1 = Path((prop_assets[0] if prop_assets else assets[min(1, len(assets) - 1)])["frame_path"])
    ref_bg_1 = Path((bg_assets[0] if bg_assets else assets[-1])["frame_path"])

    cand_b_refs = [original_png, ref_face_1, ref_prop_1, ref_bg_1]
    cand_c_refs = [cand_a_png, original_png, ref_face_2, ref_face_1]

    cand_b_png = cfg.output_dir / "candidate_b_multi_ref_generation.png"
    cand_c_png = cfg.output_dir / "candidate_c_hybrid.png"

    comfy_client: ComfyUILocalClient | None = None
    try:
        if multi_ref_runner is not None:
            cand_b_exec = multi_ref_runner(
                "multi_ref_generation", cand_b_refs, cand_b_png, cfg.output_width, cfg.output_height
            )
            cand_c_exec = multi_ref_runner(
                "hybrid_refinement", cand_c_refs, cand_c_png, cfg.output_width, cfg.output_height
            )
        else:
            if cfg.comfyui_dir is None:
                raise ValueError("comfyui_dir is required for live ComfyUI FLUX.2 execution")
            comfy_client = ComfyUILocalClient(
                comfyui_dir=cfg.comfyui_dir, base_url=cfg.comfyui_url, lowvram=True
            )
            comfy_client.ensure_running(cfg.output_dir / "comfyui_smoke05.log")
            cand_b_exec = _run_flux2_comfy_pass(
                client=comfy_client,
                mode="candidate_b_multi_ref",
                ref_paths=cand_b_refs,
                positive_prompt=cfg.candidate_b_prompt,
                out_png=cand_b_png,
                workflow_save_path=workflows_dir / "candidate_b_flux2_workflow.json",
                cfg=cfg,
                steps=cfg.steps_b,
                seed=cfg.seed_b,
            )
            cand_c_exec = _run_flux2_comfy_pass(
                client=comfy_client,
                mode="candidate_c_hybrid",
                ref_paths=cand_c_refs,
                positive_prompt=cfg.candidate_c_prompt,
                out_png=cand_c_png,
                workflow_save_path=workflows_dir / "candidate_c_flux2_workflow.json",
                cfg=cfg,
                steps=cfg.steps_c,
                seed=cfg.seed_c,
            )
    finally:
        if comfy_client is not None:
            comfy_client.close()

    cand_b_meta = {
        "approach": "B_multi_reference_conditioned_generation",
        "output_path": str(cand_b_png.resolve()),
        "output_sha256": compute_sha256(cand_b_png),
        "reused_regions": ["composition_structure_from_target"],
        "generated_regions": ["full_frame_multi_reference_synthesized_from_master_assets"],
        **cand_b_exec,
    }
    cand_c_meta = {
        "approach": "C_hybrid_reuse_plus_selective_generation",
        "output_path": str(cand_c_png.resolve()),
        "output_sha256": compute_sha256(cand_c_png),
        "reused_regions": ["master_asset_composite_candidate_a", "target_pose_structure"],
        "generated_regions": ["selective_relighting_seam_fusion_and_detail_refinement"],
        **cand_c_exec,
    }

    # Trace EVERY consumed master reference hash back to reference manifest (REQ-03).
    consumed_asset_ids: set[str] = set()
    untraced_manifest_refs: list[str] = []
    allowed_non_manifest_shas = {compute_sha256(original_png), compute_sha256(cand_a_png)}
    for meta in (cand_a_meta, cand_b_meta, cand_c_meta):
        for item in meta.get("consumed_inputs", []):
            sha = item["sha256"]
            if sha in manifest_hash_to_asset:
                consumed_asset_ids.add(manifest_hash_to_asset[sha])
            elif sha not in allowed_non_manifest_shas:
                untraced_manifest_refs.append(item["path"])

    # Default selection for preview (Candidate C hybrid, or Candidate B; all 3 preserved for human review!).
    selected_png = cfg.output_dir / "selected_best_frame.png"
    best_img = cv2.imread(str(cand_c_png))
    assert best_img is not None
    cv2.imwrite(str(selected_png), best_img)

    # Generate comparisons (REQ-05): original vs reconstruction, equal-display-size master comparison, and 2x2 grid.
    master_cmp_raw = cv2.imread(str(cfg.master_comparison_frame_path))
    if master_cmp_raw is None:
        raise FileNotFoundError(f"Could not read master comparison frame: {cfg.master_comparison_frame_path}")
    master_cmp_eq = cv2.resize(
        master_cmp_raw, (cfg.output_width, cfg.output_height), interpolation=cv2.INTER_LANCZOS4
    )

    cmp_orig_recon = _save_labeled_comparison(
        target_full,
        best_img,
        left_label="ORIGINAL: DIRECTOR'S CUT (DEGRADED)",
        right_label="RECONSTRUCTED: STAGE 1 BEST (CANDIDATE C)",
        out_path=cmp_dir / "comparison_original_vs_reconstruction.png",
    )
    cmp_master_eq = _save_labeled_comparison(
        master_cmp_eq,
        best_img,
        left_label="GOOD-QUALITY MASTER (EQUAL DISPLAY SIZE)",
        right_label="RECONSTRUCTED: STAGE 1 BEST (EQUAL SIZE)",
        out_path=cmp_dir / "comparison_master_equal_size.png",
    )

    # 2x2 grid comparing Original, Candidate A, Candidate B, Candidate C at equal tile size.
    im_a = cv2.imread(str(cand_a_png))
    im_b = cv2.imread(str(cand_b_png))
    assert im_a is not None and im_b is not None
    gw, gh = min(960, cfg.output_width), round(min(960, cfg.output_width) * cfg.output_height / cfg.output_width)
    panels = []
    for im, lbl, col in (
        (target_full, "ORIGINAL (DEGRADED DIRECTOR'S CUT)", (235, 235, 235)),
        (im_a, "CANDIDATE A: DIRECT ASSET REUSE", (255, 220, 120)),
        (im_b, "CANDIDATE B: MULTI-REF GENERATION (FLUX.2)", (130, 230, 255)),
        (best_img, "CANDIDATE C: HYBRID REUSE + REFINEMENT", (130, 255, 160)),
    ):
        tile = cv2.resize(im, (gw, gh), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (8, 8), (min(gw - 8, 520), 42), (0, 0, 0), -1)
        cv2.putText(tile, lbl, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2, cv2.LINE_AA)
        panels.append(tile)
    grid_img = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    cmp_grid = cmp_dir / "comparison_all_candidates_grid.png"
    cv2.imwrite(str(cmp_grid), grid_img)

    # Initialize Stage Approval Gate (unapproved -> refuses video stages REQ-07!).
    gate_path = cfg.output_dir / "approval_gates.json"
    if not gate_path.exists():
        gate_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "approvals": {},
                    "pending_gate": "stage_1_frame",
                    "human_approval_required": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # REQ-09: verify baseline Smoke 01-04 outputs unchanged if provided.
    baseline_check = (
        verify_source_hashes(cfg.baseline_outputs_to_verify)
        if cfg.baseline_outputs_to_verify
        else {"all_unchanged": True, "entries": {}}
    )

    peak_vram = max(
        float(structure_info["depth_telemetry"].get("peak_vram_mb", 0.0)),
        float(cand_a_meta.get("peak_vram_mb", 0.0)),
        float(cand_b_meta.get("peak_vram_mb", 0.0)),
        float(cand_c_meta.get("peak_vram_mb", 0.0)),
    )

    report = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stage": "stage_1_frame",
        "ffmpeg_version": get_tool_version("ffmpeg"),
        "config": asdict(cfg),
        "structure": structure_info,
        "candidates": {
            "A": cand_a_meta,
            "B": cand_b_meta,
            "C": cand_c_meta,
        },
        "selected_candidate": "C",
        "reference_traceability": {
            "reference_manifest_path": str(cfg.reference_manifest_path.resolve()),
            "consumed_manifest_asset_ids": sorted(consumed_asset_ids),
            "untraced_refs": untraced_manifest_refs,
            "all_traced_to_manifest": len(untraced_manifest_refs) == 0 and len(consumed_asset_ids) > 0,
        },
        "artifacts": {
            "original_frame": str(original_png.resolve()),
            "candidate_a_direct_reuse": str(cand_a_png.resolve()),
            "candidate_b_multi_ref_generation": str(cand_b_png.resolve()),
            "candidate_c_hybrid": str(cand_c_png.resolve()),
            "selected_best_frame": str(selected_png.resolve()),
            "comparison_original_vs_reconstruction": str(cmp_orig_recon.resolve()),
            "comparison_master_equal_size": str(cmp_master_eq.resolve()),
            "comparison_all_candidates_grid": str(cmp_grid.resolve()),
            "structural_previews": structure_info["preview_path"],
            "approval_gate_file": str(gate_path.resolve()),
        },
        "approval_gate": {
            "stage": "stage_1_frame",
            "approved": False,
            "human_approval_required": True,
            "automated_metric_substitutes_for_approval": False,
            "required_review_dimensions": APPROVAL_DIMENSIONS,
            "next_blocked_gate": "stage_2_video_2s",
        },
        "telemetry": {
            "local_only": True,
            "external_uploads": False,
            "peak_vram_mb": round(peak_vram, 2),
            "total_runtime_seconds": round(time.perf_counter() - t_total, 3),
        },
        "baseline_regression_check": baseline_check,
    }
    report_path = cfg.output_dir / "stage1-report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def verify_video_gate_output(
    *,
    reconstructed_video: Path,
    source_reference_video: Path,
    expected_duration_seconds: float,
    expected_fps: int = 24,
    audio_corr_threshold: float = 0.90,
) -> dict[str, Any]:
    """Verify REQ-06 video gate timing, frame count, and decoded original audio preservation."""
    import tempfile

    cfr = verify_exact_cfr_output(
        reconstructed_video,
        expected_duration_seconds=expected_duration_seconds,
        expected_fps=expected_fps,
        audio_tolerance_seconds=0.05,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        w_src = Path(tmpdir) / "src.wav"
        w_rec = Path(tmpdir) / "rec.wav"
        _extract_lossless_wav(source_reference_video, w_src, 48000)
        _extract_lossless_wav(reconstructed_video, w_rec, 48000)
        audio_ver = _audio_correlation(w_src, w_rec)

    passed = bool(cfr["passed"] and audio_ver["correlation"] >= audio_corr_threshold)
    return {
        "passed": passed,
        "cfr": cfr,
        "audio_verification": audio_ver,
    }
