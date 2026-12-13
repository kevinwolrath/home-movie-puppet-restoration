"""Reusable, model-independent reference-sheet packing and temporal comparison utilities.

Designed for any multi-reference image or video reconstruction backend (cloud Nano Banana /
Gemini API, local ComfyUI VACE / FLUX, or EbSynth-style propagation pipelines) without
calling AI models or altering original master/workprint media.

Provides:
- Exact aspect-preserving letterboxing to fixed model aspect ratios (e.g., 16:9) with recorded
  padding coordinates and fractional bounds.
- Deterministic un-letterboxing crop back to the original theatrical aspect ratio (e.g., 2.38:1).
- Deterministic high-resolution reference-sheet packing (`priority_top_two`, `grid_2x2`, `auto`)
  preserving original colors, proportions, and textures, with optional continuity-anchor panels.
- Reusable N-column x 2-row temporal comparison sheets and alternating-frame animated GIF previews.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ReferencePanel:
    """Single labelled observed reference panel for deterministic sheet packing."""

    label: str
    path: Path


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def letterbox_frame_to_aspect(
    image_path: Path,
    *,
    target_size: tuple[int, int] = (1920, 1080),
    output_path: Path,
    pad_rgb: tuple[int, int, int] = (0, 0, 0),
) -> dict[str, Any]:
    """Letterbox an image onto target_size without stretching and record exact padding coordinates."""
    src_path = Path(image_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source frame not found: {src_path}")

    im = Image.open(src_path).convert("RGB")
    sw, sh = im.size
    tw, th = target_size
    scale = min(tw / sw, th / sh)
    nw = max(1, round(sw * scale))
    nh = max(1, round(sh * scale))
    resized = im if (nw, nh) == (sw, sh) else im.resize((nw, nh), Image.Resampling.LANCZOS)

    left_pad = (tw - nw) // 2
    right_pad = tw - nw - left_pad
    top_pad = (th - nh) // 2
    bottom_pad = th - nh - top_pad

    canvas = Image.new("RGB", (tw, th), pad_rgb)
    canvas.paste(resized, (left_pad, top_pad))

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, compress_level=1)

    return {
        "source_path": str(src_path),
        "source_sha256": sha256_file(src_path),
        "source_size": [sw, sh],
        "letterboxed_path": str(out_path),
        "letterboxed_sha256": sha256_file(out_path),
        "letterboxed_size": [tw, th],
        "left_pad_px": left_pad,
        "right_pad_px": right_pad,
        "top_pad_px": top_pad,
        "bottom_pad_px": bottom_pad,
        "content_box_px": [left_pad, top_pad, nw, nh],
        "content_x_start_frac": left_pad / tw,
        "content_x_end_frac": (left_pad + nw) / tw,
        "content_y_start_frac": top_pad / th,
        "content_y_end_frac": (top_pad + nh) / th,
        "content_height_frac": nh / th,
    }


def crop_from_letterbox(
    generated_path: Path,
    padding_record: dict[str, Any],
    *,
    output_path: Path,
    auto_refine_black_bars: bool = True,
    black_threshold: float = 4.0,
) -> dict[str, Any]:
    """Crop a letterboxed generated output back to its original aspect ratio using recorded fractional padding."""
    gen_path = Path(generated_path).resolve()
    if not gen_path.exists():
        raise FileNotFoundError(f"Generated image not found: {gen_path}")

    im = Image.open(gen_path).convert("RGB")
    gw, gh = im.size
    x0 = round(gw * float(padding_record.get("content_x_start_frac", 0.0)))
    x1 = round(gw * float(padding_record.get("content_x_end_frac", 1.0)))
    y0 = round(gh * float(padding_record["content_y_start_frac"]))
    y1 = round(gh * float(padding_record["content_y_end_frac"]))

    if auto_refine_black_bars:
        arr = np.asarray(im)
        row_mean = arr.mean(axis=(1, 2))
        active_rows = np.where(row_mean > black_threshold)[0]
        if len(active_rows) > 0:
            det_y0 = int(active_rows[0])
            det_y1 = int(active_rows[-1]) + 1
            if abs(det_y0 - y0) <= max(4, round(gh * 0.015)):
                y0 = max(y0, det_y0)
            if abs(det_y1 - y1) <= max(4, round(gh * 0.015)):
                y1 = min(y1, det_y1)

    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gw, max(x0 + 1, x1)), min(gh, max(y0 + 1, y1))
    cropped = im.crop((x0, y0, x1, y1))

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(out_path, compress_level=1)

    return {
        "raw_path": str(gen_path),
        "raw_sha256": sha256_file(gen_path),
        "raw_size_px": [gw, gh],
        "crop_box_px": [x0, y0, x1 - x0, y1 - y0],
        "cropped_path": str(out_path),
        "cropped_sha256": sha256_file(out_path),
        "cropped_size_px": [cropped.width, cropped.height],
    }


def _place_panel_in_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    panel: ReferencePanel,
    box: tuple[int, int, int, int],
    font_lbl: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    accent_color: tuple[int, int, int] = (90, 95, 108),
) -> dict[str, Any]:
    src = Path(panel.path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Reference image missing for panel '{panel.label}': {src}")

    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    hdr_h = max(30, min(42, round(bh * 0.12)))
    draw.rectangle([x0, y0, x1, y1], fill=(24, 24, 28), outline=accent_color, width=2)
    draw.rectangle([x0, y0, x1, y0 + hdr_h], fill=(34, 36, 44))
    draw.text((x0 + 10, y0 + max(4, (hdr_h - 20) // 2)), panel.label, fill=(240, 242, 248), font=font_lbl)

    im = Image.open(src).convert("RGB")
    iw, ih = im.size
    avail_w = max(1, bw - 16)
    avail_h = max(1, bh - hdr_h - 16)
    scale = min(avail_w / iw, avail_h / ih)
    nw = max(1, round(iw * scale))
    nh = max(1, round(ih * scale))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    px = x0 + 8 + (avail_w - nw) // 2
    py = y0 + hdr_h + 8 + (avail_h - nh) // 2
    canvas.paste(resized, (px, py))
    return {
        "label": panel.label,
        "source_path": str(src),
        "source_sha256": sha256_file(src),
        "source_size": [iw, ih],
        "placed_box": [px, py, nw, nh],
    }


def pack_reference_sheet(
    *,
    panels: list[ReferencePanel],
    output_path: Path,
    canvas_size: tuple[int, int] = (2400, 1600),
    banner_text: str = "REFERENCE CATALOGUE ONLY — APPEARANCE REF ONLY, NOT COMPOSITION",
    layout: str = "auto",
    continuity_anchor: ReferencePanel | None = None,
) -> dict[str, Any]:
    """Pack multiple observed reference images into one high-resolution deterministic reference sheet."""
    all_panels = list(panels)
    includes_anchor = continuity_anchor is not None
    if continuity_anchor is not None:
        all_panels.insert(0, continuity_anchor)
    if not all_panels:
        raise ValueError("At least one reference panel is required")

    cw, ch = canvas_size
    canvas = Image.new("RGB", (cw, ch), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    banner_h = max(44, min(64, round(ch * 0.045)))
    font_title = _load_font(max(16, min(28, round(cw / 86))))
    font_lbl = _load_font(max(13, min(20, round(cw / 120))))

    draw.rectangle([0, 0, cw, banner_h], fill=(28, 30, 38))
    draw.text((18, max(8, (banner_h - 28) // 2)), banner_text, fill=(255, 224, 145), font=font_title)

    margin = max(12, round(cw * 0.008))
    y_top = banner_h + margin
    usable_h = ch - y_top - margin
    boxes: list[tuple[int, int, int, int]] = []

    if layout == "priority_top_two" and len(all_panels) >= 3:
        top_h = round(usable_h * 0.58)
        bot_y0 = y_top + top_h + margin
        half_w = (cw - 3 * margin) // 2
        boxes.append((margin, y_top, margin + half_w, y_top + top_h))
        boxes.append((2 * margin + half_w, y_top, cw - margin, y_top + top_h))
        rem = len(all_panels) - 2
        cell_w = (cw - (rem + 1) * margin) // rem
        for idx in range(rem):
            x0 = margin + idx * (cell_w + margin)
            boxes.append((x0, bot_y0, x0 + cell_w, ch - margin))
    else:
        cols = 2 if (layout == "grid_2x2" or len(all_panels) <= 4) else math.ceil(math.sqrt(len(all_panels)))
        rows = math.ceil(len(all_panels) / cols)
        cell_w = (cw - (cols + 1) * margin) // cols
        cell_h = (usable_h - (rows - 1) * margin) // rows
        for idx in range(len(all_panels)):
            r, c = divmod(idx, cols)
            x0 = margin + c * (cell_w + margin)
            y0 = y_top + r * (cell_h + margin)
            boxes.append((x0, y0, x0 + cell_w, y0 + cell_h))

    panel_records: list[dict[str, Any]] = []
    for idx, (panel, box) in enumerate(zip(all_panels, boxes, strict=True)):
        accent = (120, 235, 165) if (includes_anchor and idx == 0) else (90, 95, 108)
        rec = _place_panel_in_box(canvas, draw, panel, box, font_lbl, accent_color=accent)
        rec["is_continuity_anchor"] = bool(includes_anchor and idx == 0)
        panel_records.append(rec)

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, compress_level=2)

    return {
        "output_path": str(out_path),
        "output_sha256": sha256_file(out_path),
        "canvas_size_px": [cw, ch],
        "layout": layout,
        "banner_text": banner_text,
        "includes_continuity_anchor": includes_anchor,
        "panels": panel_records,
    }


def build_temporal_comparison_sheet(
    *,
    original_frames: list[tuple[str, Path]],
    reconstructed_frames: list[tuple[str, Path]],
    output_path: Path,
    tile_size: tuple[int, int] = (960, 404),
) -> dict[str, Any]:
    """Build an N-column x 2-row temporal comparison sheet (Row 1: original, Row 2: reconstructed)."""
    if not original_frames or len(original_frames) != len(reconstructed_frames):
        raise ValueError("original_frames and reconstructed_frames must be non-empty and equal length")

    cols = len(original_frames)
    tw, th = tile_size
    hdr_h = max(30, round(th * 0.10))
    pad = 10
    grid_w = cols * tw + (cols + 1) * pad
    grid_h = 2 * (hdr_h + th) + 3 * pad
    sheet = Image.new("RGB", (grid_w, grid_h), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(max(13, min(19, round(tw / 48))))

    for ci, ((orig_lbl, orig_p), (recon_lbl, recon_p)) in enumerate(
        zip(original_frames, reconstructed_frames, strict=True)
    ):
        x0 = pad + ci * (tw + pad)
        y1 = pad
        draw.rectangle([x0, y1, x0 + tw, y1 + hdr_h], fill=(26, 30, 38))
        draw.text((x0 + 10, y1 + max(4, (hdr_h - 18) // 2)), f"ORIGINAL — {orig_lbl}", fill=(225, 230, 238), font=font)
        orig_im = Image.open(orig_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(orig_im, (x0, y1 + hdr_h))

        y2 = y1 + hdr_h + th + pad
        draw.rectangle([x0, y2, x0 + tw, y2 + hdr_h], fill=(24, 36, 30))
        draw.text((x0 + 10, y2 + max(4, (hdr_h - 18) // 2)), f"RECONSTRUCTED — {recon_lbl}", fill=(145, 245, 175), font=font)
        recon_im = Image.open(recon_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(recon_im, (x0, y2 + hdr_h))

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, compress_level=2)
    return {
        "output_path": str(out_path),
        "output_sha256": sha256_file(out_path),
        "columns": cols,
        "size_px": [grid_w, grid_h],
    }


def build_alternating_gif(
    *,
    original_frames: list[tuple[str, Path]],
    reconstructed_frames: list[tuple[str, Path]],
    output_path: Path,
    frame_size: tuple[int, int] = (1080, 454),
    duration_ms: int = 700,
) -> dict[str, Any]:
    """Build a ping-pong alternating-frame animated GIF stacking original over reconstructed frames."""
    if not original_frames or len(original_frames) != len(reconstructed_frames):
        raise ValueError("original_frames and reconstructed_frames must be non-empty and equal length")

    n = len(original_frames)
    order = list(range(n)) + (list(range(n - 2, 0, -1)) if n > 2 else [])
    fw, fh = frame_size
    hdr_h = max(28, round(fh * 0.09))
    font = _load_font(max(13, min(22, round(fw / 48))))
    gif_frames: list[Image.Image] = []

    for idx in order:
        orig_lbl, orig_p = original_frames[idx]
        recon_lbl, recon_p = reconstructed_frames[idx]
        fr = Image.new("RGB", (fw, fh * 2 + hdr_h * 2 + 4), (12, 14, 18))
        draw = ImageDraw.Draw(fr)
        draw.rectangle([0, 0, fw, hdr_h], fill=(28, 32, 40))
        draw.text((12, max(4, (hdr_h - 18) // 2)), f"ORIGINAL — {orig_lbl}", fill=(230, 235, 242), font=font)
        fr.paste(Image.open(orig_p).convert("RGB").resize((fw, fh), Image.Resampling.LANCZOS), (0, hdr_h))

        y2 = hdr_h + fh + 4
        draw.rectangle([0, y2, fw, y2 + hdr_h], fill=(24, 40, 30))
        draw.text((12, y2 + max(4, (hdr_h - 18) // 2)), f"RECONSTRUCTED — {recon_lbl}", fill=(145, 245, 175), font=font)
        fr.paste(Image.open(recon_p).convert("RGB").resize((fw, fh), Image.Resampling.LANCZOS), (0, y2 + hdr_h))
        gif_frames.append(fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return {
        "output_path": str(out_path),
        "output_sha256": sha256_file(out_path),
        "frame_count": len(gif_frames),
        "duration_ms": duration_ms,
    }
