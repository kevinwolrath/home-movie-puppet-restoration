"""Frozen CPU-only acceptance tests for reusable, model-independent reference-sheet packing.

Covers:
- Aspect-preserving letterboxing to standard model aspect ratios (e.g., 16:9) without stretching and exact padding recording.
- Deterministic crop back to original widescreen aspect ratio (e.g., 2.38:1) from arbitrary output resolution.
- Deterministic multi-panel reference sheet packing (priority_top_two and grid_2x2 layouts), preserving aspect ratios and colors without AI.
- Optional visual continuity-anchor panel support for multi-keyframe experiments (e.g., Cloud Exp 03).
- Full SHA-256 provenance manifests for every input and output artifact.
- Reusable N-column x 2-row temporal comparison sheet and alternating-frame animated GIF preview generation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _make_color_panel(path: Path, size: tuple[int, int], rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    # Add asymmetric marker in top-left to verify no flipping/stretching
    arr[4 : min(24, size[1]), 4 : min(24, size[0])] = (250, 240, 220)
    Image.fromarray(arr).save(path)
    return path


def test_letterbox_and_crop_roundtrip_without_stretching(tmp_path: Path) -> None:
    from puppet_restore.reference_sheet_packer import crop_from_letterbox, letterbox_frame_to_aspect

    src = _make_color_panel(tmp_path / "src_238.png", (480, 202), (90, 120, 150))
    lb_out = tmp_path / "letterboxed_16x9.png"
    rec = letterbox_frame_to_aspect(src, target_size=(480, 270), output_path=lb_out)

    assert lb_out.exists()
    assert rec["source_size"] == [480, 202]
    assert rec["letterboxed_size"] == [480, 270]
    assert rec["top_pad_px"] == 34
    assert rec["bottom_pad_px"] == 34
    assert rec["left_pad_px"] == 0
    assert rec["right_pad_px"] == 0
    assert rec["content_box_px"] == [0, 34, 480, 202]
    assert pytest.approx(rec["content_y_start_frac"], rel=1e-6) == 34 / 270
    assert pytest.approx(rec["content_y_end_frac"], rel=1e-6) == 236 / 270

    # Simulate a generated 16:9 output at a different resolution (e.g., 640x360) with black cinema bars
    gen_img = Image.open(lb_out).resize((640, 360), Image.Resampling.LANCZOS)
    gen_path = tmp_path / "generated_16x9.png"
    gen_img.save(gen_path)

    cropped_out = tmp_path / "cropped_238.png"
    crop_rec = crop_from_letterbox(gen_path, rec, output_path=cropped_out, auto_refine_black_bars=True)
    assert cropped_out.exists()
    cw, ch = crop_rec["cropped_size_px"]
    assert cw == 640
    # Aspect ratio matches original 480/202 (~2.376) closely without black border bars
    assert abs((cw / ch) - (480 / 202)) < 0.05
    arr = np.asarray(Image.open(cropped_out).convert("RGB"))
    assert float(arr[0].mean()) > 20.0
    assert float(arr[-1].mean()) > 20.0


def test_pack_reference_sheets_and_continuity_anchor_manifest(tmp_path: Path) -> None:
    from puppet_restore.reference_sheet_packer import (
        ReferencePanel,
        build_alternating_gif,
        build_temporal_comparison_sheet,
        pack_reference_sheet,
    )

    refs = [
        ReferencePanel("PRIMARY HEAD", _make_color_panel(tmp_path / "r1.png", (300, 240), (120, 110, 95))),
        ReferencePanel("COMPLETE COSTUME", _make_color_panel(tmp_path / "r2.png", (320, 240), (140, 40, 50))),
        ReferencePanel("SPIRE DETAIL", _make_color_panel(tmp_path / "r3.png", (180, 240), (180, 80, 60))),
        ReferencePanel("COLLAR MATERIAL", _make_color_panel(tmp_path / "r4.png", (260, 160), (160, 130, 60))),
        ReferencePanel("ORNAMENTS", _make_color_panel(tmp_path / "r5.png", (200, 200), (150, 90, 70))),
    ]

    char_sheet = tmp_path / "char_sheet.png"
    res = pack_reference_sheet(
        panels=refs,
        output_path=char_sheet,
        canvas_size=(1200, 800),
        banner_text="CHARACTER REFERENCE CATALOGUE ONLY — APPEARANCE REF ONLY, NOT COMPOSITION",
        layout="priority_top_two",
    )
    assert char_sheet.exists()
    assert res["canvas_size_px"] == [1200, 800]
    assert len(res["panels"]) == 5
    assert res["output_sha256"]
    for pinfo in res["panels"]:
        assert pinfo["source_sha256"]
        # Verify aspect ratio was preserved (no stretching)
        sw, sh = pinfo["source_size"]
        _, _, pw, ph = pinfo["placed_box"]
        assert abs((pw / ph) - (sw / sh)) < 0.03

    # Continuity anchor layout (grid_2x2 with explicit continuity anchor panel)
    anchor_img = _make_color_panel(tmp_path / "approved_anchor.png", (480, 202), (110, 95, 70))
    anchored_sheet = tmp_path / "anchored_sheet.png"
    res_anchor = pack_reference_sheet(
        panels=refs[:3],
        output_path=anchored_sheet,
        canvas_size=(1200, 760),
        banner_text="ANCHORED PROPS & CONTINUITY SHEET",
        layout="grid_2x2",
        continuity_anchor=ReferencePanel("CONTINUITY ANCHOR (00:12:08 APPROVED)", anchor_img),
    )
    assert anchored_sheet.exists()
    assert res_anchor["includes_continuity_anchor"] is True
    assert len(res_anchor["panels"]) == 4

    # Temporal comparison sheet + animated GIF preview
    orig_frames = [
        ("00:12:07", _make_color_panel(tmp_path / "o1.png", (320, 134), (70, 75, 80))),
        ("00:12:08", _make_color_panel(tmp_path / "o2.png", (320, 134), (75, 80, 85))),
        ("00:12:09", _make_color_panel(tmp_path / "o3.png", (320, 134), (80, 85, 90))),
    ]
    recon_frames = [
        ("00:12:07", _make_color_panel(tmp_path / "c1.png", (320, 134), (110, 100, 80))),
        ("00:12:08", _make_color_panel(tmp_path / "c2.png", (320, 134), (112, 102, 82))),
        ("00:12:09", _make_color_panel(tmp_path / "c3.png", (320, 134), (114, 104, 84))),
    ]
    comp_out = tmp_path / "temporal_3x2.png"
    comp_res = build_temporal_comparison_sheet(
        original_frames=orig_frames,
        reconstructed_frames=recon_frames,
        output_path=comp_out,
        tile_size=(320, 134),
    )
    assert comp_out.exists()
    assert comp_res["columns"] == 3

    gif_out = tmp_path / "temporal_preview.gif"
    gif_res = build_alternating_gif(
        original_frames=orig_frames,
        reconstructed_frames=recon_frames,
        output_path=gif_out,
        frame_size=(320, 134),
        duration_ms=500,
    )
    assert gif_out.exists()
    assert gif_res["frame_count"] == 4  # ping-pong 0 -> 1 -> 2 -> 1
    assert json.loads(json.dumps(gif_res))["output_sha256"]
