"""Issue #19 Single-Frame Object-Level Reconstruction POC — Stages 1-3:
1. Extract exact 1920x808 original workprint frames:
   - Frame 1 (Jen): WP f=5803 (Shot 2, clean splice-free full emergence)
   - Frame 2 (Furry Antennaed Animal): WP f=5992 (Shot 3, clear left profile, eye, arched fur & dual curved antennae)
2. Build structured Object Graphs + visual Identified Object Maps (positions, proportions, depth order, occlusions).
3. Extract authentic HD assets from `good-quality-master.mp4` with clean RGBA alpha masks (GrabCut + soft edge matting)
   and render checkerboard contact sheets for visual inspection.
4. Prepare clean isolated actor reference packs (for independent Layer L2 puppet reconstruction) and direct HD Master
   environment layers (L0, L1, L3, L4 for Frame 1; L0, L1, L3 for Frame 2).

Zero video generation, zero VACE, zero paid GPU.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"
POC_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc"
W, H = 1920, 808


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_wp_1920(f_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(WP_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, im = cap.read()
    cap.release()
    assert ok, f"Failed to read WP f={f_idx}"
    return cv2.resize(im[40:680], (W, H), interpolation=cv2.INTER_CUBIC)


def _read_master_1920(f_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(MS_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, im = cap.read()
    cap.release()
    assert ok, f"Failed to read Master f={f_idx}"
    return im


def _checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    c = ((yy // tile) + (xx // tile)) % 2
    bg = np.where(c[..., None] == 0, 175, 215).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def _over_checker(rgba: np.ndarray, out_w: int = 640, out_h: int = 340, label: str = "") -> np.ndarray:
    # Fit rgba inside (out_w, out_h) preserving aspect ratio over checkerboard
    h0, w0 = rgba.shape[:2]
    scale = min((out_w - 20) / float(w0), (out_h - 40) / float(h0))
    nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    r = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = _checkerboard(out_h, out_w)
    x0 = (out_w - nw) // 2
    y0 = 32 + (out_h - 32 - nh) // 2
    a = (r[:, :, 3:4].astype(np.float32) / 255.0)
    roi = canvas[y0 : y0 + nh, x0 : x0 + nw].astype(np.float32)
    comp = np.clip(r[:, :, :3].astype(np.float32) * a + roi * (1.0 - a), 0, 255).astype(np.uint8)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = comp
    cv2.rectangle(canvas, (0, 0), (out_w, 30), (24, 24, 28), -1)
    cv2.putText(canvas, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 250, 220), 1, cv2.LINE_AA)
    return canvas


def _grabcut_rgba(bgr: np.ndarray, poly_norm: list[tuple[float, float]] | None = None,
                  rect_norm: tuple[float, float, float, float] | None = None,
                  feather_px: int = 7, iters: int = 5) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    if poly_norm is not None:
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in poly_norm], dtype=np.int32)
        poly_m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_m, [pts], 255)
        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        sure_fg = cv2.erode(poly_m, k_in)
        prob_fg = cv2.dilate(poly_m, k_out)
        mask[prob_fg > 0] = cv2.GC_PR_FGD
        mask[sure_fg > 0] = cv2.GC_FGD
        if (mask == cv2.GC_BGD).sum() > 50 and (mask == cv2.GC_FGD).sum() > 50:
            cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)
            bin_m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        else:
            bin_m = poly_m
    elif rect_norm is not None:
        x0, y0, x1, y1 = rect_norm
        rx, ry = max(1, int(x0 * w)), max(1, int(y0 * h))
        rw, rh = max(10, int((x1 - x0) * w)), max(10, int((y1 - y0) * h))
        rw = min(rw, w - rx - 1)
        rh = min(rh, h - ry - 1)
        cv2.grabCut(bgr, mask, (rx, ry, rw, rh), bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_RECT)
        bin_m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    else:
        bin_m = np.full((h, w), 255, dtype=np.uint8)

    if feather_px > 1:
        k = feather_px | 1
        alpha = cv2.GaussianBlur(bin_m, (k, k), 0)
    else:
        alpha = bin_m
    return np.dstack([bgr, alpha])


def _poly_rgba(bgr: np.ndarray, poly_norm: list[tuple[float, float]], feather_px: int = 19) -> np.ndarray:
    h, w = bgr.shape[:2]
    pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in poly_norm], dtype=np.int32)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 255)
    if feather_px > 1:
        k = feather_px | 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return np.dstack([bgr, m])


def _crop_tight_rgba(rgba: np.ndarray, pad: int = 12) -> np.ndarray:
    ys, xs = np.where(rgba[:, :, 3] > 12)
    if len(xs) == 0:
        return rgba
    h, w = rgba.shape[:2]
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    return rgba[y0:y1, x0:x1].copy()


def _draw_object_map(base_bgr: np.ndarray, objects: list[dict[str, Any]], title: str) -> np.ndarray:
    vis = base_bgr.copy()
    overlay = base_bgr.copy()
    h, w = vis.shape[:2]
    palette = [
        (80, 220, 120),   # green
        (255, 200, 60),   # cyan-blue
        (70, 140, 255),   # orange
        (220, 110, 240),  # magenta
        (90, 245, 245),   # yellow
        (180, 220, 255),  # warm peach
    ]
    for idx, obj in enumerate(objects):
        col = palette[idx % len(palette)]
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in obj["polygon_norm"]], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], col)
        cv2.polylines(vis, [pts], True, col, 3, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.24, vis, 0.76, 0)
    # Draw crisp labels + legend
    for idx, obj in enumerate(objects):
        col = palette[idx % len(palette)]
        pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in obj["polygon_norm"]], dtype=np.int32)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        lx, ly = int(obj.get("label_xy_norm", [cx / w, cy / h])[0] * w), int(obj.get("label_xy_norm", [cx / w, cy / h])[1] * h)
        tag = f"D{obj['depth_plane']}: {obj['object_id']} ({obj['source_strategy']})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        lx = max(8, min(w - tw - 16, lx - tw // 2))
        ly = max(th + 46, min(h - 14, ly))
        cv2.rectangle(out, (lx - 6, ly - th - 6), (lx + tw + 6, ly + 6), (18, 18, 22), -1)
        cv2.rectangle(out, (lx - 6, ly - th - 6), (lx + tw + 6, ly + 6), col, 2)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (w, 38), (16, 16, 20), -1)
    cv2.putText(out, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 250, 255), 2, cv2.LINE_AA)
    return out


def _color_match_to_ref(src_bgr: np.ndarray, ref_bgr: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """LAB mean/std transfer from authentic HD Master reference to match 1982 film stock."""
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = s_lab.copy()
    for c in range(3):
        sm, ss = s_lab[:, :, c].mean(), max(s_lab[:, :, c].std(), 1e-4)
        rm, rs = r_lab[:, :, c].mean(), max(r_lab[:, :, c].std(), 1e-4)
        matched = (s_lab[:, :, c] - sm) * (rs / ss) + rm
        out[:, :, c] = s_lab[:, :, c] * (1.0 - strength) + matched * strength
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def build_frame1_jen() -> None:
    d = POC_ROOT / "frame1_jen_f5803"
    d_assets = d / "03_extracted_hd_master_assets"
    d_layers = d / "04_independently_reconstructed_layers"
    d_assets.mkdir(parents=True, exist_ok=True)
    d_layers.mkdir(parents=True, exist_ok=True)

    wp = _read_wp_1920(5803)
    cv2.imwrite(str(d / "01_original_workprint_f5803.png"), wp)

    # 1. Authoritative Object Map for Jen Frame (WP f=5803)
    objects: list[dict[str, Any]] = [
        {
            "object_id": "obj_upper_moss_bank_and_ferns",
            "category": "environment_background_foliage",
            "depth_plane": 4,
            "occlusion": "Behind pond water and behind Jen's crown/hair",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=7940", "good-quality-master.mp4@f=7860"],
            "polygon_norm": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.76, 0.30), (0.48, 0.26), (0.0, 0.22)],
            "label_xy_norm": [0.58, 0.11],
        },
        {
            "object_id": "obj_pond_water_surface",
            "category": "environment_water",
            "depth_plane": 3,
            "occlusion": "In front of upper bank; surrounds and reflects Jen; occluded by right boulder & bottom shore rim",
            "source_strategy": "HD_MASTER_DIRECT_TILED",
            "master_sources": ["good-quality-master.mp4@f=8040", "good-quality-master.mp4@f=9267"],
            "polygon_norm": [(0.14, 0.18), (0.86, 0.18), (0.80, 0.90), (0.08, 0.90)],
            "label_xy_norm": [0.60, 0.52],
        },
        {
            "object_id": "obj_actor_jen_emerging",
            "category": "puppet_actor_jen",
            "depth_plane": 2,
            "sub_components": ["wet_dark_bangs_and_long_hair", "gelfling_face_eyes_nose_parted_lips", "pointed_left_and_right_ears", "bare_wet_shoulders_chest_and_arms"],
            "occlusion": "Emerges above pond water; waist/lower arms occluded by bottom rocky shore rim; back hair behind shoulders",
            "source_strategy": "MASTER_ANCHORED_INDEPENDENT_RECONSTRUCTION",
            "master_sources": ["good-quality-master.mp4@f=8040", "good-quality-master.mp4@f=9452", "good-quality-master.mp4@f=9649", "good-quality-master.mp4@f=10883"],
            "polygon_norm": [(0.20, 0.04), (0.42, 0.04), (0.45, 0.22), (0.44, 0.44), (0.50, 0.62), (0.51, 0.92), (0.11, 0.92), (0.19, 0.56), (0.21, 0.30)],
            "label_xy_norm": [0.33, 0.38],
        },
        {
            "object_id": "obj_fg_left_shore_rock_and_bottom_rim",
            "category": "environment_foreground_rock_and_moss",
            "depth_plane": 1,
            "occlusion": "In front of left pond water and foreground bottom water edge immediately before Jen's chest",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=8620", "good-quality-master.mp4@f=8040"],
            "polygon_norm": [(0.0, 0.0), (0.18, 0.0), (0.21, 0.45), (0.14, 0.85), (0.76, 0.85), (0.78, 1.0), (0.0, 1.0)],
            "label_xy_norm": [0.22, 0.93],
        },
        {
            "object_id": "obj_fg_right_mossy_boulder",
            "category": "environment_foreground_boulder",
            "depth_plane": 0,
            "occlusion": "Closest foreground element on right frame edge; occludes right pond water and right background foliage",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=8040"],
            "polygon_norm": [(0.86, 0.04), (1.0, 0.02), (1.0, 1.0), (0.70, 1.0), (0.73, 0.72), (0.75, 0.42), (0.79, 0.20)],
            "label_xy_norm": [0.85, 0.56],
        },
    ]

    obj_map = _draw_object_map(wp, objects, "FRAME 1 IDENTIFIED OBJECT MAP — JEN EMERGING (WP f=5803, 1920x808)")
    cv2.imwrite(str(d / "02_identified_object_map_f5803.png"), obj_map)
    (d / "02_object_graph_f5803.json").write_text(
        json.dumps({"frame": 5803, "shot": "shot_02_jen_emerging", "resolution": [W, H], "objects": objects}, indent=2),
        encoding="utf-8",
    )

    # 2. Extract Clean Alpha-Matted HD Master Assets
    m7940 = _read_master_1920(7940)
    m8040 = _read_master_1920(8040)
    m8620 = _read_master_1920(8620)
    m9267 = _read_master_1920(9267)
    m9452 = _read_master_1920(9452)
    m9649 = _read_master_1920(9649)
    m10883 = _read_master_1920(10883)

    # Asset A: Dark mossy right foreground boulder from MASTER f=8040 (exact same valley set!)
    boulder_r_crop = m8040[int(0.24 * H) : H, int(0.68 * W) : W]
    boulder_r_rgba = _grabcut_rgba(
        boulder_r_crop,
        poly_norm=[(0.48, 0.04), (0.98, 0.02), (0.99, 0.99), (0.08, 0.99), (0.14, 0.58), (0.28, 0.24)],
        feather_px=9,
    )
    boulder_r_rgba = _crop_tight_rgba(boulder_r_rgba)
    cv2.imwrite(str(d_assets / "hd_boulder_right_s07_f8040_rgba.png"), boulder_r_rgba)

    # Asset B: Mossy shoreline stone from MASTER f=8620 (bottom-left mossy rock slab)
    boulder_l_crop = m8620[int(0.56 * H) : H, 0 : int(0.42 * W)]
    boulder_l_rgba = _grabcut_rgba(
        boulder_l_crop,
        poly_norm=[(0.02, 0.12), (0.94, 0.08), (0.96, 0.96), (0.02, 0.96)],
        feather_px=11,
    )
    boulder_l_rgba = _crop_tight_rgba(boulder_l_rgba)
    cv2.imwrite(str(d_assets / "hd_mossy_shore_rocks_s08_f8620_rgba.png"), boulder_l_rgba)

    # Asset C: Authentic 1982 valley pond water surface from MASTER f=8040 + ripple detail from S10 f=9267
    water_8040 = m8040[int(0.56 * H) : H, int(0.02 * W) : int(0.40 * W)]
    water_9267 = m9267[int(0.36 * H) : int(0.76 * H), int(0.54 * W) : int(0.98 * W)]
    # Color-grade S10 ripples strictly into S07 daytime valley pond tone!
    water_9267_valley = _color_match_to_ref(water_9267, water_8040, strength=0.82)
    water_rgba = np.dstack([water_9267_valley, np.full(water_9267_valley.shape[:2], 255, dtype=np.uint8)])
    cv2.imwrite(str(d_assets / "hd_pond_water_ripples_s10_f9267_valley_graded_rgba.png"), water_rgba)

    # Asset D: Upper dark mossy bank & valley ferns from MASTER f=7940
    ferns_crop = m7940[0 : int(0.56 * H), int(0.32 * W) : int(0.98 * W)]
    ferns_rgba = np.dstack([ferns_crop, np.full(ferns_crop.shape[:2], 255, dtype=np.uint8)])
    cv2.imwrite(str(d_assets / "hd_upper_ferns_bank_s07_f7940_rgba.png"), ferns_rgba)

    # Asset E & F: Cleanly alpha-matted HD Master Jen puppet portraits (bare-shouldered S07 f=8040 + close-up S11 f=9452 + S20 f=10883)
    jen_s07_crop = m8040[int(0.12 * H) : int(0.95 * H), int(0.54 * W) : int(0.76 * W)]
    jen_s07_rgba = _grabcut_rgba(
        jen_s07_crop,
        poly_norm=[(0.26, 0.06), (0.68, 0.06), (0.82, 0.45), (0.80, 0.94), (0.20, 0.94), (0.16, 0.40)],
        feather_px=5,
    )
    jen_s07_rgba = _crop_tight_rgba(jen_s07_rgba)
    cv2.imwrite(str(d_assets / "hd_jen_bare_shoulders_valley_s07_f8040_rgba.png"), jen_s07_rgba)

    jen_s11_crop = m9452[int(0.02 * H) : int(0.98 * H), int(0.42 * W) : int(0.78 * W)]
    jen_s11_rgba = _grabcut_rgba(
        jen_s11_crop,
        poly_norm=[(0.24, 0.06), (0.72, 0.06), (0.86, 0.55), (0.80, 0.96), (0.14, 0.96), (0.14, 0.45)],
        feather_px=5,
    )
    jen_s11_rgba = _crop_tight_rgba(jen_s11_rgba)
    cv2.imwrite(str(d_assets / "hd_jen_closeup_s11_f9452_rgba.png"), jen_s11_rgba)

    jen_s20_crop = m10883[int(0.04 * H) : int(0.88 * H), int(0.16 * W) : int(0.52 * W)]
    jen_s20_rgba = _grabcut_rgba(
        jen_s20_crop,
        poly_norm=[(0.22, 0.08), (0.78, 0.08), (0.88, 0.55), (0.82, 0.94), (0.16, 0.94), (0.14, 0.50)],
        feather_px=5,
    )
    jen_s20_rgba = _crop_tight_rgba(jen_s20_rgba)
    cv2.imwrite(str(d_assets / "hd_jen_frontal_eyes_s20_f10883_rgba.png"), jen_s20_rgba)

    # Build checkerboard overview sheet of all extracted HD Master assets
    tiles = [
        _over_checker(boulder_r_rgba, label="1. HD RIGHT MOSSY BOULDER (Master S07 f=8040)"),
        _over_checker(boulder_l_rgba, label="2. HD SHORE ROCKS & MOSS (Master S08 f=8620)"),
        _over_checker(water_rgba, label="3. HD POND WATER RIPPLES (Master S10->S07 Grade)"),
        _over_checker(ferns_rgba, label="4. HD UPPER FERNS & BANK (Master S07 f=7940)"),
        _over_checker(jen_s07_rgba, label="5. HD JEN VALLEY SKIN/SHOULDERS (Master S07 f=8040)"),
        _over_checker(jen_s11_rgba, label="6. HD JEN FACE CLOSE-UP (Master S11 f=9452)"),
    ]
    sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(d / "03_extracted_hd_master_assets_sheet.png"), sheet)

    # 3. Build Direct HD Master Environmental Layers (L0, L1, L3, L4) at full 1920x808 RGBA!
    # L0: Upper mossy shoreline & ferns (Depth 4)
    l0_rgb = cv2.resize(ferns_crop, (W, int(0.36 * H)), interpolation=cv2.INTER_LANCZOS4)
    l0 = np.zeros((H, W, 4), dtype=np.uint8)
    l0[: l0_rgb.shape[0], :, :3] = l0_rgb
    # Smooth vertical fade into pond edge
    fade = np.linspace(255, 0, int(0.14 * H), dtype=np.float32)[:, None]
    l0[: l0_rgb.shape[0] - len(fade), :, 3] = 255
    l0[l0_rgb.shape[0] - len(fade) : l0_rgb.shape[0], :, 3] = np.clip(fade, 0, 255).astype(np.uint8)
    # Soft out-of-focus depth blur matching background plane
    l0[:, :, :3] = cv2.GaussianBlur(l0[:, :, :3], (9, 9), 0)
    cv2.imwrite(str(d_layers / "L0_bg_upper_moss_bank_and_ferns_rgba.png"), l0)

    # L1: Pond water surface (Depth 3) — real Master ripples warped/graded & gently modulated by workprint ripple illumination
    water_full = cv2.resize(water_9267_valley, (W, H), interpolation=cv2.INTER_LANCZOS4)
    # Modulate gently with workprint water specular brightness (keeps authentic ripple flow without copying VHS blur!)
    wp_g = cv2.GaussianBlur(cv2.cvtColor(wp, cv2.COLOR_BGR2GRAY).astype(np.float32), (31, 31), 0)
    wp_norm = (wp_g / max(wp_g[int(0.25 * H) : int(0.85 * H), int(0.45 * W) : int(0.75 * W)].mean(), 1.0))
    wp_mod = np.clip(0.72 + 0.32 * wp_norm, 0.55, 1.35)[..., None]
    l1_rgb = np.clip(water_full.astype(np.float32) * wp_mod, 0, 255).astype(np.uint8)
    l1 = _poly_rgba(l1_rgb, [(0.0, 0.14), (1.0, 0.14), (1.0, 1.0), (0.0, 1.0)], feather_px=35)
    cv2.imwrite(str(d_layers / "L1_mid_pond_water_surface_rgba.png"), l1)

    # L3: Foreground left shore rock bank + bottom wet rocky rim (Depth 1)
    l3 = np.zeros((H, W, 4), dtype=np.uint8)
    # Left bank rock slab
    rock_left_tile = cv2.resize(boulder_l_rgba[:, :, :3], (int(0.26 * W), H), interpolation=cv2.INTER_LANCZOS4)
    rock_left_tile = _color_match_to_ref(rock_left_tile, m8040, strength=0.45)
    l3[:, : rock_left_tile.shape[1], :3] = rock_left_tile
    # Bottom shore rim strip
    rim_h = int(0.17 * H)
    rim_tile = cv2.resize(boulder_l_rgba[:, :, :3], (int(0.82 * W), rim_h), interpolation=cv2.INTER_LANCZOS4)
    rim_tile = _color_match_to_ref(rim_tile, m8040, strength=0.55)
    l3[H - rim_h :, : rim_tile.shape[1], :3] = rim_tile
    l3_mask = _poly_rgba(l3[:, :, :3], [(0.0, 0.0), (0.16, 0.0), (0.18, 0.44), (0.12, 0.85), (0.76, 0.85), (0.78, 1.0), (0.0, 1.0)], feather_px=25)
    cv2.imwrite(str(d_layers / "L3_fg_left_and_bottom_shore_rocks_rgba.png"), l3_mask)

    # L4: Foreground right mossy boulder (Depth 0) — real HD Master f=8040 boulder placed strictly on WP right boulder contour!
    l4 = np.zeros((H, W, 4), dtype=np.uint8)
    bw = int(0.32 * W)
    b_resized = cv2.resize(boulder_r_rgba[:, :, :3], (bw, H), interpolation=cv2.INTER_LANCZOS4)
    l4[:, W - bw :, :3] = b_resized
    l4_mask = _poly_rgba(
        l4[:, :, :3],
        [(0.84, 0.02), (1.0, 0.0), (1.0, 1.0), (0.70, 1.0), (0.73, 0.72), (0.76, 0.40), (0.80, 0.16)],
        feather_px=21,
    )
    cv2.imwrite(str(d_layers / "L4_fg_right_mossy_boulder_rgba.png"), l4_mask)

    # 4. Stage isolated Jen pose crop + isolated Master Jen reference sheet for independent L2 puppet reconstruction!
    # Clean neutral-background pose guide of Jen ONLY (zero background forest/water!)
    jen_box = (int(0.08 * W), 0, int(0.56 * W), H)
    wp_jen_crop = wp[jen_box[1] : jen_box[3], jen_box[0] : jen_box[2]].copy()
    # Mask out pond/rocks around Jen onto neutral 50% gray so reconstruction focuses 100% on Jen puppet!
    poly_jen_local = np.array([
        [int((x * W - jen_box[0])), int((y * H - jen_box[1]))]
        for x, y in [(0.19, 0.02), (0.44, 0.02), (0.48, 0.35), (0.52, 0.94), (0.10, 0.94), (0.17, 0.45)]
    ], dtype=np.int32)
    m_jen = np.zeros(wp_jen_crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(m_jen, [poly_jen_local], 255)
    m_jen_s = cv2.GaussianBlur(m_jen, (25, 25), 0)[..., None].astype(np.float32) / 255.0
    neutral_bg = np.full_like(wp_jen_crop, 128, dtype=np.float32)
    jen_pose_neutral = np.clip(wp_jen_crop.astype(np.float32) * m_jen_s + neutral_bg * (1.0 - m_jen_s), 0, 255).astype(np.uint8)
    # Pad cleanly to 16:9 neutral gray canvas for Nano Banana independent actor-layer generation
    c_w, c_h = 1440, 810
    pose_16x9 = np.full((c_h, c_w, 3), 128, dtype=np.uint8)
    px0 = (c_w - jen_pose_neutral.shape[1]) // 2
    pose_16x9[:H, px0 : px0 + jen_pose_neutral.shape[1]] = jen_pose_neutral
    cv2.imwrite(str(d / "stage_l2_jen_pose_neutral_16x9.png"), pose_16x9)

    # Clean Master Jen identity sheet (4 verified HD Master Jen portraits on neutral gray!)
    ref_tiles = [
        _over_checker(jen_s07_rgba, 720, 405, "MASTER S07 f=8040 (EXACT VALLEY SKIN & BARE SHOULDERS)"),
        _over_checker(jen_s11_rgba, 720, 405, "MASTER S11 f=9452 (COOL DAYLIGHT FACE & HAIR)"),
        _over_checker(_grabcut_rgba(m9649[int(0.02 * H) : int(0.98 * H), int(0.46 * W) : int(0.92 * W)],
                                    poly_norm=[(0.20, 0.06), (0.80, 0.06), (0.85, 0.95), (0.15, 0.95)], feather_px=5),
                      720, 405, "MASTER S13 f=9649 (CHEEK, EARS & DARK HAIR)"),
        _over_checker(jen_s20_rgba, 720, 405, "MASTER S20 f=10883 (FRONTAL EYES, BANGS & MOUTH)"),
    ]
    jen_ref_sheet = np.vstack([np.hstack(ref_tiles[0:2]), np.hstack(ref_tiles[2:4])])
    cv2.imwrite(str(d / "stage_l2_jen_master_identity_sheet_16x9.png"), jen_ref_sheet)
    print(f"[Frame 1 Jen] Built object map, extracted 7 HD Master RGBA assets, and staged L0/L1/L3/L4 -> {d}")


def build_frame2_animal() -> None:
    d = POC_ROOT / "frame2_animal_f5992"
    d_assets = d / "03_extracted_hd_master_assets"
    d_layers = d / "04_independently_reconstructed_layers"
    d_assets.mkdir(parents=True, exist_ok=True)
    d_layers.mkdir(parents=True, exist_ok=True)

    wp = _read_wp_1920(5992)
    cv2.imwrite(str(d / "01_original_workprint_f5992.png"), wp)

    # 1. Authoritative Object Map for Furry Antennaed Animal Frame (WP f=5992)
    objects: list[dict[str, Any]] = [
        {
            "object_id": "obj_bg_deep_valley_bokeh_and_moss_rock",
            "category": "environment_far_background",
            "depth_plane": 3,
            "occlusion": "Behind all ferns and behind the animal's head, antennae, and arched fur",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=9085", "good-quality-master.mp4@f=9105"],
            "polygon_norm": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.65), (0.0, 0.65)],
            "label_xy_norm": [0.58, 0.14],
        },
        {
            "object_id": "obj_mid_valley_ferns_and_moss_bank",
            "category": "environment_midground_vegetation",
            "depth_plane": 2,
            "occlusion": "Frames upper-left and upper-right foliage behind the animal's body and antennae",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=9085", "good-quality-master.mp4@f=9065"],
            "polygon_norm": [(0.0, 0.16), (0.36, 0.16), (0.36, 0.68), (0.0, 0.72)],
            "label_xy_norm": [0.16, 0.34],
        },
        {
            "object_id": "obj_actor_furry_antennaed_animal",
            "category": "puppet_actor_furry_animal",
            "depth_plane": 1,
            "sub_components": ["left_profile_head_eye_and_dark_muzzle", "dual_curved_leaf_tipped_antennae", "fluffy_brindled_cream_and_russet_body_fur", "dark_dorsal_back_tufts"],
            "occlusion": "In front of dark valley bokeh & midground ferns; lower-left chest & right lower flank partially occluded by foreground moss/ferns",
            "source_strategy": "MASTER_EXACT_CHARACTER_INDEPENDENT_RECONSTRUCTION",
            "master_sources": ["good-quality-master.mp4@f=9065", "good-quality-master.mp4@f=9115", "good-quality-master.mp4@f=9125"],
            "polygon_norm": [(0.24, 0.16), (0.50, 0.16), (0.85, 0.34), (0.84, 0.88), (0.42, 0.92), (0.21, 0.76), (0.21, 0.44)],
            "label_xy_norm": [0.56, 0.56],
        },
        {
            "object_id": "obj_fg_left_mossy_leaves_and_right_soft_ferns",
            "category": "environment_foreground_occluding_foliage",
            "depth_plane": 0,
            "occlusion": "Closest foreground moss/leaves at bottom-left & soft out-of-focus emerald ferns along bottom/right edge",
            "source_strategy": "HD_MASTER_DIRECT",
            "master_sources": ["good-quality-master.mp4@f=9085", "good-quality-master.mp4@f=9105", "good-quality-master.mp4@f=8620"],
            "polygon_norm": [(0.0, 0.60), (0.30, 0.66), (0.42, 0.88), (0.76, 0.86), (0.84, 0.46), (1.0, 0.36), (1.0, 1.0), (0.0, 1.0)],
            "label_xy_norm": [0.18, 0.88],
        },
    ]

    obj_map = _draw_object_map(wp, objects, "FRAME 2 IDENTIFIED OBJECT MAP — FURRY ANTENNAED ANIMAL (WP f=5992, 1920x808)")
    cv2.imwrite(str(d / "02_identified_object_map_f5992.png"), obj_map)
    (d / "02_object_graph_f5992.json").write_text(
        json.dumps({"frame": 5992, "shot": "shot_03_furry_antennaed_animal", "resolution": [W, H], "objects": objects}, indent=2),
        encoding="utf-8",
    )

    # 2. Extract Clean Alpha-Matted HD Master Assets directly from EXACT SAME S09 SET!
    m9065 = _read_master_1920(9065)
    m9085 = _read_master_1920(9085)
    m9105 = _read_master_1920(9105)
    m9115 = _read_master_1920(9115)
    m9125 = _read_master_1920(9125)
    m8620 = _read_master_1920(8620)

    # Asset A: Exact-set S09 dark valley bokeh background (from f=9085 upper/mid clean foliage)
    bg_bokeh = m9085[0 : int(0.66 * H), :]
    bg_bokeh_rgba = np.dstack([bg_bokeh, np.full(bg_bokeh.shape[:2], 255, dtype=np.uint8)])
    cv2.imwrite(str(d_assets / "hd_bg_valley_bokeh_s09_f9085_rgba.png"), bg_bokeh_rgba)

    # Asset B: Exact-set S09 sharp emerald ferns (left half of f=9085)
    ferns_l = m9085[int(0.02 * H) : int(0.90 * H), 0 : int(0.56 * W)]
    ferns_l_rgba = _grabcut_rgba(
        ferns_l,
        poly_norm=[(0.02, 0.05), (0.95, 0.05), (0.92, 0.92), (0.02, 0.95)],
        feather_px=9,
    )
    cv2.imwrite(str(d_assets / "hd_mid_emerald_ferns_s09_f9085_rgba.png"), ferns_l_rgba)

    # Asset C: Exact-set S09 soft out-of-focus foreground right fern curtain (right side of f=9085)
    fg_ferns_r = m9085[:, int(0.58 * W) : W]
    fg_ferns_r_rgba = _grabcut_rgba(
        fg_ferns_r,
        poly_norm=[(0.20, 0.04), (0.98, 0.02), (0.99, 0.99), (0.04, 0.99), (0.08, 0.55)],
        feather_px=15,
    )
    cv2.imwrite(str(d_assets / "hd_fg_soft_ferns_right_s09_f9085_rgba.png"), fg_ferns_r_rgba)

    # Asset D: Foreground mossy foliage cluster (strictly clean left foliage of S09 f=9105, zero animal fur!)
    fg_moss_l = m9105[int(0.54 * H) : H, 0 : int(0.28 * W)]
    fg_moss_l_rgba = _grabcut_rgba(
        fg_moss_l,
        poly_norm=[(0.02, 0.14), (0.94, 0.14), (0.96, 0.98), (0.02, 0.98)],
        feather_px=11,
    )
    cv2.imwrite(str(d_assets / "hd_fg_moss_and_ferns_left_s09_f9105_rgba.png"), fg_moss_l_rgba)

    # Asset E & F: Exact-character HD Master furry animal cutouts from S09 f=9065 & f=9125!
    an_9065_crop = m9065[0 : int(0.95 * H), int(0.36 * W) : int(0.78 * W)]
    an_9065_rgba = _grabcut_rgba(
        an_9065_crop,
        poly_norm=[(0.42, 0.02), (0.76, 0.08), (0.86, 0.52), (0.80, 0.96), (0.08, 0.96), (0.12, 0.62), (0.36, 0.34)],
        feather_px=5,
    )
    an_9065_rgba = _crop_tight_rgba(an_9065_rgba)
    cv2.imwrite(str(d_assets / "hd_animal_alert_and_antennae_s09_f9065_rgba.png"), an_9065_rgba)

    an_9125_crop = m9125[int(0.18 * H) : H, int(0.22 * W) : int(0.60 * W)]
    an_9125_rgba = _grabcut_rgba(
        an_9125_crop,
        poly_norm=[(0.22, 0.04), (0.74, 0.04), (0.90, 0.62), (0.88, 0.98), (0.06, 0.98), (0.10, 0.45)],
        feather_px=5,
    )
    an_9125_rgba = _crop_tight_rgba(an_9125_rgba)
    cv2.imwrite(str(d_assets / "hd_animal_front_fur_and_eyes_s09_f9125_rgba.png"), an_9125_rgba)

    an_9115_crop = m9115[int(0.26 * H) : H, int(0.24 * W) : int(0.62 * W)]
    an_9115_rgba = _grabcut_rgba(
        an_9115_crop,
        poly_norm=[(0.12, 0.14), (0.82, 0.14), (0.92, 0.96), (0.06, 0.96)],
        feather_px=5,
    )
    an_9115_rgba = _crop_tight_rgba(an_9115_rgba)
    cv2.imwrite(str(d_assets / "hd_animal_profile_s09_f9115_rgba.png"), an_9115_rgba)

    tiles = [
        _over_checker(bg_bokeh_rgba, label="1. HD VALLEY BOKEH BG (Master S09 f=9085)"),
        _over_checker(ferns_l_rgba, label="2. HD EMERALD FERNS (Master S09 f=9085)"),
        _over_checker(fg_ferns_r_rgba, label="3. HD FG SOFT FERNS RIGHT (Master S09 f=9085)"),
        _over_checker(fg_moss_l_rgba, label="4. HD FG MOSSY FLOOR LEFT (Master S09 f=9105)"),
        _over_checker(an_9065_rgba, label="5. HD ANIMAL & ANTENNAE (Master S09 f=9065)"),
        _over_checker(an_9125_rgba, label="6. HD ANIMAL FACE & FUR (Master S09 f=9125)"),
    ]
    sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(d / "03_extracted_hd_master_assets_sheet.png"), sheet)

    # 3. Build Direct HD Master Environmental Layers (L0, L1, L3) at full 1920x808 RGBA!
    # L0: Deep shallow-DOF forest bokeh & dark mossy mound behind animal (Depth 3)
    l0_rgb = cv2.resize(m9085, (W, H), interpolation=cv2.INTER_LANCZOS4)
    # Soften & darken slightly to match Shot 3's shallow-DOF dark background behind the bright fluffy animal
    l0_rgb = cv2.GaussianBlur(l0_rgb, (21, 21), 0)
    l0_rgb = np.clip(l0_rgb.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    l0 = np.dstack([l0_rgb, np.full((H, W), 255, dtype=np.uint8)])
    cv2.imwrite(str(d_layers / "L0_bg_valley_bokeh_and_moss_rgba.png"), l0)

    # L1: Midground emerald ferns framing left/upper-left and right-behind-animal (Depth 2)
    l1 = np.zeros((H, W, 4), dtype=np.uint8)
    fl_h, fl_w = int(0.84 * H), int(0.46 * W)
    fl_res = cv2.resize(ferns_l_rgba[:, :, :3], (fl_w, fl_h), interpolation=cv2.INTER_LANCZOS4)
    l1[int(0.06 * H) : int(0.06 * H) + fl_h, :fl_w, :3] = fl_res
    l1_m = _poly_rgba(l1[:, :, :3], [(0.0, 0.08), (0.36, 0.12), (0.32, 0.72), (0.0, 0.78)], feather_px=31)
    cv2.imwrite(str(d_layers / "L1_mid_valley_ferns_and_moss_bank_rgba.png"), l1_m)

    # L3: Foreground occluding mossy left foliage & right soft fern fronds (Depth 0)
    l3 = np.zeros((H, W, 4), dtype=np.uint8)
    # Bottom-left mossy leaves
    ml_h, ml_w = int(0.44 * H), int(0.42 * W)
    l3[H - ml_h :, :ml_w, :3] = cv2.resize(fg_moss_l_rgba[:, :, :3], (ml_w, ml_h), interpolation=cv2.INTER_LANCZOS4)
    # Right soft foreground ferns
    fr_w = int(0.28 * W)
    l3[:, W - fr_w :, :3] = cv2.resize(fg_ferns_r_rgba[:, :, :3], (fr_w, H), interpolation=cv2.INTER_LANCZOS4)
    l3_poly = np.zeros((H, W), dtype=np.uint8)
    pts_bl = np.array([[int(x * W), int(y * H)] for x, y in [(0.0, 0.56), (0.28, 0.64), (0.38, 0.90), (0.44, 1.0), (0.0, 1.0)]], dtype=np.int32)
    pts_r = np.array([[int(x * W), int(y * H)] for x, y in [(0.84, 0.28), (1.0, 0.16), (1.0, 1.0), (0.76, 1.0), (0.82, 0.64)]], dtype=np.int32)
    cv2.fillPoly(l3_poly, [pts_bl, pts_r], 255)
    l3[:, :, 3] = cv2.GaussianBlur(l3_poly, (29, 29), 0)
    cv2.imwrite(str(d_layers / "L3_fg_occluding_moss_and_ferns_rgba.png"), l3)

    # 4. Stage isolated Furry Animal pose crop on neutral gray + Master S09 identity sheet for independent L2 reconstruction!
    an_box = (int(0.16 * W), int(0.08 * H), int(0.90 * W), int(0.98 * H))
    wp_an_crop = wp[an_box[1] : an_box[3], an_box[0] : an_box[2]].copy()
    poly_an_local = np.array([
        [int(x * W - an_box[0]), int(y * H - an_box[1])]
        for x, y in [(0.23, 0.12), (0.54, 0.12), (0.86, 0.30), (0.85, 0.92), (0.38, 0.94), (0.20, 0.78), (0.20, 0.40)]
    ], dtype=np.int32)
    m_an = np.zeros(wp_an_crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(m_an, [poly_an_local], 255)
    m_an_s = cv2.GaussianBlur(m_an, (25, 25), 0)[..., None].astype(np.float32) / 255.0
    neutral_bg = np.full_like(wp_an_crop, 128, dtype=np.float32)
    an_pose_neutral = np.clip(wp_an_crop.astype(np.float32) * m_an_s + neutral_bg * (1.0 - m_an_s), 0, 255).astype(np.uint8)
    # Fit into 16:9 neutral gray canvas
    c_w, c_h = 1440, 810
    pose_16x9 = np.full((c_h, c_w, 3), 128, dtype=np.uint8)
    sc = min((c_w - 40) / float(an_pose_neutral.shape[1]), (c_h - 40) / float(an_pose_neutral.shape[0]))
    nw, nh = int(round(an_pose_neutral.shape[1] * sc)), int(round(an_pose_neutral.shape[0] * sc))
    an_res = cv2.resize(an_pose_neutral, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (c_w - nw) // 2, (c_h - nh) // 2
    pose_16x9[y0 : y0 + nh, x0 : x0 + nw] = an_res
    cv2.imwrite(str(d / "stage_l2_animal_pose_neutral_16x9.png"), pose_16x9)
    # Save exact paste geometry so L2 aligns pixel-accurately back into 1920x808!
    (d / "stage_l2_animal_geom.json").write_text(
        json.dumps({"an_box_1920": list(an_box), "canvas_16x9": [c_w, c_h], "paste_xywh": [x0, y0, nw, nh]}, indent=2),
        encoding="utf-8",
    )

    ref_tiles = [
        _over_checker(an_9065_rgba, 720, 405, "MASTER S09 f=9065 (EXACT ANIMAL HEAD & ANTENNAE)"),
        _over_checker(an_9125_rgba, 720, 405, "MASTER S09 f=9125 (EXACT FUR, EYES & MUZZLE)"),
        _over_checker(an_9115_rgba, 720, 405, "MASTER S09 f=9115 (EXACT PROFILE & BODY FUR)"),
        _over_checker(np.dstack([m9065[int(0.18 * H) : int(0.86 * H), int(0.42 * W) : int(0.76 * W)],
                                 np.full((int(0.86 * H) - int(0.18 * H), int(0.76 * W) - int(0.42 * W)), 255, dtype=np.uint8)]),
                      720, 405, "MASTER S09 f=9065 (LIGHTING & FUR TEXTURE CONTEXT)"),
    ]
    an_ref_sheet = np.vstack([np.hstack(ref_tiles[0:2]), np.hstack(ref_tiles[2:4])])
    cv2.imwrite(str(d / "stage_l2_animal_master_identity_sheet_16x9.png"), an_ref_sheet)
    print(f"[Frame 2 Animal] Built object map, extracted 7 HD Master RGBA assets, and staged L0/L1/L3 -> {d}")


def main() -> None:
    build_frame1_jen()
    build_frame2_animal()


if __name__ == "__main__":
    main()
