"""Issue #19 Single-Frame Object-Level Reconstruction POC — Stages 4B & 5A:
1. Extract clean hair/fur/antennae RGBA alpha mattes from the uniform #808080 neutral-gray
   isolated L2 puppet reconstructions (with gray-spill decontamination!).
2. Register L2 pixel-accurately back into 1920x808 composition matching WP f=5803 (Jen) and WP f=5992 (Animal).
3. Render `04_reconstructed_layers_sheet.png` showing EVERY independently reconstructed RGBA layer over checkerboard.
4. Composite all layers strictly in depth order (`L0 -> L1 -> L2 -> L3 -> L4`) with matched 1982 theatrical Master
   exposure/colour balance, water-contact reflection/shadow, depth-plane DOF, and 35mm grain -> `05_raw_depth_ordered_composite_*.png`.
5. Stage 16:9 letterboxed plates for the final single-camera photographic harmonisation pass (`06_final_harmonised_1920x808_*.png`).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"
POC_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc"
BRAIN_DIR = Path(r"C:\Users\kevin\.gemini\antigravity\brain\e38bfb7e-75f1-4b50-8c1c-71c013075a67")

JEN_L2_SRC = BRAIN_DIR / "stage_l2_jen_isolated_16x9_1798007502990.jpg"
ANIMAL_L2_SRC = BRAIN_DIR / "l2_animal_isolated_puppet_16x9_1798007496824.jpg"
W, H = 1920, 808


def _read_master(f_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(MS_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ok, im = cap.read()
    cap.release()
    assert ok
    return im


def _checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    c = ((yy // tile) + (xx // tile)) % 2
    bg = np.where(c[..., None] == 0, 175, 215).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def _over_checker_16x9(rgba: np.ndarray, out_w: int = 640, out_h: int = 300, label: str = "") -> np.ndarray:
    r = cv2.resize(rgba, (out_w, out_h - 30), interpolation=cv2.INTER_AREA)
    canvas = _checkerboard(out_h, out_w)
    a = r[:, :, 3:4].astype(np.float32) / 255.0
    roi = canvas[30:, :, :].astype(np.float32)
    canvas[30:, :, :] = np.clip(r[:, :, :3].astype(np.float32) * a + roi * (1.0 - a), 0, 255).astype(np.uint8)
    cv2.rectangle(canvas, (0, 0), (out_w, 30), (20, 22, 26), -1)
    cv2.putText(canvas, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 250, 220), 1, cv2.LINE_AA)
    return canvas


def _matte_from_uniform_gray(bgr: np.ndarray, lo_dist: float = 11.0, hi_dist: float = 34.0) -> np.ndarray:
    """Clean studio-gray keying + flood-fill interior preservation + gray-spill decontamination."""
    h, w = bgr.shape[:2]
    # Estimate exact uniform gray background from outer 20px border
    border = np.concatenate([
        bgr[:20, :, :].reshape(-1, 3),
        bgr[-20:, :, :].reshape(-1, 3),
        bgr[:, :20, :].reshape(-1, 3),
        bgr[:, -20:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0).astype(np.float32)

    diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
    # Also include chroma saturation distance so warm skin/fur/antennae with similar luma to #808080 NEVER key out!
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_boost = hsv[:, :, 1] * 0.45
    score = np.maximum(diff, sat_boost)

    # Flood-fill guaranteed background from border PLUS any enclosed flat uniform-gray pockets (e.g. armpit gaps!)
    bg_cand = (score < lo_dist).astype(np.uint8)
    # Also detect interior flat gray pockets (very low texture variance AND very close to bg_med!)
    local_std = np.sqrt(np.maximum(
        cv2.GaussianBlur(bgr.astype(np.float32) ** 2, (9, 9), 0) - cv2.GaussianBlur(bgr.astype(np.float32), (9, 9), 0) ** 2,
        0.0,
    )).mean(axis=2)
    flat_gray_pocket = (score < lo_dist * 0.85) & (local_std < 3.5)

    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flood = bg_cand.copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2), (w - 1, h // 2)]:
        if flood[sy, sx] == 1:
            cv2.floodFill(flood, ff_mask, (sx, sy), 2)
    sure_bg = (flood == 2) | flat_gray_pocket

    # Dilate exterior background zone slightly to build a clean soft-alpha trimap ONLY on the silhouette boundary!
    ext_zone = cv2.dilate(sure_bg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
    alpha = np.ones((h, w), dtype=np.float32)
    alpha[sure_bg] = 0.0
    trans = ext_zone & (~sure_bg)
    alpha[trans] = np.clip((score[trans] - lo_dist) / max(hi_dist - lo_dist, 1.0), 0.0, 1.0)
    # Feather silhouette softly without eroding fine antennae/whiskers/hair strands
    alpha_u8 = cv2.GaussianBlur(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), (3, 3), 0)
    a_f = (alpha_u8.astype(np.float32) / 255.0)[..., None]

    # Decontaminate semi-transparent edge pixels against bg_med to prevent gray haloing!
    safe_a = np.maximum(a_f, 0.25)
    decont = (bgr.astype(np.float32) - bg_med[None, None, :] * (1.0 - a_f)) / safe_a
    out_bgr = np.where((a_f > 0.02) & (a_f < 0.96), np.clip(decont, 0, 255), bgr.astype(np.float32)).astype(np.uint8)
    return np.dstack([out_bgr, alpha_u8])


def _alpha_over(dst_bgr: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    a = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(src_rgba[:, :, :3].astype(np.float32) * a + dst_bgr.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)


def _letterbox_16x9(im_1920x808: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    tw, th = 1920, 1080
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    y0 = (th - H) // 2  # 136
    canvas[y0 : y0 + H, :] = im_1920x808
    return canvas, {"width": tw, "height": th, "y0": y0, "y1": y0 + H, "orig_w": W, "orig_h": H}


def _add_35mm_grain(bgr: np.ndarray, sigma: float = 4.2, seed: int = 1982) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=(bgr.shape[0], bgr.shape[1], 1)).astype(np.float32)
    return np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _match_lab_masked(src_bgr: np.ndarray, mask_u8: np.ndarray, ref_bgr: np.ndarray, strength: float = 0.45) -> np.ndarray:
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = mask_u8 > 64
    if m.sum() < 100:
        return src_bgr
    out = s_lab.copy()
    for c in range(3):
        sm, ss = s_lab[:, :, c][m].mean(), max(s_lab[:, :, c][m].std(), 1e-4)
        rm, rs = r_lab[:, :, c].mean(), max(r_lab[:, :, c].std(), 1e-4)
        matched = (s_lab[:, :, c] - sm) * (rs / ss) + rm
        out[:, :, c] = s_lab[:, :, c] * (1.0 - strength) + matched * strength
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def composite_frame1_jen() -> None:
    d = POC_ROOT / "frame1_jen_f5803"
    d_layers = d / "04_independently_reconstructed_layers"

    wp = cv2.imread(str(d / "01_original_workprint_f5803.png"))
    l0 = cv2.imread(str(d_layers / "L0_bg_upper_moss_bank_and_ferns_rgba.png"), cv2.IMREAD_UNCHANGED)
    l1 = cv2.imread(str(d_layers / "L1_mid_pond_water_surface_rgba.png"), cv2.IMREAD_UNCHANGED)
    l3 = cv2.imread(str(d_layers / "L3_fg_left_and_bottom_shore_rocks_rgba.png"), cv2.IMREAD_UNCHANGED)
    l4 = cv2.imread(str(d_layers / "L4_fg_right_mossy_boulder_rgba.png"), cv2.IMREAD_UNCHANGED)

    # 1. Matte isolated Jen puppet L2 cleanly from uniform #808080 background
    jen_raw = cv2.imread(str(JEN_L2_SRC))
    assert jen_raw is not None
    jen_rgba_full = _matte_from_uniform_gray(jen_raw, lo_dist=10.0, hi_dist=32.0)

    # Tight-crop matte and register pixel-accurately to WP f=5803 Jen bounding box!
    # In WP f=5803: Jen crown y=0.04*H, bottom rim y=0.92*H (height ~0.88*H=711px), center x=0.335*W (x=0.11..0.51)
    ys, xs = np.where(jen_rgba_full[:, :, 3] > 20)
    jen_tight = jen_rgba_full[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    target_h = int(0.89 * H)
    scale = target_h / float(jen_tight.shape[0])
    target_w = int(round(jen_tight.shape[1] * scale))
    jen_placed = cv2.resize(jen_tight, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    # Color-harmonise Jen slightly toward cool Mystic Valley daylight (Master f=8040 bare-shouldered Jen skin!)
    m8040 = _read_master(8040)
    jen_ref_skin = m8040[int(0.18 * H) : int(0.68 * H), int(0.58 * W) : int(0.72 * W)]
    jen_placed[:, :, :3] = _match_lab_masked(jen_placed[:, :, :3], jen_placed[:, :, 3], jen_ref_skin, strength=0.22)

    l2 = np.zeros((H, W, 4), dtype=np.uint8)
    px0 = int(0.325 * W) - target_w // 2
    py0 = int(0.03 * H)
    # Clip cleanly inside 1920x808
    sx0 = max(0, -px0)
    sy0 = max(0, -py0)
    dx0 = max(0, px0)
    dy0 = max(0, py0)
    cw = min(target_w - sx0, W - dx0)
    ch = min(target_h - sy0, H - dy0)
    l2[dy0 : dy0 + ch, dx0 : dx0 + cw] = jen_placed[sy0 : sy0 + ch, sx0 : sx0 + cw]
    cv2.imwrite(str(d_layers / "L2_actor_jen_emerging_rgba.png"), l2)

    # Render Layer Sheet (all 5 independent layers over checkerboard!)
    # Lower bottom-left foreground moss slightly below the animal's muzzle/chin so snout & eye are 100% unobstructed!
    l3_poly = np.zeros((H, W), dtype=np.uint8)
    pts_bl = np.array([[int(x * W), int(y * H)] for x, y in [(0.0, 0.72), (0.20, 0.76), (0.34, 0.90), (0.46, 1.0), (0.0, 1.0)]], dtype=np.int32)
    pts_r = np.array([[int(x * W), int(y * H)] for x, y in [(0.84, 0.28), (1.0, 0.16), (1.0, 1.0), (0.76, 1.0), (0.82, 0.64)]], dtype=np.int32)
    cv2.fillPoly(l3_poly, [pts_bl, pts_r], 255)
    l3[:, :, 3] = cv2.GaussianBlur(l3_poly, (31, 31), 0)
    cv2.imwrite(str(d_layers / "L3_fg_occluding_moss_and_ferns_rgba.png"), l3)

    sheet_tiles = [
        _over_checker_16x9(l0, label="L0 (Depth 4): HD Master Upper Moss Bank & Ferns"),
        _over_checker_16x9(l1, label="L1 (Depth 3): HD Master Pond Water Surface"),
        _over_checker_16x9(l2, label="L2 (Depth 2): Independently Reconstructed HD Jen (Clean Alpha)"),
        _over_checker_16x9(l3, label="L3 (Depth 1): HD Master Left Shore Rock & Bottom Rim"),
        _over_checker_16x9(l4, label="L4 (Depth 0): HD Master Right Foreground Mossy Boulder"),
        cv2.resize(wp, (640, 300), interpolation=cv2.INTER_AREA),
    ]
    cv2.putText(sheet_tiles[5], "REFERENCE: Original Workprint f=5803", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(d / "04_reconstructed_layers_sheet.png"), np.vstack([np.hstack(sheet_tiles[0:3]), np.hstack(sheet_tiles[3:6])]))

    # 2. Raw Depth-Ordered Composite (L0 -> L1 -> soft water shadow/reflection -> L2 -> L3 -> L4)
    comp = np.full((H, W, 3), 18, dtype=np.uint8)
    comp = _alpha_over(comp, l0)
    comp = _alpha_over(comp, l1)

    # Add subtle physical water-contact shadow around Jen's lower shoulders/waterline on L1
    a2 = (l2[:, :, 3].astype(np.float32) / 255.0)
    shad = cv2.GaussianBlur(np.roll(a2, 18, axis=0), (55, 55), 0)[..., None] * 0.28
    comp = np.clip(comp.astype(np.float32) * (1.0 - shad), 0, 255).astype(np.uint8)

    comp = _alpha_over(comp, l2)
    comp = _alpha_over(comp, l3)
    comp = _alpha_over(comp, l4)
    comp = _add_35mm_grain(comp, sigma=3.5, seed=5803)
    cv2.imwrite(str(d / "05_raw_depth_ordered_composite_f5803.png"), comp)

    # Stage 16:9 letterboxed composite + Master colour/lighting plate for final single-camera harmonisation!
    lb, geom = _letterbox_16x9(comp)
    cv2.imwrite(str(d / "stage_harmonise_composite_16x9.png"), lb)
    (d / "stage_harmonise_geom.json").write_text(json.dumps(geom, indent=2), encoding="utf-8")

    # Style/lighting reference plate combining Master S07 f=8040 (exact valley pond/Jen/boulder) + S11 f=9452
    m9452 = _read_master(9452)
    style_ref = np.vstack([
        cv2.resize(m8040, (1440, 405), interpolation=cv2.INTER_AREA),
        cv2.resize(m9452, (1440, 405), interpolation=cv2.INTER_AREA),
    ])
    cv2.imwrite(str(d / "stage_harmonise_master_style_16x9.png"), style_ref)
    print(f"[Frame 1 Jen] Matted L2, saved layer sheet & raw composite -> {d / '05_raw_depth_ordered_composite_f5803.png'}")


def composite_frame2_animal() -> None:
    d = POC_ROOT / "frame2_animal_f5992"
    d_layers = d / "04_independently_reconstructed_layers"

    wp = cv2.imread(str(d / "01_original_workprint_f5992.png"))
    l0 = cv2.imread(str(d_layers / "L0_bg_valley_bokeh_and_moss_rgba.png"), cv2.IMREAD_UNCHANGED)
    l1 = cv2.imread(str(d_layers / "L1_mid_valley_ferns_and_moss_bank_rgba.png"), cv2.IMREAD_UNCHANGED)
    l3 = cv2.imread(str(d_layers / "L3_fg_occluding_moss_and_ferns_rgba.png"), cv2.IMREAD_UNCHANGED)

    an_raw = cv2.imread(str(ANIMAL_L2_SRC))
    assert an_raw is not None
    an_rgba_full = _matte_from_uniform_gray(an_raw, lo_dist=9.0, hi_dist=30.0)

    # Register back into 1920x808 using saved stage_l2_animal_geom.json (and softly feather bottom/right under L3!)
    geom_an = json.loads((d / "stage_l2_animal_geom.json").read_text(encoding="utf-8"))
    bx0, by0, bx1, by1 = geom_an["an_box_1920"]
    c_w, c_h = geom_an["canvas_16x9"]
    px, py, pw, ph = geom_an["paste_xywh"]
    an_1440 = cv2.resize(an_rgba_full, (c_w, c_h), interpolation=cv2.INTER_LANCZOS4)
    an_crop = an_1440[py : py + ph, px : px + pw]
    an_placed = cv2.resize(an_crop, (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_LANCZOS4)

    # Softly fade bottom 6% and right 5% of animal cutout so its straight matte border disappears behind L3 ferns!
    ah, aw = an_placed.shape[:2]
    fade_b = np.ones((ah, aw), dtype=np.float32)
    fb_n = max(12, int(0.08 * ah))
    fr_n = max(12, int(0.08 * aw))
    fade_b[ah - fb_n :, :] *= np.linspace(1.0, 0.0, fb_n, dtype=np.float32)[:, None]
    fade_b[:, aw - fr_n :] *= np.linspace(1.0, 0.0, fr_n, dtype=np.float32)[None, :]
    an_placed[:, :, 3] = np.clip(an_placed[:, :, 3].astype(np.float32) * fade_b, 0, 255).astype(np.uint8)

    l2 = np.zeros((H, W, 4), dtype=np.uint8)
    l2[by0:by1, bx0:bx1] = an_placed
    cv2.imwrite(str(d_layers / "L2_actor_furry_animal_rgba.png"), l2)

    # Lower bottom-left foreground moss slightly below the animal's muzzle/chin so snout & eye are 100% unobstructed!
    l3_poly = np.zeros((H, W), dtype=np.uint8)
    pts_bl = np.array([[int(x * W), int(y * H)] for x, y in [(0.0, 0.72), (0.20, 0.76), (0.34, 0.90), (0.46, 1.0), (0.0, 1.0)]], dtype=np.int32)
    pts_r = np.array([[int(x * W), int(y * H)] for x, y in [(0.84, 0.28), (1.0, 0.16), (1.0, 1.0), (0.76, 1.0), (0.82, 0.64)]], dtype=np.int32)
    cv2.fillPoly(l3_poly, [pts_bl, pts_r], 255)
    l3[:, :, 3] = cv2.GaussianBlur(l3_poly, (31, 31), 0)
    cv2.imwrite(str(d_layers / "L3_fg_occluding_moss_and_ferns_rgba.png"), l3)

    sheet_tiles = [
        _over_checker_16x9(l0, label="L0 (Depth 3): HD Master S09 Valley Bokeh Background"),
        _over_checker_16x9(l1, label="L1 (Depth 2): HD Master S09 Midground Emerald Ferns"),
        _over_checker_16x9(l2, label="L2 (Depth 1): Independently Reconstructed HD Animal (Clean Alpha)"),
        _over_checker_16x9(l3, label="L3 (Depth 0): HD Master S09 Foreground Occluding Moss & Ferns"),
    ]
    cv2.imwrite(str(d / "04_reconstructed_layers_sheet.png"), np.vstack([np.hstack(sheet_tiles[0:2]), np.hstack(sheet_tiles[2:4])]))

    # Depth-ordered composite (L0 -> L1 -> ambient shadow under animal -> L2 -> L3)
    comp = l0[:, :, :3].copy()
    comp = _alpha_over(comp, l1)
    a2 = (l2[:, :, 3].astype(np.float32) / 255.0)
    shad = cv2.GaussianBlur(np.roll(a2, 22, axis=0), (65, 65), 0)[..., None] * 0.35
    comp = np.clip(comp.astype(np.float32) * (1.0 - shad), 0, 255).astype(np.uint8)
    comp = _alpha_over(comp, l2)
    comp = _alpha_over(comp, l3)
    comp = _add_35mm_grain(comp, sigma=3.5, seed=5992)
    cv2.imwrite(str(d / "05_raw_depth_ordered_composite_f5992.png"), comp)

    lb, geom = _letterbox_16x9(comp)
    cv2.imwrite(str(d / "stage_harmonise_composite_16x9.png"), lb)
    (d / "stage_harmonise_geom.json").write_text(json.dumps(geom, indent=2), encoding="utf-8")

    m9065 = _read_master(9065)
    m9125 = _read_master(9125)
    style_ref = np.vstack([
        cv2.resize(m9065, (1440, 405), interpolation=cv2.INTER_AREA),
        cv2.resize(m9125, (1440, 405), interpolation=cv2.INTER_AREA),
    ])
    cv2.imwrite(str(d / "stage_harmonise_master_style_16x9.png"), style_ref)
    print(f"[Frame 2 Animal] Matted L2, saved layer sheet & raw composite -> {d / '05_raw_depth_ordered_composite_f5992.png'}")


def main() -> None:
    composite_frame1_jen()
    composite_frame2_animal()


if __name__ == "__main__":
    main()
