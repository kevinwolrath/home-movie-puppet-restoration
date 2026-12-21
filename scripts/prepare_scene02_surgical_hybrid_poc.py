"""Prepare deterministic, zero-AI 3-slot reference sheets and clean denoised 16:9 letterboxed
Slot-1 target frames for the Scene 02 (Mystic Valley) 3-shot Surgical Hybrid PoC.

Slot 1: Clean denoised monochrome workprint frame (1920x808) letterboxed to 1920x1080 (136px top/bottom bars).
Slot 2: High-res canonical Master Character reference sheet (genuine observed Master crops only, no AI).
Slot 3: High-res canonical Master Environment, Water, Rocks & Lighting sheet (genuine observed Master crops only).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from run_scene02_zero_ai_master_restore import (
    ASSET_DIR,
    OUT_H,
    OUT_W,
    OUT_ROOT,
    WP_PATH,
    RaftEngine,
    warp_with_flow,
)

POC_HYBRID_DIR = OUT_ROOT / "surgical_hybrid_poc"
INPUTS_DIR = POC_HYBRID_DIR / "inputs"

LETTERBOX_W, LETTERBOX_H = 1920, 1080
PAD_TOP = (LETTERBOX_H - OUT_H) // 2  # 136 px exact
PAD_BOT = LETTERBOX_H - OUT_H - PAD_TOP  # 136 px exact


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def letterbox_16x9(img_1920x808: np.ndarray) -> np.ndarray:
    canvas = np.zeros((LETTERBOX_H, LETTERBOX_W, 3), dtype=np.uint8)
    canvas[PAD_TOP : PAD_TOP + OUT_H, 0:OUT_W] = img_1920x808
    return canvas


def fit_panel(img: np.ndarray, target_w: int, target_h: int, label: str) -> np.ndarray:
    """Aspect-preserving fit onto dark neutral charcoal matte with crisp legible header."""
    header_h = 34
    avail_h = target_h - header_h
    h, w = img.shape[:2]
    scale = min(target_w / float(w), avail_h / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
    panel = np.full((target_h, target_w, 3), 18, dtype=np.uint8)
    y0 = header_h + (avail_h - nh) // 2
    x0 = (target_w - nw) // 2
    panel[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(panel, (0, 0), (target_w, header_h), (28, 28, 28), -1)
    cv2.putText(panel, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (240, 240, 210), 2, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (target_w - 1, target_h - 1), (70, 70, 70), 1)
    return panel


def build_sheet(title: str, panels: list[tuple[np.ndarray, str]], cols: int = 2) -> np.ndarray:
    """Pack aspect-preserving observed Master photographic panels onto a 1920x1080 16:9 sheet."""
    banner_h = 54
    rows = (len(panels) + cols - 1) // cols
    pw = LETTERBOX_W // cols
    ph = (LETTERBOX_H - banner_h) // rows
    canvas = np.full((LETTERBOX_H, LETTERBOX_W, 3), 12, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (LETTERBOX_W, banner_h), (24, 28, 24), -1)
    cv2.putText(canvas, title, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 245, 190), 2, cv2.LINE_AA)
    for idx, (img, lbl) in enumerate(panels):
        r, c = divmod(idx, cols)
        tile = fit_panel(img, pw, ph, lbl)
        y0 = banner_h + r * ph
        x0 = c * pw
        canvas[y0 : y0 + ph, x0 : x0 + pw] = tile
    return canvas


def extract_clean_denoised_bw_1920(cap_w: cv2.VideoCapture, f: int, raft: RaftEngine) -> np.ndarray:
    """3-frame RAFT motion-compensated denoised monochrome workprint at 1920x808 (zero artificial colour)."""
    def grab(fi: int) -> np.ndarray:
        cap_w.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, im = cap_w.read()
        assert ok, f"Failed reading workprint frame {fi}"
        g = cv2.cvtColor(im[40:680], cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (960, 404), interpolation=cv2.INTER_CUBIC)

    g_prev, g_cur, g_next = grab(f - 1), grab(f), grab(f + 1)
    cur = g_cur.astype(np.float32)
    acc = cur.copy()
    w_tot = np.ones_like(cur)
    for nb in (g_prev, g_next):
        fl_cn = raft.flow(g_cur, nb)
        fl_nc = raft.flow(nb, g_cur)
        wnb = warp_with_flow(nb.astype(np.float32), fl_cn)
        wb = warp_with_flow(fl_nc, fl_cn, interp=cv2.INTER_LINEAR)
        fb_err = np.linalg.norm(fl_cn + wb, axis=-1)
        w = 0.50 * np.exp(-fb_err / 2.2) * np.exp(-((wnb - cur) / 14.0) ** 2)
        acc += wnb * w
        w_tot += w
    clean = np.clip(acc / w_tot, 0, 255).astype(np.uint8)
    clean_1920 = cv2.resize(clean, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return cv2.cvtColor(clean_1920, cv2.COLOR_GRAY2BGR)


def main() -> None:
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cap_w = cv2.VideoCapture(str(WP_PATH))
    raft = RaftEngine()

    # Load visually verified untouched 1920x808 HD Master frames
    m_dissolve = cv2.imread(str(ASSET_DIR / "master_dissolve_anchor_0526.png"))
    m_jen_close = cv2.imread(str(ASSET_DIR / "master_valley_jen_close_0531.png"))
    m_pond_jen = cv2.imread(str(ASSET_DIR / "master_valley_pond_jen_0534.png"))
    m_wide_0546 = cv2.imread(str(ASSET_DIR / "master_valley_pond_wide_0546.png"))
    m_wide_0618 = cv2.imread(str(ASSET_DIR / "master_valley_pond_wide_0618.png"))
    m_cr_crouch = cv2.imread(str(ASSET_DIR / "master_creature_crouched_0619.png"))
    m_cr_left = cv2.imread(str(ASSET_DIR / "master_creature_look_left_06202.png"))
    m_cr_front = cv2.imread(str(ASSET_DIR / "master_creature_frontal_06204.png"))
    m_cr_up = cv2.imread(str(ASSET_DIR / "master_creature_upright_06207.png"))
    m_jen_3qr = cv2.imread(str(ASSET_DIR / "master_jen_face_3q_right_0642.png"))
    m_jen_front = cv2.imread(str(ASSET_DIR / "master_jen_face_frontal_0643.png"))
    m_jen_3ql = cv2.imread(str(ASSET_DIR / "master_jen_face_3q_left_06433.png"))

    # 1. Pack Slot 2 — Canonical Master Character Sheet for JEN (Shots 1 & 2)
    jen_sheet = build_sheet(
        "MASTER PHOTOGRAPHIC REFERENCE ONLY (NOT COMPOSITION) - JEN (1982 PRACTICAL PUPPET)",
        [
            (m_pond_jen[155:760, 1080:1475], "A. Bare-chested Jen in Mystic Valley sunlight (MASTER 05:33.79)"),
            (m_jen_3qr[50:540, 880:1480], "B. Jen 3/4 right HD face: eyes, nose, lips & hair (MASTER 06:42.24)"),
            (m_jen_front[55:535, 860:1440], "C. Jen frontal face: eyes, brow, cheeks, mouth (MASTER 06:42.74)"),
            (m_jen_3ql[45:545, 760:1360], "D. Jen 3/4 left face, pointed ear & hair texture (MASTER 06:43.32)"),
        ],
        cols=2,
    )
    jen_sheet_p = INPUTS_DIR / "slot2_master_jen_character_sheet.png"
    cv2.imwrite(str(jen_sheet_p), jen_sheet)

    # 2. Pack Slot 2 — Canonical Master Character Sheet for FURRY CREATURE (Shot 3)
    creature_sheet = build_sheet(
        "MASTER PHOTOGRAPHIC REFERENCE ONLY (NOT COMPOSITION) - FURRY ANTENNAED CREATURE (1982 PUPPET)",
        [
            (m_cr_left[140:740, 320:1040], "A. Exact creature looking left: eyes, fur, antennae (MASTER 06:20.21)"),
            (m_cr_up[40:760, 370:1150], "B. Exact creature upright: glossy eyes, nose, paws, russet/cream fur (06:20.71)"),
            (m_cr_front[130:740, 340:1080], "C. Exact creature frontal gaze & fur colour (MASTER 06:20.38)"),
            (m_cr_crouch[330:770, 520:1240], "D. Exact creature back/flank russet & pale cream fur (MASTER 06:18.88)"),
        ],
        cols=2,
    )
    creature_sheet_p = INPUTS_DIR / "slot2_master_creature_character_sheet.png"
    cv2.imwrite(str(creature_sheet_p), creature_sheet)

    # 3. Pack Slot 3 — Canonical Master Environment Sheet for POND, ROCKS & VALLEY FERNS (Shots 1 & 2)
    env_pond_sheet = build_sheet(
        "MASTER PHOTOGRAPHIC REFERENCE ONLY (NOT COMPOSITION) - MYSTIC VALLEY POND, ROCKS & FERNS",
        [
            (m_pond_jen, "A. Exact Mystic Valley pond water, ripples, waterfall & ferns (MASTER 05:33.79)"),
            (m_wide_0618, "B. Wide Valley mossy rock banks, lush ferns & natural daylight (MASTER 06:17.75)"),
            (m_wide_0546, "C. Wide pond vegetation, wet rocks & yellow wildflowers (MASTER 05:45.89)"),
            (m_dissolve, "D. Exact adjacent mossy rock wall, waterfall & ferns (MASTER 05:25.78)"),
        ],
        cols=2,
    )
    env_pond_p = INPUTS_DIR / "slot3_master_valley_pond_env_sheet.png"
    cv2.imwrite(str(env_pond_p), env_pond_sheet)

    # 4. Pack Slot 3 — Canonical Master Environment Sheet for FERNS & LIGHTING (Shot 3)
    env_ferns_sheet = build_sheet(
        "MASTER PHOTOGRAPHIC REFERENCE ONLY (NOT COMPOSITION) - MYSTIC VALLEY FERNS & 35MM FILM LOOK",
        [
            (m_cr_up, "A. Exact same shot lighting, shallow DOF ferns & film grain (MASTER 06:20.71)"),
            (m_cr_left, "B. Lush emerald ferns, moss & foreground bokeh foliage (MASTER 06:20.21)"),
            (m_dissolve, "C. Adjacent dissolve target: exact rock/fern colour grade (MASTER 05:25.78)"),
            (m_wide_0618, "D. Natural 1982 35mm Eastman film contrast & daylight (MASTER 06:17.75)"),
        ],
        cols=2,
    )
    env_ferns_p = INPUTS_DIR / "slot3_master_valley_ferns_env_sheet.png"
    cv2.imwrite(str(env_ferns_p), env_ferns_sheet)

    # 5. Extract & letterbox the 3 clean denoised B&W target frames (Slot 1 for each shot!)
    targets = [
        ("shot1_f5718", 5718, jen_sheet_p, env_pond_p, "master_valley_pond_wide_0618.png"),
        ("shot2_f5808", 5808, jen_sheet_p, env_pond_p, "master_valley_pond_jen_0534.png"),
        ("shot3_f6030", 6030, creature_sheet_p, env_ferns_p, "master_creature_look_left_06202.png"),
    ]
    manifest = {
        "letterbox_geometry": {
            "full_w": LETTERBOX_W,
            "full_h": LETTERBOX_H,
            "active_w": OUT_W,
            "active_h": OUT_H,
            "pad_top": PAD_TOP,
            "pad_bottom": PAD_BOT,
            "active_y_frac": [round(PAD_TOP / LETTERBOX_H, 6), round((PAD_TOP + OUT_H) / LETTERBOX_H, 6)],
        },
        "shots": [],
    }

    for tag, fidx, s2_path, s3_path, ref_name in targets:
        clean_1920 = extract_clean_denoised_bw_1920(cap_w, fidx, raft)
        clean_p = INPUTS_DIR / f"slot1_{tag}_clean_bw_1920x808.png"
        lb_p = INPUTS_DIR / f"slot1_{tag}_target_16x9.png"
        cv2.imwrite(str(clean_p), clean_1920)
        cv2.imwrite(str(lb_p), letterbox_16x9(clean_1920))
        manifest["shots"].append(
            {
                "tag": tag,
                "workprint_frame": fidx,
                "slot1_target_16x9": str(lb_p.resolve()),
                "slot1_clean_238": str(clean_p.resolve()),
                "slot2_character_sheet": str(s2_path.resolve()),
                "slot3_environment_sheet": str(s3_path.resolve()),
                "master_comparison_ref": str((ASSET_DIR / ref_name).resolve()),
                "slot1_sha256": sha256_file(lb_p),
                "slot2_sha256": sha256_file(s2_path),
                "slot3_sha256": sha256_file(s3_path),
            }
        )

    cap_w.release()
    (POC_HYBRID_DIR / "poc_inputs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Prepared all 3-slot surgical hybrid PoC inputs in:", INPUTS_DIR)


if __name__ == "__main__":
    main()
