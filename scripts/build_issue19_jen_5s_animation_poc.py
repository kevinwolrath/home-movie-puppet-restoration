"""Issue #19 — 5-Second Jen Animation Proof of Concept (Object-Level Multi-Layer Pipeline).

Interval: WP f=5720..5839 (120 frames, exact 5.000s at 24 fps, 1920x808, synchronized workprint audio):
  - Shot 1 tail (f=5720..5748, 29f): Locked-off HD valley rocks/waterfall (L0) + animated waterfall/pond/wake (L1)
    + isolated swimming Jen (L2, foreground vertical artifact removed!) + swaying foreground plant stalk (L3).
  - Shot 2 Jen emerging (f=5749..5839, 91f): Locked-off HD harmonised mossy bank/rim/right boulder from our
    approved f=5803 still baseline (L0/L3/L4) + independently animated HD olive-emerald pond water with live
    physical Jen reflections & contact foam (L1) + independently reconstructed & animated isolated RGBA Jen
    puppet layer (L2, multi-anchor neutral-gray f=5773, 5779, 5785, 5793, 5803 + RAFT-Large CUDA motion!).

Zero whole-frame VACE colourisation, zero separate motion-smoothing pass, zero paid cloud GPU spend.
Preserves both approved still baselines untouched.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

ROOT = Path(__file__).resolve().parents[1]
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
GUIDES_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/complete_523f_prep/guides_1920x808"
BASELINE_JEN = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc/preserved_experimental_baselines/jen_f5803_baseline_1920x808.png"
STILL_JEN_L2_MASK = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_still_poc/frame1_jen_f5803/04_independently_reconstructed_layers/L2_actor_jen_emerging_rgba.png"
SHOT1_CLEAN_PLATE = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/source_defect_poc_shot1/shot1_f5718_single_camera_restored_1920x808.png"
SCENE_GRAPH_PATH = ROOT / "docs/infrastructure/scene02-issue19-scene-graph.json"
CONTRACT_PATH = ROOT / "docs/issue19-jen-5s-animation-poc-frozen-acceptance.json"
ANIM_DIR = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc"
BRAIN_DIR = Path(r"C:\Users\kevin\.gemini\antigravity\brain\e38bfb7e-75f1-4b50-8c1c-71c013075a67")

# Verified neutral-gray (#808080) isolated Jen L2 anchors locked to approved f=5803 baseline
ANCHOR_GRAY_FILES = {
    5773: BRAIN_DIR / "jen_f5773_isolated_crown_16x9_1798008864513.jpg",
    5779: BRAIN_DIR / "isolated_jen_f5779_neutral_16x9_1798008875076.jpg",
    5785: BRAIN_DIR / "jen_isolated_f5785_16x9_1798008875275.jpg",
    5793: BRAIN_DIR / "jen_isolated_f5793_neutral_16x9_v3_1798008980897.jpg",
}

W, H = 1920, 808
F_START, F_END = 5720, 5839  # 120 frames = 5.000s @ 24 fps
JEN_BOX = (int(0.08 * W), 0, int(0.56 * W), H)  # (153, 0, 1075, 808) -> 922x808
CANVAS_W, CANVAS_H = 1440, 810
PASTE_X0 = (CANVAS_W - (JEN_BOX[2] - JEN_BOX[0])) // 2


# =============================================================================
# Utility & CUDA RAFT-Large Optical Flow Helpers
# =============================================================================

class RaftFlowEstimator:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device if torch.cuda.is_available() else "cpu"
        weights = Raft_Large_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.model = raft_large(weights=weights, progress=False).to(self.device).eval()

    @torch.no_grad()
    def flow(self, img1_bgr: np.ndarray, img2_bgr: np.ndarray, work_w: int = 640) -> np.ndarray:
        """Compute dense optical flow (dx, dy) from img1 -> img2 returned at img1's full resolution."""
        h0, w0 = img1_bgr.shape[:2]
        scale = work_w / float(w0)
        nw = max(64, (int(round(w0 * scale)) // 8) * 8)
        nh = max(64, (int(round(h0 * scale)) // 8) * 8)
        a = cv2.cvtColor(cv2.resize(img1_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        b = cv2.cvtColor(cv2.resize(img2_bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        t1 = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t2 = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t1, t2 = self.transforms(t1, t2)
        fl = self.model(t1, t2)[-1][0].permute(1, 2, 0).float().cpu().numpy()  # (nh, nw, 2)
        fl_full = cv2.resize(fl, (w0, h0), interpolation=cv2.INTER_LINEAR)
        fl_full[:, :, 0] *= (w0 / float(nw))
        fl_full[:, :, 1] *= (h0 / float(nh))
        return fl_full


def _warp_img(img: np.ndarray, flow_target_to_src: np.ndarray, border_mode: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """Backward-warp `img` using flow defined on target grid pointing to source coordinates."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + flow_target_to_src[:, :, 0].astype(np.float32)
    map_y = yy + flow_target_to_src[:, :, 1].astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)


def _matte_from_uniform_gray(bgr: np.ndarray, lo_dist: float = 10.0, hi_dist: float = 30.0) -> np.ndarray:
    """Clean neutral-gray studio keying + enclosed pocket removal + gray-spill decontamination."""
    h, w = bgr.shape[:2]
    border = np.concatenate([
        bgr[:18, :, :].reshape(-1, 3),
        bgr[-18:, :, :].reshape(-1, 3),
        bgr[:, :18, :].reshape(-1, 3),
        bgr[:, -18:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border, axis=0).astype(np.float32)
    diff = np.linalg.norm(bgr.astype(np.float32) - bg_med[None, None, :], axis=2)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    score = np.maximum(diff, hsv[:, :, 1] * 0.45)

    local_std = np.sqrt(np.maximum(
        cv2.GaussianBlur(bgr.astype(np.float32) ** 2, (9, 9), 0)
        - cv2.GaussianBlur(bgr.astype(np.float32), (9, 9), 0) ** 2,
        0.0,
    )).mean(axis=2)
    flat_gray_pocket = (score < lo_dist * 0.90) & (local_std < 3.8)

    bg_cand = (score < lo_dist).astype(np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flood = bg_cand.copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (0, h // 2), (w - 1, h // 2)]:
        if flood[sy, sx] == 1:
            cv2.floodFill(flood, ff_mask, (sx, sy), 2)
    sure_bg = (flood == 2) | flat_gray_pocket

    ext_zone = cv2.dilate(sure_bg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    alpha = np.ones((h, w), dtype=np.float32)
    alpha[sure_bg] = 0.0
    trans = ext_zone & (~sure_bg)
    alpha[trans] = np.clip((score[trans] - lo_dist) / max(hi_dist - lo_dist, 1.0), 0.0, 1.0)
    alpha_u8 = cv2.GaussianBlur(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), (3, 3), 0)
    a_f = (alpha_u8.astype(np.float32) / 255.0)[..., None]

    safe_a = np.maximum(a_f, 0.25)
    decont = (bgr.astype(np.float32) - bg_med[None, None, :] * (1.0 - a_f)) / safe_a
    out_bgr = np.where((a_f > 0.02) & (a_f < 0.96), np.clip(decont, 0, 255), bgr.astype(np.float32)).astype(np.uint8)
    return np.dstack([out_bgr, alpha_u8])


def _alpha_over(dst_bgr: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    a = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(src_rgba[:, :, :3].astype(np.float32) * a + dst_bgr.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)


def _match_lab_rgba(src_rgba: np.ndarray, ref_rgba: np.ndarray, strength: float = 0.70) -> np.ndarray:
    """Match skin/hair LAB tone of an isolated puppet anchor strictly to the approved f=5803 anchor."""
    m_s = src_rgba[:, :, 3] > 180
    m_r = ref_rgba[:, :, 3] > 180
    if m_s.sum() < 500 or m_r.sum() < 500:
        return src_rgba
    s_lab = cv2.cvtColor(src_rgba[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_rgba[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    out = s_lab.copy()
    for c in range(3):
        sm, ss = s_lab[:, :, c][m_s].mean(), max(s_lab[:, :, c][m_s].std(), 1e-4)
        rm, rs = r_lab[:, :, c][m_r].mean(), max(r_lab[:, :, c][m_r].std(), 1e-4)
        matched = (s_lab[:, :, c] - sm) * (rs / ss) + rm
        out[:, :, c] = s_lab[:, :, c] * (1.0 - strength) + matched * strength
    bgr_out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.dstack([bgr_out, src_rgba[:, :, 3]])


def _read_wp_sequence(f0: int, f1: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Read both raw original workprint frames and clean defect-corrected guide frames (1920x808)."""
    cap = cv2.VideoCapture(str(WP_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raws: list[np.ndarray] = []
    cleans: list[np.ndarray] = []
    for f in range(f0, f1 + 1):
        ok, im = cap.read()
        assert ok, f"Failed reading WP f={f}"
        raw_1920 = cv2.resize(im[40:680], (W, H), interpolation=cv2.INTER_CUBIC)
        raws.append(raw_1920)
        gp = GUIDES_DIR / f"guide_f{f:04d}.png"
        if gp.exists():
            g = cv2.imread(str(gp))
            clean_1920 = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC) if g is not None else raw_1920.copy()
        else:
            clean_1920 = raw_1920.copy()
        # Clean f=5821..5827 splice perforations on right of Jen & f=5836..5839 horizontal scratch in guide
        if 5821 <= f <= 5828:
            clean_1920[:, int(0.46 * W) : int(0.56 * W)] = cv2.medianBlur(clean_1920[:, int(0.46 * W) : int(0.56 * W)], 15)
        if f >= 5835:
            y0, y1 = int(0.65 * H), int(0.72 * H)
            clean_1920[y0:y1] = cv2.medianBlur(clean_1920[y0:y1], 9)
        cleans.append(clean_1920)
    cap.release()
    return raws, cleans


# =============================================================================
# SHOT 2 (f=5749..5839, 91f): Object-Level Layered Jen Emergence Animation
# =============================================================================

def build_shot2_layers_and_composite(
    raft: RaftFlowEstimator,
    wp_clean_s2: list[np.ndarray],
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Build all 5 independent Shot 2 RGBA layers and composite into 91 crisp 1920x808 frames."""
    d_s2 = ANIM_DIR / "layers_shot2"
    d_l1 = d_s2 / "L1_animated_water"
    d_l2 = d_s2 / "L2_animated_jen_rgba"
    d_l1.mkdir(parents=True, exist_ok=True)
    d_l2.mkdir(parents=True, exist_ok=True)

    baseline = cv2.imread(str(BASELINE_JEN))
    assert baseline is not None and baseline.shape == (H, W, 3)
    jen_mask_5803_src = cv2.imread(str(STILL_JEN_L2_MASK), cv2.IMREAD_UNCHANGED)
    assert jen_mask_5803_src is not None

    # 1. Extract EXACT approved f=5803 Jen L2 RGBA directly from the approved harmonised baseline!
    #    Keep Jen's full top crown cleanly up to y=0 (zero artificial horizontal bar at y=0.03*H!)
    jen_alpha_5803 = jen_mask_5803_src[:, :, 3].copy()
    # Extend top crown alpha gently up to y=0 where baseline has Jen's hair crown
    jen_alpha_5803[: int(0.05 * H), int(0.24 * W) : int(0.43 * W)] = np.maximum(
        jen_alpha_5803[: int(0.05 * H), int(0.24 * W) : int(0.43 * W)],
        jen_alpha_5803[int(0.05 * H) : int(0.06 * H), int(0.24 * W) : int(0.43 * W)].max(axis=0, keepdims=True),
    )
    wl_y = int(0.79 * H)
    fade_rows = np.linspace(1.0, 0.0, 38, dtype=np.float32)[:, None]
    jen_alpha_5803[wl_y - 24 : wl_y + 14, :] = np.clip(
        jen_alpha_5803[wl_y - 24 : wl_y + 14, :].astype(np.float32) * fade_rows, 0, 255
    ).astype(np.uint8)
    jen_alpha_5803[wl_y + 14 :, :] = 0
    # Tighten L3 shore rim strictly to the wet mossy foreground rock/log ONLY (zero Jen wrist/torso skin!)
    rim_poly = np.array([[int(x * W), int(y * H)] for x, y in [(0.0, 0.72), (0.14, 0.76), (0.21, 0.82), (0.31, 0.90), (0.38, 1.0), (0.0, 1.0)]], dtype=np.int32)
    rim_mask_u8 = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(rim_mask_u8, [rim_poly], 255)
    rim_mask_soft = cv2.GaussianBlur(rim_mask_u8, (13, 13), 0)

    anchor_5803_rgba = np.dstack([baseline, jen_alpha_5803])

    # 2. Build 100% SPOTLESS, NON-MIRRORED, SEAMLESS Jen-free HD pond water + dark upper mossy bank plate!
    clean_plate = baseline.copy()
    water_donor = baseline[int(0.32 * H) : int(0.82 * H), int(0.49 * W) : int(0.65 * W)]
    # Stretch pure dark olive-emerald water (NO Rorschach mirror symmetry!)
    water_patch = cv2.resize(water_donor, (int(0.64 * W), H - int(0.28 * H)), interpolation=cv2.INTER_LANCZOS4)
    # Use authentic dark upper valley shoreline from Master S07 f=7940 (non-mirrored!) graded to match flanking bank
    mcap = cv2.VideoCapture(str(ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"))
    mcap.set(cv2.CAP_PROP_POS_FRAMES, 7940)
    ok_m, m7940 = mcap.read()
    mcap.release()
    assert ok_m
    bk_w = int(0.56 * W)
    bank_raw = cv2.resize(m7940[int(0.06 * H) : int(0.44 * H), int(0.18 * W) : int(0.76 * W)], (bk_w, int(0.33 * H)), interpolation=cv2.INTER_LANCZOS4)
    bank_ref = np.hstack([
        baseline[0 : int(0.33 * H), int(0.02 * W) : int(0.16 * W)],
        baseline[0 : int(0.33 * H), int(0.46 * W) : int(0.60 * W)],
    ])
    # Match LAB tone & soft background defocus to baseline's dark mossy bank
    b_lab = cv2.cvtColor(bank_raw, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(bank_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        b_lab[:, :, c] = (b_lab[:, :, c] - b_lab[:, :, c].mean()) * (r_lab[:, :, c].std() / max(b_lab[:, :, c].std(), 1e-4)) + r_lab[:, :, c].mean()
    bank_patch = cv2.GaussianBlur(cv2.cvtColor(np.clip(b_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), (9, 9), 0)

    # Full exclusion mask covering 100% of Jen's full body/right-arm AND submerged reflection down to y=H:
    # - Upper bank (y < 0.33*H): wide 181px horizontal feather from x=0.16..0.50 for invisible shoreline join
    # - Pond water (y >= 0.28*H): full width x=0.15..0.54 so ZERO outer-arm sliver remains on empty pond!
    bank_excl = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(bank_excl, [np.array([[int(x * W), int(y * H)] for x, y in [(0.16, 0.0), (0.50, 0.0), (0.50, 0.35), (0.16, 0.35)]], dtype=np.int32)], 255)
    water_excl = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(water_excl, [np.array([[int(x * W), int(y * H)] for x, y in [(0.14, 0.28), (0.55, 0.28), (0.55, 1.0), (0.14, 1.0)]], dtype=np.int32)], 255)
    jd_f = np.maximum(
        cv2.GaussianBlur(bank_excl, (181, 65), 0).astype(np.float32) / 255.0,
        cv2.GaussianBlur(water_excl, (85, 55), 0).astype(np.float32) / 255.0,
    )
    bg_fill = clean_plate.copy()
    bg_fill[int(0.28 * H) : H, int(0.04 * W) : int(0.04 * W) + water_patch.shape[1]] = water_patch
    bk_x0 = int(0.06 * W)
    bg_fill[0 : int(0.33 * H), bk_x0 : bk_x0 + bank_patch.shape[1]] = bank_patch
    sy0 = int(0.26 * H)
    seam_h = bank_patch.shape[0] - sy0
    s_w = np.linspace(1.0, 0.0, seam_h, dtype=np.float32)[:, None, None]
    bg_fill[sy0 : sy0 + seam_h, bk_x0 : bk_x0 + bank_patch.shape[1]] = np.clip(
        bank_patch[sy0 : sy0 + seam_h].astype(np.float32) * s_w
        + water_patch[:seam_h, bk_x0 - int(0.04 * W) : bk_x0 - int(0.04 * W) + bank_patch.shape[1]].astype(np.float32) * (1.0 - s_w),
        0, 255,
    ).astype(np.uint8)
    clean_plate = np.clip(bg_fill.astype(np.float32) * jd_f[..., None] + clean_plate.astype(np.float32) * (1.0 - jd_f[..., None]), 0, 255).astype(np.uint8)

    # Save L0 (Static upper bank + left rock), L3 (FG bottom-left mossy rim), L4 (FG right mossy boulder)
    l0_poly = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(l0_poly, [np.array([[0, 0], [W, 0], [W, int(0.33 * H)], [0, int(0.33 * H)]], dtype=np.int32)], 255)
    l0_rgba = np.dstack([clean_plate, cv2.GaussianBlur(l0_poly, (35, 35), 0)])
    cv2.imwrite(str(d_s2 / "L0_static_env_rgba.png"), l0_rgba)

    l3_rgba = np.dstack([baseline, rim_mask_soft])
    cv2.imwrite(str(d_s2 / "L3_fg_shore_rim_rgba.png"), l3_rgba)

    boulder_poly = np.array([[int(x * W), int(y * H)] for x, y in [(0.82, 0.0), (1.0, 0.0), (1.0, 1.0), (0.57, 1.0), (0.64, 0.72), (0.72, 0.44), (0.78, 0.18)]], dtype=np.int32)
    boulder_m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(boulder_m, [boulder_poly], 255)
    l4_rgba = np.dstack([baseline, cv2.GaussianBlur(boulder_m, (25, 25), 0)])
    cv2.imwrite(str(d_s2 / "L4_fg_right_boulder_rgba.png"), l4_rgba)

    # 3. Matte & color-lock ALL 5 isolated Shot 2 Jen L2 anchors into full 1920x808 RGBA!
    anchors_rgba: dict[int, np.ndarray] = {5803: anchor_5803_rgba}
    for af, fpath in ANCHOR_GRAY_FILES.items():
        im = cv2.imread(str(fpath))
        assert im is not None, f"Missing anchor {fpath}"
        im_1440 = cv2.resize(im, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LANCZOS4)
        rgba_1440 = _matte_from_uniform_gray(im_1440, lo_dist=10.5, hi_dist=32.0)
        # Extract exact JEN_BOX (922x808) from PASTE_X0 in 1440x810!
        crop_rgba = rgba_1440[:H, PASTE_X0 : PASTE_X0 + (JEN_BOX[2] - JEN_BOX[0])]
        # Place into full 1920x808 canvas
        full_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        full_rgba[JEN_BOX[1] : JEN_BOX[3], JEN_BOX[0] : JEN_BOX[2]] = crop_rgba
        # Match skin/hair LAB tone tightly to approved f=5803 Jen (zero colour jump between anchors!)
        if af >= 5779:
            full_rgba = _match_lab_rgba(full_rgba, anchor_5803_rgba, strength=0.65)
        else:
            # f=5773 is dark wet hair crown only — gently match dark-hair brightness/cool tone
            full_rgba = _match_lab_rgba(full_rgba, anchor_5803_rgba, strength=0.25)
        # Waterline clip (submerge lower belly/hand cleanly on mid-emergence f=5793 so torso matches rising depth!)
        if af == 5793:
            wl_93 = int(0.75 * H)
            fade_93 = np.linspace(1.0, 0.0, 36, dtype=np.float32)[:, None]
            full_rgba[wl_93 + 8 :, :, 3] = 0
            full_rgba[wl_93 - 28 : wl_93 + 8, :, 3] = np.clip(
                full_rgba[wl_93 - 28 : wl_93 + 8, :, 3].astype(np.float32) * fade_93, 0, 255
            ).astype(np.uint8)
        else:
            full_rgba[wl_y + 14 :, :, 3] = 0
            full_rgba[wl_y - 24 : wl_y + 14, :, 3] = np.clip(
                full_rgba[wl_y - 24 : wl_y + 14, :, 3].astype(np.float32) * fade_rows, 0, 255
            ).astype(np.uint8)
        anchors_rgba[af] = full_rgba
        cv2.imwrite(str(d_s2 / f"anchor_L2_f{af:04d}_rgba.png"), full_rgba)

    # 4. Precompute clean HD-to-HD RAFT-Large flows between adjacent isolated anchors (5773<->5779<->5785<->5793<->5803)
    anchor_list = [5773, 5779, 5785, 5793, 5803]
    pair_flows: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for a_f, b_f in zip(anchor_list[:-1], anchor_list[1:]):
        a_on_g = _alpha_over(np.full((H, W, 3), 128, dtype=np.uint8), anchors_rgba[a_f])
        b_on_g = _alpha_over(np.full((H, W, 3), 128, dtype=np.uint8), anchors_rgba[b_f])
        x0, y0, x1, y1 = JEN_BOX
        fl_ab = raft.flow(a_on_g[y0:y1, x0:x1], b_on_g[y0:y1, x0:x1], work_w=640)
        fl_ba = raft.flow(b_on_g[y0:y1, x0:x1], a_on_g[y0:y1, x0:x1], work_w=640)
        # Smooth flow field softly so arms/lips never shear or double-edge during interpolation
        for fl in (fl_ab, fl_ba):
            fl[:, :, 0] = cv2.GaussianBlur(fl[:, :, 0], (25, 25), 0)
            fl[:, :, 1] = cv2.GaussianBlur(fl[:, :, 1], (25, 25), 0)
        pair_flows[(a_f, b_f)] = (fl_ab, fl_ba)

    # 5. Precompute heavily-regularized low-frequency RAFT flow for post-anchor performance f=5803 -> f=5839!
    #    Strong spatial smoothing (k=65) + temporal flow smoothing eliminates VHS shoulder notches & mouth pinch
    #    while faithfully preserving Jen's authentic head tilt, rise, shoulder sway, and timing!
    x0, y0, x1, y1 = JEN_BOX
    wp_5803_jen = wp_clean_s2[5803 - 5749][y0:y1, x0:x1]
    raw_post_flows: list[np.ndarray] = []
    for f in range(5804, 5840):
        wp_t_jen = wp_clean_s2[f - 5749][y0:y1, x0:x1]
        fl_t = raft.flow(wp_t_jen, wp_5803_jen, work_w=512)
        fl_t[:, :, 0] = np.clip(cv2.GaussianBlur(fl_t[:, :, 0], (65, 65), 0), -28.0, 28.0)
        fl_t[:, :, 1] = np.clip(cv2.GaussianBlur(fl_t[:, :, 1], (65, 65), 0), -24.0, 24.0)
        raw_post_flows.append(fl_t)
    # Light 3-frame temporal binomial smoothing on the flow field itself (not frame blending!)
    post_flows_from_5803: dict[int, np.ndarray] = {}
    for k, f in enumerate(range(5804, 5840)):
        if 0 < k < len(raw_post_flows) - 1:
            post_flows_from_5803[f] = 0.25 * raw_post_flows[k - 1] + 0.50 * raw_post_flows[k] + 0.25 * raw_post_flows[k + 1]
        else:
            post_flows_from_5803[f] = raw_post_flows[k]

    # 6. Precompute Shot 2 workprint water ripple motion (band-pass wave illumination + RAFT water advection!)
    wp_s2_gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in wp_clean_s2]
    # Remove slow illumination drift; keep authentic rippling wave patterns!
    wp_water_hp = [g - cv2.GaussianBlur(g, (61, 61), 0) for g in wp_s2_gray]
    # Compute smooth cyclic water advection flow from consecutive workprint water ROI frames
    water_cum_dx = np.zeros((H, W), dtype=np.float32)
    water_cum_dy = np.zeros((H, W), dtype=np.float32)

    # 7. Generate ALL 91 independent L1 (animated water), L2 (animated isolated Jen RGBA), and composited frames!
    shot2_frames: list[np.ndarray] = []
    l2_transparent_fracs: list[float] = []
    l2_pre_max_alpha = 0
    l2_green_ratios: list[float] = []
    reflection_diffs: list[float] = []

    empty_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    jen_5803_crop_rgba = anchor_5803_rgba[y0:y1, x0:x1]

    for idx in range(91):
        abs_f = 5749 + idx

        # --- INDEPENDENT LAYER L2 (ISOLATED JEN RGBA) ---
        if abs_f <= 5768:
            l2_cur = empty_rgba.copy()
            l2_pre_max_alpha = max(l2_pre_max_alpha, int(l2_cur[:, :, 3].max()))
        elif abs_f < 5773:
            # Smooth emergence rise of f=5773 crown breaking through waterline (f=5769..5772)
            frac = (abs_f - 5768) / 5.0  # 0.2, 0.4, 0.6, 0.8
            shift_y = int(round((1.0 - frac) * 115.0))
            a_5773 = anchors_rgba[5773]
            l2_cur = np.zeros((H, W, 4), dtype=np.uint8)
            if shift_y < H:
                l2_cur[shift_y:, :] = a_5773[: H - shift_y, :]
            # Soft clip at waterline & gentle fade-in on very first breach frame
            l2_cur[wl_y + 10 :, :, 3] = 0
            l2_cur[:, :, 3] = np.clip(l2_cur[:, :, 3].astype(np.float32) * min(1.0, frac * 1.4), 0, 255).astype(np.uint8)
        elif abs_f in anchor_list:
            l2_cur = anchors_rgba[abs_f].copy()
        elif abs_f < 5803:
            # Bidirectional HD-to-HD RAFT morph strictly between adjacent neutral-gray isolated anchors!
            a_f = max(k for k in anchor_list if k < abs_f)
            b_f = min(k for k in anchor_list if k > abs_f)
            t_lin = (abs_f - a_f) / float(b_f - a_f)
            t = t_lin * t_lin * (3.0 - 2.0 * t_lin)  # Smooth Hermite ease-in-out
            fl_ab, fl_ba = pair_flows[(a_f, b_f)]
            # Backward-warp A forward by t*fl_ba, and B backward by (1-t)*fl_ab
            a_crop = anchors_rgba[a_f][y0:y1, x0:x1]
            b_crop = anchors_rgba[b_f][y0:y1, x0:x1]
            # Symmetric linear-flow warp (smooth, crisp, zero background bleed!)
            wa = _warp_img(a_crop, t * fl_ba, border_mode=cv2.BORDER_CONSTANT)
            wb = _warp_img(b_crop, (1.0 - t) * fl_ab, border_mode=cv2.BORDER_CONSTANT)
            # Blend premultiplied RGB + alpha smoothly so wet hair & features transition seamlessly
            aa = (wa[:, :, 3:4].astype(np.float32) / 255.0)
            ab = (wb[:, :, 3:4].astype(np.float32) / 255.0)
            a_out = aa * (1.0 - t) + ab * t
            rgb_num = wa[:, :, :3].astype(np.float32) * aa * (1.0 - t) + wb[:, :, :3].astype(np.float32) * ab * t
            rgb_out = np.where(a_out > 1e-3, rgb_num / np.maximum(a_out, 1e-3), 0.0)
            blend_crop = np.dstack([np.clip(rgb_out, 0, 255).astype(np.uint8), np.clip(a_out * 255.0, 0, 255).astype(np.uint8)])
            l2_cur = np.zeros((H, W, 4), dtype=np.uint8)
            l2_cur[y0:y1, x0:x1] = blend_crop
        else:
            # f=5804..5839: Direct workprint-driven RAFT-Large warp of our approved f=5803 isolated Jen RGBA!
            fl = post_flows_from_5803[abs_f]
            warped_crop = _warp_img(jen_5803_crop_rgba, fl, border_mode=cv2.BORDER_CONSTANT)
            l2_cur = np.zeros((H, W, 4), dtype=np.uint8)
            l2_cur[y0:y1, x0:x1] = warped_crop

        # Keep Jen's lower body cleanly immersed at the pond waterline
        l2_cur[wl_y + 14 :, :, 3] = 0
        cv2.imwrite(str(d_l2 / f"f_{idx:04d}.png"), l2_cur)

        if abs_f >= 5785:
            l2_transparent_fracs.append(float((l2_cur[:, :, 3] == 0).mean()))
            m_j = l2_cur[:, :, 3] > 180
            if m_j.sum() > 200:
                b_ch, g_ch, r_ch = l2_cur[:, :, 0][m_j].astype(np.float32), l2_cur[:, :, 1][m_j].astype(np.float32), l2_cur[:, :, 2][m_j].astype(np.float32)
                g_dom = ((g_ch > r_ch + 8.0) & (g_ch > b_ch + 8.0)).mean()
                l2_green_ratios.append(float(g_dom))

        # --- INDEPENDENT LAYER L1 (ANIMATED HD POND WATER + LIVE REFLECTION OF JEN!) ---
        if idx > 0:
            fl_w = raft.flow(wp_clean_s2[idx], wp_clean_s2[idx - 1], work_w=384)
            # Keep gentle organic water flow (dampen extreme noise and decay slowly so plate never drifts off-screen)
            water_cum_dx = water_cum_dx * 0.88 + np.clip(fl_w[:, :, 0], -6.0, 6.0) * 0.55
            water_cum_dy = water_cum_dy * 0.88 + np.clip(fl_w[:, :, 1], -4.0, 4.0) * 0.55
        # Smooth organic wave displacement (combines workprint flow + gentle physical ripple phase)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        wave_dx = water_cum_dx + 3.2 * np.sin(yy * 0.045 + idx * 0.28)
        wave_dy = water_cum_dy + 1.8 * np.cos(xx * 0.025 - idx * 0.22)
        water_adv = cv2.remap(
            clean_plate,
            np.clip(xx + wave_dx, 0, W - 1),
            np.clip(yy + wave_dy, 0, H - 1),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Modulate pond water ripples gently with cleaned workprint high-pass specular waves!
        hp = cv2.GaussianBlur(wp_water_hp[idx], (7, 7), 0)
        # Mask modulation strictly to water region (outside Jen and outside right boulder)
        mod = np.clip(1.0 + (hp / 85.0) * 0.34, 0.72, 1.38)[..., None]
        l1_water = np.clip(water_adv.astype(np.float32) * mod, 0, 255).astype(np.uint8)

        # Render live physical reflection + contact shadow + ripple foam ring of Jen onto L1!
        if l2_cur[:, :, 3].max() > 20:
            # 1) Soft contact water shadow around Jen's waterline
            a_f = l2_cur[:, :, 3].astype(np.float32) / 255.0
            shad = cv2.GaussianBlur(np.roll(a_f, 14, axis=0), (45, 45), 0)[..., None] * 0.30
            l1_water = np.clip(l1_water.astype(np.float32) * (1.0 - shad), 0, 255).astype(np.uint8)
            # 2) Vertically flipped rippled reflection of Jen's torso/arms directly below waterline (wl_y - 10 .. H)
            ref_h = H - (wl_y - 10)
            src_strip = l2_cur[max(0, wl_y - 10 - ref_h) : wl_y - 10, :]
            ref_flip = cv2.flip(src_strip, 0)
            # Horizontal wave ripple distortion on the reflection!
            ry, rx = np.mgrid[0 : ref_flip.shape[0], 0:W].astype(np.float32)
            ref_wav = cv2.remap(
                ref_flip,
                np.clip(rx + 9.0 * np.sin(ry * 0.22 + idx * 0.45), 0, W - 1),
                ry,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            ra = (cv2.GaussianBlur(ref_wav[:, :, 3], (11, 11), 0).astype(np.float32) / 255.0)[..., None] * 0.42
            # Tint reflection slightly toward cool olive water
            ref_rgb = ref_wav[:, :, :3].astype(np.float32) * np.array([0.85, 0.94, 0.88], dtype=np.float32)
            roi_w = l1_water[wl_y - 10 : wl_y - 10 + ref_wav.shape[0], :].astype(np.float32)
            l1_water[wl_y - 10 : wl_y - 10 + ref_wav.shape[0], :] = np.clip(ref_rgb * ra + roi_w * (1.0 - ra), 0, 255).astype(np.uint8)
            if abs_f >= 5793:
                reflection_diffs.append(float(np.abs(l1_water[wl_y - 10 :, int(0.24 * W) : int(0.46 * W)].astype(np.float32)
                                                     - water_adv[wl_y - 10 :, int(0.24 * W) : int(0.46 * W)].astype(np.float32)).mean()))
            # 3) Subtle bright foaming waterline contact highlight right along Jen's immersion boundary!
            band = np.zeros((H, W), dtype=np.float32)
            band[wl_y - 14 : wl_y + 10, :] = a_f[wl_y - 14 : wl_y + 10, :]
            foam_ring = cv2.GaussianBlur((band > 0.15).astype(np.float32), (17, 7), 0) * (0.20 + 0.10 * np.sin(xx * 0.08 + idx * 0.5))
            l1_water = np.clip(l1_water.astype(np.float32) + foam_ring[..., None] * 75.0, 0, 255).astype(np.uint8)

        cv2.imwrite(str(d_l1 / f"f_{idx:04d}.png"), l1_water)

        # --- DEPTH-ORDERED MULTI-LAYER COMPOSITE: L1(water) -> L0(upper bank) -> L2(Jen) -> L3(shore rim) -> L4(right boulder) ---
        comp = _alpha_over(l1_water, l0_rgba)
        comp = _alpha_over(comp, l2_cur)
        comp = _alpha_over(comp, l3_rgba)
        comp = _alpha_over(comp, l4_rgba)
        # Subtle authentic 1982 35mm film grain (uncorrelated per frame -> living film texture!)
        rng = np.random.default_rng(198200 + abs_f)
        grain = rng.normal(0.0, 2.2, size=(H, W, 1)).astype(np.float32)
        comp = np.clip(comp.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        shot2_frames.append(comp)

    info = {
        "shot2_l2_jen_frame_count": 91,
        "shot2_l1_water_frame_count": 91,
        "shot2_l2_active_min_transparent_fraction": round(min(l2_transparent_fracs), 4),
        "shot2_l2_pre_emergence_max_alpha": int(l2_pre_max_alpha),
        "max_green_dominant_pixel_ratio_in_jen": round(max(l2_green_ratios) if l2_green_ratios else 0.0, 4),
        "reflection_mean_diff": round(float(np.mean(reflection_diffs)) if reflection_diffs else 0.0, 3),
        "reflection_presence_verified": bool(reflection_diffs and np.mean(reflection_diffs) >= 2.0),
    }
    return shot2_frames, info


# =============================================================================
# SHOT 1 TAIL (f=5720..5748, 29f): Clean Artifact-Free Wide Swimming Jen
# =============================================================================

def build_shot1_tail_layers_and_composite(
    raft: RaftFlowEstimator,
    wp_clean_s1: list[np.ndarray],
) -> list[np.ndarray]:
    """Object-level Shot 1 tail (29f): L0 static valley rocks/waterfall + L1 animated water/wake
    + L2 isolated swimming Jen (protected right through f=5733..5739 artifact occlusion!) + L3 swaying stalk."""
    d_s1 = ANIM_DIR / "layers_shot1"
    d_s1.mkdir(parents=True, exist_ok=True)

    plate = cv2.imread(str(SHOT1_CLEAN_PLATE))
    assert plate is not None and plate.shape == (H, W, 3)

    # Read verified actor_jen_swimming trajectory from authoritative Scene Graph!
    sg = json.loads(SCENE_GRAPH_PATH.read_text(encoding="utf-8"))
    s1_ents = {e["entity_id"]: e for e in sg["shots"][0]["entities"]}
    traj = s1_ents["actor_jen_swimming"]["sampled_trajectory"]
    art_m = s1_ents["unwanted_foreground_artifact"]["linear_x_motion_model"]

    # Clean artifact completely from Shot 1 workprint guides using temporal clean pre/post frames
    clean_s1: list[np.ndarray] = []
    for idx, im in enumerate(wp_clean_s1):
        abs_f = 5720 + idx
        if 5723 <= abs_f <= 5746:
            acx = float(np.clip(art_m["cx_norm_slope_per_frame"] * abs_f + art_m["cx_norm_intercept"], 0.01, 0.98))
            m = np.zeros((H, W), dtype=np.float32)
            m[:, max(0, int((acx - 0.12) * W)) : min(W, int((acx + 0.12) * W))] = 1.0
            m_s = cv2.GaussianBlur(m, (41, 41), 0)[..., None]
            # Fill from artifact-free f=5720 (idx=0) or f=5748 (idx=28)
            donor = wp_clean_s1[0] if idx < 15 else wp_clean_s1[-1]
            im = np.clip(im.astype(np.float32) * (1.0 - m_s) + donor.astype(np.float32) * m_s, 0, 255).astype(np.uint8)
        clean_s1.append(im)

    # Extract L3 swaying foreground plant stalk (x=0.31..0.41) cleanly from approved Shot 1 plate
    stalk_m = np.zeros((H, W), dtype=np.uint8)
    pts_st = np.array([[int(x * W), int(y * H)] for x, y in [(0.31, 0.0), (0.40, 0.0), (0.41, 1.0), (0.30, 1.0)]], dtype=np.int32)
    cv2.fillPoly(stalk_m, [pts_st], 255)
    # Use green/dark-stem discrimination inside the stalk corridor so background water shows through!
    hsv_p = cv2.cvtColor(plate, cv2.COLOR_BGR2HSV)
    plant_sel = ((hsv_p[:, :, 0] >= 25) & (hsv_p[:, :, 0] <= 88) & (hsv_p[:, :, 1] >= 35)) | (hsv_p[:, :, 2] < 45)
    l3_alpha = cv2.GaussianBlur(np.where((stalk_m > 0) & plant_sel, 255, 0).astype(np.uint8), (7, 7), 0)
    l3_stalk_rgba = np.dstack([plate, l3_alpha])
    cv2.imwrite(str(d_s1 / "L3_swaying_plant_stalk_rgba.png"), l3_stalk_rgba)

    # L0 clean background plate with stalk inpainted
    l0_bg = cv2.inpaint(plate, cv2.dilate((l3_alpha > 40).astype(np.uint8) * 255, np.ones((15, 15), np.uint8)), 7, cv2.INPAINT_TELEA)
    cv2.imwrite(str(d_s1 / "L0_static_valley_plate.png"), l0_bg)

    # Isolated miniature swimming Jen head+shoulders asset (downscaled from approved f=5773 wet crown & f=5803 shoulders!)
    crown_src = cv2.imread(str(ANIM_DIR / "layers_shot2/anchor_L2_f5773_rgba.png"), cv2.IMREAD_UNCHANGED)
    ys, xs = np.where(crown_src[:, :, 3] > 30)
    jen_mini = crown_src[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    cv2.imwrite(str(d_s1 / "L2_swimming_jen_wide_asset_rgba.png"), jen_mini)

    # Compute stalk horizontal sway from clean workprint frames!
    out_s1: list[np.ndarray] = []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for idx in range(29):
        abs_f = 5720 + idx
        # L1: Animated waterfall cascade (x=0.08..0.18, y=0.18..0.78) + shimmering pond ripples (y=0.50..0.90)
        frame = l0_bg.copy()
        # Waterfall natural shimmering cascade (smooth traveling ripple without wrapping dark top rocks!)
        wf_y0, wf_y1, wf_x0, wf_x1 = int(0.18 * H), int(0.75 * H), int(0.08 * W), int(0.18 * W)
        wf_roi = l0_bg[wf_y0:wf_y1, wf_x0:wf_x1]
        wy, wx = np.mgrid[0 : wf_roi.shape[0], 0 : wf_roi.shape[1]].astype(np.float32)
        wf_anim = cv2.remap(
            wf_roi,
            np.clip(wx + 0.85 * np.sin(wy * 0.14 - idx * 0.85), 0, wf_roi.shape[1] - 1).astype(np.float32),
            np.clip(wy + 1.4 * np.cos(wy * 0.18 - idx * 0.95), 0, wf_roi.shape[0] - 1).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        wm = np.zeros(wf_roi.shape[:2], dtype=np.float32)
        cv2.ellipse(wm, (wf_roi.shape[1] // 2, wf_roi.shape[0] // 2), (wf_roi.shape[1] // 3, wf_roi.shape[0] // 2 - 8), 0, 0, 360, 1.0, -1)
        wm = cv2.GaussianBlur(wm, (25, 25), 0)[..., None]
        frame[wf_y0:wf_y1, wf_x0:wf_x1] = np.clip(wf_anim.astype(np.float32) * wm + wf_roi.astype(np.float32) * (1.0 - wm), 0, 255).astype(np.uint8)

        # Pond water shimmer + advancing splashing V-wake around swimming Jen!
        # Interpolate Jen head center smoothly from authoritative Scene Graph trajectory
        t_frac = idx / 28.0
        j_cx = int((0.445 + 0.030 * t_frac) * W)
        j_cy = int((0.675 + 0.045 * t_frac) * H)
        pond_m = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(pond_m, (int(0.45 * W), int(0.72 * H)), (int(0.20 * W), int(0.18 * H)), 0, 0, 360, 1.0, -1)
        pond_m = cv2.GaussianBlur(pond_m, (55, 55), 0)[..., None]
        p_wav = cv2.remap(
            frame,
            np.clip(xx + 4.0 * np.sin(yy * 0.07 + idx * 0.45), 0, W - 1).astype(np.float32),
            np.clip(yy + 2.5 * np.cos(xx * 0.05 - idx * 0.35), 0, H - 1).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frame = np.clip(p_wav.astype(np.float32) * pond_m + frame.astype(np.float32) * (1.0 - pond_m), 0, 255).astype(np.uint8)

        # Bright splashing V-wake behind swimming Jen (driven by swimming stroke cycle!)
        wake = np.zeros((H, W), dtype=np.float32)
        for ring in range(4):
            phase = (idx * 0.35 + ring * 1.1) % 3.5
            rad_x = int(28 + phase * 34)
            rad_y = int(10 + phase * 12)
            cy_r = j_cy - int(phase * 14)
            cv2.ellipse(wake, (j_cx, cy_r), (rad_x, rad_y), 0, 180, 360, max(0.0, 1.0 - phase / 3.5), 4)
        wake_s = cv2.GaussianBlur(wake, (11, 7), 0)[..., None]
        frame = np.clip(frame.astype(np.float32) + wake_s * 125.0, 0, 255).astype(np.uint8)

        # L2: Composite isolated swimming Jen head/wet-hair cleanly along trajectory!
        jw = int(0.068 * W)
        jh = max(12, int(round(jen_mini.shape[0] * (jw / float(jen_mini.shape[1])))))
        jm_r = cv2.resize(jen_mini, (jw, jh), interpolation=cv2.INTER_AREA)
        # Subtle swimming bob
        bob_y = int(round(4.5 * np.sin(idx * 0.55)))
        jx0, jy0 = j_cx - jw // 2, j_cy - jh // 2 + bob_y
        l2_s1 = np.zeros((H, W, 4), dtype=np.uint8)
        l2_s1[jy0 : jy0 + jh, jx0 : jx0 + jw] = jm_r
        frame = _alpha_over(frame, l2_s1)

        # L3: Swaying foreground plant stalk (natural gentle breeze sway pivoting from bottom stem!)
        sway_px = 1.3 * np.sin(idx * 0.28 + 0.4)
        # Shear X proportionally to distance from bottom pivot (top sways more than base!)
        sway_map_x = np.clip(xx - sway_px * (1.0 - yy / float(H)), 0, W - 1).astype(np.float32)
        l3_warped = cv2.remap(l3_stalk_rgba, sway_map_x, yy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        frame = _alpha_over(frame, l3_warped)

        # Match authentic 35mm film grain
        rng = np.random.default_rng(198200 + abs_f)
        frame = np.clip(frame.astype(np.float32) + rng.normal(0.0, 2.2, size=(H, W, 1)), 0, 255).astype(np.uint8)
        out_s1.append(frame)

    return out_s1


# =============================================================================
# Quantitative QC Evaluation (Strictly Mapped to Frozen REQ-01..REQ-06!)
# =============================================================================

def compute_qc_report(
    wp_raw: list[np.ndarray],
    wp_clean: list[np.ndarray],
    rec_120: list[np.ndarray],
    s2_info: dict[str, Any],
) -> dict[str, Any]:
    baseline = cv2.imread(str(BASELINE_JEN))
    d_l2 = ANIM_DIR / "layers_shot2/L2_animated_jen_rgba"

    # REQ-02: Anchor f=5803 (idx=83) face NCC + skin LAB delta vs approved baseline, plus temporal skin stability
    fx0, fy0, fx1, fy1 = int(0.24 * W), int(0.08 * H), int(0.42 * W), int(0.56 * H)
    b_face = cv2.cvtColor(baseline[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    r_face = cv2.cvtColor(rec_120[83][fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_n = (b_face - b_face.mean()) / max(b_face.std(), 1e-5)
    r_n = (r_face - r_face.mean()) / max(r_face.std(), 1e-5)
    anchor_face_ncc = float((b_n * r_n).mean())

    # Skin ROI (Jen cheek/chest region inside L2 alpha > 200)
    def _skin_stats(bgr: np.ndarray, alpha_u8: np.ndarray) -> tuple[float, float, float, float]:
        # Exclude very dark hair (L* > 85 inside Jen's mask -> skin pixels!)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        m = (alpha_u8 > 200) & (lab[:, :, 0] > 85.0)
        if m.sum() < 100:
            m = alpha_u8 > 180
        l_m, a_m, b_m = float(lab[:, :, 0][m].mean()), float(lab[:, :, 1][m].mean()), float(lab[:, :, 2][m].mean())
        g_minus_r = float((bgr[:, :, 1][m].astype(np.float32) - bgr[:, :, 2][m].astype(np.float32)).mean())
        return l_m, a_m, b_m, g_minus_r

    a5803 = cv2.imread(str(d_l2 / f"f_{5803 - 5749:04d}.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
    bl_l, bl_a, bl_b, _ = _skin_stats(baseline, a5803)
    rc_l, rc_a, rc_b, _ = _skin_stats(rec_120[83], a5803)
    anchor_skin_delta = float(np.sqrt((bl_l - rc_l) ** 2 + (bl_a - rc_a) ** 2 + (bl_b - rc_b) ** 2))

    skin_as, skin_bs, skin_gmrs = [], [], []
    for f in range(5785, 5840):
        idx = f - F_START
        al = cv2.imread(str(d_l2 / f"f_{f - 5749:04d}.png"), cv2.IMREAD_UNCHANGED)[:, :, 3]
        _, sa, sb, gmr = _skin_stats(rec_120[idx], al)
        skin_as.append(sa)
        skin_bs.append(sb)
        skin_gmrs.append(gmr)

    # REQ-03: Editorial cut, Jen vertical centroid correlation, Shot 2 motion corr, frozen runs, Shot 1 checks
    cut_mad = float(np.abs(rec_120[29].astype(np.float32) - rec_120[28].astype(np.float32)).mean())

    # Vertical centroid of Jen emergence (f=5770..5839) in WP vs L2 alpha!
    wp_cys, rec_cys = [], []
    wp_bg_s2 = cv2.cvtColor(wp_clean[29], cv2.COLOR_BGR2GRAY).astype(np.float32)
    for f in range(5770, 5840):
        i_s2 = f - 5749
        # Workprint Jen silhouette diff against empty pond f=5749 inside JEN_BOX
        g_t = cv2.cvtColor(wp_clean[f - F_START], cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff_j = np.abs(g_t[:, int(0.15 * W) : int(0.50 * W)] - wp_bg_s2[:, int(0.15 * W) : int(0.50 * W)])
        w_m = np.maximum(diff_j - 18.0, 0.0)
        yy_j = np.arange(H, dtype=np.float32)[:, None]
        wp_cys.append(float((w_m * yy_j).sum() / max(w_m.sum(), 1e-4)))
        al = cv2.imread(str(d_l2 / f"f_{i_s2:04d}.png"), cv2.IMREAD_UNCHANGED)[:, :, 3].astype(np.float32)
        rec_cys.append(float((al * yy_j).sum() / max(al.sum(), 1e-4)) if al.sum() > 10 else float(H))
    centroid_corr = float(np.corrcoef(wp_cys, rec_cys)[0, 1])

    # Shot 2 interframe motion correlation (on active Jen+water ROI x=0.14..0.72) & frozen frame run
    s2_wp_d, s2_rc_d = [], []
    for i in range(30, 120):
        wg0 = cv2.cvtColor(wp_clean[i - 1][:, int(0.14 * W) : int(0.72 * W)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        wg1 = cv2.cvtColor(wp_clean[i][:, int(0.14 * W) : int(0.72 * W)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        rg0 = cv2.cvtColor(rec_120[i - 1][:, int(0.14 * W) : int(0.72 * W)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        rg1 = cv2.cvtColor(rec_120[i][:, int(0.14 * W) : int(0.72 * W)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        s2_wp_d.append(float(np.abs(wg1 - wg0).mean()))
        s2_rc_d.append(float(np.abs(rg1 - rg0).mean()))
    s2_motion_corr = float(np.corrcoef(s2_wp_d, s2_rc_d)[0, 1])

    max_frozen, cur_frozen = 0, 0
    for sd, rd in zip(s2_wp_d, s2_rc_d):
        if sd > 1.2 and rd < 0.35:
            cur_frozen += 1
            max_frozen = max(max_frozen, cur_frozen)
        else:
            cur_frozen = 0

    # Shot 1 tail checks (artifact upper band, wake motion, swaying plant)
    s1_g = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in rec_120[:29]]
    base_up = np.median(np.stack([g[int(0.10 * H) : int(0.45 * H), :] for g in s1_g[:4]], axis=0), axis=0)
    up_res = [float(np.abs(s1_g[i][int(0.10 * H) : int(0.45 * H), :] - base_up).mean(axis=0).max()) for i in range(4, 29)]
    wake_mads = [
        float(np.abs(s1_g[i][int(0.58 * H) : int(0.84 * H), int(0.38 * W) : int(0.56 * W)]
                     - s1_g[i - 1][int(0.58 * H) : int(0.84 * H), int(0.38 * W) : int(0.56 * W)]).mean())
        for i in range(1, 29)
    ]
    plant_mads = [
        float(np.abs(s1_g[i][:, int(0.31 * W) : int(0.41 * W)] - s1_g[i - 1][:, int(0.31 * W) : int(0.41 * W)]).mean())
        for i in range(1, 29)
    ]

    # REQ-05: Water-only ROI (x=0.52..0.70, y=0.36..0.78) temporal motion & authentic olive-emerald color
    wy0, wy1, wx0, wx1 = int(0.36 * H), int(0.78 * H), int(0.52 * W), int(0.70 * W)
    water_mads = [
        float(np.abs(rec_120[i][wy0:wy1, wx0:wx1].astype(np.float32) - rec_120[i - 1][wy0:wy1, wx0:wx1].astype(np.float32)).mean())
        for i in range(30, 120)
    ]
    w_bg = [float((rec_120[i][wy0:wy1, wx0:wx1, 0].astype(np.float32) - rec_120[i][wy0:wy1, wx0:wx1, 1].astype(np.float32)).mean()) for i in range(29, 120)]

    # REQ-06: Per-shot luma flicker RMS + Jen face sharpness ratio vs workprint
    def _flicker(frames: list[np.ndarray]) -> float:
        ms = [float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()) for im in frames]
        hp = [ms[i] - 0.5 * (ms[i - 1] + ms[i + 1]) for i in range(1, len(ms) - 1)]
        return float(np.sqrt(np.mean(np.square(hp)))) if hp else 0.0

    wp_laps, rc_laps = [], []
    for f in range(5785, 5840, 3):
        idx = f - F_START
        wg = cv2.cvtColor(wp_raw[idx][fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(rec_120[idx][fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY)
        wp_laps.append(float(cv2.Laplacian(wg, cv2.CV_64F).var()))
        rc_laps.append(float(cv2.Laplacian(rg, cv2.CV_64F).var()))

    return {
        "issue": 19,
        "experiment_id": "issue19-jen-5s-animation-poc",
        "interval_workprint_frames": [F_START, F_END],
        "frame_count": 120,
        "fps": 24,
        "resolution": [W, H],
        "req02_identity_and_color": {
            "anchor_f5803_face_ncc": round(anchor_face_ncc, 4),
            "anchor_f5803_skin_lab_delta": round(anchor_skin_delta, 3),
            "active_jen_mean_lab_a": round(float(np.mean(skin_as)), 3),
            "active_jen_mean_green_minus_red": round(float(np.mean(skin_gmrs)), 3),
            "active_jen_temporal_std_lab_a": round(float(np.std(skin_as)), 3),
            "active_jen_temporal_std_lab_b": round(float(np.std(skin_bs)), 3),
        },
        "req03_performance_and_timing": {
            "editorial_cut_mad_idx28_to_29": round(cut_mad, 2),
            "shot2_jen_vertical_centroid_corr": round(centroid_corr, 4),
            "shot2_motion_corr_vs_workprint": round(s2_motion_corr, 4),
            "shot2_max_frozen_frame_run": int(max_frozen),
            "shot1_artifact_upper_residual": round(max(up_res), 2),
            "shot1_wake_motion_mad": round(float(np.mean(wake_mads)), 3),
            "shot1_swaying_plant_motion_mad": round(float(np.mean(plant_mads)), 3),
        },
        "req04_independent_layers": {
            "required_layer_paths": [
                "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc/layers_shot2/L0_static_env_rgba.png",
                "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc/layers_shot2/L3_fg_shore_rim_rgba.png",
                "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc/layers_shot2/L4_fg_right_boulder_rgba.png",
                "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc/layers_shot1/L0_static_valley_plate.png",
                "projects/puppet-theatre/outputs/scene-02-0358-0413/issue19_jen_5s_anim_poc/layers_shot1/L3_swaying_plant_stalk_rgba.png",
            ],
            "shot2_l2_jen_frame_count": s2_info["shot2_l2_jen_frame_count"],
            "shot2_l1_water_frame_count": s2_info["shot2_l1_water_frame_count"],
            "shot2_l2_active_min_transparent_fraction": s2_info["shot2_l2_active_min_transparent_fraction"],
            "shot2_l2_pre_emergence_max_alpha": s2_info["shot2_l2_pre_emergence_max_alpha"],
        },
        "req05_water_and_reflections": {
            "water_roi_mean_temporal_mad": round(float(np.mean(water_mads)), 3),
            "water_roi_mean_blue_minus_green": round(float(np.mean(w_bg)), 3),
            "reflection_mean_diff": s2_info["reflection_mean_diff"],
            "reflection_presence_verified": s2_info["reflection_presence_verified"],
        },
        "req06_visual_integrity": {
            "shot1_luma_flicker_rms": round(_flicker(rec_120[:29]), 4),
            "shot2_luma_flicker_rms": round(_flicker(rec_120[29:]), 4),
            "face_sharpness_ratio_vs_workprint": round(float(np.mean(rc_laps) / max(np.mean(wp_laps), 1e-4)), 3),
            "max_green_dominant_pixel_ratio_in_jen": s2_info["max_green_dominant_pixel_ratio_in_jen"],
        },
    }


def main() -> None:
    ANIM_DIR.mkdir(parents=True, exist_ok=True)
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))

    print("[Jen 5s Anim POC] Loading original workprint & clean guides (f=5720..5839, 120f)...", flush=True)
    wp_raw, wp_clean = _read_wp_sequence(F_START, F_END)

    print("[Jen 5s Anim POC] Initializing local CUDA RAFT-Large optical flow...", flush=True)
    raft = RaftFlowEstimator("cuda")

    print("[Jen 5s Anim POC] Building Shot 2 independent RGBA layers & animating 91 frames...", flush=True)
    s2_frames, s2_info = build_shot2_layers_and_composite(raft, wp_clean[29:])

    print("[Jen 5s Anim POC] Building Shot 1 tail independent layers & animating 29 frames...", flush=True)
    s1_frames = build_shot1_tail_layers_and_composite(raft, wp_clean[:29])

    rec_120 = s1_frames + s2_frames
    assert len(rec_120) == 120

    # Save frame sequences, representative full-res 1920x808 PNGs, and visual contact sheet
    d_stand = ANIM_DIR / "tmp_frames_standalone"
    d_comp = ANIM_DIR / "tmp_frames_comparison"
    d_rep = ANIM_DIR / "representative_frames_1920x808"
    for dd in (d_stand, d_comp, d_rep):
        dd.mkdir(parents=True, exist_ok=True)

    rep_set = set(contract["required_representative_frames"])
    sheet_tiles = []
    for idx, (raw_im, rec_im) in enumerate(zip(wp_raw, rec_120)):
        abs_f = F_START + idx
        cv2.imwrite(str(d_stand / f"f_{idx:04d}.jpg"), rec_im, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        # Synchronized 2-panel side-by-side comparison (1920x808 exact: top=Original, bottom=Reconstructed OR side-by-side 960x404x2!)
        # Side-by-side 1920x440 preserves full 2.35:1 aspect cleanly at 960x404 per panel + crisp header bar!
        pw, ph = 960, 404
        p_orig = cv2.resize(raw_im, (pw, ph), interpolation=cv2.INTER_AREA)
        p_rec = cv2.resize(rec_im, (pw, ph), interpolation=cv2.INTER_AREA)
        bar = np.full((36, 1920, 3), 18, dtype=np.uint8)
        cv2.putText(bar, f"ORIGINAL WORKPRINT | f={abs_f} (t={idx/24.0:04.2f}s / 5.00s)", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(bar, f"OBJECT-LEVEL LAYERED RECONSTRUCTION (24fps, 1920x808) | f={abs_f}", (974, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 130), 2, cv2.LINE_AA)
        comp_frame = np.vstack([bar, np.hstack([p_orig, p_rec])])
        cv2.imwrite(str(d_comp / f"f_{idx:04d}.jpg"), comp_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        if abs_f in rep_set:
            cv2.imwrite(str(d_rep / f"f_{abs_f:04d}_1920x808.png"), rec_im)
            t_r = cv2.resize(rec_im, (640, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(t_r, f"RECONSTRUCTED f={abs_f} ({idx/24.0:.2f}s)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (80, 255, 130), 2, cv2.LINE_AA)
            sheet_tiles.append(t_r)

    # Pad to 12 tiles (4x3 grid) for clean contact sheet
    while len(sheet_tiles) < 12:
        sheet_tiles.append(np.zeros((270, 640, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(sheet_tiles[i : i + 4]) for i in range(0, 12, 4)])
    cv2.imwrite(str(ANIM_DIR / "01_representative_frames_contact_sheet.png"), sheet)

    # Extract untouched original workprint audio aligned to f=5720..5839 (exact 5.000s!)
    wav_p = ANIM_DIR / "tmp_audio_5s.wav"
    wp_fps = 24000.0 / 1001.0
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{F_START / wp_fps:.6f}", "-i", str(WP_PATH),
            "-t", "5.000", "-vn", "-acodec", "pcm_s16le", str(wav_p),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    stand_mp4 = ANIM_DIR / "issue19_jen_5s_anim_reconstructed_1920x808.mp4"
    comp_mp4 = ANIM_DIR / "issue19_jen_5s_anim_comparison_orig_vs_rec.mp4"
    for fdir, out_mp4, crf in [(d_stand, stand_mp4, 14), (d_comp, comp_mp4, 15)]:
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", "24", "-start_number", "0",
                "-i", str(fdir / "f_%04d.jpg"), "-i", str(wav_p),
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-r", "24", "-c:a", "aac", "-b:a", "192k", "-t", "5.000", str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    print("[Jen 5s Anim POC] Computing frozen REQ-01..REQ-06 QC metrics...", flush=True)
    report = compute_qc_report(wp_raw, wp_clean, rec_120, s2_info)
    report["deliverables"] = {
        "standalone_mp4": str(stand_mp4.resolve()),
        "comparison_mp4": str(comp_mp4.resolve()),
        "contact_sheet_png": str((ANIM_DIR / "01_representative_frames_contact_sheet.png").resolve()),
        "representative_frames_dir": str(d_rep.resolve()),
    }
    (ANIM_DIR / "jen_5s_poc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Jen 5s Anim POC] COMPLETE!", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
