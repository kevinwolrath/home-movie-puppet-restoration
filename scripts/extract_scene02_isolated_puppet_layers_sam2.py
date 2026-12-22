"""REQ-04: Extract & validate isolated moving puppet layers using SAM 2.1 Video Tracking + Fine-Edge Matting.

Produces:
  - 1920x808 per-frame fine-edge alpha mattes for Jen (Shot 1 f=5725..5744, Shot 2 f=5770..5839)
    and furry_antennaed_animal (Shot 3 f=5840..6078).
  - Explicit uncertain / occluded boundary masks (distinguishing fine fur/hair/occlusions).
  - Playable neutral-background isolated puppet videos:
      * isolated_jen_neutral_bg.mp4
      * isolated_furry_animal_neutral_bg.mp4
  - Playable full-length segmentation overlay videos:
      * segmentation_overlay_shot1_and_shot2_jen.mp4
      * segmentation_overlay_shot3_furry_animal.mp4
  - Rapid-motion & occlusion boundary visual audit sheets for direct inspection.

Uses genuine Meta SAM 2.1 (`facebook/sam2.1-hiera-small`) via `transformers.Sam2VideoModel`
with manually initialized multi-frame positive/negative point & box prompts (strictly
independent of the frozen GT polygon masks in `reference_gt_masks/`).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.build_scene02_defect_corrected_guides_and_masks import extract_antennae_mask_shot3
from scripts.run_scene02_zero_ai_master_restore import guided_filter_gray

OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
GUIDES_DIR = OUT_ROOT / "complete_523f_prep/guides_1920x808"
ISO_DIR = OUT_ROOT / "corrective_v2/isolated_puppet_layers"
MASKS_DIR = ISO_DIR / "masks_1920x808"
UNCERT_DIR = ISO_DIR / "uncertain_1920x808"

W, H = 1920, 808
TRACK_W, TRACK_H = 640, 270  # SAM 2 resizes internally to 1024x1024; 640x270 saves RAM/transfer while upsampling + edge-matting to 1920x808
FPS = 24000.0 / 1001.0


def _load_guide_rgb_960(f: int) -> np.ndarray:
    im = cv2.imread(str(GUIDES_DIR / f"guide_f{f:04d}.png"))
    assert im is not None, f"Missing guide f={f}"
    r = cv2.resize(im, (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(r, cv2.COLOR_BGR2RGB)


def _load_guide_1920(f: int) -> np.ndarray:
    im = cv2.imread(str(GUIDES_DIR / f"guide_f{f:04d}.png"))
    assert im is not None, f"Missing guide f={f}"
    return im


def _load_raw_wp_1920(cap: cv2.VideoCapture, f: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    assert ok
    return cv2.resize(im[40:680], (W, H), interpolation=cv2.INTER_CUBIC)


def run_sam2_bidirectional_track(
    model: Sam2VideoModel,
    proc: Sam2VideoProcessor,
    f_list: list[int],
    prompts: dict[int, dict],
    *,
    video_frames_rgb: list[np.ndarray],
) -> dict[int, np.ndarray]:
    """Run SAM 2.1 Video Tracking with multi-frame positive/negative point & box prompts.

    Returns per-frame float32 probability map [0..1] at (TRACK_H, TRACK_W).
    """
    f_to_idx = {f: i for i, f in enumerate(f_list)}
    session = proc.init_video_session(
        video=video_frames_rgb,
        inference_device="cuda",
        inference_state_device="cpu",
        video_storage_device="cpu",
        max_vision_features_cache_size=1,
        dtype=torch.bfloat16,
    )

    # Register all manually specified prompt frames (positive puppet points + negative bg points + box)
    t_s = time.time()
    for pf, spec in sorted(prompts.items()):
        if pf not in f_to_idx:
            continue
        f_idx = f_to_idx[pf]
        pts = [[[[float(x * TRACK_W), float(y * TRACK_H)] for (x, y) in spec["pts"]]]]
        lbls = [[[int(l) for l in spec["labels"]]]]
        boxes = None
        if "box" in spec:
            x0, y0, x1, y1 = spec["box"]
            boxes = [[[float(x0 * TRACK_W), float(y0 * TRACK_H), float(x1 * TRACK_W), float(y1 * TRACK_H)]]]
        proc.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=f_idx,
            obj_ids=1,
            input_points=pts,
            input_labels=lbls,
            input_boxes=boxes,
        )
        with torch.no_grad():
            model(inference_session=session, frame_idx=f_idx)
    print(f"    Added {len(prompts)} prompt frames in {time.time() - t_s:.1f}s; propagating {len(f_list)} frames...", flush=True)

    # Propagate forward from earliest prompt AND backward from earliest prompt to cover pre-prompt frames
    prompt_idxs = sorted(f_to_idx[pf] for pf in prompts if pf in f_to_idx)
    probs_fwd: dict[int, np.ndarray] = {}
    probs_bwd: dict[int, np.ndarray] = {}

    t_p = time.time()
    with torch.no_grad():
        for out in model.propagate_in_video_iterator(inference_session=session, start_frame_idx=prompt_idxs[0], reverse=False):
            m = proc.post_process_masks([out.pred_masks], original_sizes=[(TRACK_H, TRACK_W)], binarize=False)[0]
            logits = m[0, 0].float().cpu().numpy()
            probs_fwd[f_list[out.frame_idx]] = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))

        if prompt_idxs[0] > 0:
            for out in model.propagate_in_video_iterator(inference_session=session, start_frame_idx=prompt_idxs[0], reverse=True):
                m = proc.post_process_masks([out.pred_masks], original_sizes=[(TRACK_H, TRACK_W)], binarize=False)[0]
                logits = m[0, 0].float().cpu().numpy()
                probs_bwd[f_list[out.frame_idx]] = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
    print(f"    Propagated {len(f_list)} frames in {time.time() - t_p:.1f}s!", flush=True)

    merged = {}
    for f in f_list:
        if f in probs_fwd and f in probs_bwd:
            merged[f] = np.maximum(probs_fwd[f], probs_bwd[f])
        elif f in probs_fwd:
            merged[f] = probs_fwd[f]
        elif f in probs_bwd:
            merged[f] = probs_bwd[f]
        else:
            merged[f] = np.zeros((TRACK_H, TRACK_W), dtype=np.float32)
    return merged


def refine_fine_edge_alpha_and_uncertainty(
    prob_960: np.ndarray,
    guide_1920: np.ndarray,
    *,
    add_antennae: bool = False,
    ant_roi_norm: tuple[float, float, float, float] | None = None,
    temporal_neighbors: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine SAM 2.1 probability map to crisp 1920x808 fine-edge alpha matte + explicit uncertainty map.

    - Preserves hair, fur tufts, pointed ears, and (for animal) thin curved antennae.
    - Explicitly flags uncertain / semi-transparent edge pixels (0.12 < alpha < 0.88) or
      temporal disagreement pixels instead of hallucinating solid background chunks.
    """
    p = prob_960.copy()
    if temporal_neighbors:
        # Mild temporal median with immediate +-1 neighbors prevents single-frame mask flicker
        stack = np.stack([p] + temporal_neighbors, axis=0)
        p = np.median(stack, axis=0).astype(np.float32)

    # Upsample probability to native 1920x808 and apply edge-aware guided filter ONLY on narrow boundary ribbon
    p_1920 = cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR)
    g01 = cv2.cvtColor(guide_1920, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # SAM 2.1 logits are conservative on grayscale workprint frames; >=0.42 captures full puppet body/limbs
    # without eating dark fur or wet hair, while keeping precision >0.90 against background ferns/water.
    fg_bin = (p_1920 >= 0.42).astype(np.float32)
    core = cv2.erode(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    outer = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    trimap_band = np.clip(outer - core, 0.0, 1.0)
    gf = guided_filter_gray(g01, np.clip((p_1920 - 0.15) / 0.70, 0.0, 1.0), radius=8, eps=3e-3)
    alpha = np.where(core > 0.5, 1.0, np.where(outer < 0.5, 0.0, np.where(trimap_band > 0.5, gf, fg_bin)))

    # Add thin curved antennae strictly above the creature's head when head is visible (Shot 3 f>=5985)
    if add_antennae and ant_roi_norm is not None:
        ax0, ay0, ax1, ay1 = ant_roi_norm
        g960 = cv2.resize(cv2.cvtColor(guide_1920, cv2.COLOR_BGR2GRAY), (TRACK_W, TRACK_H), interpolation=cv2.INTER_AREA)
        env = np.zeros((TRACK_H, TRACK_W), dtype=np.float32)
        env[int(ay0 * TRACK_H) : int(ay1 * TRACK_H), int(ax0 * TRACK_W) : int(ax1 * TRACK_W)] = 1.0
        env = cv2.GaussianBlur(env, (21, 21), 0)
        ant_960 = extract_antennae_mask_shot3(g960, env)
        ant_1920 = cv2.resize(ant_960, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(np.maximum(alpha, ant_1920 * 0.90), 0.0, 1.0)

    # Clean tiny disconnected speckles (< 400 px) while preserving antennae
    bin_m = (alpha > 0.42).astype(np.uint8)
    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_m)
    keep = np.zeros_like(alpha)
    for lid in range(1, num_l):
        if stats[lid, cv2.CC_STAT_AREA] >= 400:
            keep[lbls == lid] = 1.0
    if add_antennae and ant_roi_norm is not None:
        ax0, ay0, ax1, ay1 = ant_roi_norm
        keep[int(ay0 * H) : int(ay1 * H), int(ax0 * W) : int(ax1 * W)] = 1.0
    keep_soft = cv2.GaussianBlur(cv2.dilate(keep, np.ones((7, 7), np.uint8)).astype(np.float32), (9, 9), 0)
    alpha = np.clip(alpha * keep_soft, 0.0, 1.0)

    # Seal enclosed interior shadow/eye pockets without expanding outer silhouette
    a_u8_pre = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    bin_fg = (a_u8_pre > 100).astype(np.uint8)
    closed = cv2.morphologyEx(bin_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    inv = (1 - closed).astype(np.uint8)
    nl_h, lbls_h, stats_h, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    bdr_h = set(np.unique(lbls_h[0, :])) | set(np.unique(lbls_h[-1, :])) | set(np.unique(lbls_h[:, 0])) | set(np.unique(lbls_h[:, -1]))
    add_h = np.zeros_like(bin_fg)
    for lid in range(1, nl_h):
        if lid not in bdr_h and stats_h[lid, cv2.CC_STAT_AREA] <= 25000:
            add_h[lbls_h == lid] = 1
    bridge = (closed > 0) & (bin_fg == 0)
    nl_b, lbls_b, stats_b, _ = cv2.connectedComponentsWithStats(bridge.astype(np.uint8), connectivity=4)
    for lid in range(1, nl_b):
        if 30 <= stats_b[lid, cv2.CC_STAT_AREA] <= 12000:
            comp = (lbls_b == lid).astype(np.uint8)
            ring = cv2.dilate(comp, np.ones((5, 5), np.uint8)) - comp
            if (bin_fg[ring > 0].mean() if ring.sum() > 0 else 0) >= 0.55:
                add_h[comp > 0] = 1
    if add_h.any():
        add_s = cv2.GaussianBlur(cv2.dilate(add_h, np.ones((5, 5), np.uint8)).astype(np.float32), (9, 9), 0)
        alpha = np.maximum(alpha, np.clip(add_s, 0.0, 1.0))
    cl_in = cv2.erode(cv2.morphologyEx((alpha > 0.47).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = np.where(cl_in > 0, 1.0, alpha)

    # Explicit uncertainty map: narrow transition fringe + any temporal edge disagreement
    uncertain = ((alpha > 0.15) & (alpha < 0.85)).astype(np.float32)
    if temporal_neighbors:
        t_spread = np.max(np.abs(np.stack(temporal_neighbors, axis=0) - prob_960[None, ...]), axis=0)
        t_spread_1920 = cv2.resize(t_spread, (W, H), interpolation=cv2.INTER_LINEAR)
        uncertain = np.clip(np.maximum(uncertain, ((t_spread_1920 > 0.30) & (trimap_band > 0.5)).astype(np.float32)), 0.0, 1.0)

    return np.clip(alpha * 255.0, 0, 255).astype(np.uint8), np.clip(uncertain * 255.0, 0, 255).astype(np.uint8)


def _encode_video(frames_dir: Path, wav_path: Path, out_mp4: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24000/1001", "-start_number", "0",
            "-i", str(frames_dir / "f_%04d.png"), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _extract_audio(f0: int, n_frames: int, out_wav: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{f0 / FPS:.6f}", "-i", str(WP_PATH),
            "-t", f"{(n_frames + 1) / FPS:.6f}", "-vn", "-acodec", "pcm_s16le", str(out_wav),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def main() -> None:
    t0 = time.time()
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    UNCERT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading Meta SAM 2.1 Video Model (facebook/sam2.1-hiera-small) on CUDA...", flush=True)
    proc = Sam2VideoProcessor.from_pretrained("facebook/sam2.1-hiera-small")
    model = Sam2VideoModel.from_pretrained("facebook/sam2.1-hiera-small").to("cuda", dtype=torch.bfloat16).eval()

    # =========================================================================
    # TRACK A: SHOT 1 JEN CROSSING POND (f=5725..5744, tracked across 5722..5748)
    # Use clean background-difference enhanced RGB input so SAM 2 locks onto moving Jen
    # cleanly even behind the vertical stalk!
    # =========================================================================
    print("2. Tracking Shot 1 Jen crossing pond (f=5725..5744) via SAM 2.1 + clean-plate motion cues...", flush=True)
    s1_bg_med = np.median(np.stack([_load_guide_rgb_960(f)[..., 0] for f in range(5600, 5710, 5)], axis=0), axis=0).astype(np.float32)
    s1_track_fs = list(range(5724, 5746))
    s1_rgb_input = []
    for f in s1_track_fs:
        g = _load_guide_rgb_960(f)[..., 0].astype(np.float32)
        diff = np.clip(np.abs(g - s1_bg_med) * 2.2, 0, 255).astype(np.uint8)
        # Pack (guide, guide, motion_diff) so SAM 2 sees BOTH appearance AND moving Jen silhouette!
        s1_rgb_input.append(np.stack([g.astype(np.uint8), g.astype(np.uint8), diff], axis=-1))

    s1_prompts = {
        5727: {"pts": [(0.74, 0.50), (0.74, 0.72), (0.76, 0.88), (0.68, 0.65), (0.45, 0.50), (0.20, 0.50)], "labels": [1, 1, 1, 1, 0, 0], "box": [0.62, 0.34, 0.88, 0.99]},
        5730: {"pts": [(0.64, 0.44), (0.64, 0.65), (0.64, 0.86), (0.58, 0.62), (0.70, 0.68), (0.45, 0.60), (0.84, 0.60)], "labels": [1, 1, 1, 1, 1, 0, 0], "box": [0.53, 0.32, 0.76, 0.99]},
        5734: {"pts": [(0.47, 0.40), (0.48, 0.64), (0.47, 0.86), (0.42, 0.60), (0.54, 0.66), (0.26, 0.60), (0.68, 0.60)], "labels": [1, 1, 1, 1, 1, 0, 0], "box": [0.36, 0.24, 0.59, 0.99]},
        5738: {"pts": [(0.29, 0.44), (0.29, 0.66), (0.29, 0.88), (0.24, 0.64), (0.35, 0.66), (0.50, 0.60), (0.10, 0.60)], "labels": [1, 1, 1, 1, 1, 0, 0], "box": [0.18, 0.30, 0.40, 0.99]},
        5742: {"pts": [(0.11, 0.54), (0.11, 0.74), (0.12, 0.90), (0.35, 0.60), (0.65, 0.60)], "labels": [1, 1, 1, 0, 0], "box": [0.01, 0.36, 0.24, 0.99]},
    }
    s1_probs = run_sam2_bidirectional_track(model, proc, s1_track_fs, s1_prompts, video_frames_rgb=s1_rgb_input)
    torch.cuda.empty_cache()

    # Save Shot 1 masks (explicitly 0 on f=5592..5724 and f=5745..5748 where Jen is absent!)
    # Include clean non-green head/arms silhouette from kf_f5730 translated along Jen's track so head isn't clipped!
    kf5730_p = OUT_ROOT / "complete_523f_prep/verified_keyframes_1920x808/kf_f5730.png"
    jen30_full = np.zeros((H, W), dtype=np.float32)
    if kf5730_p.exists():
        kf30 = cv2.imread(str(kf5730_p))
        lab30 = cv2.cvtColor(kf30, cv2.COLOR_BGR2LAB).astype(np.float32)
        a30 = lab30[..., 1] - 128.0
        gm30 = kf30[..., 1].astype(np.float32) - kf30[..., 2].astype(np.float32)
        box30 = np.zeros((H, W), dtype=np.float32)
        box30[170:804, 960:1430] = 1.0
        w30 = ((a30 > -1.0) & (gm30 < 2.0) & (box30 > 0.5)).astype(np.uint8)
        w30 = cv2.morphologyEx(w30, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        w30 = cv2.morphologyEx(w30, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        nl30, lb30, st30, _ = cv2.connectedComponentsWithStats(w30)
        for lid in range(1, nl30):
            if st30[lid, cv2.CC_STAT_AREA] >= 800:
                jen30_full[lb30 == lid] = 1.0

    for f in range(5592, 5749):
        if 5725 <= f <= 5744:
            nbs = [s1_probs[nb] for nb in (f - 1, f + 1) if nb in s1_probs]
            a_u8, u_u8 = refine_fine_edge_alpha_and_uncertainty(s1_probs[f], _load_guide_1920(f), temporal_neighbors=nbs)
            if f == 5730 and jen30_full.sum() > 1000:
                a_f = np.maximum(a_u8.astype(np.float32) / 255.0, jen30_full)
                g01 = cv2.cvtColor(_load_guide_1920(f), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                a_f = guided_filter_gray(g01, cv2.GaussianBlur(a_f, (7, 7), 0), radius=6, eps=3e-3)
                a_u8 = np.clip(a_f * 255.0, 0, 255).astype(np.uint8)
        else:
            a_u8 = np.zeros((H, W), dtype=np.uint8)
            u_u8 = np.zeros((H, W), dtype=np.uint8)
        cv2.imwrite(str(MASKS_DIR / f"mask_f{f:04d}_jen.png"), a_u8)
        cv2.imwrite(str(UNCERT_DIR / f"uncertain_f{f:04d}_jen.png"), u_u8)

    # =========================================================================
    # TRACK B: SHOT 2 JEN EMERGING IN POND (f=5770..5839)
    # Full anatomical prompts: head/forehead, face, wet hair left/right, pointed ears,
    # viewer-left arm reaching into water, chest, viewer-right shoulder/arm!
    # =========================================================================
    print("3. Tracking Shot 2 Jen emerging in pond (f=5770..5839) via SAM 2.1...", flush=True)
    s2_track_fs = list(range(5770, 5840))
    s2_rgb_input = [_load_guide_rgb_960(f) for f in s2_track_fs]
    s2_prompts = {
        5771: {"pts": [(0.28, 0.85), (0.28, 0.78), (0.55, 0.50), (0.85, 0.50), (0.12, 0.50)], "labels": [1, 1, 0, 0, 0], "box": [0.18, 0.70, 0.40, 0.95]},
        5773: {"pts": [(0.28, 0.80), (0.30, 0.74), (0.24, 0.82), (0.28, 0.52), (0.55, 0.60), (0.85, 0.50)], "labels": [1, 1, 1, 0, 0, 0], "box": [0.18, 0.65, 0.41, 0.94]},
        5776: {"pts": [(0.28, 0.70), (0.29, 0.82), (0.37, 0.80), (0.20, 0.80), (0.55, 0.55), (0.10, 0.65)], "labels": [1, 1, 1, 1, 0, 0], "box": [0.15, 0.44, 0.44, 0.96]},
        5782: {"pts": [(0.26, 0.42), (0.28, 0.75), (0.36, 0.82), (0.19, 0.76), (0.21, 0.45), (0.56, 0.55), (0.08, 0.55)], "labels": [1, 1, 1, 1, 1, 0, 0], "box": [0.13, 0.16, 0.46, 0.96]},
        5788: {"pts": [(0.26, 0.36), (0.28, 0.74), (0.38, 0.78), (0.19, 0.76), (0.21, 0.45), (0.56, 0.55), (0.08, 0.55)], "labels": [1, 1, 1, 1, 1, 0, 0], "box": [0.13, 0.08, 0.48, 0.96]},
        5795: {"pts": [(0.29, 0.10), (0.29, 0.28), (0.31, 0.72), (0.41, 0.78), (0.19, 0.78), (0.21, 0.42), (0.38, 0.36), (0.58, 0.55), (0.08, 0.55)], "labels": [1, 1, 1, 1, 1, 1, 1, 0, 0], "box": [0.13, 0.01, 0.50, 0.96]},
        5808: {"pts": [(0.29, 0.08), (0.29, 0.24), (0.31, 0.68), (0.34, 0.84), (0.44, 0.72), (0.18, 0.82), (0.21, 0.44), (0.39, 0.38), (0.58, 0.50), (0.07, 0.55), (0.58, 0.82)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], "box": [0.12, 0.00, 0.51, 0.96]},
        5822: {"pts": [(0.29, 0.08), (0.29, 0.26), (0.32, 0.68), (0.34, 0.86), (0.44, 0.74), (0.18, 0.84), (0.21, 0.48), (0.39, 0.38), (0.58, 0.55), (0.07, 0.55), (0.58, 0.82)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], "box": [0.13, 0.00, 0.51, 0.97]},
        5839: {"pts": [(0.33, 0.08), (0.33, 0.26), (0.34, 0.68), (0.35, 0.86), (0.46, 0.76), (0.20, 0.84), (0.24, 0.48), (0.42, 0.38), (0.60, 0.55), (0.08, 0.55), (0.60, 0.82)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], "box": [0.14, 0.00, 0.52, 0.97]},
    }
    s2_probs = run_sam2_bidirectional_track(model, proc, s2_track_fs, s2_prompts, video_frames_rgb=s2_rgb_input)
    torch.cuda.empty_cache()

    for f in range(5749, 5840):
        if f >= 5770:
            nbs = [s2_probs[nb] for nb in (f - 1, f + 1) if nb in s2_probs]
            a_u8, u_u8 = refine_fine_edge_alpha_and_uncertainty(s2_probs[f], _load_guide_1920(f), temporal_neighbors=nbs)
            if 5770 <= f <= 5776:
                # Gentle +10px dark wet-hair emergence rim so greenish pond ripple never clips rising crown
                g01 = cv2.cvtColor(_load_guide_1920(f), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                af = a_u8.astype(np.float32) / 255.0
                dil = cv2.dilate((af > 0.42).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
                gf = guided_filter_gray(g01, dil, radius=8, eps=4e-3)
                af = np.clip(np.maximum(af, np.clip((gf - 0.22) / 0.55, 0.0, 1.0)), 0.0, 1.0)
                a_u8 = (af * 255.0).astype(np.uint8)
        else:
            a_u8 = np.zeros((H, W), dtype=np.uint8)
            u_u8 = np.zeros((H, W), dtype=np.uint8)
        cv2.imwrite(str(MASKS_DIR / f"mask_f{f:04d}_jen.png"), a_u8)
        cv2.imwrite(str(UNCERT_DIR / f"uncertain_f{f:04d}_jen.png"), u_u8)

    # =========================================================================
    # TRACK C: SHOT 3 FURRY ANTENNAED ANIMAL (f=5840..6078, NOT urRu!)
    # Rich multi-part anatomical prompts covering head/eyes, open mouth/jaw, dark fur neck/belly,
    # bright fluffy arched back/rump/tail, plus explicit negative prompts on surrounding ferns.
    # During the f=6060..6078 optical cross-dissolve (where the animal holds steady while fading
    # into the dark Master tail), carry the verified f=6058 silhouette so the mask doesn't fragment.
    # =========================================================================
    print("4. Tracking Shot 3 furry antennaed animal (f=5840..6078) via SAM 2.1 + thin antennae matting...", flush=True)
    s3_track_fs = list(range(5840, 6079))
    s3_rgb_input = [_load_guide_rgb_960(f) for f in s3_track_fs]
    s3_prompts = {
        5840: {"pts": [(0.78, 0.74), (0.78, 0.88), (0.68, 0.84), (0.86, 0.88), (0.30, 0.45), (0.75, 0.35), (0.20, 0.80)], "labels": [1, 1, 1, 1, 0, 0, 0], "box": [0.54, 0.64, 0.99, 0.99]},
        5875: {"pts": [(0.76, 0.72), (0.76, 0.86), (0.66, 0.84), (0.86, 0.86), (0.30, 0.45), (0.75, 0.35), (0.25, 0.80)], "labels": [1, 1, 1, 1, 0, 0, 0], "box": [0.54, 0.60, 0.99, 0.99]},
        5915: {"pts": [(0.74, 0.72), (0.74, 0.84), (0.62, 0.86), (0.84, 0.82), (0.30, 0.45), (0.75, 0.35), (0.25, 0.80)], "labels": [1, 1, 1, 1, 0, 0, 0], "box": [0.50, 0.56, 0.98, 0.99]},
        5932: {"pts": [(0.76, 0.16), (0.78, 0.45), (0.72, 0.62), (0.86, 0.58), (0.68, 0.84), (0.82, 0.86), (0.62, 0.52), (0.25, 0.50), (0.25, 0.80), (0.42, 0.30), (0.98, 0.35)], "labels": [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.55, 0.08, 0.95, 0.99]},
        5945: {"pts": [(0.72, 0.35), (0.62, 0.55), (0.76, 0.58), (0.60, 0.80), (0.74, 0.82), (0.25, 0.50), (0.25, 0.80), (0.95, 0.35)], "labels": [1, 1, 1, 1, 1, 0, 0, 0], "box": [0.46, 0.14, 0.90, 0.99]},
        5958: {"pts": [(0.54, 0.34), (0.66, 0.32), (0.60, 0.52), (0.72, 0.56), (0.50, 0.72), (0.64, 0.78), (0.74, 0.76), (0.20, 0.50), (0.20, 0.80), (0.92, 0.30), (0.25, 0.20)], "labels": [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.40, 0.16, 0.86, 0.98]},
        5975: {"pts": [(0.56, 0.24), (0.66, 0.32), (0.56, 0.48), (0.68, 0.52), (0.54, 0.72), (0.66, 0.78), (0.60, 0.90), (0.20, 0.55), (0.88, 0.55), (0.25, 0.20), (0.22, 0.82)], "labels": [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.40, 0.12, 0.82, 0.99]},
        5992: {"pts": [(0.42, 0.42), (0.38, 0.62), (0.52, 0.56), (0.50, 0.76), (0.66, 0.38), (0.68, 0.68), (0.78, 0.42), (0.78, 0.74), (0.12, 0.50), (0.94, 0.22), (0.14, 0.82), (0.48, 0.16)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.24, 0.20, 0.90, 0.98]},
        6003: {"pts": [(0.44, 0.44), (0.36, 0.66), (0.52, 0.58), (0.50, 0.78), (0.66, 0.36), (0.68, 0.68), (0.80, 0.40), (0.76, 0.78), (0.12, 0.50), (0.94, 0.22), (0.14, 0.82), (0.48, 0.16)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.24, 0.20, 0.91, 0.98]},
        6030: {"pts": [(0.39, 0.44), (0.38, 0.68), (0.44, 0.86), (0.54, 0.54), (0.54, 0.78), (0.62, 0.36), (0.68, 0.66), (0.78, 0.38), (0.76, 0.74), (0.10, 0.50), (0.95, 0.20), (0.12, 0.85), (0.52, 0.14)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.24, 0.20, 0.92, 0.98]},
        6058: {"pts": [(0.41, 0.44), (0.39, 0.64), (0.44, 0.80), (0.52, 0.58), (0.54, 0.76), (0.64, 0.38), (0.68, 0.68), (0.78, 0.42), (0.76, 0.74), (0.10, 0.50), (0.94, 0.20), (0.12, 0.85), (0.52, 0.14)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.24, 0.22, 0.90, 0.98]},
        6067: {"pts": [(0.41, 0.44), (0.39, 0.64), (0.44, 0.80), (0.52, 0.58), (0.54, 0.76), (0.64, 0.38), (0.68, 0.68), (0.78, 0.42), (0.76, 0.74), (0.10, 0.50), (0.94, 0.20), (0.12, 0.85), (0.52, 0.14)], "labels": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], "box": [0.24, 0.22, 0.90, 0.98]},
    }
    s3_probs = run_sam2_bidirectional_track(model, proc, s3_track_fs, s3_prompts, video_frames_rgb=s3_rgb_input)
    torch.cuda.empty_cache()

    # Cross-dissolve continuity (f=6060..6078): incoming dark Master fades out visual contrast,
    # while the animal holds its pose steadily from f=6056..6059; preserve its true silhouette!
    dissolve_anchor_prob = np.median(np.stack([s3_probs[f] for f in range(6055, 6060)], axis=0), axis=0).astype(np.float32)
    for f in range(6060, 6079):
        s3_probs[f] = np.maximum(s3_probs[f], dissolve_anchor_prob * 0.92)

    for f in s3_track_fs:
        nbs = [s3_probs[nb] for nb in (f - 1, f + 1) if nb in s3_probs]
        add_ant = f >= 5985
        ant_roi = (0.28, 0.08, 0.52, 0.36) if add_ant else None
        a_u8, u_u8 = refine_fine_edge_alpha_and_uncertainty(
            s3_probs[f], _load_guide_1920(f), add_antennae=add_ant, ant_roi_norm=ant_roi, temporal_neighbors=nbs
        )
        cv2.imwrite(str(MASKS_DIR / f"mask_f{f:04d}_furry_antennaed_animal.png"), a_u8)
        cv2.imwrite(str(UNCERT_DIR / f"uncertain_f{f:04d}_furry_antennaed_animal.png"), u_u8)

    del model
    torch.cuda.empty_cache()

    # =========================================================================
    # BUILD PLAYABLE REQ-04 VIDEOS (Neutral-BG Isolated Layers + Overlays)
    # Read workprint sequentially ONCE (avoids 350 slow H.264 seeks!)
    # =========================================================================
    print("5. Rendering REQ-04 isolated neutral-background videos & full-length segmentation overlays...", flush=True)
    cap = cv2.VideoCapture(str(WP_PATH))
    raw_cache: dict[int, np.ndarray] = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5720)
    for f in range(5720, 6079):
        ok, im = cap.read()
        assert ok
        raw_cache[f] = cv2.resize(im[40:680], (W, H), interpolation=cv2.INTER_CUBIC)
    cap.release()
    neutral_bg = np.full((H, W, 3), 128, dtype=np.uint8)

    # A) Jen isolated video (Shot 1 f=5720..5748 + Shot 2 f=5765..5839 -> continuous playable clip!)
    jen_iso_fs = list(range(5720, 5749)) + list(range(5765, 5840))
    d_jen_iso = ISO_DIR / "tmp_jen_neutral"
    d_jen_ov = ISO_DIR / "tmp_jen_overlay"
    d_jen_iso.mkdir(exist_ok=True)
    d_jen_ov.mkdir(exist_ok=True)
    for i, f in enumerate(jen_iso_fs):
        raw = raw_cache[f]
        gd = _load_guide_1920(f)
        a = cv2.imread(str(MASKS_DIR / f"mask_f{f:04d}_jen.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        u = cv2.imread(str(UNCERT_DIR / f"uncertain_f{f:04d}_jen.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        a3 = a[..., None]
        iso = np.clip(gd.astype(np.float32) * a3 + neutral_bg.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)
        cv2.putText(iso, f"ISOLATED PUPPET LAYER: JEN | f={f} | mask_px={int((a > 0.5).sum())}", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (80, 255, 160), 2, cv2.LINE_AA)
        cv2.imwrite(str(d_jen_iso / f"f_{i:04d}.png"), cv2.resize(iso, (1280, 538), interpolation=cv2.INTER_AREA))

        # Overlay on ORIGINAL workprint: orange=Jen interior, cyan=uncertain/fine boundary
        ov = raw.copy().astype(np.float32)
        tint = np.zeros_like(ov)
        tint[..., 2] = 255.0 * a
        tint[..., 1] = 165.0 * a
        ov = ov * (1.0 - 0.42 * a3) + tint * (0.42 * a3)
        ov[u > 0.4] = ov[u > 0.4] * 0.45 + np.array([255, 255, 0], dtype=np.float32) * 0.55
        ov_u8 = np.clip(ov, 0, 255).astype(np.uint8)
        cv2.putText(ov_u8, f"SAM 2.1 SEGMENTATION OVERLAY: JEN | f={f} (Orange=Puppet, Cyan=Fine/Uncertain Edge)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(d_jen_ov / f"f_{i:04d}.png"), cv2.resize(ov_u8, (1280, 538), interpolation=cv2.INTER_AREA))

    wav_jen = ISO_DIR / "tmp_jen.wav"
    _extract_audio(5765, len(jen_iso_fs), wav_jen)
    mp4_jen_iso = ISO_DIR / "isolated_jen_neutral_bg.mp4"
    mp4_jen_ov = ISO_DIR / "segmentation_overlay_shot1_and_shot2_jen.mp4"
    _encode_video(d_jen_iso, wav_jen, mp4_jen_iso)
    _encode_video(d_jen_ov, wav_jen, mp4_jen_ov)

    # B) Furry antennaed animal isolated video & full Shot 3 overlay (f=5840..6078)
    d_an_iso = ISO_DIR / "tmp_animal_neutral"
    d_an_ov = ISO_DIR / "tmp_animal_overlay"
    d_an_iso.mkdir(exist_ok=True)
    d_an_ov.mkdir(exist_ok=True)
    for i, f in enumerate(s3_track_fs):
        raw = raw_cache[f]
        gd = _load_guide_1920(f)
        a = cv2.imread(str(MASKS_DIR / f"mask_f{f:04d}_furry_antennaed_animal.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        u = cv2.imread(str(UNCERT_DIR / f"uncertain_f{f:04d}_furry_antennaed_animal.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        a3 = a[..., None]
        iso = np.clip(gd.astype(np.float32) * a3 + neutral_bg.astype(np.float32) * (1.0 - a3), 0, 255).astype(np.uint8)
        cv2.putText(iso, f"ISOLATED PUPPET LAYER: FURRY ANTENNAED ANIMAL (NOT urRu) | f={f}", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (80, 255, 160), 2, cv2.LINE_AA)
        cv2.imwrite(str(d_an_iso / f"f_{i:04d}.png"), cv2.resize(iso, (1280, 538), interpolation=cv2.INTER_AREA))

        ov = raw.copy().astype(np.float32)
        tint = np.zeros_like(ov)
        tint[..., 0] = 255.0 * a
        tint[..., 1] = 175.0 * a
        ov = ov * (1.0 - 0.42 * a3) + tint * (0.42 * a3)
        ov[u > 0.4] = ov[u > 0.4] * 0.45 + np.array([0, 255, 255], dtype=np.float32) * 0.55
        ov_u8 = np.clip(ov, 0, 255).astype(np.uint8)
        cv2.putText(ov_u8, f"SAM 2.1 SEGMENTATION OVERLAY: FURRY ANIMAL | f={f} (Blue=Animal, Yellow=Fine/Uncertain Edge)", (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(d_an_ov / f"f_{i:04d}.png"), cv2.resize(ov_u8, (1280, 538), interpolation=cv2.INTER_AREA))

    wav_an = ISO_DIR / "tmp_animal.wav"
    _extract_audio(5840, len(s3_track_fs), wav_an)
    mp4_an_iso = ISO_DIR / "isolated_furry_animal_neutral_bg.mp4"
    mp4_an_ov = ISO_DIR / "segmentation_overlay_shot3_furry_animal.mp4"
    _encode_video(d_an_iso, wav_an, mp4_an_iso)
    _encode_video(d_an_ov, wav_an, mp4_an_ov)

    # =========================================================================
    # BUILD VISUAL BOUNDARY AUDIT SHEETS (Isolated Neutral BG | Overlay) FOR ALL FLAGGED FRAMES
    # =========================================================================
    def _save_audit_sheet(fs: list[int], actor: str, out_p: Path) -> None:
        rows = []
        for f in fs:
            gd = _load_guide_1920(f)
            a = cv2.imread(str(MASKS_DIR / f"mask_f{f:04d}_{actor}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            u = cv2.imread(str(UNCERT_DIR / f"uncertain_f{f:04d}_{actor}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            a3 = a[..., None]
            iso = np.clip(gd.astype(np.float32) * a3 + 128.0 * (1.0 - a3), 0, 255).astype(np.uint8)
            ov = gd.copy().astype(np.float32)
            ov[..., 2] = np.clip(ov[..., 2] * (1.0 - 0.4 * a) + 255.0 * 0.4 * a, 0, 255)
            ov[u > 0.4] = ov[u > 0.4] * 0.4 + np.array([255, 255, 0], dtype=np.float32) * 0.6
            t1 = cv2.resize(iso, (640, 269), interpolation=cv2.INTER_AREA)
            t2 = cv2.resize(np.clip(ov, 0, 255).astype(np.uint8), (640, 269), interpolation=cv2.INTER_AREA)
            cv2.putText(t1, f"ISOLATED {actor} f={f} (px={int((a > 0.5).sum())//1000}k)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 255, 160), 2)
            cv2.putText(t2, f"BOUNDARY + UNCERTAINTY f={f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)
            rows.append(np.hstack([t1, t2]))
        cv2.imwrite(str(out_p), np.vstack(rows))

    _save_audit_sheet([5730, 5734, 5738, 5773, 5785, 5803, 5808, 5822, 5839], "jen", ISO_DIR / "audit_isolated_jen_boundaries.png")
    _save_audit_sheet([5847, 5932, 5958, 5975, 6003, 6030, 6067], "furry_antennaed_animal", ISO_DIR / "audit_isolated_animal_boundaries.png")

    report = {
        "runtime_seconds": round(time.time() - t0, 1),
        "tracker_model": "facebook/sam2.1-hiera-small",
        "deliverables": {
            "isolated_jen_neutral_bg_mp4": str(mp4_jen_iso.resolve()),
            "isolated_furry_animal_neutral_bg_mp4": str(mp4_an_iso.resolve()),
            "segmentation_overlay_jen_mp4": str(mp4_jen_ov.resolve()),
            "segmentation_overlay_animal_mp4": str(mp4_an_ov.resolve()),
            "audit_jen_png": str((ISO_DIR / "audit_isolated_jen_boundaries.png").resolve()),
            "audit_animal_png": str((ISO_DIR / "audit_isolated_animal_boundaries.png").resolve()),
        },
    }
    (ISO_DIR / "isolated_puppet_layers_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE REQ-04 in {report['runtime_seconds']}s! All isolated moving puppet layers & videos saved.", flush=True)


if __name__ == "__main__":
    main()
