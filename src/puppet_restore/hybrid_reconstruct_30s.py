"""Hybrid 30-second footage reconstruction and CPU motion-guided temporal propagation engine.

Implements the production hybrid pipeline:
  Master asset library + exact master matches
  -> Deterministic packed reference sheets
  -> Sparse anchor-conditioned cloud keyframes (e.g., Nano Banana)
  -> Local CPU bidirectional DIS optical-flow motion-guided temporal propagation
  -> Authoritative untouched original workprint audio
  -> Playable 1920x808 24fps final assembly & side-by-side comparisons

Runs strictly on CPU (no local GPU inference) and preserves all source media and prior experiments.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.reference_sheet_packer import sha256_file


def crop_active_widescreen_region(frame_bgr: np.ndarray, *, dark_threshold: float = 10.0) -> np.ndarray:
    """Crop top/bottom black letterbox bars from a 16:9 workprint frame (matching Smoke 07/08 active 2.38:1 region)."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    row_means = gray.mean(axis=1)
    active = np.where(row_means > dark_threshold)[0]
    if len(active) < int(h * 0.5):
        # Fallback to exact 2.38:1 center strip inside 16:9 (matching Smoke 07/08 dark fade frames)
        target_h = round(w * 808 / 1920)
        y0 = max(0, (h - target_h) // 2)
        return frame_bgr[y0 : y0 + target_h, :]
    y0 = int(active[0])
    y1 = int(active[-1]) + 1
    # Keep consistent ~2.38:1 bounds if bars are slightly noisy
    return frame_bgr[y0:y1, :]


def build_default_30s_shot_plan(
    *,
    reused_keyframes: dict[int, dict[str, Any]],
    master_shot01_start_frame: int = 17641,
) -> dict[str, Any]:
    """Build the authoritative 30-second (720 frames @ 24fps, 1920x808) hybrid shot & keyframe manifest."""
    reused_str_keys = {str(k): v for k, v in sorted(reused_keyframes.items())}
    return {
        "schema_version": "1.0",
        "sequence_label": "Emperor's Funeral Sequence (Director's Cut 00:11:53 - 00:12:23)",
        "total_frames": 720,
        "fps": 24,
        "duration_seconds": 30.0,
        "resolution": [1920, 808],
        "reused_keyframes": reused_str_keys,
        "shots": [
            {
                "shot_id": "shot_01_deathbed_lineup",
                "start_frame": 0,
                "end_frame": 179,
                "method": "exact_master_reuse",
                "master_start_frame": master_shot01_start_frame,
                "fade_out_start_frame": 136,
                "fade_out_end_frame": 179,
                "authoritative_anchor_frame": None,
                "keyframe_indices": [],
                "characters": ["skeksis_lineup_deathbed"],
                "description": "Exact 1080p master footage reuse of the eight Skeksis behind the Emperor's deathbed, with exact workprint fade-out curve applied over f=136..179.",
            },
            {
                "shot_id": "shot_02_editorial_black",
                "start_frame": 180,
                "end_frame": 259,
                "method": "editorial_black_preserved",
                "authoritative_anchor_frame": None,
                "keyframe_indices": [],
                "characters": [],
                "description": "Intentional 80-frame (3.333s) pure-black editorial silence/transition preserved verbatim.",
            },
            {
                "shot_id": "shot_03_funeral_procession",
                "start_frame": 260,
                "end_frame": 505,
                "method": "cloud_keyframe_motion_propagated",
                "fade_in_start_frame": 260,
                "fade_in_end_frame": 300,
                "static_background_lock": False,
                "authoritative_anchor_frame": 360,
                "keyframe_indices": [296, 336, 360, 384, 420, 456, 480, 505],
                "reused_keyframe_indices": [336, 360, 384],
                "characters": [
                    "skeksis_ritual_master_skekzok",
                    "skeksis_gourmand_skekayuk",
                    "unresolved_funeral_rear_pallbearer_01",
                ],
                "description": "Exclusive Director's Cut tracking shot of the funeral procession. Reuses approved Cloud Exp 01 (f=360 anchor) and Cloud Exp 02 (f=336, f=384) plus 5 anchor-conditioned keyframes covering fade-in and Gourmand's entry on the right.",
            },
            {
                "shot_id": "shot_04_chamber_wide",
                "start_frame": 506,
                "end_frame": 719,
                "method": "cloud_keyframe_motion_propagated",
                "static_background_lock": True,
                "authoritative_anchor_frame": 612,
                "keyframe_indices": [506, 560, 612, 666, 719],
                "reused_keyframe_indices": [],
                "characters": [
                    "skeksis_funeral_pallbearers_wide",
                    "skeksis_ornamentalist_skekekt",
                ],
                "description": "Exclusive Director's Cut locked-off high-angle wide shot of the circular Crystal Chamber. Anchored at f=612 with 4 anchor-conditioned keyframes, static-architecture lock, and bidirectional foreground/flame motion propagation.",
            },
        ],
    }


def validate_30s_shot_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Deterministically validate shot coverage, resolution/FPS spec, anchors, and reused Cloud Exp 01/02 SHA-256s."""
    errors: list[str] = []
    if plan.get("total_frames") != 720:
        errors.append(f"Expected 720 total_frames, got {plan.get('total_frames')}")
    if plan.get("fps") != 24:
        errors.append(f"Expected 24 fps, got {plan.get('fps')}")
    if plan.get("resolution") != [1920, 808]:
        errors.append(f"Expected [1920, 808] resolution, got {plan.get('resolution')}")

    shots = plan.get("shots", [])
    expected_next = 0
    for shot in shots:
        s0, s1 = int(shot["start_frame"]), int(shot["end_frame"])
        if s0 != expected_next:
            errors.append(f"Shot '{shot['shot_id']}' start_frame {s0} != expected {expected_next}")
        if s1 < s0:
            errors.append(f"Shot '{shot['shot_id']}' end_frame {s1} < start_frame {s0}")
        expected_next = s1 + 1
        if shot["method"] == "cloud_keyframe_motion_propagated":
            anchor = shot.get("authoritative_anchor_frame")
            kfs = shot.get("keyframe_indices", [])
            if anchor is None or anchor not in kfs:
                errors.append(f"Shot '{shot['shot_id']}' authoritative_anchor_frame {anchor} not in keyframe_indices")
            if kfs != sorted(set(kfs)):
                errors.append(f"Shot '{shot['shot_id']}' keyframe_indices must be strictly increasing")
    if expected_next != 720:
        errors.append(f"Shots end at frame {expected_next - 1}, expected 719")

    # Verify reused Cloud Exp 01 & 02 keyframe files and SHA-256s
    reused = plan.get("reused_keyframes", {})
    for k_str, entry in reused.items():
        p = Path(entry["path"])
        if not p.exists():
            raise FileNotFoundError(f"Reused keyframe f={k_str} missing: {p}")
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            raise ValueError(f"Reused keyframe f={k_str} SHA-256 hash mismatch: expected {entry['sha256']}, got {actual}")

    if errors:
        raise ValueError("Invalid 30s shot plan: " + "; ".join(errors))
    return {"valid": True, "shot_count": len(shots), "reused_verified": len(reused)}


def compute_workprint_fade_envelope(
    frames_bgr: list[np.ndarray],
    *,
    reference_index: int,
    black_floor: float = 1.0,
) -> list[float]:
    """Compute exact normalized per-frame fade gain envelope [0..1] from original workprint luminance."""
    if not frames_bgr:
        return []
    ref_luma = max(float(frames_bgr[reference_index].mean()), 1e-3)
    envelope: list[float] = []
    for f in frames_bgr:
        m = float(f.mean())
        if m <= black_floor:
            envelope.append(0.0)
        else:
            envelope.append(min(1.0, max(0.0, m / ref_luma)))
    return envelope


def apply_fade_envelope(
    frames_bgr: list[np.ndarray],
    envelope: list[float],
    *,
    start_idx: int,
    end_idx: int,
) -> list[np.ndarray]:
    """Apply a measured fade envelope cleanly over [start_idx..end_idx] inclusive."""
    out = [f.copy() for f in frames_bgr]
    for i in range(max(0, start_idx), min(len(out), end_idx + 1)):
        gain = float(np.clip(envelope[i], 0.0, 1.0))
        out[i] = np.clip(out[i].astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return out


def _match_lab_global(src_bgr: np.ndarray, ref_bgr: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """Gently harmonize global CIELAB exposure/color grade of a keyframe to the shot's authoritative anchor."""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = src_lab.copy()
    for ch in range(3):
        s_m, s_s = float(src_lab[:, :, ch].mean()), max(float(src_lab[:, :, ch].std()), 2.0)
        r_m, r_s = float(ref_lab[:, :, ch].mean()), max(float(ref_lab[:, :, ch].std()), 2.0)
        ratio = min(1.20, max(0.82, r_s / s_s))
        matched = (src_lab[:, :, ch] - s_m) * ratio + r_m
        out[:, :, ch] = (1.0 - strength) * src_lab[:, :, ch] + strength * matched
    return cv2.cvtColor(np.clip(out, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _warp_array(arr: np.ndarray, flow: np.ndarray, *, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
    map_y = (grid_y + flow[:, :, 1]).astype(np.float32)
    return np.asarray(cv2.remap(arr, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REPLICATE), dtype=arr.dtype)


def _compose_backward_flow(flow_prev_to_anchor: np.ndarray, flow_cur_to_prev: np.ndarray) -> np.ndarray:
    """Compose backward flow cur->prev with prev->anchor to yield cur->anchor."""
    warped_prev = _warp_array(flow_prev_to_anchor, flow_cur_to_prev, interp=cv2.INTER_LINEAR)
    return np.asarray(flow_cur_to_prev + warped_prev, dtype=np.float32)


def _compute_pair_dis_flow_and_conf(
    src_gray: np.ndarray,
    dst_gray: np.ndarray,
    dis: Any,
    *,
    smooth_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute regularized DIS optical flow (dst -> src backward warp) and forward-backward occlusion confidence [0.05..1.0]."""
    h, w = dst_gray.shape[:2]
    f_d2s = np.asarray(dis.calc(dst_gray, src_gray, np.zeros((h, w, 2), dtype=np.float32)), dtype=np.float32)
    f_s2d = np.asarray(dis.calc(src_gray, dst_gray, np.zeros((h, w, 2), dtype=np.float32)), dtype=np.float32)
    if smooth_sigma > 0.0:
        f_d2s = np.asarray(cv2.GaussianBlur(f_d2s, (0, 0), smooth_sigma), dtype=np.float32)
        f_s2d = np.asarray(cv2.GaussianBlur(f_s2d, (0, 0), smooth_sigma), dtype=np.float32)
    warped_s2d = _warp_array(f_s2d, f_d2s, interp=cv2.INTER_LINEAR)
    fb_err = np.linalg.norm(f_d2s + warped_s2d, axis=2)
    mag = np.linalg.norm(f_d2s, axis=2)
    thresh = 1.5 + 0.05 * mag
    conf = np.exp(-np.maximum(0.0, fb_err - thresh) / 2.5).astype(np.float32)
    return f_d2s, np.clip(conf, 0.05, 1.0)


def _upscale_flow(flow_small: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    sh, sw = flow_small.shape[:2]
    if (sh, sw) == (th, tw):
        return flow_small
    sx = tw / float(sw)
    sy = th / float(sh)
    up = np.asarray(cv2.resize(flow_small, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    up[:, :, 0] = up[:, :, 0] * sx
    up[:, :, 1] = up[:, :, 1] * sy
    return up


def _compute_static_background_mask(workprint_grays: list[np.ndarray], target_hw: tuple[int, int]) -> np.ndarray:
    """Compute soft dynamic-foreground mask [0..1] for locked-off camera shots (0 = static architecture, 1 = moving subjects/flames)."""
    stack = np.stack(workprint_grays, axis=0).astype(np.float32)
    med = np.median(stack, axis=0)
    max_dev = np.percentile(np.abs(stack - med[None, :, :]), 98.0, axis=0)
    # Threshold dynamic regions cleanly (flames, moving pallbearers, bier, crystal reflections)
    dyn = ((max_dev - 7.0) / 14.0).clip(0.0, 1.0).astype(np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dyn = np.asarray(cv2.dilate(dyn, kernel, iterations=2), dtype=np.float32)
    dyn = np.asarray(cv2.GaussianBlur(dyn, (21, 21), 6.0), dtype=np.float32)
    th, tw = target_hw
    if dyn.shape != (th, tw):
        dyn = np.asarray(cv2.resize(dyn, (tw, th), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    return np.asarray(np.clip(dyn, 0.0, 1.0), dtype=np.float32)


def propagate_shot_bidirectional_motion_guided(
    *,
    workprint_frames_bgr: list[np.ndarray],
    keyframes_bgr: dict[int, np.ndarray],
    authoritative_anchor_index: int,
    static_background_lock: bool = False,
    harmonize_keyframe_color: bool = True,
    temporal_stabilize: bool = True,
    flow_max_width: int = 960,
    flame_luma_track_strength: float = 0.25,
) -> list[np.ndarray]:
    """Propagate sparse reconstructed keyframes across a shot using bidirectional workprint-driven DIS optical flow (REQ-04, REQ-05)."""
    n = len(workprint_frames_bgr)
    if n == 0:
        raise ValueError("workprint_frames_bgr must be non-empty")
    if not keyframes_bgr:
        raise ValueError("keyframes_bgr must contain at least one keyframe")
    if authoritative_anchor_index not in keyframes_bgr:
        raise ValueError(f"authoritative_anchor_index {authoritative_anchor_index} missing from keyframes_bgr")

    th, tw = workprint_frames_bgr[0].shape[:2]
    # Resize all keyframes to exact target canvas and optionally harmonize global Lab exposure to shot anchor
    anchor_kf = cv2.resize(keyframes_bgr[authoritative_anchor_index], (tw, th), interpolation=cv2.INTER_LANCZOS4)
    norm_kfs: dict[int, np.ndarray] = {}
    for kidx, kim in sorted(keyframes_bgr.items()):
        resized = kim if kim.shape[:2] == (th, tw) else cv2.resize(kim, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        if harmonize_keyframe_color and kidx != authoritative_anchor_index:
            resized = _match_lab_global(resized, anchor_kf, strength=0.60)
        norm_kfs[kidx] = resized

    # Downscale workprint frames and apply CLAHE exposure normalization so fades & flame flicker do not corrupt optical flow
    scale = min(1.0, flow_max_width / float(tw))
    fw = max(32, round(tw * scale))
    fh = max(32, round(th * scale))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    wp_grays_raw = [
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        for f in workprint_frames_bgr
    ]
    wp_grays = [clahe.apply(g) for g in wp_grays_raw]
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    smooth_sig = max(1.2, min(3.2, fw / 320.0))

    kf_sorted = sorted(norm_kfs.keys())
    out_frames: list[np.ndarray | None] = [None] * n
    for kidx in kf_sorted:
        out_frames[kidx] = norm_kfs[kidx].copy()

    # 1. Extrapolate backward before first keyframe (if kf_sorted[0] > 0) using direct CLAHE flow + dark-fade safety clamp
    first_k = kf_sorted[0]
    if first_k > 0:
        ref_luma = max(float(wp_grays_raw[first_k].mean()), 1.0)
        for t in range(first_k - 1, -1, -1):
            cur_luma = float(wp_grays_raw[t].mean())
            if cur_luma < max(6.0, ref_luma * 0.35):
                # Very dark fade-in frames have minimal reliable optical signal; estimate clean rigid global shift only
                shift, _ = cv2.phaseCorrelate(wp_grays[first_k].astype(np.float32), wp_grays[t].astype(np.float32))
                dx = float(np.clip(-shift[0], -18.0, 18.0))
                dy = float(np.clip(-shift[1], -8.0, 8.0))
                direct_f = np.zeros((fh, fw, 2), dtype=np.float32)
                direct_f[:, :, 0] = dx
                direct_f[:, :, 1] = dy
            else:
                direct_f, conf_d = _compute_pair_dis_flow_and_conf(
                    wp_grays[first_k], wp_grays[t], dis, smooth_sigma=smooth_sig * 1.4
                )
                # Attenuate unreliable low-confidence flow to rigid median shift so dark regions stay solid
                med_x = float(np.median(direct_f[:, :, 0]))
                med_y = float(np.median(direct_f[:, :, 1]))
                direct_f[:, :, 0] = conf_d * direct_f[:, :, 0] + (1.0 - conf_d) * med_x
                direct_f[:, :, 1] = conf_d * direct_f[:, :, 1] + (1.0 - conf_d) * med_y
            out_frames[t] = _warp_array(norm_kfs[first_k], _upscale_flow(direct_f, (th, tw)))

    # 2. Extrapolate forward after last keyframe (if kf_sorted[-1] < n - 1) using direct CLAHE flow
    last_k = kf_sorted[-1]
    if last_k < n - 1:
        for t in range(last_k + 1, n):
            direct_f, conf_d = _compute_pair_dis_flow_and_conf(
                wp_grays[last_k], wp_grays[t], dis, smooth_sigma=smooth_sig * 1.4
            )
            med_x = float(np.median(direct_f[:, :, 0]))
            med_y = float(np.median(direct_f[:, :, 1]))
            direct_f[:, :, 0] = conf_d * direct_f[:, :, 0] + (1.0 - conf_d) * med_x
            direct_f[:, :, 1] = conf_d * direct_f[:, :, 1] + (1.0 - conf_d) * med_y
            out_frames[t] = _warp_array(norm_kfs[last_k], _upscale_flow(direct_f, (th, tw)))

    # 3. Direct keyframe-to-frame bidirectional occlusion-aware motion-guided propagation inside every span [k0, k1]
    for s_idx in range(len(kf_sorted) - 1):
        k0, k1 = kf_sorted[s_idx], kf_sorted[s_idx + 1]
        span = k1 - k0
        if span <= 1:
            continue

        wp_k0_gray = cv2.cvtColor(workprint_frames_bgr[k0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        wp_k1_gray = cv2.cvtColor(workprint_frames_bgr[k1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        for t in range(k0 + 1, k1):
            alpha = (t - k0) / float(span)
            # Direct regularized DIS flow from frame t -> k0 and frame t -> k1 (avoids exponential multi-step warp drift!)
            f_t2k0, c_t2k0 = _compute_pair_dis_flow_and_conf(
                wp_grays[k0], wp_grays[t], dis, smooth_sigma=smooth_sig
            )
            f_t2k1, c_t2k1 = _compute_pair_dis_flow_and_conf(
                wp_grays[k1], wp_grays[t], dis, smooth_sigma=smooth_sig
            )

            # Stabilize low-confidence areas (e.g. flickering flame core / dark corners) toward coherent local median flow
            for flw, cnf in ((f_t2k0, c_t2k0), (f_t2k1, c_t2k1)):
                blend_c = np.clip(cnf, 0.25, 1.0)
                med_x = float(np.median(flw[:, :, 0]))
                med_y = float(np.median(flw[:, :, 1]))
                flw[:, :, 0] = blend_c * flw[:, :, 0] + (1.0 - blend_c) * med_x
                flw[:, :, 1] = blend_c * flw[:, :, 1] + (1.0 - blend_c) * med_y

            up_f = _upscale_flow(f_t2k0, (th, tw))
            up_b = _upscale_flow(f_t2k1, (th, tw))
            w_f_img = _warp_array(norm_kfs[k0], up_f).astype(np.float32)
            w_b_img = _warp_array(norm_kfs[k1], up_b).astype(np.float32)

            c_f = cv2.resize(c_t2k0, (tw, th), interpolation=cv2.INTER_LINEAR)
            c_b = cv2.resize(c_t2k1, (tw, th), interpolation=cv2.INTER_LINEAR)
            # Smooth temporal weighting modulated by forward-backward occlusion confidence
            wt_f = ((1.0 - alpha) ** 1.35) * c_f + 1e-4
            wt_b = (alpha ** 1.35) * c_b + 1e-4
            w_sum = (wt_f + wt_b)[:, :, None]
            blended = (w_f_img * wt_f[:, :, None] + w_b_img * wt_b[:, :, None]) / w_sum

            # Follow original 24fps workprint local lighting/flame flicker delta gently
            if flame_luma_track_strength > 0.0:
                wp_t_gray = cv2.cvtColor(workprint_frames_bgr[t], cv2.COLOR_BGR2GRAY).astype(np.float32)
                wp_ref_w = (
                    _warp_array(wp_k0_gray, up_f, interp=cv2.INTER_LINEAR) * wt_f
                    + _warp_array(wp_k1_gray, up_b, interp=cv2.INTER_LINEAR) * wt_b
                ) / (wt_f + wt_b)
                d_luma = cv2.GaussianBlur(wp_t_gray - wp_ref_w, (15, 15), 4.0)
                d_luma = np.clip(d_luma * flame_luma_track_strength, -20.0, 20.0)
                blended = blended + d_luma[:, :, None]

            out_frames[t] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

    result = [f if f is not None else anchor_kf.copy() for f in out_frames]

    # 4. Locked-off static background lock (eliminates background breathing/swimming on static wide shots)
    if static_background_lock:
        dyn_mask = _compute_static_background_mask(wp_grays_raw, (th, tw))[:, :, None]
        anchor_f = anchor_kf.astype(np.float32)
        for t in range(n):
            result[t] = np.clip(
                result[t].astype(np.float32) * dyn_mask + anchor_f * (1.0 - dyn_mask),
                0.0,
                255.0,
            ).astype(np.uint8)

    # 5. Gentle 3-tap flow-aligned temporal stabilization (reduces high-frequency pixel shimmer without blurring motion)
    if temporal_stabilize and n >= 3:
        stabilized = [result[0].copy()]
        for t in range(1, n - 1):
            if t in norm_kfs:
                stabilized.append(result[t].copy())
                continue
            f_prev, _ = _compute_pair_dis_flow_and_conf(wp_grays[t - 1], wp_grays[t], dis, smooth_sigma=smooth_sig)
            f_next, _ = _compute_pair_dis_flow_and_conf(wp_grays[t + 1], wp_grays[t], dis, smooth_sigma=smooth_sig)
            prev_w = _warp_array(result[t - 1], _upscale_flow(f_prev, (th, tw)), interp=cv2.INTER_LINEAR).astype(np.float32)
            next_w = _warp_array(result[t + 1], _upscale_flow(f_next, (th, tw)), interp=cv2.INTER_LINEAR).astype(np.float32)
            cur_f = result[t].astype(np.float32)
            stab = 0.14 * prev_w + 0.72 * cur_f + 0.14 * next_w
            stabilized.append(np.clip(stab, 0.0, 255.0).astype(np.uint8))
        stabilized.append(result[-1].copy())
        result = stabilized

    return result


def assemble_video_with_original_audio(
    *,
    frames_bgr: list[np.ndarray],
    audio_source_video: Path,
    output_mp4: Path,
    fps: int = 24,
    crf: int = 15,
) -> Path:
    """Encode BGR frame list to H.264 MP4 and mux untouched original audio stream from audio_source_video (REQ-01, REQ-02)."""
    if not frames_bgr:
        raise ValueError("frames_bgr must be non-empty")
    out_mp4 = Path(output_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_vid = out_mp4.with_suffix(".video_only.mp4")

    h, w = frames_bgr[0].shape[:2]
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
            "-preset",
            "slow",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(tmp_vid),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for frame in frames_bgr:
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LANCZOS4)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed encoding video frames to {tmp_vid}")

    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(tmp_vid),
            "-i",
            str(Path(audio_source_video).resolve()),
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
            "-shortest",
            str(out_mp4),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)
    return out_mp4


def build_side_by_side_comparison_video(
    *,
    left_video: Path,
    right_video: Path,
    left_label: str,
    right_label: str,
    audio_source_video: Path,
    output_mp4: Path,
    panel_size: tuple[int, int] = (960, 404),
    fps: int = 24,
    crop_left_active: bool = False,
    crop_right_active: bool = False,
) -> Path:
    """Build a labelled side-by-side H.264 MP4 comparison video with synced untouched original audio (REQ-08)."""
    pw, ph = panel_size
    hdr_h = 32
    cap_l = cv2.VideoCapture(str(left_video))
    cap_r = cv2.VideoCapture(str(right_video))
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError(f"Failed opening comparison inputs: {left_video}, {right_video}")

    frames: list[np.ndarray] = []
    try:
        while True:
            ok_l, fl = cap_l.read()
            ok_r, fr = cap_r.read()
            if not ok_l or not ok_r:
                break
            if crop_left_active:
                fl = crop_active_widescreen_region(fl)
            if crop_right_active:
                fr = crop_active_widescreen_region(fr)
            fl_r = cv2.resize(fl, (pw, ph), interpolation=cv2.INTER_AREA if fl.shape[1] > pw else cv2.INTER_LANCZOS4)
            fr_r = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA if fr.shape[1] > pw else cv2.INTER_LANCZOS4)
            canvas = np.zeros((ph + hdr_h, pw * 2, 3), dtype=np.uint8)
            canvas[:hdr_h, :pw] = (34, 30, 26)
            canvas[:hdr_h, pw:] = (30, 40, 26)
            cv2.putText(canvas, left_label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 235, 240), 1, cv2.LINE_AA)
            cv2.putText(canvas, right_label, (pw + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (150, 245, 175), 1, cv2.LINE_AA)
            canvas[hdr_h:, :pw] = fl_r
            canvas[hdr_h:, pw:] = fr_r
            frames.append(canvas)
    finally:
        cap_l.release()
        cap_r.release()

    return assemble_video_with_original_audio(
        frames_bgr=frames,
        audio_source_video=audio_source_video,
        output_mp4=output_mp4,
        fps=fps,
        crf=16,
    )


def verify_video_deliverable(
    video_path: Path,
    *,
    expected_frames: int,
    expected_fps: int,
    expected_size: tuple[int, int],
    require_audio: bool = True,
) -> dict[str, Any]:
    """Deterministically verify exact frame count, FPS, resolution, and audio presence via ffprobe (REQ-01, REQ-02, REQ-08)."""
    vp = Path(video_path).resolve()
    if not vp.exists():
        raise FileNotFoundError(f"Video deliverable missing: {vp}")
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(vp)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    a_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not v_streams:
        raise AssertionError(f"No video stream in {vp}")
    vs = v_streams[0]
    w, h = int(vs["width"]), int(vs["height"])
    nb_frames = int(vs.get("nb_frames") or 0)
    fps_str = str(vs.get("r_frame_rate", ""))

    errors: list[str] = []
    if (w, h) != expected_size:
        errors.append(f"Resolution mismatch: expected {expected_size}, got {(w, h)}")
    if nb_frames != expected_frames:
        errors.append(f"Frame count mismatch: expected {expected_frames}, got {nb_frames}")
    if fps_str != f"{expected_fps}/1":
        errors.append(f"FPS mismatch: expected {expected_fps}/1, got {fps_str}")
    if require_audio and not a_streams:
        errors.append("Expected original audio stream, found none")
    if errors:
        raise AssertionError(f"Deliverable verification failed for {vp.name}: " + "; ".join(errors))

    return {
        "valid": True,
        "path": str(vp),
        "sha256": sha256_file(vp),
        "width": w,
        "height": h,
        "nb_frames": nb_frames,
        "r_frame_rate": fps_str,
        "duration_s": float(info.get("format", {}).get("duration", 0.0)),
        "has_audio": bool(a_streams),
        "audio_sample_rate": int(a_streams[0]["sample_rate"]) if a_streams else None,
    }
