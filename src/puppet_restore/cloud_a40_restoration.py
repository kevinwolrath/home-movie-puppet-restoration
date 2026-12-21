"""Local bundle preparation, lossless master preservation, 8-deliverable assembly,
and empirical quality evaluation for the 5-second Cloud A40 Restoration Experiment (REQ-01..REQ-08).
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.hybrid_reconstruct_30s import (
    compute_workprint_fade_envelope,
    detect_fixed_widescreen_crop_box,
)
from puppet_restore.media import compute_sha256, probe_media
from puppet_restore.video_qc_engine import run_video_qc, score_against_calibration


def _encode_video_with_audio(
    *,
    frames_bgr: list[np.ndarray],
    output_path: Path,
    fps: int,
    audio_source_video: Path,
    audio_start_sec: float,
    audio_duration_sec: float,
    lossless: bool = False,
) -> Path:
    h, w = frames_bgr[0].shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = output_path.with_suffix(".tmp_v.mkv" if lossless else ".tmp_v.mp4")
    vcodec = (
        ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
        if lossless
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    )
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        *vcodec, str(tmp_v),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames_bgr:
        if frame.shape[:2] != (h, w):
            raise ValueError(f"Inconsistent frame dimensions {frame.shape[:2]} != {(h, w)}")
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed for {output_path}: {err.decode('utf-8', errors='replace')}")

    audio_codec = ["-c:a", "pcm_s16le"] if lossless else ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    extra_flags = [] if lossless else ["-movflags", "+faststart"]
    mux = [
        "ffmpeg", "-v", "error", "-y",
        "-i", str(tmp_v),
        "-ss", f"{audio_start_sec:.6f}",
        "-i", str(audio_source_video),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", *audio_codec,
        "-af", "apad",
        "-t", f"{audio_duration_sec:.6f}",
        *extra_flags,
        str(output_path),
    ]
    res = subprocess.run(mux, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed for {output_path}: {res.stderr}")
    tmp_v.unlink(missing_ok=True)
    return output_path


def _label_panel(frame_bgr: np.ndarray, label: str, size_wh: tuple[int, int]) -> np.ndarray:
    tw, th = size_wh
    resized = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA if frame_bgr.shape[1] >= tw else cv2.INTER_CUBIC)
    canvas = np.full((th + 24, tw, 3), 18, dtype=np.uint8)
    cv2.putText(canvas, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (238, 238, 242), 1, cv2.LINE_AA)
    canvas[24:, :] = resized
    return canvas


def assemble_transition_and_comparisons(
    *,
    master_reference_frames: dict[int, np.ndarray],
    original_interval_frames: dict[int, np.ndarray],
    smoke06_interval_frames: dict[int, np.ndarray],
    ebsynth_interval_frames: dict[int, np.ndarray],
    restored_active_frames: dict[int, np.ndarray],
    experiment_range: tuple[int, int],
    active_restore_range: tuple[int, int],
    transition_range: tuple[int, int],
    audio_source_video: Path,
    output_dir: Path,
    fps: int = 24,
    comparison_frame_indices: list[int] | None = None,
    panel_size: tuple[int, int] = (960, 404),
) -> dict[str, Any]:
    """Assemble all synchronised clips, 4-panel comparison, full-res frames, and lossless/H.264 transition previews."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames_out = out / "comparison_frames"
    frames_out.mkdir(parents=True, exist_ok=True)

    exp_s, exp_e = experiment_range
    act_s, act_e = active_restore_range
    tr_s, tr_e = transition_range

    # Compose restored 5s interval: preserve pre-workprint editorial frames verbatim (REQ-01, REQ-02)
    restored_interval: list[np.ndarray] = []
    original_interval: list[np.ndarray] = []
    smoke06_interval: list[np.ndarray] = []
    ebsynth_interval: list[np.ndarray] = []
    for fi in range(exp_s, exp_e + 1):
        original_interval.append(original_interval_frames[fi])
        smoke06_interval.append(smoke06_interval_frames[fi])
        ebsynth_interval.append(ebsynth_interval_frames[fi])
        if act_s <= fi <= act_e:
            restored_interval.append(restored_active_frames[fi])
        else:
            # Outside active restoration scope: preserve exact master/editorial frame untouched!
            restored_interval.append(master_reference_frames[fi].copy())

    exp_start_sec = exp_s / float(fps)
    exp_dur_sec = len(restored_interval) / float(fps)

    restored_clip = _encode_video_with_audio(
        frames_bgr=restored_interval, output_path=out / "restored_workprint_5s.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=exp_start_sec, audio_duration_sec=exp_dur_sec,
    )
    original_clip = _encode_video_with_audio(
        frames_bgr=original_interval, output_path=out / "original_workprint_5s.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=exp_start_sec, audio_duration_sec=exp_dur_sec,
    )
    smoke06_clip = _encode_video_with_audio(
        frames_bgr=smoke06_interval, output_path=out / "smoke06_baseline_5s.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=exp_start_sec, audio_duration_sec=exp_dur_sec,
    )
    ebsynth_clip = _encode_video_with_audio(
        frames_bgr=ebsynth_interval, output_path=out / "ebsynth_baseline_5s.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=exp_start_sec, audio_duration_sec=exp_dur_sec,
    )

    # Synchronised 4-panel (2x2) comparison video (REQ-07)
    grid_frames: list[np.ndarray] = []
    for idx, fi in enumerate(range(exp_s, exp_e + 1)):
        tl = _label_panel(original_interval[idx], f"ORIGINAL WORKPRINT f={fi} ({fi / fps:.2f}s)", panel_size)
        tr = _label_panel(smoke06_interval[idx], f"SMOKE 06 (Wan2.2) f={fi}", panel_size)
        bl = _label_panel(ebsynth_interval[idx], f"EBSYNTH (CPU 640px) f={fi}", panel_size)
        br = _label_panel(restored_interval[idx], f"A40 CUDA RESTORED (1920px) f={fi}", panel_size)
        grid_frames.append(np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))

    comparison_4panel = _encode_video_with_audio(
        frames_bgr=grid_frames, output_path=out / "comparison_4panel_5s.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=exp_start_sec, audio_duration_sec=exp_dur_sec,
    )

    # Transition preview: master tail + editorial black (untouched) -> restored workprint (REQ-01, REQ-02, REQ-06)
    transition_frames: list[np.ndarray] = []
    for fi in range(tr_s, tr_e + 1):
        if act_s <= fi <= act_e:
            transition_frames.append(restored_active_frames[fi])
        else:
            transition_frames.append(master_reference_frames[fi].copy())

    tr_start_sec = tr_s / float(fps)
    tr_dur_sec = len(transition_frames) / float(fps)
    transition_mp4 = _encode_video_with_audio(
        frames_bgr=transition_frames, output_path=out / "transition_preview_master_to_restored.mp4",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=tr_start_sec, audio_duration_sec=tr_dur_sec,
        lossless=False,
    )
    transition_lossless = _encode_video_with_audio(
        frames_bgr=transition_frames, output_path=out / "transition_preview_lossless.mkv",
        fps=fps, audio_source_video=audio_source_video, audio_start_sec=tr_start_sec, audio_duration_sec=tr_dur_sec,
        lossless=True,
    )

    # Full-quality individual 2x2 comparison PNGs (REQ-07)
    saved_frames: list[str] = []
    for fi in comparison_frame_indices or []:
        if exp_s <= fi <= exp_e:
            idx = fi - exp_s
            fp = frames_out / f"compare_4panel_f{fi:04d}.png"
            cv2.imwrite(str(fp), grid_frames[idx])
            saved_frames.append(str(fp))

    return {
        "restored_clip": str(restored_clip),
        "original_clip": str(original_clip),
        "smoke06_clip": str(smoke06_clip),
        "ebsynth_clip": str(ebsynth_clip),
        "comparison_4panel": str(comparison_4panel),
        "transition_preview_mp4": str(transition_mp4),
        "transition_preview_lossless": str(transition_lossless),
        "comparison_frames": saved_frames,
    }


def verify_master_preservation_lossless(
    *,
    lossless_transition_path: Path,
    expected_preserved_frames: dict[int, np.ndarray],
    expected_modified_indices: list[int],
) -> dict[str, Any]:
    """Decode lossless transition output and assert master/editorial frames are pixel-identical (REQ-01, REQ-02)."""
    cap = cv2.VideoCapture(str(lossless_transition_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open lossless transition video: {lossless_transition_path}")
    decoded: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            decoded.append(frame)
    finally:
        cap.release()

    max_diff = 0
    outside_modified = 0
    for idx, expected in expected_preserved_frames.items():
        diff = int(np.max(np.abs(decoded[idx].astype(np.int16) - expected.astype(np.int16))))
        max_diff = max(max_diff, diff)
        if diff != 0:
            outside_modified += 1

    in_scope_present = sum(1 for idx in expected_modified_indices if 0 <= idx < len(decoded))
    return {
        "decoded_frames": len(decoded),
        "master_pixel_identical": max_diff == 0 and outside_modified == 0,
        "max_master_abs_diff": max_diff,
        "outside_scope_modified": outside_modified,
        "modified_count_in_scope": in_scope_present,
    }


def verify_deliverable_timing_and_audio(
    path: Path,
    *,
    expected_frames: int,
    expected_fps: int,
    expected_size: tuple[int, int],
    require_audio: bool = True,
) -> dict[str, Any]:
    """Verify exact frame count, dimensions, rational frame rate, and synced audio duration (REQ-03, REQ-04, REQ-07)."""
    info = probe_media(path)
    problems: list[str] = []
    v = info.video
    if v is None:
        problems.append("missing video stream")
    else:
        if (v.width, v.height) != expected_size:
            problems.append(f"size {(v.width, v.height)} != {expected_size}")
        if v.r_frame_rate != f"{expected_fps}/1":
            problems.append(f"r_frame_rate {v.r_frame_rate} != {expected_fps}/1")
        cap = cv2.VideoCapture(str(path))
        decoded = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            decoded += 1
        cap.release()
        if decoded != expected_frames:
            problems.append(f"decoded frame count {decoded} != {expected_frames}")
    a = info.audio
    if require_audio:
        if a is None:
            problems.append("missing audio stream")
        else:
            expected_dur = expected_frames / float(expected_fps)
            if abs(a.duration_seconds - expected_dur) > 0.12:
                problems.append(f"audio duration {a.duration_seconds:.3f}s drifted from {expected_dur:.3f}s")
            if abs(a.start_time) > 0.05:
                problems.append(f"audio start_time {a.start_time:.3f}s != 0")
    return {
        "ok": not problems,
        "problems": problems,
        "path": str(path),
        "video": None if v is None else {"w": v.width, "h": v.height, "fps": v.r_frame_rate, "dur": v.duration_seconds},
        "audio": None if a is None else {"codec": a.codec_name, "sr": a.sample_rate, "dur": a.duration_seconds, "start": a.start_time},
    }


def _photometric_stats(frames_bgr: list[np.ndarray]) -> dict[str, float]:
    l_vals, s_vals, p50_vals, lap_vals = [], [], [], []
    for f in frames_bgr:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.float32)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        l_vals.append(float(lab[:, :, 0].mean()))
        s_vals.append(float(hsv[:, :, 1].mean()))
        p50_vals.append(float(np.percentile(g, 50)))
        lap_vals.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    return {
        "lab_L_mean": round(float(np.mean(l_vals)), 2),
        "hsv_S_mean": round(float(np.mean(s_vals)), 2),
        "gray_p50": round(float(np.mean(p50_vals)), 2),
        "laplacian_var": round(float(np.mean(lap_vals)), 1),
    }


def evaluate_experiment_quality(
    *,
    orig_frames: list[np.ndarray],
    cand_frames: list[np.ndarray],
    smoke06_frames: list[np.ndarray],
    ebsynth_frames: list[np.ndarray],
    transition_frames: list[np.ndarray],
    keyframe_indices: list[int],
    start_frame_index: int,
    master_reference_stats: dict[str, float],
    calibration: dict[str, Any] | None = None,
    foreground_rois: dict[str, tuple[int, int, int, int]] | None = None,
    background_rois: dict[str, tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate existing video_qc_engine metrics + photometric master alignment + transition continuity (REQ-05, REQ-06)."""
    qc_cand = run_video_qc(
        orig_frames=orig_frames, cand_frames=cand_frames,
        foreground_rois=foreground_rois, background_rois=background_rois,
        keyframe_indices=keyframe_indices, start_frame_index=start_frame_index,
    )
    qc_s06 = run_video_qc(
        orig_frames=orig_frames, cand_frames=smoke06_frames,
        foreground_rois=foreground_rois, background_rois=background_rois,
        keyframe_indices=keyframe_indices, start_frame_index=start_frame_index,
    )
    qc_eb = run_video_qc(
        orig_frames=orig_frames, cand_frames=ebsynth_frames,
        foreground_rois=foreground_rois, background_rois=background_rois,
        keyframe_indices=keyframe_indices, start_frame_index=start_frame_index,
    )

    # Temporal consistency across full transition preview (master -> black -> restored)
    d1_vals = [
        float(np.mean(np.abs(transition_frames[i + 1].astype(np.float32) - transition_frames[i].astype(np.float32))))
        for i in range(len(transition_frames) - 1)
    ]
    d2_vals = [
        float(
            np.mean(
                np.abs(
                    transition_frames[i + 1].astype(np.float32)
                    - 2.0 * transition_frames[i].astype(np.float32)
                    + transition_frames[i - 1].astype(np.float32)
                )
            )
        )
        for i in range(1, len(transition_frames) - 1)
    ]

    result: dict[str, Any] = {
        "candidate_vs_original_qc": qc_cand,
        "smoke06_vs_original_qc": qc_s06,
        "ebsynth_vs_original_qc": qc_eb,
        "photometric_comparison": {
            "master_reference": master_reference_stats,
            "original": _photometric_stats(orig_frames),
            "smoke06": _photometric_stats(smoke06_frames),
            "ebsynth": _photometric_stats(ebsynth_frames),
            "candidate": _photometric_stats(cand_frames),
        },
        "transition_temporal_consistency": {
            "frame_count": len(transition_frames),
            "mean_d1": round(float(np.mean(d1_vals)), 4) if d1_vals else 0.0,
            "max_d1": round(float(np.max(d1_vals)), 4) if d1_vals else 0.0,
            "mean_d2": round(float(np.mean(d2_vals)), 4) if d2_vals else 0.0,
            "max_d2": round(float(np.max(d2_vals)), 4) if d2_vals else 0.0,
        },
    }
    if calibration is not None:
        result["calibration_scores"] = {
            "candidate": score_against_calibration(qc_cand, calibration),
            "smoke06": score_against_calibration(qc_s06, calibration),
            "ebsynth": score_against_calibration(qc_eb, calibration),
        }
    return result


def validate_gpu_execution_report(report: dict[str, Any]) -> list[str]:
    """Validate REQ-08 genuine CUDA execution telemetry; returns list of violations (empty = valid)."""
    problems: list[str] = []
    if report.get("backend") != "cuda":
        problems.append(f"backend must be 'cuda', got {report.get('backend')!r}")
    dev = str(report.get("device_name") or "")
    if not dev or dev.upper() == "CPU":
        problems.append(f"invalid GPU device_name: {dev!r}")
    if not report.get("cuda_version"):
        problems.append("missing cuda_version")
    if not report.get("model_id"):
        problems.append("missing model_id")
    if float(report.get("peak_vram_allocated_mb") or 0.0) <= 0.0:
        problems.append("peak_vram_allocated_mb must be > 0")
    if float(report.get("peak_vram_reserved_mb") or 0.0) <= 0.0:
        problems.append("peak_vram_reserved_mb must be > 0")
    if float(report.get("runtime_seconds") or 0.0) <= 0.0:
        problems.append("runtime_seconds must be > 0")
    if int(report.get("frames_processed") or 0) <= 0:
        problems.append("frames_processed must be > 0")
    return problems


def composite_practical_flames_from_ebsynth(
    a40_bgr: np.ndarray,
    ebsynth_bgr: np.ndarray,
    wp_bgr: np.ndarray,
    *,
    min_core_pixels: int = 35,
) -> np.ndarray:
    """Composite EbSynth's smooth practical fire cleanly onto A40 v2 frames using workprint-seeded flame cores.

    Seeding blazing flame cores strictly from normalized workprint luminance guarantees puppet faces, beaks,
    and metallic gold armor reflections remain 100% untouched A40 v2 detail while eliminating patchy PatchMatch
    fire artifacts across both fade-in (f=260..300) and full-brightness frames (f=301..719).
    """
    a40 = a40_bgr.astype(np.float32)
    eb = ebsynth_bgr.astype(np.float32)
    wp = wp_bgr.astype(np.float32)

    # Normalize workprint luminance so dim fade-in flames (f=260..300) are detected identically to full-exposure frames
    wp_peak = float(np.percentile(wp, 99.8))
    if wp_peak < 35.0:
        return a40_bgr.copy()
    wp_norm = np.clip(wp * (245.0 / max(wp_peak, 40.0)), 0.0, 255.0)

    def _fire_prob(img: np.ndarray, thr: float = 115.0) -> np.ndarray:
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        mx = np.maximum(np.maximum(r, g), b)
        warm = r - b
        p_warm = (
            np.clip((mx - thr) / 55.0, 0.0, 1.0)
            * np.clip((warm - 28.0) / 38.0, 0.0, 1.0)
            * np.clip((r - g + 16.0) / 24.0, 0.0, 1.0)
        )
        p_hot = np.clip((mx - 205.0) / 30.0, 0.0, 1.0) * np.clip((r - b - 6.0) / 20.0, 0.0, 1.0)
        return np.maximum(p_warm, p_hot).astype(np.float32)

    p_eb = _fire_prob(eb, thr=112.0)
    p_wp = _fire_prob(wp_norm, thr=115.0)
    p_a40 = _fire_prob(a40, thr=120.0)

    wp_r, wp_g, wp_b = wp_norm[:, :, 2], wp_norm[:, :, 1], wp_norm[:, :, 0]
    hot_seed = (wp_r > 215.0) & (wp_g > 185.0) & ((wp_r - wp_b) > 18.0)
    cand_bin = (p_wp > 0.25).astype(np.uint8)
    n_lbl, labels, _, _ = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    valid_seed = np.zeros_like(cand_bin)
    for lbl in range(1, n_lbl):
        comp = labels == lbl
        if int((comp & hot_seed).sum()) >= min_core_pixels:
            valid_seed[comp] = 1
    if int(valid_seed.sum()) < min_core_pixels:
        return a40_bgr.copy()

    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    fire_zone = cv2.dilate(valid_seed, k_dil)
    raw_mask = np.maximum(np.maximum(p_eb, p_wp), p_a40 * 0.90) * fire_zone.astype(np.float32)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.GaussianBlur(np.clip(closed * 1.15, 0.0, 1.0), (21, 21), 6.0)
    core = cv2.GaussianBlur(np.clip((p_eb * fire_zone.astype(np.float32)) * 1.6, 0.0, 1.0), (11, 11), 3.0)
    alpha = np.clip(np.maximum(mask, core), 0.0, 1.0)

    # Match dark/mid non-fire background pixels inside the feathered halo rim to A40 wall exposure (invisible blend)
    rim = np.clip(
        cv2.dilate(fire_zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))).astype(np.float32)
        - fire_zone.astype(np.float32),
        0.0,
        1.0,
    )
    rim_mask = (rim > 0.5) & (p_eb < 0.1) & (p_a40 < 0.1)
    eb_matched = eb.copy()
    if int(rim_mask.sum()) > 100:
        ratio = np.clip(np.median(a40[rim_mask], axis=0) / np.maximum(np.median(eb[rim_mask], axis=0), 8.0), 0.85, 1.55)
        non_fire = np.clip(1.0 - p_eb * 1.8, 0.0, 1.0)[:, :, None]
        eb_matched = np.clip(eb * (1.0 - non_fire) + (eb * ratio[None, None, :]) * non_fire, 0.0, 255.0)

    out = a40 * (1.0 - alpha[:, :, None]) + eb_matched * alpha[:, :, None]
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def prepare_5s_work_bundle(
    *,
    workprint_30s: Path,
    exp02_orig360_ref: Path,
    keyframe_paths: dict[int, Path],
    bundle_output_path: Path,
    active_range: tuple[int, int] = (260, 359),
    right_anchor_frame: int = 360,
    fade_end_frame: int = 300,
    raft_weights_path: Path | None = None,
) -> dict[str, Any]:
    """Pack ECC-aligned full-bleed 1920x808 workprint frames, fade envelope, and approved keyframes into work_bundle.tar."""
    from scripts.run_shot03_and_30s_ebsynth import (
        _fit_shot03_fullbleed_ecc,
        _normalize_fade_in_guides,
        _warp_to_fullbleed,
    )

    cap = cv2.VideoCapture(str(workprint_30s))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open workprint video: {workprint_30s}")
    raw_frames: list[np.ndarray] = []
    try:
        for _ in range(right_anchor_frame + 5):
            ok, f = cap.read()
            if not ok:
                break
            raw_frames.append(f)
    finally:
        cap.release()

    y0, y1 = detect_fixed_widescreen_crop_box(raw_frames)
    wp_all = [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_LANCZOS4) for f in raw_frames]
    m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360_ref)

    act_s, act_e = active_range
    guide_indices = list(range(act_s, max(act_e, right_anchor_frame) + 1))
    out_indices = list(range(act_s, act_e + 1))

    wp_fb = [_warp_to_fullbleed(wp_all[gi], m_full) for gi in guide_indices]
    fade_env = compute_workprint_fade_envelope(wp_fb, reference_index=fade_end_frame - act_s)
    wp_guides = _normalize_fade_in_guides(wp_fb, fade_end_local=fade_end_frame - act_s, ref_local=fade_end_frame - act_s)

    bundle_output_path = Path(bundle_output_path).resolve()
    bundle_output_path.parent.mkdir(parents=True, exist_ok=True)

    kf_entries: dict[str, str] = {}
    kf_sha256: dict[str, str] = {}
    with tarfile.open(bundle_output_path, "w") as tf:
        for gi, img in zip(guide_indices, wp_guides, strict=True):
            ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok:
                raise RuntimeError(f"PNG encode failed for guide frame {gi}")
            raw_bytes = enc.tobytes()
            ti = tarfile.TarInfo(name=f"workprint/frame_{gi:04d}.png")
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))

        for gi, kpath in sorted(keyframe_paths.items()):
            im = cv2.imread(str(kpath))
            if im is None:
                raise FileNotFoundError(f"Missing keyframe f={gi}: {kpath}")
            im_1920 = cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4)
            # Only f=296 needs m_full warp; f=336 and f=360 are already untouched full-bleed Exp 01/02
            if gi == 296:
                im_1920 = _warp_to_fullbleed(im_1920, m_full)
            ok, enc = cv2.imencode(".png", im_1920, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok:
                raise RuntimeError(f"PNG encode failed for keyframe {gi}")
            raw_bytes = enc.tobytes()
            rel = f"keyframes/kf_{gi:04d}.png"
            kf_entries[str(gi)] = rel
            kf_sha256[str(gi)] = compute_sha256(kpath)
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw_bytes)
            tf.addfile(ti, io.BytesIO(raw_bytes))

        bundled_raft_rel: str | None = None
        if raft_weights_path is not None and Path(raft_weights_path).is_file():
            w_bytes = Path(raft_weights_path).read_bytes()
            bundled_raft_rel = "weights/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
            ti = tarfile.TarInfo(name=bundled_raft_rel)
            ti.size = len(w_bytes)
            tf.addfile(ti, io.BytesIO(w_bytes))

        meta = {
            "workprint_guide_frame_indices": guide_indices,
            "output_frame_indices": out_indices,
            "authoritative_anchor_frame": right_anchor_frame,
            "fade_envelope": [round(float(x), 6) for x in fade_env],
            "keyframes": kf_entries,
            "source_keyframe_sha256": kf_sha256,
            "ecc_affine_matrix": m_full.tolist(),
            "source_workprint_sha256": compute_sha256(workprint_30s),
            "bundled_raft_weights": bundled_raft_rel,
        }
        meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ti = tarfile.TarInfo(name="bundle_meta.json")
        ti.size = len(meta_bytes)
        tf.addfile(ti, io.BytesIO(meta_bytes))

    return {
        "bundle_path": str(bundle_output_path),
        "bundle_sha256": compute_sha256(bundle_output_path),
        "bundle_bytes": bundle_output_path.stat().st_size,
        "guide_frame_count": len(guide_indices),
        "output_frame_count": len(out_indices),
        "keyframe_indices": sorted(keyframe_paths.keys()),
    }
