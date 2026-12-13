"""Run the 5-second Shot 04 wide-chamber motion-fidelity benchmark (24.0s-29.0s, f=576..695) on CPU.

Retains all existing Shot 04 Nano Banana keyframes (560, 612, 666, 719) without regeneration,
runs genuine source-performance-driven EbSynth-style guided PatchMatch propagation on CPU,
audits per-ROI motion recovery vs Original & Current v2, and builds the 3-panel comparison video.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from puppet_restore.ebsynth_propagator import (
    EbSynthConfig,
    build_three_panel_comparison_video,
    evaluate_motion_fidelity_rois,
    propagate_ebsynth_sequence,
)
from puppet_restore.hybrid_reconstruct_30s import detect_fixed_widescreen_crop_box

# Authoritative Shot 04 motion-audit ROIs in 1920x808 coordinates
SHOT04_AUDIT_ROIS: dict[str, tuple[int, int, int, int]] = {
    "front_pallbearers": (720, 380, 1230, 690),
    "rear_pallbearers": (430, 390, 740, 670),
    "trailing_attendant": (260, 410, 460, 660),
    "brazier_left": (110, 290, 260, 470),
    "static_bg_wall": (620, 50, 1280, 240),
}

# Synchronized zoom ROI covering trailing attendant + pallbearers + bier + left brazier
SHOT04_ZOOM_ROI: tuple[int, int, int, int] = (100, 270, 1340, 720)


def _read_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _write_mp4_with_audio(
    *,
    frames_bgr: list[np.ndarray],
    output_path: Path,
    fps: int,
    audio_source: Path,
    audio_start_sec: float,
    audio_duration_sec: float,
) -> None:
    import subprocess

    h, w = frames_bgr[0].shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp_noaudio.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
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
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_bgr:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg write failed: {err.decode('utf-8', errors='replace')}")

    mux = [
        "ffmpeg",
        "-y",
        "-i",
        str(tmp),
        "-ss",
        f"{audio_start_sec:.6f}",
        "-t",
        f"{audio_duration_sec:.6f}",
        "-i",
        str(audio_source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    res = subprocess.run(mux, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr}")
    tmp.unlink(missing_ok=True)


def _render_motion_curve_chart(
    *,
    v2_audit: dict[str, Any],
    eb_audit: dict[str, Any],
    output_png: Path,
    keyframe_secs: list[float],
) -> None:
    """Render clean 5-ROI frame-by-frame motion comparison plot (Original vs v2 vs EbSynth)."""
    rois = list(SHOT04_AUDIT_ROIS.keys())
    n_rows = len(rois)
    w, row_h = 1440, 210
    pad_l, pad_r, pad_t, pad_b = 110, 40, 68, 42
    total_h = pad_t + n_rows * row_h + pad_b
    canvas = np.full((total_h, w, 3), 22, dtype=np.uint8)

    cv2.putText(
        canvas,
        "SHOT 04 MOTION FIDELITY (24.0s - 29.0s): ORIGINAL (Cyan) vs CURRENT v2 (Orange) vs NEW EBSYNTH (Green)",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    pf_v2 = v2_audit["per_frame"]
    pf_eb = eb_audit["per_frame"]
    secs = [float(r["sec"]) for r in pf_eb]
    s_min, s_max = secs[0], secs[-1]
    plot_w = w - pad_l - pad_r

    def x_of(sec: float) -> int:
        return pad_l + round((sec - s_min) / max(1e-6, s_max - s_min) * plot_w)

    for idx, roi in enumerate(rois):
        y_top = pad_t + idx * row_h
        y_bot = y_top + row_h - 34
        cv2.rectangle(canvas, (pad_l, y_top + 18), (w - pad_r, y_bot), (42, 42, 48), -1)
        cv2.rectangle(canvas, (pad_l, y_top + 18), (w - pad_r, y_bot), (78, 78, 90), 1)

        orig_vals = [float(r[f"{roi}_orig_sp"]) for r in pf_eb]
        v2_vals = [float(r[f"{roi}_cand_sp"]) for r in pf_v2]
        eb_vals = [float(r[f"{roi}_cand_sp"]) for r in pf_eb]
        ymax = max(1.5, max(max(orig_vals), max(v2_vals), max(eb_vals)) * 1.15)

        def y_of(val: float, yt: int = y_top + 18, yb: int = y_bot, ym: float = ymax) -> int:
            return yb - round(min(1.0, max(0.0, val / ym)) * (yb - yt))

        # Keyframe vertical markers
        for ks in keyframe_secs:
            if s_min <= ks <= s_max:
                kx = x_of(ks)
                cv2.line(canvas, (kx, y_top + 18), (kx, y_bot), (110, 110, 130), 1, cv2.LINE_AA)
                if idx == 0:
                    cv2.putText(canvas, f"KF {ks:.2f}s", (kx + 5, y_top + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (205, 205, 230), 1, cv2.LINE_AA)

        def draw_series(vals: list[float], color: tuple[int, int, int], thickness: int = 2) -> None:
            pts = np.array([[x_of(s), y_of(v)] for s, v in zip(secs, vals, strict=True)], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, color, thickness, cv2.LINE_AA)

        draw_series(orig_vals, (235, 220, 80), 2)  # Cyan
        draw_series(v2_vals, (60, 155, 255), 2)    # Orange
        draw_series(eb_vals, (100, 240, 120), 2)   # Green

        s_v2 = v2_audit["summary"][roi]
        s_eb = eb_audit["summary"][roi]
        header = (
            f"{roi} | v2: ratio={s_v2['speed_ratio_cand_over_orig']:.2f} cos={s_v2['mean_flow_cosine_sim']:+.2f} "
            f"corr={s_v2['temporal_speed_corr']:+.2f}  ||  "
            f"EbSynth: ratio={s_eb['speed_ratio_cand_over_orig']:.2f} cos={s_eb['mean_flow_cosine_sim']:+.2f} "
            f"corr={s_eb['temporal_speed_corr']:+.2f}"
        )
        cv2.putText(canvas, header, (pad_l + 6, y_top + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{ymax:.1f} px", (20, y_top + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 165, 175), 1)
        cv2.putText(canvas, "0.0", (50, y_bot), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 165, 175), 1)

    for sec_tick in [24.0, 25.0, 26.0, 27.0, 27.5, 28.0, 29.0]:
        tx = x_of(sec_tick)
        cv2.putText(canvas, f"{sec_tick:.1f}s", (tx - 18, total_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 210), 1)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), canvas)


def _save_inspection_contact_sheet(
    *,
    orig_frames: list[np.ndarray],
    v2_frames: list[np.ndarray],
    eb_frames: list[np.ndarray],
    start_frame: int,
    sample_global_frames: list[int],
    output_png: Path,
) -> None:
    """Save zoomed 3-column contact sheet at key motion timestamps for visual quality inspection."""
    zx0, zy0, zx1, zy1 = SHOT04_ZOOM_ROI
    tile_w, tile_h = 560, 204
    gap = 6
    rows: list[np.ndarray] = []

    for gf in sample_global_frames:
        li = gf - start_frame
        if not (0 <= li < len(orig_frames)):
            continue
        row = np.full((tile_h + 26, tile_w * 3 + gap * 2, 3), 20, dtype=np.uint8)
        for col, (arr, tag, col_bgr) in enumerate(
            [
                (orig_frames[li], f"ORIG f={gf} ({gf/24.0:.2f}s)", (235, 220, 80)),
                (v2_frames[li], f"v2 f={gf} ({gf/24.0:.2f}s)", (60, 155, 255)),
                (eb_frames[li], f"EBSYNTH f={gf} ({gf/24.0:.2f}s)", (100, 240, 120)),
            ]
        ):
            x0 = col * (tile_w + gap)
            crop = cv2.resize(arr[zy0:zy1, zx0:zx1], (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            row[26 : 26 + tile_h, x0 : x0 + tile_w] = crop
            cv2.putText(row, tag, (x0 + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col_bgr, 1, cv2.LINE_AA)
        rows.append(row)

    sheet = np.vstack(rows)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5s Shot 04 wide-chamber EbSynth motion-fidelity benchmark on CPU.")
    parser.add_argument(
        "--original-video",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"),
    )
    parser.add_argument(
        "--v2-video",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/funeral_reconstructed_30s_1920x808.mp4"),
    )
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/keyframes"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-05-motion-wide-5s"),
    )
    parser.add_argument("--work-width", type=int, default=640)
    parser.add_argument("--pm-iters", type=int, default=4)
    parser.add_argument("--stabilize-static-architecture", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temporal-consistency", type=float, default=0.28)
    args = parser.parse_args()

    t0 = time.perf_counter()
    start_frame = 576  # 24.000s
    end_frame = 695    # 28.958s (120 frames = exact 5.000s)
    ctx_start = 560    # Nearest preceding Shot 04 Nano Banana keyframe
    ctx_end = 719      # Nearest following Shot 04 Nano Banana keyframe
    kf_global_indices = [560, 612, 666, 719]

    print("Loading original workprint and v2 reconstruction...")
    orig_raw = _read_video_frames(args.original_video)
    v2_all = _read_video_frames(args.v2_video)
    y0, y1 = detect_fixed_widescreen_crop_box(orig_raw)
    print(f"Fixed active widescreen crop: y={y0}..{y1} (h={y1 - y0})")

    # Build context workprint frames (f=560..719) resized cleanly to 1920x808
    wp_ctx = [
        cv2.resize(orig_raw[i][y0:y1, :], (1920, 808), interpolation=cv2.INTER_CUBIC)
        for i in range(ctx_start, ctx_end + 1)
    ]

    keyframes_local: dict[int, np.ndarray] = {}
    for gi in kf_global_indices:
        p = args.keyframes_dir / f"s04_f{gi:04d}_238.png"
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Missing preserved Shot 04 keyframe: {p}")
        keyframes_local[gi - ctx_start] = cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4)

    out_local_indices = list(range(start_frame - ctx_start, end_frame - ctx_start + 1))
    print(
        f"Running CPU EbSynth-style multi-scale guided PatchMatch on f={start_frame}..{end_frame} "
        f"({len(out_local_indices)} frames, work_width={args.work_width}, pm_iters={args.pm_iters})..."
    )

    cfg = EbSynthConfig(
        work_width=args.work_width,
        pyramid_scales=(0.25, 0.5, 1.0),
        patch_size=5,
        pm_iters=args.pm_iters,
        stabilize_static_architecture=bool(args.stabilize_static_architecture),
        temporal_consistency_strength=float(args.temporal_consistency),
    )
    eb_frames, diag = propagate_ebsynth_sequence(
        workprint_frames=wp_ctx,
        keyframes=keyframes_local,
        config=cfg,
        anchor_idx=612 - ctx_start,
        output_indices=out_local_indices,
    )
    t_prop = time.perf_counter() - t0
    print(f"Propagation complete in {t_prop:.1f}s ({t_prop / len(eb_frames):.2f}s/frame).")

    orig_5s = [wp_ctx[i] for i in out_local_indices]
    v2_5s = [cv2.resize(v2_all[i], (1920, 808), interpolation=cv2.INTER_CUBIC) for i in range(start_frame, end_frame + 1)]
    frame_indices = list(range(start_frame, end_frame + 1))

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    eb_mp4 = out_dir / "wide_5s_ebsynth_reconstructed.mp4"
    print(f"Encoding standalone 5s EbSynth reconstruction: {eb_mp4}")
    _write_mp4_with_audio(
        frames_bgr=eb_frames,
        output_path=eb_mp4,
        fps=24,
        audio_source=args.original_video,
        audio_start_sec=start_frame / 24.0,
        audio_duration_sec=len(eb_frames) / 24.0,
    )

    print("Running per-ROI motion-fidelity audit (Original vs Current v2 vs New EbSynth)...")
    v2_audit = evaluate_motion_fidelity_rois(
        orig_frames=orig_5s,
        cand_frames=v2_5s,
        rois=SHOT04_AUDIT_ROIS,
        eval_width=640,
        frame_indices=frame_indices,
        fps=24,
    )
    eb_audit = evaluate_motion_fidelity_rois(
        orig_frames=orig_5s,
        cand_frames=eb_frames,
        rois=SHOT04_AUDIT_ROIS,
        eval_width=640,
        frame_indices=frame_indices,
        fps=24,
    )

    audit_report = {
        "window": {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_sec": start_frame / 24.0,
            "end_sec": (end_frame + 1) / 24.0,
            "frame_count": len(eb_frames),
            "fps": 24,
        },
        "diagnostics": diag,
        "runtime_seconds": round(t_prop, 2),
        "v2_summary": v2_audit["summary"],
        "ebsynth_summary": eb_audit["summary"],
        "v2_per_frame": v2_audit["per_frame"],
        "ebsynth_per_frame": eb_audit["per_frame"],
    }
    audit_json = out_dir / "motion_audit" / "shot04_motion_comparison_24_29s.json"
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    curve_png = out_dir / "motion_audit" / "shot04_motion_comparison_curves_24_29s.png"
    _render_motion_curve_chart(
        v2_audit=v2_audit,
        eb_audit=eb_audit,
        output_png=curve_png,
        keyframe_secs=[k / 24.0 for k in kf_global_indices],
    )

    inspect_png = out_dir / "motion_audit" / "inspection_frames_24_29s.png"
    _save_inspection_contact_sheet(
        orig_frames=orig_5s,
        v2_frames=v2_5s,
        eb_frames=eb_frames,
        start_frame=start_frame,
        sample_global_frames=[588, 624, 648, 682],
        output_png=inspect_png,
    )

    comp_mp4 = out_dir / "comparison_3panel_wide_5s.mp4"
    print(f"Building 3-panel 5s comparison video: {comp_mp4}")
    comp_meta = build_three_panel_comparison_video(
        orig_frames=orig_5s,
        current_frames=v2_5s,
        new_frames=eb_frames,
        output_path=comp_mp4,
        fps=24,
        panel_width=640,
        labels=(
            "1. ORIGINAL WORKPRINT",
            "2. CURRENT v2 RECONSTRUCTION",
            "3. NEW SOURCE-DRIVEN EBSYNTH",
        ),
        zoom_roi=SHOT04_ZOOM_ROI,
        start_frame_index=start_frame,
        audio_source_path=args.original_video,
        audio_start_sec=start_frame / 24.0,
        audio_duration_sec=len(eb_frames) / 24.0,
    )

    print("\n=== MOTION FIDELITY SUMMARY (24.0s - 29.0s, f=576..695) ===")
    for roi in SHOT04_AUDIT_ROIS:
        sv = v2_audit["summary"][roi]
        se = eb_audit["summary"][roi]
        print(
            f"{roi:20s} | orig={sv['orig_mean_speed_px']:.3f} | "
            f"v2={sv['cand_mean_speed_px']:.3f} (ratio={sv['speed_ratio_cand_over_orig']:.2f}, cos={sv['mean_flow_cosine_sim']:+.2f}, corr={sv['temporal_speed_corr']:+.2f}) | "
            f"EbSynth={se['cand_mean_speed_px']:.3f} (ratio={se['speed_ratio_cand_over_orig']:.2f}, cos={se['mean_flow_cosine_sim']:+.2f}, corr={se['temporal_speed_corr']:+.2f})"
        )
    print(f"\nOutputs:\n  - {eb_mp4}\n  - {comp_mp4} ({comp_meta['width']}x{comp_meta['height']})\n  - {curve_png}\n  - {inspect_png}\n  - {audit_json}")


if __name__ == "__main__":
    main()
