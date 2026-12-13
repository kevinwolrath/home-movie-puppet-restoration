"""Full-bleed ECC-aligned Shot 03 (10.83s-21.04s, f=260..505) and Shot 04 (21.08s-29.96s, f=506..719)
source-performance-driven CPU EbSynth reconstruction, calibrated QC, and 30-second assembly runner.

Key architectural improvements over legacy v2:
  - Shot 03: Fits exact ECC affine transform (cc~0.9998) from original-30s.mp4 -> full-bleed Cloud Exp 01/02
    active 2.38:1 canvas (removing VHS left/right black overscan and eliminating the 17.9% horizontal
    scale mismatch between f=336/360/384 and f=420/456/480/505!). Uses newly aligned f=296 keyframe +
    exposure-normalized fade-in workprint guides + genuine CPU EbSynth guided PatchMatch (zero rigid gliding!).
  - Shot 04: Uses smooth camera-tracked static-architecture plate (excluding all moving puppets, shadows,
    disoccluded pedestals, and live flames) + smooth keyframe boundary envelope + occlusion-aware workprint
    flow-guided temporal consistency filtering.
  - Preserves Shot 01 exact 1080p master reuse + fade-out, Shot 02 editorial black, and untouched original audio.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from puppet_restore.ebsynth_propagator import (
    EbSynthConfig,
    apply_multiframe_flow_detail_stabilizer,
    build_three_panel_comparison_video,
    propagate_ebsynth_sequence,
    reconstruct_practical_35mm_fire_zone,
)
from puppet_restore.hybrid_reconstruct_30s import (
    apply_fade_envelope,
    compute_workprint_fade_envelope,
    detect_fixed_widescreen_crop_box,
)
from puppet_restore.video_qc_engine import (
    render_qc_diagnostic_sheets,
    run_video_qc,
    score_against_calibration,
)

SHOT03_FG_ROIS = {
    "skekzok_and_bier": (180, 80, 1260, 790),
    "rear_and_gourmand": (1080, 120, 1880, 790),
}
SHOT03_BG_ROIS = {
    "stone_corridor_upper": (200, 16, 1720, 130),
}
SHOT03_ZOOM_ROI = (0, 60, 1920, 790)

SHOT04_FG_ROIS = {
    "front_pallbearers": (720, 380, 1230, 690),
    "rear_pallbearers": (430, 390, 740, 670),
    "trailing_attendant": (260, 410, 460, 660),
    "golden_ornamentalist_right": (1250, 320, 1780, 760),
    "brazier_left": (110, 290, 260, 470),
}
SHOT04_BG_ROIS = {
    "static_bg_wall": (620, 50, 1280, 240),
}
SHOT04_ZOOM_ROI = (100, 270, 1820, 750)


def _read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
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
        raise RuntimeError(f"ffmpeg encode failed: {err.decode('utf-8', errors='replace')}")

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


def _fit_shot03_fullbleed_ecc(wp360_1920: np.ndarray, exp02_orig360_path: Path) -> np.ndarray:
    """Fit exact 1920x808 affine transform mapping original-30s active frame -> full-bleed Cloud Exp 01/02 canvas."""
    exp360 = cv2.imread(str(exp02_orig360_path))
    if exp360 is None:
        raise FileNotFoundError(f"Missing exp02 original reference frame: {exp02_orig360_path}")
    g_wp = cv2.cvtColor(cv2.resize(wp360_1920, (640, 269)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_exp = cv2.cvtColor(cv2.resize(exp360, (640, 269)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    m_init = np.eye(2, 3, dtype=np.float32)
    cc, m_fit = cv2.findTransformECC(
        g_wp,
        g_exp,
        m_init,
        cv2.MOTION_AFFINE,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
    )
    m_small = np.asarray(m_fit, dtype=np.float32)
    print(f"Shot 03 ECC affine fit (orig-30s -> full-bleed Exp01/02): cc={cc:.5f}")
    sx, sy = 1920.0 / 640.0, 808.0 / 269.0
    m_full = m_small.copy()
    m_full[0, 1] *= sx / sy
    m_full[1, 0] *= sy / sx
    m_full[0, 2] *= sx
    m_full[1, 2] *= sy
    return m_full


def _warp_to_fullbleed(img_1920: np.ndarray, m_full: np.ndarray) -> np.ndarray:
    return np.asarray(
        cv2.warpAffine(img_1920, m_full, (1920, 808), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE),
        dtype=np.uint8,
    )


def _normalize_fade_in_guides(
    wp_shot: list[np.ndarray],
    *,
    fade_end_local: int,
    ref_local: int,
) -> list[np.ndarray]:
    """Boost dim fade-in guide frames smoothly to match reference luminance so PatchMatch tracks silhouettes down to black."""
    ref_luma = max(15.0, float(wp_shot[ref_local].mean()))
    out = [f.copy() for f in wp_shot]
    for i in range(fade_end_local):
        m = float(wp_shot[i].mean())
        if m < 3.0:
            continue
        gain = min(5.5, ref_luma / m)
        out[i] = np.clip(wp_shot[i].astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-bleed CPU EbSynth reconstruction on Shot 03 and/or Shot 04 and assemble 30s.")
    parser.add_argument("--mode", choices=["shot03", "shot04", "polish", "shot03_polish", "assemble30s"], required=True)
    parser.add_argument("--work-width", type=int, default=640)
    parser.add_argument("--pm-iters", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("projects/puppet-theatre/outputs/cloud-exp-06-autonomous-30s"),
    )
    args = parser.parse_args()

    orig_30s_path = Path("projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4")
    v2_30s_path = Path("projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/funeral_reconstructed_30s_1920x808.mp4")
    smoke06_30s_path = Path("projects/puppet-theatre/outputs/smoke-06-funeral/reconstructed-30s.mp4")
    kf_dir = Path("projects/puppet-theatre/outputs/cloud-exp-04-funeral-30s/keyframes")
    exp02_orig360 = next(Path("projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency").rglob("original_001208_f0360.png"))
    cal_path = Path("projects/puppet-theatre/outputs/qc-calibration-and-reviews/qc_calibration_and_shot04_round1.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))["calibration"]

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_orig = _read_frames(orig_30s_path)
    y0, y1 = detect_fixed_widescreen_crop_box(raw_orig)
    wp_all = [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_CUBIC) for f in raw_orig]

    if args.mode == "shot03":
        t0 = time.perf_counter()
        m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)

        # Warp Shot 03 workprint frames f=260..505 cleanly into full-bleed Exp01/02 canvas
        s03_start, s03_end = 260, 505
        wp_s03 = [_warp_to_fullbleed(wp_all[i], m_full) for i in range(s03_start, s03_end + 1)]
        fade_env = compute_workprint_fade_envelope(wp_s03, reference_index=300 - s03_start)
        wp_s03_guides = _normalize_fade_in_guides(wp_s03, fade_end_local=300 - s03_start, ref_local=300 - s03_start)

        # Load all 8 Shot 03 keyframes: 336/360/384 untouched full-bleed Exp01/02; 296/420/456/480/505 warped via m_full!
        kfs_fullbleed: dict[int, np.ndarray] = {}
        untouched = {
            336: Path("projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency/cloud_exp_02_001207_nano_banana_cropped_238.png"),
            360: Path("projects/puppet-theatre/outputs/cloud-exp-01-funeral-google/cloud_exp_01_nano_banana_cropped_238.png"),
            384: Path("projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency/cloud_exp_02_001209_nano_banana_cropped_238.png"),
        }
        needs_warp = {
            296: kf_dir / "s03_f0296_aligned_238.png",
            420: kf_dir / "s03_f0420_238.png",
            456: kf_dir / "s03_f0456_238.png",
            480: kf_dir / "s03_f0480_238.png",
            505: kf_dir / "s03_f0505_238.png",
        }
        for gi, p in untouched.items():
            im = cv2.imread(str(p))
            if im is None:
                raise FileNotFoundError(str(p))
            kfs_fullbleed[gi - s03_start] = cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4)
        for gi, p in needs_warp.items():
            im = cv2.imread(str(p))
            if im is None:
                raise FileNotFoundError(str(p))
            kfs_fullbleed[gi - s03_start] = _warp_to_fullbleed(
                cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4),
                m_full,
            )

        cfg = EbSynthConfig(
            work_width=args.work_width,
            pyramid_scales=(0.25, 0.5, 1.0),
            patch_size=5,
            pm_iters=args.pm_iters,
            w_raw_luma=2.6,
            w_temp=2.2,
            pos_radius_px=26.0,
            random_search_hysteresis=0.92,
            stabilize_static_architecture=False,  # Tracking dolly shot! Never freeze moving stone walls!
            preserve_workprint_flames=True,
            temporal_consistency_strength=0.42,
            temporal_photo_sigma=18.0,
            lab_harmonize_strength=0.65,
        )
        print(f"Running CPU EbSynth PatchMatch on Shot 03 (f={s03_start}..{s03_end}, {len(wp_s03)} frames, 8 aligned keyframes)...")
        s03_frames, diag = propagate_ebsynth_sequence(
            workprint_frames=wp_s03_guides,
            keyframes=kfs_fullbleed,
            config=cfg,
            anchor_idx=360 - s03_start,
        )
        # Re-apply exact original workprint fade-in curve over f=260..300
        s03_frames = apply_fade_envelope(s03_frames, fade_env, start_idx=0, end_idx=300 - s03_start)
        elapsed = time.perf_counter() - t0
        print(f"Shot 03 complete in {elapsed:.1f}s ({elapsed / len(s03_frames):.2f}s/frame).")

        s03_mp4 = out_dir / "shot03_ebsynth_1920x808.mp4"
        _write_mp4_with_audio(
            frames_bgr=s03_frames,
            output_path=s03_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=s03_start / 24.0,
            audio_duration_sec=len(s03_frames) / 24.0,
        )

        # Calibrated QC on BOTH previously rejected Shot 03 windows: Early (10.8-14s, f=275..336) & Mid (14-21s, f=336..505)
        qc_early = run_video_qc(
            orig_frames=wp_s03[275 - s03_start : 337 - s03_start],
            cand_frames=s03_frames[275 - s03_start : 337 - s03_start],
            foreground_rois=SHOT03_FG_ROIS,
            background_rois=SHOT03_BG_ROIS,
            keyframe_indices=[296, 336],
            start_frame_index=275,
        )
        qc_mid = run_video_qc(
            orig_frames=wp_s03[336 - s03_start : 506 - s03_start],
            cand_frames=s03_frames[336 - s03_start : 506 - s03_start],
            foreground_rois=SHOT03_FG_ROIS,
            background_rois=SHOT03_BG_ROIS,
            keyframe_indices=[360, 384, 420, 456, 480],
            start_frame_index=336,
        )
        sheets_early = render_qc_diagnostic_sheets(
            orig_frames=wp_s03[275 - s03_start : 337 - s03_start],
            cand_frames=s03_frames[275 - s03_start : 337 - s03_start],
            qc_report=qc_early,
            output_dir=out_dir / "qc_shot03" / "early_108_14s",
            candidate_label="Candidate S03-Early",
            zoom_roi=SHOT03_ZOOM_ROI,
            keyframe_indices=[296],
        )
        sheets_mid = render_qc_diagnostic_sheets(
            orig_frames=wp_s03[336 - s03_start : 506 - s03_start],
            cand_frames=s03_frames[336 - s03_start : 506 - s03_start],
            qc_report=qc_mid,
            output_dir=out_dir / "qc_shot03" / "mid_14_21s",
            candidate_label="Candidate S03-Mid",
            zoom_roi=SHOT03_ZOOM_ROI,
            keyframe_indices=[360, 384, 420, 456, 480],
        )
        s03_report = {
            "runtime_seconds": round(elapsed, 2),
            "diagnostics": diag,
            "qc_early": qc_early,
            "qc_early_score": score_against_calibration(qc_early, cal),
            "qc_mid": qc_mid,
            "qc_mid_score": score_against_calibration(qc_mid, cal),
            "sheets_early": sheets_early,
            "sheets_mid": sheets_mid,
        }
        (out_dir / "qc_shot03" / "shot03_qc_report.json").write_text(json.dumps(s03_report, indent=2), encoding="utf-8")
        print("\n=== SHOT 03 CALIBRATED QC SUMMARY ===")
        print("Early (10.8-14s):", json.dumps(qc_early["headline"], indent=2))
        print("Early rigid_gliding_suspected:", qc_early["fg_bg_separation"]["rigid_gliding_suspected"])
        print("Mid   (14-21s)  :", json.dumps(qc_mid["headline"], indent=2))
        print("Mid   rigid_gliding_suspected:", qc_mid["fg_bg_separation"]["rigid_gliding_suspected"])

    elif args.mode == "shot04":
        t0 = time.perf_counter()
        s04_start, s04_end = 506, 719
        wp_s04 = wp_all[s04_start : s04_end + 1]
        del raw_orig, wp_all
        kfs_s04: dict[int, np.ndarray] = {}
        # Use 7 spotless, scythe-free, pixel-locked keyframes (dropping old f=506 scythe & hallucinated f=666 pedestal;
        # f=586_r2 & f=612_r2 have scythe deterministically cleaned; f=639 is spotless anchor; f=692_r2 & f=719_r2 lock tail!)
        shot04_kf_indices = [533, 560, 586, 612, 639, 692, 719]
        for gi in shot04_kf_indices:
            p_r2 = kf_dir / f"s04_f{gi:04d}_r2_238.png"
            p = p_r2 if p_r2.exists() else (kf_dir / f"s04_f{gi:04d}_238.png")
            im = cv2.imread(str(p))
            if im is None:
                raise FileNotFoundError(str(p))
            kfs_s04[gi - s04_start] = cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4)

        cfg = EbSynthConfig(
            work_width=args.work_width,
            pyramid_scales=(0.25, 0.5, 1.0),
            patch_size=5,
            pm_iters=args.pm_iters,
            w_raw_luma=2.6,
            w_temp=2.6,
            pos_radius_px=26.0,
            random_search_hysteresis=0.92,
            stabilize_static_architecture=True,
            preserve_workprint_flames=True,
            temporal_consistency_strength=0.52,
            temporal_photo_sigma=18.0,
            lab_harmonize_strength=0.65,
        )
        print(f"Running CPU EbSynth PatchMatch on FULL Shot 04 R9 (f={s04_start}..{s04_end}, {len(wp_s04)} frames, {len(shot04_kf_indices)} spotless keyframes)...")
        s04_frames, diag = propagate_ebsynth_sequence(
            workprint_frames=wp_s04,
            keyframes=kfs_s04,
            config=cfg,
            anchor_idx=639 - s04_start,
        )
        print("Applying crisp 5-frame HF temporal stabilization to Shot 04 R9...")
        s04_frames = apply_multiframe_flow_detail_stabilizer(
            cand_frames=s04_frames,
            workprint_frames=wp_s04,
            flow_width=640,
            w1=0.65,
            w2=0.35,
            photo_sigma=28.0,
            preserve_flames=True,
            film_highlight_rolloff=0.06,
        )
        elapsed = time.perf_counter() - t0
        print(f"Full Shot 04 R9 complete in {elapsed:.1f}s ({elapsed / len(s04_frames):.2f}s/frame).")

        s04_mp4 = out_dir / "shot04_ebsynth_1920x808.mp4"
        _write_mp4_with_audio(
            frames_bgr=s04_frames,
            output_path=s04_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=s04_start / 24.0,
            audio_duration_sec=len(s04_frames) / 24.0,
        )

        # Full zero-blind-spot QC for Shot 04 R9 across early (21-24s), mid (24-29s), and tail (29-30s)
        s04_qc_dir = out_dir / "qc_final_review" / "shot04_r9"
        s04_qc_dir.mkdir(parents=True, exist_ok=True)
        qc_early_21_24 = run_video_qc(
            orig_frames=wp_s04[0:70],
            cand_frames=s04_frames[0:70],
            foreground_rois=SHOT04_FG_ROIS,
            background_rois=SHOT04_BG_ROIS,
            keyframe_indices=[533, 560],
            start_frame_index=506,
        )
        qc_24_29 = run_video_qc(
            orig_frames=wp_s04[576 - s04_start : 696 - s04_start],
            cand_frames=s04_frames[576 - s04_start : 696 - s04_start],
            foreground_rois=SHOT04_FG_ROIS,
            background_rois=SHOT04_BG_ROIS,
            keyframe_indices=[586, 612, 639, 692],
            start_frame_index=576,
        )
        qc_full = run_video_qc(
            orig_frames=wp_s04,
            cand_frames=s04_frames,
            foreground_rois=SHOT04_FG_ROIS,
            background_rois=SHOT04_BG_ROIS,
            keyframe_indices=[533, 560, 586, 612, 639, 692],
            start_frame_index=506,
        )
        sheets_24_29 = render_qc_diagnostic_sheets(
            orig_frames=wp_s04[576 - s04_start : 696 - s04_start],
            cand_frames=s04_frames[576 - s04_start : 696 - s04_start],
            qc_report=qc_24_29,
            output_dir=s04_qc_dir / "window_24_29s",
            candidate_label="Candidate S04-R9",
            zoom_roi=SHOT04_ZOOM_ROI,
            keyframe_indices=[586, 612, 639, 692],
        )
        sheets_early = render_qc_diagnostic_sheets(
            orig_frames=wp_s04[0:70],
            cand_frames=s04_frames[0:70],
            qc_report=qc_early_21_24,
            output_dir=s04_qc_dir / "window_21_24s",
            candidate_label="Candidate S04-R9-Early",
            zoom_roi=SHOT04_ZOOM_ROI,
            keyframe_indices=[533, 560],
        )
        qc_tail = run_video_qc(
            orig_frames=wp_s04[696 - s04_start : 720 - s04_start],
            cand_frames=s04_frames[696 - s04_start : 720 - s04_start],
            foreground_rois=SHOT04_FG_ROIS,
            background_rois=SHOT04_BG_ROIS,
            start_frame_index=696,
        )
        sheets_tail = render_qc_diagnostic_sheets(
            orig_frames=wp_s04[696 - s04_start : 720 - s04_start],
            cand_frames=s04_frames[696 - s04_start : 720 - s04_start],
            qc_report=qc_tail,
            output_dir=s04_qc_dir / "window_29_30s",
            candidate_label="Candidate S04-R9-Tail",
            zoom_roi=SHOT04_ZOOM_ROI,
        )

        # Targeted high-res inspection strips covering f=604..609 (no scythe!), f=664..669 (open floor!), f=690..695, f=714..719
        def _s04_strip(g_start: int, g_end: int, title: str) -> np.ndarray:
            rx0, ry0, rx1, ry1 = SHOT04_ZOOM_ROI
            tw_c, th_c, gap = 320, 145, 4
            cols_s = g_end - g_start + 1
            canvas = np.full((28 + (th_c + 22) * 2 + gap, cols_s * tw_c + (cols_s - 1) * gap, 3), 18, dtype=np.uint8)
            cv2.putText(canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 240), 1, cv2.LINE_AA)
            for ci, gf in enumerate(range(g_start, g_end + 1)):
                x0 = ci * (tw_c + gap)
                li = gf - s04_start
                o = cv2.resize(wp_s04[li][ry0:ry1, rx0:rx1], (tw_c, th_c), interpolation=cv2.INTER_CUBIC)
                c = cv2.resize(s04_frames[li][ry0:ry1, rx0:rx1], (tw_c, th_c), interpolation=cv2.INTER_CUBIC)
                canvas[50 : 50 + th_c, x0 : x0 + tw_c] = o
                cv2.putText(canvas, f"ORIG f={gf}", (x0 + 6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 220, 80), 1, cv2.LINE_AA)
                y2 = 50 + th_c + gap
                canvas[y2 + 22 : y2 + 22 + th_c, x0 : x0 + tw_c] = c
                cv2.putText(canvas, f"S04-R9 f={gf}", (x0 + 6, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 235, 160), 1, cv2.LINE_AA)
            return canvas

        sep4 = np.full((8, 320 * 6 + 4 * 5, 3), 12, dtype=np.uint8)
        cv2.imwrite(
            str(s04_qc_dir / "shot04_r9_targeted_all_windows.png"),
            np.vstack([
                _s04_strip(604, 609, "SHOT 04 R9 SCYTHE CHECK f=604..609 (clean straight pole)"),
                sep4,
                _s04_strip(664, 669, "SHOT 04 R9 OPEN FLOOR CHECK f=664..669 (no phantom pedestal, intact stand)"),
                sep4,
                _s04_strip(690, 695, "SHOT 04 R9 PEDESTAL + TALL SKEKEKT + RIGHT STAND f=690..695"),
                sep4,
                _s04_strip(714, 719, "SHOT 04 R9 FINAL TAIL + SKEKEKT LOCK f=714..719"),
            ]),
        )

        s04_report = {
            "runtime_seconds": round(elapsed, 2),
            "diagnostics": diag,
            "qc_early_21_24": qc_early_21_24,
            "qc_24_29": qc_24_29,
            "qc_24_29_score": score_against_calibration(qc_24_29, cal),
            "qc_tail_29_30": qc_tail,
            "qc_full": qc_full,
            "qc_full_score": score_against_calibration(qc_full, cal),
            "sheets_24_29": sheets_24_29,
            "sheets_early": sheets_early,
            "sheets_tail": sheets_tail,
        }
        (s04_qc_dir / "shot04_r9_qc_report.json").write_text(json.dumps(s04_report, indent=2), encoding="utf-8")
        print("\n=== SHOT 04 (R4 8-KF UNTHROTTLED) CALIBRATED QC SUMMARY ===")
        print("21-24s early :", json.dumps(qc_early_21_24["headline"], indent=2))
        print("24-29s window:", json.dumps(qc_24_29["headline"], indent=2))
        print("Full 21-30s  :", json.dumps(qc_full["headline"], indent=2))

    elif args.mode == "polish":
        # Fast 5-frame occlusion-aware flow detail stabilization + enclosed-smoke flame veil on Shot 03 & Shot 04
        import shutil

        m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)
        wp_s03 = [_warp_to_fullbleed(wp_all[i], m_full) for i in range(260, 506)]
        wp_s04 = wp_all[506:720]

        def _strip_pair(
            wp_list: list[np.ndarray],
            cand_list: list[np.ndarray],
            shot_start: int,
            g_start: int,
            g_end: int,
            title: str,
            label: str,
            crop_roi: tuple[int, int, int, int] | None = None,
        ) -> np.ndarray:
            cols = g_end - g_start + 1
            tw = 320
            if crop_roi is not None:
                x0c, y0c, x1c, y1c = crop_roi
                th = max(64, round(tw * (y1c - y0c) / float(x1c - x0c)))
            else:
                x0c, y0c, x1c, y1c = 0, 0, 1920, 808
                th = 135
            gap = 4
            canvas = np.full((28 + (th + 22) * 2 + gap, cols * tw + (cols - 1) * gap, 3), 18, dtype=np.uint8)
            cv2.putText(canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 240), 1, cv2.LINE_AA)
            for ci, gf in enumerate(range(g_start, g_end + 1)):
                x0 = ci * (tw + gap)
                li = gf - shot_start
                o = cv2.resize(wp_list[li][y0c:y1c, x0c:x1c], (tw, th), interpolation=cv2.INTER_CUBIC)
                c = cv2.resize(cand_list[li][y0c:y1c, x0c:x1c], (tw, th), interpolation=cv2.INTER_CUBIC)
                canvas[28 + 22 : 28 + 22 + th, x0 : x0 + tw] = o
                cv2.putText(canvas, f"ORIG f={gf} ({gf/24:.2f}s)", (x0 + 6, 28 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 220, 80), 1, cv2.LINE_AA)
                y2 = 28 + th + 22 + gap
                canvas[y2 + 22 : y2 + 22 + th, x0 : x0 + tw] = c
                cv2.putText(canvas, f"{label} f={gf}", (x0 + 6, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 235, 160), 1, cv2.LINE_AA)
            return canvas

        # 1. Polish Shot 03 (from preserved R2 raw PatchMatch output so we never double-filter!)
        r2_s03_src = out_dir / "r2_shot03_preserved" / "shot03_ebsynth_1920x808.mp4"
        s03_mp4 = out_dir / "shot03_ebsynth_1920x808.mp4"
        r3_bak = out_dir / "r3_shot03_preserved"
        r3_bak.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s03_mp4, r3_bak / "shot03_ebsynth_1920x808.mp4")

        print("Polishing Shot 03 -> R4 (enclosed-smoke flame veil + 5-frame HF specular stabilization)...")
        s03_src = _read_frames(r2_s03_src if r2_s03_src.exists() else s03_mp4)
        s03_r4 = apply_multiframe_flow_detail_stabilizer(
            cand_frames=s03_src,
            workprint_frames=wp_s03,
            flow_width=640,
            w1=0.58,
            w2=0.30,
            photo_sigma=28.0,
            preserve_flames=True,
            film_highlight_rolloff=0.18,
        )
        # NOTE: r2_s03_src ALREADY has the exact 1x workprint fade-in curve applied on f=260..300;
        # do NOT apply apply_fade_envelope a second time (which previously squared the fade gain on f=268..273!).
        # Only enforce exact pure black on frames where original workprint itself is pure black (mean < 1.0).
        for fi_local in range(20):
            if float(wp_s03[fi_local].mean()) < 1.0:
                s03_r4[fi_local] = np.zeros_like(s03_r4[fi_local])
        _write_mp4_with_audio(
            frames_bgr=s03_r4,
            output_path=s03_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=260 / 24.0,
            audio_duration_sec=246 / 24.0,
        )

        # 2. Polish Shot 04 (from R5 -> R6, preserving R5 safely)
        s04_mp4 = out_dir / "shot04_ebsynth_1920x808.mp4"
        r5_bak = out_dir / "r5_shot04_preserved"
        r5_bak.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s04_mp4, r5_bak / "shot04_ebsynth_1920x808.mp4")

        print("Polishing Shot 04 -> R6 (5-frame HF detail stabilization + clean flow-warped QC)...")
        s04_src = _read_frames(s04_mp4)
        s04_r6 = apply_multiframe_flow_detail_stabilizer(
            cand_frames=s04_src,
            workprint_frames=wp_s04,
            flow_width=640,
            w1=0.55,
            w2=0.28,
            photo_sigma=24.0,
            preserve_flames=True,
            film_highlight_rolloff=0.10,
        )
        _write_mp4_with_audio(
            frames_bgr=s04_r6,
            output_path=s04_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=506 / 24.0,
            audio_duration_sec=214 / 24.0,
        )

        # Full zero-blind-spot QC for Shot 03 R4
        qc_s03_e = run_video_qc(orig_frames=wp_s03[15:77], cand_frames=s03_r4[15:77], foreground_rois=SHOT03_FG_ROIS, background_rois=SHOT03_BG_ROIS, keyframe_indices=[296, 336], start_frame_index=275)
        qc_s03_m = run_video_qc(orig_frames=wp_s03[76:246], cand_frames=s03_r4[76:246], foreground_rois=SHOT03_FG_ROIS, background_rois=SHOT03_BG_ROIS, keyframe_indices=[360, 384, 420, 456, 480], start_frame_index=336)
        s03_dir = out_dir / "qc_final_review" / "shot03_r4"
        render_qc_diagnostic_sheets(orig_frames=wp_s03[15:77], cand_frames=s03_r4[15:77], qc_report=qc_s03_e, output_dir=s03_dir / "early_108_14s", candidate_label="Candidate S03-R4", zoom_roi=SHOT03_ZOOM_ROI, keyframe_indices=[296])
        render_qc_diagnostic_sheets(orig_frames=wp_s03[76:246], cand_frames=s03_r4[76:246], qc_report=qc_s03_m, output_dir=s03_dir / "mid_14_21s", candidate_label="Candidate S03-R4", zoom_roi=SHOT03_ZOOM_ROI, keyframe_indices=[360, 384, 420, 456, 480])

        # Targeted zero-blind-spot strips for Shot 03: fade-in f=268..273, flame f=326..331, spike window f=405..410, f=460..465
        sep = np.full((8, 320 * 6 + 4 * 5, 3), 12, dtype=np.uint8)
        s03_targeted = np.vstack([
            _strip_pair(wp_s03, s03_r4, 260, 268, 273, "SHOT 03 FADE-IN HEAD f=268..273", "S03-R4"),
            sep,
            _strip_pair(wp_s03, s03_r4, 260, 326, 331, "SHOT 03 FLAME-SMOKE CHECK f=326..331 (f=329)", "S03-R4"),
            sep,
            _strip_pair(wp_s03, s03_r4, 260, 405, 410, "SHOT 03 FLAME-EXIT / SPIKE WINDOW f=405..410", "S03-R4"),
            sep,
            _strip_pair(wp_s03, s03_r4, 260, 460, 465, "SHOT 03 MID SPECULAR CHECK f=460..465", "S03-R4"),
        ])
        cv2.imwrite(str(s03_dir / "shot03_targeted_all_windows.png"), s03_targeted)

        # Full zero-blind-spot QC for Shot 04 R6
        qc_s04_e = run_video_qc(orig_frames=wp_s04[0:70], cand_frames=s04_r6[0:70], foreground_rois=SHOT04_FG_ROIS, background_rois=SHOT04_BG_ROIS, keyframe_indices=[533, 560], start_frame_index=506)
        qc_s04_m = run_video_qc(orig_frames=wp_s04[70:190], cand_frames=s04_r6[70:190], foreground_rois=SHOT04_FG_ROIS, background_rois=SHOT04_BG_ROIS, keyframe_indices=[586, 612, 639, 666], start_frame_index=576)
        qc_s04_t = run_video_qc(orig_frames=wp_s04[190:214], cand_frames=s04_r6[190:214], foreground_rois=SHOT04_FG_ROIS, background_rois=SHOT04_BG_ROIS, start_frame_index=696)
        s04_dir = out_dir / "qc_final_review" / "shot04_r6"
        render_qc_diagnostic_sheets(orig_frames=wp_s04[0:70], cand_frames=s04_r6[0:70], qc_report=qc_s04_e, output_dir=s04_dir / "early_21_24s", candidate_label="Candidate S04-R6", zoom_roi=SHOT04_ZOOM_ROI, keyframe_indices=[533, 560])
        render_qc_diagnostic_sheets(orig_frames=wp_s04[70:190], cand_frames=s04_r6[70:190], qc_report=qc_s04_m, output_dir=s04_dir / "mid_24_29s", candidate_label="Candidate S04-R6", zoom_roi=SHOT04_ZOOM_ROI, keyframe_indices=[586, 612, 639, 666])
        render_qc_diagnostic_sheets(orig_frames=wp_s04[190:214], cand_frames=s04_r6[190:214], qc_report=qc_s04_t, output_dir=s04_dir / "tail_29_30s", candidate_label="Candidate S04-R6", zoom_roi=SHOT04_ZOOM_ROI)

        s04_targeted = np.vstack([
            _strip_pair(wp_s04, s04_r6, 506, 520, 525, "SHOT 04 EARLY CHECK f=520..525", "S04-R6", SHOT04_ZOOM_ROI),
            np.full((8, 320 * 6 + 4 * 5, 3), 12, dtype=np.uint8),
            _strip_pair(wp_s04, s04_r6, 506, 664, 669, "SHOT 04 BOUNDARY CHECK f=664..669", "S04-R6", SHOT04_ZOOM_ROI),
            np.full((8, 320 * 6 + 4 * 5, 3), 12, dtype=np.uint8),
            _strip_pair(wp_s04, s04_r6, 506, 690, 695, "SHOT 04 PEDESTAL + GOLDEN SKEKSIS f=690..695", "S04-R6", SHOT04_ZOOM_ROI),
        ])
        cv2.imwrite(str(s04_dir / "shot04_targeted_all_windows.png"), s04_targeted)

        summary = {
            "shot03_r4_early": qc_s03_e["headline"],
            "shot03_r4_mid": qc_s03_m["headline"],
            "shot04_r6_early": qc_s04_e["headline"],
            "shot04_r6_mid_24_29s": qc_s04_m["headline"],
            "shot04_r6_tail_29_30s": qc_s04_t["headline"],
        }
        (out_dir / "qc_final_review" / "final_polish_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== FINAL POLISH CALIBRATED QC SUMMARY ===")
        print(json.dumps(summary, indent=2))

    elif args.mode == "shot03_polish":
        # Unified Shot 03 polish from clean R5 (pre-fire-LUT) source:
        # 1. Gentle s03_f0296 exposure match to s03_f0336 (eliminates dim->bright litter jump)
        # 2. Smooth far-left carrying-pole vertical alignment on f=265..335 (fixes s03_f0296 -23px pole tip)
        # 3. Unified photographic 1982 tungsten-gold fire-zone reconstruction across f=272..367 with fade-in
        #    normalization, full upper smoke-plume hysteresis, and horizontal VHS splice-bar repair (f=320-321)
        m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)
        wp_s03 = [_warp_to_fullbleed(wp_all[i], m_full) for i in range(260, 506)]
        del raw_orig, wp_all  # Free ~8 GB RAM before full-res Shot 03 stabilization & fire pass!
        fade_env = compute_workprint_fade_envelope(wp_s03, reference_index=300 - 260)

        s03_mp4 = out_dir / "shot03_ebsynth_1920x808.mp4"
        # Start from crisp raw PatchMatch output (r2_shot03_preserved) so we apply ONLY ONE stabilization pass
        # (never double-smoothing or double-blooming ornate gold brocade & cool pewter bier scrollwork on f=420..505!)
        r2_path = out_dir / "r2_shot03_preserved" / "shot03_ebsynth_1920x808.mp4"
        s03_pol = [f.copy() for f in _read_frames(r2_path if r2_path.exists() else s03_mp4)]

        # 1. Gentle exposure match on f=260..336
        for li in range(336 - 260):
            if li <= 36:
                g_exp = 1.12
            else:
                u = (li - 36) / float(76 - 36)
                g_exp = 1.0 + 0.12 * 0.5 * (1.0 + np.cos(np.pi * u))
            s03_pol[li] = np.clip(s03_pol[li].astype(np.float32) * g_exp + 0.5, 0.0, 255.0).astype(np.uint8)

        # 2. Align far-left carrying pole vertical tilt on f=265..335 (extrapolate clean f=296 tilt into dim fade-in!)
        raw_dy = np.zeros(78, dtype=np.float32)
        valid_mask = np.zeros(78, dtype=bool)
        for li in range(26, 76):  # f=286..335 (high-contrast pole visibility)
            o_prof = wp_s03[li][460:640, 10:170].mean(axis=(1, 2)).astype(np.float32)
            c_prof = s03_pol[li][460:640, 10:170].mean(axis=(1, 2)).astype(np.float32)
            o_prof -= o_prof.mean()
            c_prof -= c_prof.mean()
            if np.std(o_prof) > 2.5 and np.std(c_prof) > 2.5:
                best_s, best_cc = 0.0, -1e9
                for s in range(-28, 35):
                    if s >= 0:
                        a, b = o_prof[s:], c_prof[: len(c_prof) - s]
                    else:
                        a, b = o_prof[: len(o_prof) + s], c_prof[-s:]
                    cc = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
                    if cc > best_cc:
                        best_cc = cc
                        best_s = float(s)
                if best_cc > 0.5:
                    raw_dy[li] = best_s
                    valid_mask[li] = True

        # Backfill dim fade-in frames (f=260..295) with earliest clean full-visibility pole tilt (~23px)
        first_valid = int(np.argmax(valid_mask)) if np.any(valid_mask) else 36
        ref_pole_dy = float(np.median(raw_dy[first_valid : min(first_valid + 10, 76)])) if np.any(valid_mask) else 0.0
        for li in range(first_valid):
            raw_dy[li] = ref_pole_dy
        for li in range(first_valid, 76):
            if not valid_mask[li]:
                raw_dy[li] = raw_dy[li - 1]

        k_t = np.array([1, 4, 9, 14, 16, 14, 9, 4, 1], dtype=np.float32)
        k_t /= k_t.sum()
        smooth_dy = np.convolve(np.pad(raw_dy, 4, mode="edge"), k_t, mode="valid")
        for li in range(62, 78):
            u = (li - 62) / 15.0
            smooth_dy[li] *= max(0.0, 0.5 * (1.0 + np.cos(np.pi * min(1.0, u))))

        print(
            "Smoothed left-pole dy (shift down px): "
            f"f290={smooth_dy[30]:.1f}, f296={smooth_dy[36]:.1f}, f310={smooth_dy[50]:.1f}, "
            f"f321={smooth_dy[61]:.1f}, f328={smooth_dy[68]:.1f}, f335={smooth_dy[75]:.1f}"
        )

        h_f, w_f = 808, 1920
        yy_full, xx_full = np.meshgrid(np.arange(h_f, dtype=np.float32), np.arange(w_f, dtype=np.float32), indexing="ij")
        wx = np.clip((480.0 - xx_full) / 480.0, 0.0, 1.0) ** 1.05
        wy = np.clip((yy_full - 420.0) / 50.0, 0.0, 1.0) * np.clip((740.0 - yy_full) / 50.0, 0.0, 1.0)
        pole_weight = (wx * wy).astype(np.float32)

        for li in range(5, 76):
            dy = float(smooth_dy[li])
            if abs(dy) > 0.4:
                map_y = np.clip(yy_full - dy * pole_weight, 0.0, h_f - 1.0).astype(np.float32)
                s03_pol[li] = cv2.remap(s03_pol[li], xx_full, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # 2b. Single crisp pass of 5-frame HF specular stabilizer (minimal highlight rolloff=0.06 so ornate brocade
        #     and weathered Skeksis beak stay razor-sharp without molten-gold bloom!)
        s03_pol = apply_multiframe_flow_detail_stabilizer(
            cand_frames=s03_pol,
            workprint_frames=wp_s03,
            flow_width=640,
            w1=0.52,
            w2=0.24,
            photo_sigma=26.0,
            preserve_flames=True,
            film_highlight_rolloff=0.06,
        )

        # 3. Unified photographic 1982 golden-amber fire reconstruction ONLY across the actual corridor brazier flame
        #    visibility window (f=272..419 -> li=12..160), leaving f=420..505 (after flame exits) 100% crisp & untouched!
        li_start, li_end = 12, 162
        f_env_slice = [float(fade_env[li]) if li < len(fade_env) else 1.0 for li in range(li_start, li_end)]
        s03_pol[li_start:li_end] = reconstruct_practical_35mm_fire_zone(
            cand_frames=s03_pol[li_start:li_end],
            workprint_frames=wp_s03[li_start:li_end],
            fade_envelope=f_env_slice,
            max_seed_y_frac=0.62,
        )
        for li in range(20):
            if float(wp_s03[li].mean()) < 1.0:
                s03_pol[li] = np.zeros_like(s03_pol[li])

        _write_mp4_with_audio(
            frames_bgr=s03_pol,
            output_path=s03_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=260 / 24.0,
            audio_duration_sec=246 / 24.0,
        )

        # Render full diagnostic suite (including f=319..322, f=375..380, f=460..465, AND f=498..505 end-of-shot strip!)
        qc_dir = out_dir / "qc_final_review" / "shot03_r10"
        qc_dir.mkdir(parents=True, exist_ok=True)
        qc_e = run_video_qc(orig_frames=wp_s03[15:77], cand_frames=s03_pol[15:77], foreground_rois=SHOT03_FG_ROIS, background_rois=SHOT03_BG_ROIS, keyframe_indices=[296, 336], start_frame_index=275)
        qc_m = run_video_qc(orig_frames=wp_s03[76:246], cand_frames=s03_pol[76:246], foreground_rois=SHOT03_FG_ROIS, background_rois=SHOT03_BG_ROIS, keyframe_indices=[360, 384, 420, 456, 480], start_frame_index=336)
        render_qc_diagnostic_sheets(orig_frames=wp_s03[15:77], cand_frames=s03_pol[15:77], qc_report=qc_e, output_dir=qc_dir / "early_108_14s", candidate_label="Candidate S03-R10", zoom_roi=SHOT03_ZOOM_ROI, keyframe_indices=[296])
        render_qc_diagnostic_sheets(orig_frames=wp_s03[76:246], cand_frames=s03_pol[76:246], qc_report=qc_m, output_dir=qc_dir / "mid_14_21s", candidate_label="Candidate S03-R10", zoom_roi=SHOT03_ZOOM_ROI, keyframe_indices=[360, 384, 420, 456, 480])

        def _make_flame_strip(f_start: int, f_end: int, out_p: Path, x0_c: int = 950, x1_c: int = 1680) -> None:
            cols: list[np.ndarray] = []
            for gi in range(f_start, f_end + 1):
                li = gi - 260
                o = cv2.resize(wp_s03[li][0:500, x0_c:x1_c], (260, 178), interpolation=cv2.INTER_AREA)
                c = cv2.resize(s03_pol[li][0:500, x0_c:x1_c], (260, 178), interpolation=cv2.INTER_AREA)
                cv2.putText(o, f"ORIG f={gi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 100), 1, cv2.LINE_AA)
                cv2.putText(c, f"R10 f={gi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120), 1, cv2.LINE_AA)
                cols.append(np.vstack([o, c]))
            rows = []
            for i in range(0, len(cols), 6):
                chunk = cols[i : i + 6]
                while len(chunk) < 6:
                    chunk.append(np.zeros_like(cols[0]))
                rows.append(np.hstack(chunk))
            cv2.imwrite(str(out_p), np.vstack(rows))

        _make_flame_strip(288, 299, qc_dir / "shot03_r10_flame_288_299.png")
        _make_flame_strip(318, 335, qc_dir / "shot03_r10_flame_318_335.png")
        _make_flame_strip(332, 343, qc_dir / "shot03_r10_flame_332_343.png", x0_c=900, x1_c=1650)

        mid_rows = []
        for title_s, fs, fe, roi_box in [
            ("FULL-WIDTH SPLICE CHECK f=319..322 (pole + flame)", 319, 322, (0, 0, 1920, 808)),
            ("MID FLAME CONTINUITY f=375..380", 375, 380, (700, 0, 1500, 500)),
            ("MID COSTUME/BEAK/SCROLLWORK f=460..465", 460, 465, (180, 120, 1450, 790)),
            ("END-OF-SHOT TRAILING SKEKSIS f=500..505", 500, 505, (180, 120, 1880, 790)),
        ]:
            rx0, ry0, rx1, ry1 = roi_box
            cols_m = []
            for gi in range(fs, fe + 1):
                li = gi - 260
                o = cv2.resize(wp_s03[li][ry0:ry1, rx0:rx1], (260, 178), interpolation=cv2.INTER_AREA)
                c = cv2.resize(s03_pol[li][ry0:ry1, rx0:rx1], (260, 178), interpolation=cv2.INTER_AREA)
                cv2.putText(o, f"ORIG f={gi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 100), 1, cv2.LINE_AA)
                cv2.putText(c, f"R10 f={gi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 120), 1, cv2.LINE_AA)
                cols_m.append(np.vstack([o, c]))
            while len(cols_m) < 6:
                cols_m.append(np.zeros_like(cols_m[0]))
            hdr = np.full((26, 260 * 6, 3), 20, dtype=np.uint8)
            cv2.putText(hdr, title_s, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 240), 1, cv2.LINE_AA)
            mid_rows.append(np.vstack([hdr, np.hstack(cols_m)]))
        cv2.imwrite(str(qc_dir / "shot03_r10_targeted_strips.png"), np.vstack(mid_rows))

        cu_rows: list[np.ndarray] = []
        for gi in [290, 320, 321, 328, 329, 378]:
            li = gi - 260
            wpl = 0.114 * wp_s03[li][:, :, 0] + 0.587 * wp_s03[li][:, :, 1] + 0.299 * wp_s03[li][:, :, 2]
            _ys, xs = np.where(wpl[0:480, :] > max(120.0, float(np.percentile(wpl[0:480, :], 98.5))))
            cx = int(np.median(xs)) if len(xs) > 0 else 1300
            x0 = max(0, min(1920 - 640, cx - 320))
            o = cv2.resize(wp_s03[li][0:480, x0 : x0 + 640], (480, 360), interpolation=cv2.INTER_CUBIC)
            c = cv2.resize(s03_pol[li][0:480, x0 : x0 + 640], (480, 360), interpolation=cv2.INTER_CUBIC)
            go = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
            gc = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            ana = np.stack([go, go, gc], axis=2)
            cv2.putText(o, f"ORIG FLAME f={gi}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 80), 2, cv2.LINE_AA)
            cv2.putText(c, f"S03-R10 FLAME f={gi}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 120), 2, cv2.LINE_AA)
            cv2.putText(ana, "ANAGLYPH (Cyan=Orig, Red=S03-R10)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2, cv2.LINE_AA)
            cu_rows.append(np.hstack([o, c, ana]))
        cv2.imwrite(str(qc_dir / "shot03_r10_flame_highres_closeups.png"), np.vstack(cu_rows))

        print("S03-R10 Early:", json.dumps(qc_e["headline"], indent=2))
        print("S03-R10 Mid  :", json.dumps(qc_m["headline"], indent=2))

    elif args.mode == "assemble30s":
        # Assemble complete 720-frame 30s sequence:
        # Shot 01 (f=0..179): exact master reuse + fade-out from v2 (identical exact master)
        # Shot 02 (f=180..259): pure editorial black
        # Shot 03 (f=260..505): new full-bleed EbSynth Shot 03
        # Shot 04 (f=506..719): new smooth-plate EbSynth Shot 04
        v2_all = _read_frames(v2_30s_path)
        s03_frames = _read_frames(out_dir / "shot03_ebsynth_1920x808.mp4")
        s04_frames = _read_frames(out_dir / "shot04_ebsynth_1920x808.mp4")
        if len(s03_frames) != 246 or len(s04_frames) != 214:
            raise ValueError(f"Expected 246 Shot 03 & 214 Shot 04 frames, got {len(s03_frames)} & {len(s04_frames)}")

        final_720 = [cv2.resize(f, (1920, 808), interpolation=cv2.INTER_CUBIC) for f in v2_all[0:260]]
        final_720.extend(s03_frames)
        final_720.extend(s04_frames)
        assert len(final_720) == 720

        final_mp4 = out_dir / "funeral_reconstructed_30s_ebsynth_1920x808.mp4"
        print(f"Encoding complete 30s (720f @ 24fps, 1920x808) reconstruction: {final_mp4}")
        _write_mp4_with_audio(
            frames_bgr=final_720,
            output_path=final_mp4,
            fps=24,
            audio_source=orig_30s_path,
            audio_start_sec=0.0,
            audio_duration_sec=30.0,
        )

        # Build 3-panel 30s comparison: Original Workprint | Previous v2 | New Source-Driven EbSynth
        # For Shot 03, warp Original Workprint to full-bleed so all panels align visually!
        m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)
        orig_disp = list(wp_all)
        for fi in range(260, 506):
            orig_disp[fi] = _warp_to_fullbleed(wp_all[fi], m_full)

        comp_30s = out_dir / "comparison_3panel_30s_orig_vs_v2_vs_ebsynth.mp4"
        print(f"Encoding 3-panel 30s comparison video: {comp_30s}")
        build_three_panel_comparison_video(
            orig_frames=orig_disp,
            current_frames=[cv2.resize(f, (1920, 808), interpolation=cv2.INTER_CUBIC) for f in v2_all],
            new_frames=final_720,
            output_path=comp_30s,
            fps=24,
            panel_width=640,
            labels=(
                "1. ORIGINAL WORKPRINT",
                "2. PREVIOUS v2 (REJECTED)",
                "3. NEW AUTONOMOUS EBSYNTH",
            ),
            zoom_roi=None,
            start_frame_index=0,
            audio_source_path=orig_30s_path,
            audio_start_sec=0.0,
            audio_duration_sec=30.0,
        )

        # Also build Smoke 06 vs New EbSynth comparison if smoke06_30s exists
        if smoke06_30s_path.exists():
            s06_all = [cv2.resize(f, (1920, 808), interpolation=cv2.INTER_CUBIC) for f in _read_frames(smoke06_30s_path)]
            comp_s06 = out_dir / "comparison_3panel_30s_orig_vs_smoke06_vs_ebsynth.mp4"
            build_three_panel_comparison_video(
                orig_frames=orig_disp,
                current_frames=s06_all[:720],
                new_frames=final_720,
                output_path=comp_s06,
                fps=24,
                panel_width=640,
                labels=(
                    "1. ORIGINAL WORKPRINT",
                    "2. SMOKE 06 BASELINE",
                    "3. NEW AUTONOMOUS EBSYNTH",
                ),
                zoom_roi=None,
                start_frame_index=0,
                audio_source_path=orig_30s_path,
                audio_start_sec=0.0,
                audio_duration_sec=30.0,
            )
            print(f"Encoded Smoke 06 comparison: {comp_s06}")

        print(f"Assembly complete:\n  - {final_mp4}\n  - {comp_30s}")


if __name__ == "__main__":
    main()
