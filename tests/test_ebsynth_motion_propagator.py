"""Frozen deterministic acceptance tests for source-performance-driven EbSynth-style propagation.

These tests enforce genuine per-frame workprint-guided PatchMatch synthesis:
- Independent per-puppet timing, articulation, pauses, and acceleration (no global u(t)).
- Perpendicular / non-monotonic articulated motion tracking (no endpoint-to-endpoint morphing).
- Dynamic brazier flame retention (no static-mask freezing).
- Clean background stability without VHS grain boil.
- Accurate per-ROI motion-fidelity auditing and 3-panel comparison video assembly.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from puppet_restore.ebsynth_propagator import (
    EbSynthConfig,
    build_three_panel_comparison_video,
    evaluate_motion_fidelity_rois,
    propagate_ebsynth_sequence,
)
from puppet_restore.hybrid_reconstruct_30s import propagate_shot_bidirectional_motion_guided


def _render_synthetic_puppet_scene(
    *,
    num_frames: int = 17,
    width: int = 240,
    height: int = 104,
) -> tuple[list[np.ndarray], dict[int, np.ndarray], dict[str, tuple[int, int, int, int]]]:
    """Build a synthetic multi-puppet articulated chamber scene with independent puppet timings & flickering flame."""
    rng = np.random.default_rng(42)

    # Textured static stone chamber background
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    stone_base = np.zeros((height, width, 3), dtype=np.float32)
    stone_pattern = 8.0 * np.sin(xx * 0.25) * np.cos(yy * 0.22) + 5.0 * np.sin((xx + yy) * 0.13)
    stone_base[:, :, 0] = 36.0 + stone_pattern
    stone_base[:, :, 1] = 34.0 + stone_pattern * 0.9
    stone_base[:, :, 2] = 40.0 + stone_pattern * 0.8
    # Add stone masonry lines
    stone_base[::16, :, :] -= 7.0
    stone_base[:, ::24, :] -= 5.0

    def draw_puppet_sprite(
        canvas: np.ndarray,
        cx: float,
        cy: float,
        *,
        high_res: bool,
        robe_bgr: tuple[int, int, int],
        crest_bgr: tuple[int, int, int],
        head_bob_y: float = 0.0,
    ) -> None:
        ix, iy = round(cx), round(cy)
        # Robed body
        cv2.ellipse(canvas, (ix, iy + 8), (11, 15), 0, 0, 360, robe_bgr, -1)
        if high_res:
            # Fine gold brocade stripes only in high-res stylized keyframes
            for dy in range(-4, 20, 4):
                cv2.line(canvas, (ix - 8, iy + dy), (ix + 8, iy + dy), (70, 170, 210), 1)
            cv2.ellipse(canvas, (ix, iy + 8), (11, 15), 0, 0, 360, (190, 210, 230), 1)
        # Articulated head & crest
        hy = round(cy - 10 + head_bob_y)
        cv2.circle(canvas, (ix, hy), 7, crest_bgr, -1)
        cv2.circle(canvas, (ix + 3, hy - 1), 2, (240, 240, 250), -1)
        if high_res:
            cv2.circle(canvas, (ix, hy), 7, (235, 220, 180), 1)

    def draw_brazier(canvas: np.ndarray, fx: float, fy: float, *, high_res: bool) -> None:
        # Stone bowl
        cv2.rectangle(canvas, (22, 66), (38, 76), (75, 75, 95), -1)
        # Flickering flame tongue
        pts = np.array(
            [
                [25, 66],
                [35, 66],
                [round(fx + 5), round(fy + 8)],
                [round(fx), round(fy)],
                [round(fx - 5), round(fy + 8)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], (45, 165, 250))
        if high_res:
            cv2.circle(canvas, (round(fx), round(fy + 6)), 3, (170, 235, 255), -1)

    # Independent trajectories:
    # Puppet A: moves right fast f=0..6, PAUSES + bobs vertically f=6..10, moves right f=10..16
    pa_x = [82.0]
    pa_bob = [0.0]
    for t in range(1, num_frames):
        if t <= 6:
            pa_x.append(pa_x[-1] + 2.4)
            pa_bob.append(2.0 * np.sin(t * 1.1))
        elif t <= 10:
            pa_x.append(pa_x[-1] + 0.1)  # Pause
            pa_bob.append(3.0 * np.sin((t - 6) * 1.5))
        else:
            pa_x.append(pa_x[-1] + 2.1)
            pa_bob.append(1.5 * np.sin(t * 0.9))

    # Puppet B: nearly still f=0..9, then ACCELERATES sharply f=10..16
    pb_x = [148.0]
    pb_bob = [0.0]
    for t in range(1, num_frames):
        if t <= 9:
            pb_x.append(pb_x[-1] + 0.25)
            pb_bob.append(0.3 * np.sin(t))
        else:
            pb_x.append(pb_x[-1] + 3.6)
            pb_bob.append(2.0 * np.cos(t * 1.2))

    # Brazier flame: flickers strongly on every frame, returns near start at endpoint f=16
    flame_x = [30.0 + 4.0 * np.sin(2.0 * np.pi * t / 5.0) for t in range(num_frames)]
    flame_y = [48.0 + 5.0 * np.cos(2.0 * np.pi * t / 4.0) for t in range(num_frames)]
    flame_x[-1] = flame_x[0]
    flame_y[-1] = flame_y[0]

    workprint_frames: list[np.ndarray] = []
    keyframes: dict[int, np.ndarray] = {}

    for t in range(num_frames):
        wp = stone_base.copy()
        draw_brazier(wp, flame_x[t], flame_y[t], high_res=False)
        draw_puppet_sprite(wp, pa_x[t], 56.0, high_res=False, robe_bgr=(115, 65, 130), crest_bgr=(140, 155, 175), head_bob_y=pa_bob[t])
        draw_puppet_sprite(wp, pb_x[t], 58.0, high_res=False, robe_bgr=(65, 95, 145), crest_bgr=(155, 145, 130), head_bob_y=pb_bob[t])
        # Simulate mild VHS softening + noise on workprint
        wp_u8 = np.clip(wp, 0, 255).astype(np.uint8)
        wp_u8 = np.asarray(cv2.GaussianBlur(wp_u8, (3, 3), 0.7), dtype=np.uint8)
        noise = rng.normal(0.0, 2.2, size=wp_u8.shape).astype(np.float32)
        wp_u8 = np.clip(wp_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        workprint_frames.append(wp_u8)

        if t in (0, num_frames - 1):
            kf = stone_base.copy()
            draw_brazier(kf, flame_x[t], flame_y[t], high_res=True)
            draw_puppet_sprite(kf, pa_x[t], 56.0, high_res=True, robe_bgr=(130, 72, 150), crest_bgr=(165, 180, 200), head_bob_y=pa_bob[t])
            draw_puppet_sprite(kf, pb_x[t], 58.0, high_res=True, robe_bgr=(72, 110, 168), crest_bgr=(180, 168, 150), head_bob_y=pb_bob[t])
            keyframes[t] = np.clip(kf, 0, 255).astype(np.uint8)

    rois = {
        "puppet_a": (66, 30, 128, 86),
        "puppet_b": (132, 32, 198, 88),
        "brazier_left": (14, 36, 46, 80),
        "static_bg_wall": (60, 4, 180, 24),
    }
    return workprint_frames, keyframes, rois


def test_ebsynth_preserves_independent_per_puppet_articulation_and_timing() -> None:
    """EbSynth-style PatchMatch must preserve independent Puppet A pause, Puppet B acceleration, and flame flicker."""
    workprint, keyframes, rois = _render_synthetic_puppet_scene(num_frames=17)

    cfg = EbSynthConfig(
        pyramid_scales=(0.5, 1.0),
        patch_size=5,
        pm_iters=4,
        work_width=240,
    )
    ebsynth_frames, diag = propagate_ebsynth_sequence(
        workprint_frames=workprint,
        keyframes=keyframes,
        config=cfg,
    )

    assert len(ebsynth_frames) == len(workprint)
    assert ebsynth_frames[0].shape == keyframes[0].shape
    assert ebsynth_frames[0].dtype == np.uint8
    assert diag["method"] == "ebsynth_guided_patchmatch"
    # Keyframe endpoints preserved closely
    assert float(np.mean(np.abs(ebsynth_frames[0].astype(np.float32) - keyframes[0].astype(np.float32)))) < 2.0
    assert float(np.mean(np.abs(ebsynth_frames[-1].astype(np.float32) - keyframes[16].astype(np.float32)))) < 2.0

    # Compare against legacy v2 endpoint-morphing baseline on the exact same clip
    v2_frames = propagate_shot_bidirectional_motion_guided(
        workprint_frames_bgr=workprint,
        keyframes_bgr=keyframes,
        authoritative_anchor_index=0,
        static_background_lock=True,
        flow_max_width=240,
    )

    eb_metrics = evaluate_motion_fidelity_rois(
        orig_frames=workprint,
        cand_frames=ebsynth_frames,
        rois=rois,
        eval_width=240,
    )
    v2_metrics = evaluate_motion_fidelity_rois(
        orig_frames=workprint,
        cand_frames=v2_frames,
        rois=rois,
        eval_width=240,
    )

    # 1. Puppet A independent timing: active early (f=1..5) strictly faster than pause (f=7..9)
    pa_per_frame = eb_metrics["per_frame"]
    pa_early = float(np.mean([r["puppet_a_cand_sp"] for r in pa_per_frame[1:6]]))
    pa_pause = float(np.mean([r["puppet_a_cand_sp"] for r in pa_per_frame[6:10]]))
    assert pa_early > pa_pause * 1.35, f"Puppet A pause not preserved: early={pa_early:.3f}, pause={pa_pause:.3f}"
    assert eb_metrics["summary"]["puppet_a"]["mean_flow_cosine_sim"] >= 0.65
    assert eb_metrics["summary"]["puppet_a"]["speed_ratio_cand_over_orig"] >= 0.60

    # 2. Puppet B independent late acceleration: late (f=10..15) strictly >= 2.0x early (f=1..8)
    pb_early = float(np.mean([r["puppet_b_cand_sp"] for r in pa_per_frame[1:9]]))
    pb_late = float(np.mean([r["puppet_b_cand_sp"] for r in pa_per_frame[10:16]]))
    assert pb_late >= pb_early * 2.0, f"Puppet B late acceleration lost: early={pb_early:.3f}, late={pb_late:.3f}"
    assert eb_metrics["summary"]["puppet_b"]["mean_flow_cosine_sim"] >= 0.65

    # 3. Brazier flame flicker preserved (not frozen like v2)
    eb_flame_ratio = eb_metrics["summary"]["brazier_left"]["speed_ratio_cand_over_orig"]
    v2_flame_ratio = v2_metrics["summary"]["brazier_left"]["speed_ratio_cand_over_orig"]
    assert eb_flame_ratio >= 0.45, f"Brazier flame overly damped: {eb_flame_ratio:.3f}"
    assert eb_flame_ratio > v2_flame_ratio + 0.20, f"EbSynth flame ({eb_flame_ratio:.3f}) did not beat v2 ({v2_flame_ratio:.3f})"

    # 4. Static stone wall remains stable (suppresses VHS grain boil)
    assert eb_metrics["summary"]["static_bg_wall"]["cand_mean_speed_px"] < 0.35

    # 5. Strictly beats v2 endpoint morphing on articulated puppet flow cosine similarity
    eb_avg_cos = 0.5 * (
        eb_metrics["summary"]["puppet_a"]["mean_flow_cosine_sim"]
        + eb_metrics["summary"]["puppet_b"]["mean_flow_cosine_sim"]
    )
    v2_avg_cos = 0.5 * (
        v2_metrics["summary"]["puppet_a"]["mean_flow_cosine_sim"]
        + v2_metrics["summary"]["puppet_b"]["mean_flow_cosine_sim"]
    )
    assert eb_avg_cos > v2_avg_cos + 0.08, f"EbSynth avg_cos ({eb_avg_cos:.3f}) did not clearly beat v2 ({v2_avg_cos:.3f})"


def test_guided_patchmatch_tracks_perpendicular_articulation_absent_from_endpoints() -> None:
    """When a puppet bobs vertically (+y) mid-shot while endpoints share the same y, output must follow +y."""
    w, h = 160, 96
    workprint: list[np.ndarray] = []
    keyframes: dict[int, np.ndarray] = {}

    # Horizontal endpoint motion +0px, pure vertical head/body excursion peaking at f=4 (+10 px)
    ys = [40, 43, 46, 49, 50, 49, 46, 43, 40]
    for t, cy in enumerate(ys):
        wp = np.full((h, w, 3), 28, dtype=np.uint8)
        cv2.circle(wp, (80, cy), 12, (70, 120, 210), -1)
        cv2.circle(wp, (80, cy - 3), 4, (220, 230, 245), -1)
        workprint.append(wp)
        if t in (0, 8):
            kf = np.full((h, w, 3), 28, dtype=np.uint8)
            cv2.circle(kf, (80, cy), 12, (80, 135, 230), -1)
            cv2.circle(kf, (80, cy - 3), 4, (245, 245, 255), -1)
            keyframes[t] = kf

    out_frames, _ = propagate_ebsynth_sequence(
        workprint_frames=workprint,
        keyframes=keyframes,
        config=EbSynthConfig(pyramid_scales=(0.5, 1.0), patch_size=5, pm_iters=4, work_width=160),
    )

    # Measure bright-centroid y at peak excursion frame f=4
    def bright_centroid_y(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = gray > 90
        ys_idx = np.where(mask)[0]
        return float(np.mean(ys_idx))

    y_start = bright_centroid_y(out_frames[0])
    y_mid = bright_centroid_y(out_frames[4])
    excursion = y_mid - y_start
    assert excursion >= 6.5, f"Expected vertical excursion >= 6.5px at f=4 (true=10px), got {excursion:.2f}px"


def test_build_three_panel_comparison_video_with_audio(tmp_path: Path) -> None:
    """3-panel comparison builder must produce valid 24fps H.264 MP4 with 3 labelled panels and audio."""
    n = 12
    w, h = 480, 202
    orig = [np.full((h, w, 3), (40, 40, 40 + i * 5), dtype=np.uint8) for i in range(n)]
    v2 = [np.full((h, w, 3), (40, 60 + i * 5, 40), dtype=np.uint8) for i in range(n)]
    eb = [np.full((h, w, 3), (60 + i * 5, 40, 40), dtype=np.uint8) for i in range(n)]

    # Create a tiny 0.5s silent wav to test audio muxing
    wav_path = tmp_path / "audio_05s.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            "0.5",
            str(wav_path),
        ],
        check=True,
        capture_output=True,
    )

    out_mp4 = tmp_path / "comparison_3panel.mp4"
    meta = build_three_panel_comparison_video(
        orig_frames=orig,
        current_frames=v2,
        new_frames=eb,
        output_path=out_mp4,
        fps=24,
        audio_source_path=wav_path,
        audio_start_sec=0.0,
        audio_duration_sec=0.5,
        panel_width=640,
        zoom_roi=(120, 40, 360, 180),
    )

    assert out_mp4.exists()
    assert meta["frame_count"] == n
    assert meta["fps"] == 24

    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                str(out_mp4),
            ],
            text=True,
        )
    )
    streams = probe["streams"]
    v_streams = [s for s in streams if s["codec_type"] == "video"]
    a_streams = [s for s in streams if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert v_streams[0]["r_frame_rate"] == "24/1"
    assert int(v_streams[0]["nb_frames"]) == n


def test_ebsynth_prevents_black_holes_in_stochastic_flames() -> None:
    """Bright flickering flames rising into dark space must stay luminous (no dark stone cutouts/black holes)."""
    w, h = 160, 96
    workprint: list[np.ndarray] = []
    keyframes: dict[int, np.ndarray] = {}
    # Flame leaps dramatically upward in mid-frames (f=3..5) into space that was dark at endpoints f=0 & f=8
    heights = [22, 26, 36, 48, 54, 46, 34, 26, 22]
    for t, fh in enumerate(heights):
        wp = np.full((h, w, 3), 14, dtype=np.uint8)
        # Warm bright roaring flame tongue rising upward from y=76
        pts = np.array([[68, 76], [92, 76], [85, 76 - fh // 2], [80, 76 - fh], [75, 76 - fh // 2]], dtype=np.int32)
        cv2.fillPoly(wp, [pts], (95, 215, 255))
        cv2.circle(wp, (80, 76 - fh // 2), 6, (180, 238, 255), -1)
        workprint.append(wp)
        if t in (0, 8):
            keyframes[t] = wp.copy()

    out_frames, _ = propagate_ebsynth_sequence(
        workprint_frames=workprint,
        keyframes=keyframes,
        config=EbSynthConfig(
            pyramid_scales=(0.5, 1.0),
            patch_size=5,
            pm_iters=3,
            work_width=160,
            preserve_workprint_flames=True,
        ),
    )

    # At peak flame leap f=4, the upper flame core (y=36..56, x=75..85) must stay bright, NOT blackened!
    peak_wp_luma = float(cv2.cvtColor(workprint[4][36:56, 75:85], cv2.COLOR_BGR2GRAY).mean())
    peak_out_luma = float(cv2.cvtColor(out_frames[4][36:56, 75:85], cv2.COLOR_BGR2GRAY).mean())
    assert peak_out_luma >= peak_wp_luma * 0.72, (
        f"Upper flame collapsed/blackened at f=4: out_luma={peak_out_luma:.1f} vs wp={peak_wp_luma:.1f}"
    )


def test_practical_35mm_fire_zone_repairs_splice_bars_and_fade_in() -> None:
    """Fire zone reconstructor must suppress horizontal VHS splice bars and preserve faded-in flames without wireframes."""
    from puppet_restore.ebsynth_propagator import reconstruct_practical_35mm_fire_zone

    w, h = 320, 240
    wp_frames: list[np.ndarray] = []
    cand_frames: list[np.ndarray] = []
    fade_env = [0.75, 1.0, 1.0]
    for i, g in enumerate(fade_env):
        wp = np.full((h, w, 3), 16, dtype=np.uint8)
        # Roaring fire core (>1200 px area) + smoky upper plume
        cv2.ellipse(wp, (160, 145), (42, 55), 0, 0, 360, (130, 210, 250), -1)
        cv2.ellipse(wp, (160, 155), (28, 36), 0, 0, 360, (215, 245, 255), -1)
        # Dim smoky upper plume
        cv2.ellipse(wp, (160, 75), (26, 26), 0, 0, 360, (68, 95, 125), -1)
        if i == 1:
            # Inject a 3px-tall dark horizontal VHS tape-splice bar straight across the bright fire core!
            wp[144:147, 90:230] = (30, 40, 48)
        wp = np.clip(wp.astype(np.float32) * g, 0, 255).astype(np.uint8)
        wp_frames.append(wp)

        # Corrupted candidate with a synthetic bright 1px wireframe contour on the smoky plume & grey blotch
        cand = wp.copy()
        cv2.circle(cand, (160, 75), 24, (240, 240, 240), 1)
        cand_frames.append(cand)

    rebuilt = reconstruct_practical_35mm_fire_zone(
        cand_frames=cand_frames,
        workprint_frames=wp_frames,
        fade_envelope=fade_env,
    )

    # 1. Horizontal dark splice bar at y=145 in frame 1 must be repaired cleanly (not left dark!)
    bar_luma = float(cv2.cvtColor(rebuilt[1][144:147, 135:185], cv2.COLOR_BGR2GRAY).mean())
    above_luma = float(cv2.cvtColor(rebuilt[1][132:136, 135:185], cv2.COLOR_BGR2GRAY).mean())
    assert bar_luma >= above_luma * 0.85, f"Horizontal splice bar not repaired: bar={bar_luma:.1f} vs above={above_luma:.1f}"

    # 2. Faded-in frame 0 (gain=0.75, wp_max=191 < 205) must still be reconstructed (not skipped with wireframe!)
    ring_diff = float(np.abs(rebuilt[0][50:100, 130:190].astype(np.float32) - cand_frames[0][50:100, 130:190].astype(np.float32)).max())
    assert ring_diff > 20.0, f"Fade-in frame was skipped by fire reconstructor (max diff={ring_diff:.1f})"


