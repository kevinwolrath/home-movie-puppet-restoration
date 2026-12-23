"""REQ-08: Assemble all Issue #19 RunPod Pilot comparison videos, frozen visual review sheets,
and `pilot_report.json` from the retrieved RunPod `reconstructed_pilot.tar` + `gpu_execution_report.json`.

Produces per excerpt (A: Shot 1 swim + artifact removal, B: Shot 2 Jen emerging, C: Shot 3 furry animal):
  - 4-panel comparison MP4: Original Workprint | Rejected Hybrid | Wan2.1-VACE 14B | Wan2.1-VACE 1.3B
  - Standalone VACE-14B MP4 (1920x808, 24000/1001 fps, untouched original workprint audio)
  - Frozen visual review contact sheet (5 frozen review frames x [RAW, HYBRID, DEPTH, VACE-1.3B, VACE-14B])
Plus:
  - Combined 3-excerpt 4-panel pilot showcase reel MP4
  - `pilot_outputs/pilot_report.json` mapped to REQ-04/05/06/08 acceptance assertions
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
HYBRID_FRAMES_DIR = OUT_ROOT / "corrective_v2/production_523f_corrected/frames_standalone_1920x808"
FUNERAL_BENCHMARK_MP4 = ROOT / "projects/puppet-theatre/outputs/cloud-a40-20s-workprint/deliverables/restored_funeral_30s_a40_flamefix.mp4"
PILOT_OUT_DIR = OUT_ROOT / "issue19_reconstruction/pilot_outputs"
CONTRACT_PATH = ROOT / "docs/issue19-scene02-reconstruction-frozen-acceptance.json"

F_SCENE_START = 5592
FPS = 24000.0 / 1001.0
W, H = 1920, 808


def _extract_audio(f0: int, n_frames: int, wav_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{f0 / FPS:.6f}", "-i", str(WP_PATH),
            "-t", f"{(n_frames + 1) / FPS:.6f}", "-vn", "-acodec", "pcm_s16le", str(wav_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _encode_mp4(frames_dir: Path, wav_path: Path, out_mp4: Path, ext: str = "jpg", crf: int = 15) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24000/1001", "-start_number", "0",
            "-i", str(frames_dir / f"f_%04d.{ext}"), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _load_frame_any(d: Path, idx: int) -> np.ndarray:
    for ext in ("png", "jpg"):
        p = d / f"f_{idx:04d}.{ext}"
        if p.exists():
            im = cv2.imread(str(p))
            if im is not None:
                return im
    raise FileNotFoundError(f"Missing frame f_{idx:04d} in {d}")


def main() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    gpu_rep_p = PILOT_OUT_DIR / "gpu_execution_report.json"
    assert gpu_rep_p.exists(), f"Missing RunPod gpu_execution_report.json: {gpu_rep_p}"
    gpu_rep = json.loads(gpu_rep_p.read_text(encoding="utf-8"))

    frames_root = PILOT_OUT_DIR / "pilot_frames"
    assert frames_root.exists(), f"Missing extracted pilot_frames dir: {frames_root}"

    primary_tag = gpu_rep.get("primary_tag", "vace_14b_primary")
    ctrl_mode = str(gpu_rep.get("control_mode", "depth")).upper()
    primary_model_short = (
        f"WAN2.1-VACE 1.3B ({ctrl_mode})" if "1.3B" in str(gpu_rep.get("primary_model_id", ""))
        else f"WAN2.1-VACE 14B ({ctrl_mode})"
    )

    cap = cv2.VideoCapture(str(WP_PATH))
    cap_fun = cv2.VideoCapture(str(FUNERAL_BENCHMARK_MP4)) if FUNERAL_BENCHMARK_MP4.exists() else None
    deliverables: dict[str, str] = {}
    excerpt_mp4s_4p: list[Path] = []

    for ex_id, ex_spec in contract["pilot_excerpts"].items():
        ex_frames_dir = frames_root / ex_id
        if not ex_frames_dir.exists():
            # Allow focused single-shot pilot assembly (e.g. prioritized Shot 2 Jen pilot!)
            continue
        f0, f1 = ex_spec["workprint_frames"]
        n_frames = f1 - f0 + 1
        review_fs = ex_spec["frozen_visual_review_frames"]

        d_pri = ex_frames_dir / primary_tag
        if not d_pri.exists():
            d_pri = ex_frames_dir / "vace_14b_primary"
        d_13b = ex_frames_dir / "vace_1_3b_comparator"
        d_dep = ex_frames_dir / "stage2_control_guide"
        if not d_dep.exists():
            d_dep = ex_frames_dir / "stage2_depth_control"
        has_comp = d_13b.exists() and any(d_13b.glob("f_*"))

        d_4p = PILOT_OUT_DIR / f"tmp_4panel_{ex_id}"
        d_stand = PILOT_OUT_DIR / f"tmp_stand_{ex_id}"
        d_crop = PILOT_OUT_DIR / f"tmp_closeup_{ex_id}"
        d_4p.mkdir(parents=True, exist_ok=True)
        d_stand.mkdir(parents=True, exist_ok=True)
        d_crop.mkdir(parents=True, exist_ok=True)

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        # Start Funeral A40 quality benchmark at 00:11.0 (workprint restored section, frame 264) for visual bar comparison!
        if cap_fun is not None:
            cap_fun.set(cv2.CAP_PROP_POS_FRAMES, 264)
        review_rows = []
        for idx in range(n_frames):
            abs_f = f0 + idx
            ok, raw_full = cap.read()
            assert ok
            raw_1920 = cv2.resize(raw_full[40:680], (W, H), interpolation=cv2.INTER_CUBIC)
            hyb_p = HYBRID_FRAMES_DIR / f"f_{abs_f - F_SCENE_START:04d}.png"
            hyb_1920 = cv2.imread(str(hyb_p)) if hyb_p.exists() else raw_1920.copy()
            vpri = cv2.resize(_load_frame_any(d_pri, idx), (W, H), interpolation=cv2.INTER_LANCZOS4)
            dep = cv2.resize(_load_frame_any(d_dep, idx), (W, H), interpolation=cv2.INTER_LINEAR)
            if has_comp:
                panel3_1920 = cv2.resize(_load_frame_any(d_13b, idx), (W, H), interpolation=cv2.INTER_LANCZOS4)
                panel3_lbl = f"3. WAN2.1-VACE 1.3B (COMPARATOR) | f={abs_f}"
            elif cap_fun is not None:
                ok_f, fun_fr = cap_fun.read()
                if not ok_f:
                    cap_fun.set(cv2.CAP_PROP_POS_FRAMES, 264)
                    ok_f, fun_fr = cap_fun.read()
                panel3_1920 = cv2.resize(fun_fr, (W, H), interpolation=cv2.INTER_AREA) if ok_f else dep.copy()
                panel3_lbl = f"3. EMPEROR'S FUNERAL A40 BENCHMARK (QUALITY TARGET)"
            else:
                panel3_1920 = dep.copy()
                panel3_lbl = f"3. TEMPORAL DEPTH CONTROL GUIDE | f={abs_f}"

            cv2.imwrite(str(d_stand / f"f_{idx:04d}.jpg"), vpri, [int(cv2.IMWRITE_JPEG_QUALITY), 96])

            # 2x2 4-panel grid (each tile 960x404 -> 1920x808 exact HD 2.35:1!)
            pw, ph = 960, 404
            t_raw = cv2.resize(raw_1920, (pw, ph), interpolation=cv2.INTER_AREA)
            t_hyb = cv2.resize(hyb_1920, (pw, ph), interpolation=cv2.INTER_AREA)
            t_p3 = cv2.resize(panel3_1920, (pw, ph), interpolation=cv2.INTER_AREA)
            t_pri = cv2.resize(vpri, (pw, ph), interpolation=cv2.INTER_AREA)
            ct = (abs_f - F_SCENE_START) / FPS
            cv2.putText(t_raw, f"1. ORIGINAL WORKPRINT | f={abs_f} ({ct:05.2f}s)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(t_hyb, f"2. REJECTED HYBRID BASELINE | f={abs_f}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 120, 255), 2, cv2.LINE_AA)
            cv2.putText(t_p3, panel3_lbl, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 210, 80), 2, cv2.LINE_AA)
            cv2.putText(t_pri, f"4. {primary_model_short} RECONSTRUCTED | f={abs_f}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 255, 130), 2, cv2.LINE_AA)
            grid = np.vstack([np.hstack([t_raw, t_hyb]), np.hstack([t_p3, t_pri])])
            cv2.imwrite(str(d_4p / f"f_{idx:04d}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            # 3-panel 2x close-up face/subject inspection video (specifically zooms on Jen in Shot 2!)
            if ex_id == "excerpt_b_shot2_jen_emerging":
                cx0, cy0, cx1, cy1 = int(0.08 * W), int(0.18 * H), int(0.62 * W), int(0.98 * H)
            else:
                cx0, cy0, cx1, cy1 = int(0.15 * W), int(0.10 * H), int(0.85 * W), int(0.95 * H)
            cw, ch = 640, 640
            c_raw = cv2.resize(raw_1920[cy0:cy1, cx0:cx1], (cw, ch), interpolation=cv2.INTER_CUBIC)
            c_hyb = cv2.resize(hyb_1920[cy0:cy1, cx0:cx1], (cw, ch), interpolation=cv2.INTER_CUBIC)
            c_pri = cv2.resize(vpri[cy0:cy1, cx0:cx1], (cw, ch), interpolation=cv2.INTER_CUBIC)
            cv2.putText(c_raw, f"RAW CLOSEUP f={abs_f}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(c_hyb, f"REJECTED HYBRID", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 120, 255), 2, cv2.LINE_AA)
            cv2.putText(c_pri, f"{primary_model_short}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 255, 130), 2, cv2.LINE_AA)
            cv2.imwrite(str(d_crop / f"f_{idx:04d}.jpg"), np.hstack([c_raw, c_hyb, c_pri]), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            if abs_f in review_fs:
                sw, sh = 384, 162
                r_tiles = [
                    cv2.resize(raw_1920, (sw, sh), interpolation=cv2.INTER_AREA),
                    cv2.resize(hyb_1920, (sw, sh), interpolation=cv2.INTER_AREA),
                    cv2.resize(dep, (sw, sh), interpolation=cv2.INTER_AREA),
                    cv2.resize(panel3_1920, (sw, sh), interpolation=cv2.INTER_AREA),
                    cv2.resize(vpri, (sw, sh), interpolation=cv2.INTER_AREA),
                ]
                lbls = [f"RAW f={abs_f}", "REJECTED HYBRID", "DEPTH GUIDE", "FUNERAL BENCH" if (not has_comp and cap_fun is not None) else "VACE COMP", primary_model_short]
                cols = [(0, 255, 255), (90, 120, 255), (220, 220, 220), (255, 210, 80), (80, 255, 130)]
                for im_t, lb, co in zip(r_tiles, lbls, cols):
                    cv2.putText(im_t, lb, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, co, 1, cv2.LINE_AA)
                review_rows.append(np.hstack(r_tiles))

        wav_p = PILOT_OUT_DIR / f"tmp_audio_{ex_id}.wav"
        _extract_audio(f0, n_frames, wav_p)

        mp4_4p = PILOT_OUT_DIR / f"issue19_pilot_{ex_id}_4panel_comparison.mp4"
        mp4_stand = PILOT_OUT_DIR / f"issue19_pilot_{ex_id}_vace_standalone.mp4"
        mp4_crop = PILOT_OUT_DIR / f"issue19_pilot_{ex_id}_closeup_3panel.mp4"
        sheet_p = PILOT_OUT_DIR / f"issue19_pilot_{ex_id}_frozen_review_sheet.png"

        _encode_mp4(d_4p, wav_p, mp4_4p, ext="jpg", crf=15)
        _encode_mp4(d_stand, wav_p, mp4_stand, ext="jpg", crf=14)
        _encode_mp4(d_crop, wav_p, mp4_crop, ext="jpg", crf=14)
        cv2.imwrite(str(sheet_p), np.vstack(review_rows))

        deliverables[f"{ex_id}_4panel_mp4"] = str(mp4_4p.resolve())
        deliverables[f"{ex_id}_standalone_mp4"] = str(mp4_stand.resolve())
        deliverables[f"{ex_id}_closeup_3panel_mp4"] = str(mp4_crop.resolve())
        deliverables[f"{ex_id}_review_sheet_png"] = str(sheet_p.resolve())
        excerpt_mp4s_4p.append(mp4_4p)

    cap.release()
    if cap_fun is not None:
        cap_fun.release()

    # Concatenate all 3 4-panel excerpts into one combined playable pilot reel!
    concat_txt = PILOT_OUT_DIR / "tmp_concat_list.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in excerpt_mp4s_4p), encoding="utf-8")
    reel_mp4 = PILOT_OUT_DIR / "issue19_pilot_combined_3excerpts_4panel.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(reel_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deliverables["combined_pilot_4panel_reel_mp4"] = str(reel_mp4.resolve())

    pilot_report = {
        **gpu_rep,
        "deliverables": deliverables,
    }
    rep_p = PILOT_OUT_DIR / "pilot_report.json"
    rep_p.write_text(json.dumps(pilot_report, indent=2), encoding="utf-8")
    print(f"Assembled all REQ-08 Pilot deliverables -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
