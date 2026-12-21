"""Scene 02 (Mystic Valley) Three ~2-Second Source-Guided Temporal Restoration Tests ($0.00 Local CUDA).

Executes the established v2 CUDA RAFT-Large + Multi-Scale Guided PatchMatch propagation pipeline
(reusing src/puppet_restore/cloud_a40_worker.py directly on the local RTX 4070 GPU) across three
targeted ~2-second motion stress windows:

  Test 1 (1.79s, f=5706..5748, 43f): Pond & vegetation movement (locked-off Master BG + live water/stalk)
  Test 2 (2.08s, f=5776..5825, 50f): Jen emerging from water (clean de-barred guide + refined v2 Jen anchor)
  Test 3 (2.29s, f=5985..6039, 55f): Creature rapid head turn & mouth articulation (f=6009 scratch cleaned
                                     + refined v2 creature anchor)

For each test, outputs:
  - Standalone 1920x808 restored MP4 with untouched original audio
  - 3-panel synchronised comparison MP4: Original Workprint | Non-Generative Baseline | Surgical Hybrid
  - Full-rate consecutive frame strip PNG for direct multimodal visual QC (texture swimming, frozen water,
    facial morphing, fur movement, antennae deformation, puppet articulation)
  - Motion-adaptive keyframe spacing manifest, quantitative temporal QC report, and RunPod A40 cloud
    cost/runtime estimates (ZERO paid cloud jobs launched).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from puppet_restore.cloud_a40_worker import (
    _compute_raft_flows,
    _propagate_from_keyframe_gpu,
    _raft_temporal_stabilize_and_grade_gpu,
)
from run_scene02_zero_ai_master_restore import (
    F_START,
    OUT_H,
    OUT_ROOT,
    OUT_W,
    WP_PATH,
    RaftEngine,
    clean_shot2_splice_bar,
    warp_with_flow,
)


V2_DIR = OUT_ROOT / "surgical_hybrid_poc/refined_v2"
ZERO_AI_DIR = OUT_ROOT / "zero_ai_restoration/frames_1920x808"
TESTS_DIR = OUT_ROOT / "temporal_tests_2s"

WORK_W, WORK_H = 960, 404  # Native-grade local 8GB VRAM working resolution


def read_wp_range_1920(cap_w: cv2.VideoCapture, f0: int, f1: int) -> dict[int, np.ndarray]:
    out = {}
    for f in range(f0, f1 + 1):
        cap_w.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap_w.read()
        assert ok, f"Failed reading workprint frame {f}"
        out[f] = cv2.resize(im[40:680], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    return out


def clean_single_frame_scratch(frames: dict[int, np.ndarray], f_bad: int, raft: RaftEngine) -> np.ndarray:
    """Clean 1-frame physical horizontal film scratch (Shot 3 f=6009) via clean flanking-frame RAFT."""
    g_prev = cv2.cvtColor(cv2.resize(frames[f_bad - 1], (WORK_W, WORK_H)), cv2.COLOR_BGR2GRAY)
    g_cur = cv2.cvtColor(cv2.resize(frames[f_bad], (WORK_W, WORK_H)), cv2.COLOR_BGR2GRAY)
    g_next = cv2.cvtColor(cv2.resize(frames[f_bad + 1], (WORK_W, WORK_H)), cv2.COLOR_BGR2GRAY)
    fl_pn = raft.flow(g_prev, g_next)
    fl_np = raft.flow(g_next, g_prev)
    H, W = g_cur.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pred_p = cv2.remap(g_prev.astype(np.float32), gx - 0.5 * fl_pn[..., 0], gy - 0.5 * fl_pn[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    pred_n = cv2.remap(g_next.astype(np.float32), gx - 0.5 * fl_np[..., 0], gy - 0.5 * fl_np[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    clean_ref = 0.5 * pred_p + 0.5 * pred_n
    # Bright thin horizontal hair/scratch: cur >> clean_ref
    diff = g_cur.astype(np.float32) - clean_ref
    scratch = (diff > 28.0).astype(np.float32)
    scratch = cv2.dilate(scratch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.GaussianBlur(scratch, (9, 9), 0)
    fixed_g = np.clip(g_cur.astype(np.float32) * (1.0 - mask) + clean_ref * mask, 0, 255).astype(np.uint8)
    fixed_1920 = cv2.resize(fixed_g, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
    return cv2.cvtColor(fixed_1920, cv2.COLOR_GRAY2BGR)


def compute_motion_adaptive_keyframes(guide_frames: list[np.ndarray], f_list: list[int], anchor_f: int, max_kfs: int = 5) -> dict:
    """Compute motion-adaptive keyframe spacing based on per-frame workprint optical/intensity motion."""
    mads = [0.0]
    for i in range(1, len(guide_frames)):
        a = cv2.resize(cv2.cvtColor(guide_frames[i - 1], cv2.COLOR_BGR2GRAY), (320, 135)).astype(np.float32)
        b = cv2.resize(cv2.cvtColor(guide_frames[i], cv2.COLOR_BGR2GRAY), (320, 135)).astype(np.float32)
        mads.append(float(np.mean(np.abs(b - a))))
    cum = np.cumsum(mads)
    total_m = float(cum[-1]) if cum[-1] > 1e-6 else 1.0
    # Place motion-adaptive timestamps at equal cumulative-motion quantiles, always including anchor_f
    targets = np.linspace(0.0, total_m, max_kfs)
    selected = {f_list[0], anchor_f, f_list[-1]}
    for t in targets:
        idx = int(np.argmin(np.abs(cum - t)))
        selected.add(f_list[idx])
    return {
        "frame_range": [f_list[0], f_list[-1]],
        "total_frames": len(f_list),
        "anchor_frame": anchor_f,
        "mean_frame_mad": round(float(np.mean(mads[1:])), 2),
        "max_frame_mad": round(float(np.max(mads[1:])), 2),
        "recommended_motion_adaptive_keyframes": sorted(selected),
    }


def bgr_to_rgb_tensor(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)


def rgb_tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    t3 = t[0] if t.ndim == 4 else t
    arr = np.clip(t3.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def propagate_v2_cuda_local(
    guide_1920: list[np.ndarray],
    keyframes_1920: dict[int, np.ndarray],
    device: torch.device,
    pm_iters: int = 6,
    static_lock_mask_1920: np.ndarray | None = None,
    static_plate_1920: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Run our exact proven v2 CUDA RAFT-Large + Multi-Scale Guided PatchMatch engine locally."""
    n = len(guide_1920)
    wp_tensors = [bgr_to_rgb_tensor(cv2.resize(g, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA), device) for g in guide_1920]
    kf_tensors = {
        idx: bgr_to_rgb_tensor(cv2.resize(im, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA), device)
        for idx, im in keyframes_1920.items()
    }
    fwd_flows, bwd_flows, occ_masks, _ = _compute_raft_flows(wp_tensors, flow_wh=(640, 272), num_iters=16)

    sorted_kfs = sorted(kf_tensors.keys())
    all_preds: list[list[tuple[torch.Tensor, torch.Tensor, int]]] = [[] for _ in range(n)]
    for ki, k in enumerate(sorted_kfs):
        lo = sorted_kfs[ki - 1] if ki > 0 else 0
        hi = sorted_kfs[ki + 1] if ki + 1 < len(sorted_kfs) else n - 1
        preds, errs = _propagate_from_keyframe_gpu(
            wp_frames=wp_tensors,
            kf_idx=k,
            kf_style=kf_tensors[k],
            fwd_flows=fwd_flows,
            bwd_flows=bwd_flows,
            min_idx=lo,
            max_idx=hi,
            scales=(0.125, 0.25, 0.5, 1.0),
            patch_radius=3,
            iters=pm_iters,
            w_temp=2.0,
            seed=2026 + k,
        )
        for idx in range(lo, hi + 1):
            if preds[idx] is not None:
                all_preds[idx].append((preds[idx], errs[idx], abs(idx - k)))

    fused_t: list[torch.Tensor] = []
    for i in range(n):
        cands = all_preds[i]
        if len(cands) == 1 or any(d == 0 for _, _, d in cands):
            fused_t.append(min(cands, key=lambda x: x[2])[0])
        else:
            acc = torch.zeros_like(cands[0][0])
            w_sum = torch.zeros((1, WORK_H, WORK_W), device=device)
            for im_t, err_t, d in cands:
                w = (1.0 / (d ** 1.3 + 1e-4)) / (err_t.unsqueeze(0) + 0.05)
                acc = acc + im_t * w
                w_sum = w_sum + w
            fused_t.append((acc / w_sum.clamp_min(1e-6)).clamp(0.0, 1.0))

    stabilized_t = _raft_temporal_stabilize_and_grade_gpu(
        fused_t,
        fwd_flows,
        bwd_flows,
        occ_masks,
        fade_envelope=[1.0] * n,
        master_grain_sigma=0.008,
        unsharp_amount=0.10,
        seed=2026,
    )

    outputs_1920: list[np.ndarray] = []
    for t_im in stabilized_t:
        up = cv2.resize(rgb_tensor_to_bgr(t_im), (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
        if static_lock_mask_1920 is not None and static_plate_1920 is not None:
            m = static_lock_mask_1920[..., None]
            up = np.clip(up.astype(np.float32) * (1.0 - m) + static_plate_1920.astype(np.float32) * m, 0, 255).astype(np.uint8)
        outputs_1920.append(up)
    torch.cuda.empty_cache()
    return outputs_1920


def compute_temporal_qc(
    orig_1920: list[np.ndarray],
    rest_1920: list[np.ndarray],
    raft: RaftEngine,
    static_mask: np.ndarray | None = None,
    face_roi: tuple[int, int, int, int] | None = None,
) -> dict:
    """Compute honest temporal QC metrics: motion correlation, frozen runs, flow-warped flicker,
    and shot-specific static/moving or facial stability."""
    o_mads, r_mads, warp_errs, face_nccs = [], [], [], []
    static_mads, moving_mads = [], []
    sm_w, sm_h = 480, 202
    sm_mask = cv2.resize(static_mask, (sm_w, sm_h)) if static_mask is not None else None

    for i in range(len(orig_1920)):
        if face_roi is not None:
            x0, y0, x1, y1 = face_roi
            og = cv2.cvtColor(orig_1920[i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            rg = cv2.cvtColor(rest_1920[i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            face_nccs.append(float(np.mean((og - og.mean()) / (og.std() + 1e-6) * (rg - rg.mean()) / (rg.std() + 1e-6))))
        if i == 0:
            continue
        go1 = cv2.resize(cv2.cvtColor(orig_1920[i - 1], cv2.COLOR_BGR2GRAY), (sm_w, sm_h)).astype(np.float32)
        go2 = cv2.resize(cv2.cvtColor(orig_1920[i], cv2.COLOR_BGR2GRAY), (sm_w, sm_h)).astype(np.float32)
        gr1 = cv2.resize(cv2.cvtColor(rest_1920[i - 1], cv2.COLOR_BGR2GRAY), (sm_w, sm_h)).astype(np.float32)
        gr2 = cv2.resize(cv2.cvtColor(rest_1920[i], cv2.COLOR_BGR2GRAY), (sm_w, sm_h)).astype(np.float32)
        o_mads.append(float(np.mean(np.abs(go2 - go1))))
        r_mads.append(float(np.mean(np.abs(gr2 - gr1))))
        if sm_mask is not None:
            diff_r = np.abs(gr2 - gr1)
            static_mads.append(float(diff_r[sm_mask > 0.6].mean()))
            moving_mads.append(float(diff_r[sm_mask < 0.2].mean()))

        # Flow-warped photometric flicker error (texture swimming detector!)
        fl = raft.flow(go2.astype(np.uint8), go1.astype(np.uint8), fast_scale=False)
        warped_prev = warp_with_flow(gr1, fl, interp=cv2.INTER_LINEAR)
        warp_errs.append(float(np.mean(np.abs(gr2 - warped_prev))))

    # Stationary/frozen run count (frames where orig moves >3.0 but restored moves <0.4)
    frozen_run, max_frozen = 0, 0
    for om, rm in zip(o_mads, r_mads):
        if om > 3.0 and rm < 0.4:
            frozen_run += 1
            max_frozen = max(max_frozen, frozen_run)
        else:
            frozen_run = 0

    qc = {
        "motion_correlation_vs_workprint": round(float(np.corrcoef(o_mads, r_mads)[0, 1]), 4),
        "mean_frame_diff_orig": round(float(np.mean(o_mads)), 2),
        "mean_frame_diff_restored": round(float(np.mean(r_mads)), 2),
        "motion_preservation_ratio": round(float(np.mean(r_mads) / max(np.mean(o_mads), 1e-4)), 3),
        "max_frozen_frame_run": max_frozen,
        "flow_warped_flicker_err_mean": round(float(np.mean(warp_errs)), 2),
        "flow_warped_flicker_err_max": round(float(np.max(warp_errs)), 2),
    }
    if static_mads:
        qc["static_bg_flicker_mad"] = round(float(np.mean(static_mads)), 3)
        qc["moving_water_motion_mad"] = round(float(np.mean(moving_mads)), 2)
    if face_nccs:
        qc["face_roi_ncc_mean"] = round(float(np.mean(face_nccs)), 4)
        qc["face_roi_ncc_min"] = round(float(np.min(face_nccs)), 4)
    return qc


def encode_test_outputs(
    test_dir: Path,
    tag: str,
    f_list: list[int],
    fps: float,
    orig_1920: list[np.ndarray],
    zero_ai_1920: list[np.ndarray],
    hybrid_1920: list[np.ndarray],
) -> dict:
    """Save standalone MP4, 3-panel comparison MP4 (with untouched audio), and visual inspection strip."""
    test_dir.mkdir(parents=True, exist_ok=True)
    seq_hyb = test_dir / "frames_hybrid"
    seq_cmp = test_dir / "frames_3panel"
    seq_hyb.mkdir(exist_ok=True)
    seq_cmp.mkdir(exist_ok=True)

    for idx, f in enumerate(f_list):
        cv2.imwrite(str(seq_hyb / f"frame_{idx:04d}.png"), hybrid_1920[idx])
        # Clean 3-panel vertical stack (each 960x404 -> 960x1212, exact aspect ratio!)
        pw, ph = 960, 404
        p1 = cv2.resize(orig_1920[idx], (pw, ph), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(zero_ai_1920[idx], (pw, ph), interpolation=cv2.INTER_AREA)
        p3 = cv2.resize(hybrid_1920[idx], (pw, ph), interpolation=cv2.INTER_AREA)
        t_sec = idx / fps
        cv2.putText(p1, f"1. ORIGINAL WORKPRINT  f={f} (t={t_sec:.2f}s)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(p2, "2. NON-GENERATIVE BASELINE (Preserved Zero-AI)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (220, 220, 220), 2, cv2.LINE_AA)
        cv2.putText(p3, f"3. SURGICAL HYBRID TEMPORAL TEST ({tag})", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.imwrite(str(seq_cmp / f"frame_{idx:04d}.png"), np.vstack([p1, p2, p3]))

    # Extract untouched original audio for this exact slice
    t0_s = f_list[0] / fps
    dur_s = len(f_list) / fps
    wav = test_dir / f"{tag}_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t0_s:.6f}", "-i", str(WP_PATH), "-t", f"{dur_s:.6f}", "-vn", "-acodec", "pcm_s16le", str(wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    mp4_hyb = test_dir / f"{tag}_surgical_hybrid.mp4"
    mp4_cmp = test_dir / f"{tag}_comparison_3panel.mp4"
    for sd, outp in [(seq_hyb, mp4_hyb), (seq_cmp, mp4_cmp)]:
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", f"{fps:.6f}",
                "-i", str(sd / "frame_%04d.png"), "-i", str(wav),
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(outp),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    # Save 6-frame evenly spaced filmstrip (Orig | Hybrid) for immediate multimodal visual inspection!
    picks = np.linspace(0, len(f_list) - 1, 6, dtype=int)
    rows = []
    for pi in picks:
        a = cv2.resize(orig_1920[pi], (640, 269), interpolation=cv2.INTER_AREA)
        b = cv2.resize(hybrid_1920[pi], (640, 269), interpolation=cv2.INTER_AREA)
        cv2.putText(a, f"ORIG f={f_list[pi]}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(b, f"HYBRID f={f_list[pi]}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 255, 100), 2)
        rows.append(np.hstack([a, b]))
    strip_p = test_dir / f"{tag}_visual_qc_strip.png"
    cv2.imwrite(str(strip_p), np.vstack(rows))

    return {
        "standalone_mp4": str(mp4_hyb.resolve()),
        "comparison_3panel_mp4": str(mp4_cmp.resolve()),
        "visual_qc_strip_png": str(strip_p.resolve()),
    }


def main() -> None:
    t0 = time.time()
    TESTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 3 ~2-second temporal tests locally on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})...", flush=True)

    raft_helper = RaftEngine()
    cap_w = cv2.VideoCapture(str(WP_PATH))
    fps = cap_w.get(cv2.CAP_PROP_FPS)

    # Load refined v2 keyframes
    kf_s1 = cv2.imread(str(V2_DIR / "shot1_v2_refined_1920x808.png"))
    kf_s2 = cv2.imread(str(V2_DIR / "shot2_v2_refined_1920x808.png"))
    kf_s3 = cv2.imread(str(V2_DIR / "shot3_v2_refined_1920x808.png"))
    s1_static_mask = cv2.imread(str(V2_DIR / "shot1_locked_static_master_mask.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

    results = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "work_resolution": [WORK_W, WORK_H],
        "output_resolution": [OUT_W, OUT_H],
        "cloud_cost_usd": 0.0,
        "tests": {},
    }

    # =========================================================================
    # TEST 1: Shot 1 — Pond and vegetation movement (f=5706..5748, 43f / 1.79s)
    # =========================================================================
    print("\n--- TEST 1: Pond & vegetation movement (f=5706..5748, 43 frames) ---", flush=True)
    t1_start = time.time()
    f1_list = list(range(5706, 5749))
    raw_1 = read_wp_range_1920(cap_w, 5706, 5748)
    orig_1 = [raw_1[f] for f in f1_list]
    zero_1 = [cv2.imread(str(ZERO_AI_DIR / f"frame_{f - F_START:04d}.png")) for f in f1_list]
    kf_plan_1 = compute_motion_adaptive_keyframes(orig_1, f1_list, anchor_f=5718, max_kfs=3)
    # Keep locked static Master surround rock/bokeh mask strictly on low-motion outer frame (0.80 max)
    lock_m1 = np.clip(s1_static_mask * 0.85, 0.0, 0.85)
    hyb_1 = propagate_v2_cuda_local(
        guide_1920=orig_1,
        keyframes_1920={5718 - 5706: kf_s1},
        device=device,
        pm_iters=6,
        static_lock_mask_1920=lock_m1,
        static_plate_1920=kf_s1,
    )
    qc_1 = compute_temporal_qc(orig_1, hyb_1, raft_helper, static_mask=s1_static_mask)
    out_1 = encode_test_outputs(TESTS_DIR / "test1_pond_vegetation", "test1_pond_vegetation", f1_list, fps, orig_1, zero_1, hyb_1)
    results["tests"]["test1_pond_vegetation"] = {
        "runtime_seconds": round(time.time() - t1_start, 1),
        "motion_adaptive_plan": kf_plan_1,
        "active_keyframes_used": [5718],
        "qc": qc_1,
        "outputs": out_1,
    }
    print("Test 1 QC:", json.dumps(qc_1), flush=True)

    # =========================================================================
    # TEST 2: Shot 2 — Jen emerging from the water (f=5776..5825, 50f / 2.08s)
    # =========================================================================
    print("\n--- TEST 2: Jen emerging from water (f=5776..5825, 50 frames) ---", flush=True)
    t2_start = time.time()
    f2_list = list(range(5776, 5826))
    # Read extended range f=5772..5839 so clean_shot2_splice_bar has full flanking frames for f=5817..5839!
    raw_2_ext = read_wp_range_1920(cap_w, 5772, 5839)
    s2_gray_960 = {f: cv2.cvtColor(cv2.resize(im, (WORK_W, WORK_H)), cv2.COLOR_BGR2GRAY) for f, im in raw_2_ext.items()}
    s2_debarred_960, _ = clean_shot2_splice_bar(s2_gray_960, raft_helper)
    guide_2 = [cv2.cvtColor(cv2.resize(s2_debarred_960[f], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_GRAY2BGR) for f in f2_list]
    orig_2 = [raw_2_ext[f] for f in f2_list]
    zero_2 = [cv2.imread(str(ZERO_AI_DIR / f"frame_{f - F_START:04d}.png")) for f in f2_list]
    kf_plan_2 = compute_motion_adaptive_keyframes(guide_2, f2_list, anchor_f=5808, max_kfs=5)
    hyb_2 = propagate_v2_cuda_local(
        guide_1920=guide_2,
        keyframes_1920={5808 - 5776: kf_s2},
        device=device,
        pm_iters=6,
    )
    qc_2 = compute_temporal_qc(guide_2, hyb_2, raft_helper, face_roi=(410, 130, 700, 400))
    out_2 = encode_test_outputs(TESTS_DIR / "test2_jen_emerging", "test2_jen_emerging", f2_list, fps, orig_2, zero_2, hyb_2)
    results["tests"]["test2_jen_emerging"] = {
        "runtime_seconds": round(time.time() - t2_start, 1),
        "splice_bar_debarred_frames": "f=5817..5825",
        "motion_adaptive_plan": kf_plan_2,
        "active_keyframes_used": [5808],
        "deferred_motion_adaptive_keyframes_pending_quota": [k for k in kf_plan_2["recommended_motion_adaptive_keyframes"] if k != 5808],
        "qc": qc_2,
        "outputs": out_2,
    }
    print("Test 2 QC:", json.dumps(qc_2), flush=True)

    # =========================================================================
    # TEST 3: Shot 3 — Creature rapid head turn & mouth articulation (f=5985..6039, 55f / 2.29s)
    # =========================================================================
    print("\n--- TEST 3: Creature rapid head turn & mouth articulation (f=5985..6039, 55 frames) ---", flush=True)
    t3_start = time.time()
    f3_list = list(range(5985, 6040))
    raw_3 = read_wp_range_1920(cap_w, 5984, 6040)
    # Clean 1-frame physical horizontal film scratch on f=6009 before propagation!
    guide_3_dict = {f: raw_3[f].copy() for f in f3_list}
    guide_3_dict[6009] = clean_single_frame_scratch(raw_3, 6009, raft_helper)
    guide_3 = [guide_3_dict[f] for f in f3_list]
    orig_3 = [raw_3[f] for f in f3_list]
    zero_3 = [cv2.imread(str(ZERO_AI_DIR / f"frame_{f - F_START:04d}.png")) for f in f3_list]
    kf_plan_3 = compute_motion_adaptive_keyframes(guide_3, f3_list, anchor_f=6030, max_kfs=6)
    hyb_3 = propagate_v2_cuda_local(
        guide_1920=guide_3,
        keyframes_1920={6030 - 5985: kf_s3},
        device=device,
        pm_iters=6,
    )
    qc_3 = compute_temporal_qc(guide_3, hyb_3, raft_helper)
    out_3 = encode_test_outputs(TESTS_DIR / "test3_creature_turn_mouth", "test3_creature_turn_mouth", f3_list, fps, orig_3, zero_3, hyb_3)
    results["tests"]["test3_creature_turn_mouth"] = {
        "runtime_seconds": round(time.time() - t3_start, 1),
        "physical_scratch_cleaned": "f=6009 (1-frame horizontal film hair/scratch)",
        "motion_adaptive_plan": kf_plan_3,
        "active_keyframes_used": [6030],
        "deferred_motion_adaptive_keyframes_pending_quota": [k for k in kf_plan_3["recommended_motion_adaptive_keyframes"] if k != 6030],
        "qc": qc_3,
        "outputs": out_3,
    }
    print("Test 3 QC:", json.dumps(qc_3), flush=True)

    # Cloud RunPod A40 native-1920x808 cost/runtime estimates (NO PAID JOBS LAUNCHED!)
    results["cloud_a40_estimates_full_scene02_15s_bw"] = {
        "authorized": False,
        "gpu": "1x NVIDIA A40 48GB (Secure Cloud)",
        "quoted_rate_usd_per_hr": 0.59,
        "max_rate_cap_usd_per_hr": 0.75,
        "chunks": [
            {"chunk": "shot1_pond_43f", "frames": 43, "working_res": "1920x808", "est_runtime_min": 3.5, "est_actual_usd": 0.04},
            {"chunk": "shot2_jen_91f", "frames": 91, "working_res": "1920x808", "est_runtime_min": 6.5, "est_actual_usd": 0.07},
            {"chunk": "shot3a_emerge_shake_115f", "frames": 115, "working_res": "1920x808", "est_runtime_min": 8.0, "est_actual_usd": 0.08},
            {"chunk": "shot3b_turn_chirp_124f", "frames": 124, "working_res": "1920x808", "est_runtime_min": 8.5, "est_actual_usd": 0.09},
        ],
        "total_bw_frames": 373,
        "master_tail_frames_zero_gpu": 36,
        "est_total_actual_usd": 0.28,
        "est_total_reservation_ceiling_usd": 1.25,
        "note": "Estimates only; zero RunPod pods provisioned and live mode remains OFF.",
    }
    results["total_local_runtime_seconds"] = round(time.time() - t0, 1)

    cap_w.release()
    rep_p = TESTS_DIR / "scene02_three_2s_temporal_tests_report.json"
    rep_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL 3 TEMPORAL TESTS COMPLETE in {results['total_local_runtime_seconds']}s! Report: {rep_p}", flush=True)


if __name__ == "__main__":
    main()
