"""Complete 523-frame (f=5592..6114, 21.81s) Mystic Valley Production Pipeline.

Executes:
  1. Semantic mask-gated local CUDA RAFT-Large + Multi-Scale Guided PatchMatch propagation
     driven strictly by the 487 defect-corrected workprint guides (complete_523f_prep/guides_1920x808/)
     and separate per-frame motion masks (complete_523f_prep/masks_960x404/), using all verified
     single-camera Nano Banana keyframes from the recalculated motion-adaptive schedule.
  2. Exact workprint-matched optical cross-dissolve (f=6060..6078) into pixel-identical
     untouched theatrical HD Master tail (f=6079..6114, offset +1719, max_diff == 0).
  3. Validated Final Temporal Restoration Wash (src/puppet_restore/temporal_film_wash.py)
     isolated within editorial shot boundaries, preserving intentional lighting ramps,
     optical dissolve curve, natural water/puppet motion, and pixel-identical Master frames.
  4. Full autonomous quantitative & visual QC (defect severity, motion correlation,
     zero frozen runs, static bg stability, live water motion, before-vs-after wash metrics).
  5. Exports all 4 required deliverables with untouched original audio:
     - scene02_mystic_valley_complete_523f_restored.mp4
     - scene02_mystic_valley_complete_523f_orig_vs_restored.mp4
     - scene02_mystic_valley_complete_523f_before_vs_after_final_wash.mp4
     - scene02_mystic_valley_complete_523f_lossless_master.mkv (FFV1 lossless + PCM audio)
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from puppet_restore.cloud_a40_worker import _compute_raft_flows, _propagate_from_keyframe_gpu
from puppet_restore.source_defect_qc import measure_source_defect_metrics
from puppet_restore.temporal_film_wash import (
    FinalTemporalWashConfig,
    apply_final_temporal_wash,
    measure_flicker,
)
from run_scene02_three_2s_temporal_tests import bgr_to_rgb_tensor, compute_temporal_qc, rgb_tensor_to_bgr
from run_scene02_zero_ai_master_restore import RaftEngine, find_exact_master_dissolve_offset

WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
PREP_DIR = OUT_ROOT / "complete_523f_prep"
GUIDES_1920_DIR = PREP_DIR / "guides_1920x808"
MASKS_960_DIR = PREP_DIR / "masks_960x404"
KEYFRAMES_DIR = PREP_DIR / "verified_keyframes_1920x808"
PROD_DIR = OUT_ROOT / "production_complete_523f"

WORK_W, WORK_H = 960, 404
OUT_W, OUT_H = 1920, 808
FPS = 24000.0 / 1001.0  # 23.976023976...

F_SCENE_START = 5592
F_SHOT1_END = 5748
F_SHOT2_START = 5749
F_SHOT2_END = 5839
F_SHOT3_START = 5840
F_DISSOLVE_START = 6060
F_DISSOLVE_END = 6078
F_MASTER_START = 6079
F_MASTER_END = 6114
MASTER_OFFSET = 1719


def _load_mask_bundle(f: int) -> dict[str, np.ndarray]:
    d = np.load(str(MASKS_960_DIR / f"masks_f{f:04d}.npz"))
    return {k: d[k].astype(np.float32) / 255.0 for k in d.files}


def _build_semantic_guide_tensor(
    guide_1920: np.ndarray,
    masks_960: dict[str, np.ndarray],
    shot_name: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build BOTH:
      - flow_tensor (clean grayscale 3ch for RAFT optical flow — never distorts motion!)
      - pm_guide_tensor (clean guide in R + semantic mask channels in G/B for mask-gated PatchMatch!)
    """
    g960 = cv2.resize(guide_1920, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    if g960.ndim == 3:
        g960 = cv2.cvtColor(g960, cv2.COLOR_BGR2GRAY)
    g01 = g960.astype(np.float32) / 255.0

    # Clean 3ch tensor for RAFT optical flow
    flow_arr = np.stack([g01, g01, g01], axis=0)[None, ...]
    flow_t = torch.from_numpy(flow_arr).contiguous().to(device)

    # Semantic mask-encoded guide tensor for PatchMatch (prevents fern->creature & water->Jen bleed!)
    if shot_name == "shot1":
        m1 = masks_960["water"]
        m2 = masks_960["foliage_moving_stalk"]
        w_sem = 0.38
    elif shot_name == "shot2":
        m1 = np.clip(masks_960["jen_face"] + masks_960["jen_torso"], 0.0, 1.0)
        m2 = np.clip(masks_960["jen_hair"] * 0.85 + masks_960["rock_foliage"] * 0.35, 0.0, 1.0)
        w_sem = 0.44
    else:  # shot3
        m1 = np.clip(masks_960["creature_head_mouth"] + masks_960["creature_fur_body"] * 0.85, 0.0, 1.0)
        m2 = np.clip(masks_960["antennae"] * 1.0 + masks_960["creature_head_mouth"] * 0.40, 0.0, 1.0)
        w_sem = 0.48

    c0 = g01
    c1 = (1.0 - w_sem) * g01 + w_sem * m1
    c2 = (1.0 - w_sem) * g01 + w_sem * m2
    pm_arr = np.stack([c0, c1, c2], axis=0)[None, ...]
    pm_t = torch.from_numpy(pm_arr).contiguous().to(device)
    return flow_t, pm_t


def propagate_shot_mask_gated_cuda(
    f_list: list[int],
    guides_1920: list[np.ndarray],
    keyframes_by_abs_f: dict[int, np.ndarray],
    shot_name: str,
    device: torch.device,
    pm_iters: int = 6,
    static_lock_mask_1920: np.ndarray | None = None,
    static_plate_1920: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Semantic mask-gated local CUDA RAFT-Large + Multi-Scale Guided PatchMatch propagation."""
    n = len(f_list)
    f_to_local = {f: i for i, f in enumerate(f_list)}
    flow_tensors: list[torch.Tensor] = []
    pm_tensors: list[torch.Tensor] = []
    for f, g in zip(f_list, guides_1920):
        masks = _load_mask_bundle(f)
        ft, pt = _build_semantic_guide_tensor(g, masks, shot_name, device)
        flow_tensors.append(ft)
        pm_tensors.append(pt)

    # 1. Compute RAFT-Large optical flow strictly on CLEAN defect-corrected guides
    fwd_flows, bwd_flows, _, _ = _compute_raft_flows(flow_tensors, flow_wh=(640, 272), num_iters=16)

    # 2. Propagate from every verified keyframe using semantic mask-gated PatchMatch guides
    kf_tensors = {
        f_to_local[abs_f]: bgr_to_rgb_tensor(cv2.resize(im, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA), device)
        for abs_f, im in keyframes_by_abs_f.items()
        if abs_f in f_to_local
    }
    sorted_kfs = sorted(kf_tensors.keys())
    assert sorted_kfs, f"No keyframes found for {shot_name}"

    all_preds: list[list[tuple[torch.Tensor, torch.Tensor, int]]] = [[] for _ in range(n)]
    for ki, k in enumerate(sorted_kfs):
        lo = sorted_kfs[ki - 1] if ki > 0 else 0
        hi = sorted_kfs[ki + 1] if ki + 1 < len(sorted_kfs) else n - 1
        preds, errs = _propagate_from_keyframe_gpu(
            wp_frames=pm_tensors,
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

    # 3. Distance- & error-weighted fusion across adjacent adaptive keyframes + full-res detail preservation
    out_1920: list[np.ndarray] = []
    for i, abs_f in enumerate(f_list):
        if abs_f in keyframes_by_abs_f:
            out_1920.append(keyframes_by_abs_f[abs_f].copy())
            continue
        cands = all_preds[i]
        if len(cands) == 1:
            fused = cands[0][0]
        else:
            acc = torch.zeros((1, 3, WORK_H, WORK_W), device=device, dtype=torch.float32)
            w_sum = torch.zeros((1, 1, WORK_H, WORK_W), device=device, dtype=torch.float32)
            for im_t, err_t, d in cands:
                im4 = im_t if im_t.ndim == 4 else im_t.unsqueeze(0)
                err2d = err_t.reshape(WORK_H, WORK_W)
                w = ((1.0 / (d ** 1.35 + 1e-4)) / (err2d + 0.04)).view(1, 1, WORK_H, WORK_W)
                acc = acc + im4 * w
                w_sum = w_sum + w
            fused = acc / torch.clamp(w_sum, min=1e-6)
        bgr_960 = rgb_tensor_to_bgr(fused)
        bgr_1920 = cv2.resize(bgr_960, (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)

        # For locked-off Shot 1, softly anchor purely static rock/canopy pixels while leaving water/stalk 100% live!
        if static_lock_mask_1920 is not None and static_plate_1920 is not None:
            m3 = (static_lock_mask_1920 * 0.85)[..., None]
            bgr_1920 = np.clip(bgr_1920.astype(np.float32) * (1.0 - m3) + static_plate_1920.astype(np.float32) * m3, 0, 255).astype(np.uint8)
        out_1920.append(bgr_1920)

    torch.cuda.empty_cache()
    return out_1920


def _encode_h264(frames_dir: Path, wav_path: Path, out_mp4: Path, crf: int = 14) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24000/1001", "-start_number", "0",
            "-i", str(frames_dir / "f_%04d.png"), "-i", str(wav_path),
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-shortest", str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _encode_lossless_ffv1(frames_dir: Path, wav_path: Path, out_mkv: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24000/1001", "-start_number", "0",
            "-i", str(frames_dir / "f_%04d.png"), "-i", str(wav_path),
            "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-slicecrc", "1", "-pix_fmt", "bgr0",
            "-c:a", "pcm_s16le", "-shortest", str(out_mkv),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def main() -> None:
    t0 = time.time()
    PROD_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for local mask-gated propagation"

    # Load all verified keyframes in KEYFRAMES_DIR (named kf_fXXXX.png)
    keyframes: dict[int, np.ndarray] = {}
    for p in sorted(KEYFRAMES_DIR.glob("kf_f*.png")):
        abs_f = int(p.stem.split("_f")[1])
        im = cv2.imread(str(p))
        assert im is not None and im.shape[:2] == (OUT_H, OUT_W), f"Invalid keyframe {p}"
        keyframes[abs_f] = im
    print(f"Loaded {len(keyframes)} verified 1920x808 keyframes: {sorted(keyframes.keys())}", flush=True)

    # Load all 487 defect-corrected guides (f=5592..6078)
    guides: dict[int, np.ndarray] = {}
    for f in range(F_SCENE_START, F_DISSOLVE_END + 1):
        im = cv2.imread(str(GUIDES_1920_DIR / f"guide_f{f:04d}.png"))
        assert im is not None, f"Missing cleaned guide f={f}"
        guides[f] = im

    # Load original workprint frames (f=5592..6114) and exact untouched HD Master frames (f=6060..6114)
    wp_cap = cv2.VideoCapture(str(WP_PATH))
    ms_cap = cv2.VideoCapture(str(MS_PATH))
    dissolve_info = find_exact_master_dissolve_offset(wp_cap, ms_cap)
    m_off = int(dissolve_info["best_offset"])
    dissolve_alphas = {int(k): float(v) for k, v in dissolve_info["dissolve_alphas"].items()}
    print(f"Verified HD Master tail offset: +{m_off} (mean NCC={dissolve_info['mean_ncc']})", flush=True)

    orig_wp_1920: dict[int, np.ndarray] = {}
    wp_cap.set(cv2.CAP_PROP_POS_FRAMES, F_SCENE_START)
    for f in range(F_SCENE_START, F_MASTER_END + 1):
        ok, im = wp_cap.read()
        assert ok, f"Failed WP read f={f}"
        orig_wp_1920[f] = cv2.resize(im[40:680], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    wp_cap.release()

    master_1920: dict[int, np.ndarray] = {}
    ms_cap.set(cv2.CAP_PROP_POS_FRAMES, F_DISSOLVE_START + m_off)
    for f in range(F_DISSOLVE_START, F_MASTER_END + 1):
        ok, im = ms_cap.read()
        assert ok and im.shape[:2] == (OUT_H, OUT_W), f"Failed Master read mf={f + m_off}"
        master_1920[f] = im
    ms_cap.release()

    # =========================================================================
    # 1. PROPAGATE ALL 3 SHOTS WITH SEMANTIC MASK-GATED LOCAL CUDA PATCHMATCH
    # =========================================================================
    s1_list = list(range(F_SCENE_START, F_SHOT1_END + 1))
    s2_list = list(range(F_SHOT2_START, F_SHOT2_END + 1))
    s3_list = list(range(F_SHOT3_START, F_DISSOLVE_END + 1))

    # Build Shot 1 static_rock_foliage lock mask from f=5718 mask bundle
    m5718 = _load_mask_bundle(5718)
    s1_static_lock_1920 = cv2.resize(m5718["static_rock_foliage"], (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)

    cache_dir = PROD_DIR / "cache_prewash"
    cache_dir.mkdir(exist_ok=True)

    def _run_or_load_shot(tag: str, f_list: list[int], fn):
        d = cache_dir / tag
        d.mkdir(exist_ok=True)
        paths = [d / f"f_{f:04d}.png" for f in f_list]
        if all(p.exists() for p in paths):
            print(f"[{tag}] Loading {len(f_list)} cached pre-wash frames...", flush=True)
            return [cv2.imread(str(p)) for p in paths]
        res = fn()
        for p, im in zip(paths, res):
            cv2.imwrite(str(p), im)
        return res

    print(f"\n[Shot 1] Mask-gated CUDA propagation ({len(s1_list)} frames, f={s1_list[0]}..{s1_list[-1]})...", flush=True)
    s1_prop = _run_or_load_shot(
        "shot1",
        s1_list,
        lambda: propagate_shot_mask_gated_cuda(
            s1_list,
            [guides[f] for f in s1_list],
            {f: keyframes[f] for f in s1_list if f in keyframes},
            "shot1",
            device,
            pm_iters=6,
            static_lock_mask_1920=s1_static_lock_1920,
            static_plate_1920=keyframes[5718],
        ),
    )

    print(f"[Shot 2] Mask-gated CUDA propagation ({len(s2_list)} frames, f={s2_list[0]}..{s2_list[-1]})...", flush=True)
    s2_prop = _run_or_load_shot(
        "shot2",
        s2_list,
        lambda: propagate_shot_mask_gated_cuda(
            s2_list,
            [guides[f] for f in s2_list],
            {f: keyframes[f] for f in s2_list if f in keyframes},
            "shot2",
            device,
            pm_iters=6,
        ),
    )

    print(f"[Shot 3] Mask-gated CUDA propagation ({len(s3_list)} frames, f={s3_list[0]}..{s3_list[-1]})...", flush=True)
    s3_prop = _run_or_load_shot(
        "shot3",
        s3_list,
        lambda: propagate_shot_mask_gated_cuda(
            s3_list,
            [guides[f] for f in s3_list],
            {f: keyframes[f] for f in s3_list if f in keyframes},
            "shot3",
            device,
            pm_iters=6,
        ),
    )

    # Blend Shot 3 optical dissolve tail (f=6060..6078) using exact measured workprint optical alpha!
    for i, f in enumerate(s3_list):
        if f >= F_DISSOLVE_START:
            a = dissolve_alphas.get(f, (f - F_DISSOLVE_START) / float(F_DISSOLVE_END - F_DISSOLVE_START + 1))
            s3_prop[i] = np.clip(
                s3_prop[i].astype(np.float32) * (1.0 - a) + master_1920[f].astype(np.float32) * a,
                0,
                255,
            ).astype(np.uint8)

    # Assemble complete 523-frame sequence BEFORE Final Temporal Wash
    master_tail_list = [master_1920[f].copy() for f in range(F_MASTER_START, F_MASTER_END + 1)]
    pre_wash_frames = s1_prop + s2_prop + s3_prop + master_tail_list
    all_abs_fs = list(range(F_SCENE_START, F_MASTER_END + 1))
    assert len(pre_wash_frames) == len(all_abs_fs) == 523

    # =========================================================================
    # 2. APPLY VALIDATED FINAL TEMPORAL RESTORATION WASH (Master-safe, shot-isolated)
    # =========================================================================
    print("\n[Final Wash] Applying validated Final Temporal Restoration Wash...", flush=True)
    raft = RaftEngine()

    def _raft_flow_960(ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
        # Compute RAFT at 960x404 and scale flow cleanly to 1920x808 for fast local GPU polish
        H, W = ga.shape[:2]
        a960 = cv2.resize(ga, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
        b960 = cv2.resize(gb, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
        fl = raft.flow(a960, b960)
        fl_up = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR)
        fl_up[..., 0] *= W / float(WORK_W)
        fl_up[..., 1] *= H / float(WORK_H)
        return fl_up

    shot_ranges = [
        (0, F_SHOT1_END - F_SCENE_START),                                # Shot 1: 0..156
        (F_SHOT2_START - F_SCENE_START, F_SHOT2_END - F_SCENE_START),    # Shot 2: 157..247
        (F_SHOT3_START - F_SCENE_START, F_DISSOLVE_END - F_SCENE_START), # Shot 3: 248..486
        (F_MASTER_START - F_SCENE_START, F_MASTER_END - F_SCENE_START),  # Master: 487..522
    ]
    dissolve_local_indices = set(range(F_DISSOLVE_START - F_SCENE_START, F_DISSOLVE_END - F_SCENE_START + 1))
    master_local_indices = set(range(F_MASTER_START - F_SCENE_START, F_MASTER_END - F_SCENE_START + 1))

    final_wash_cfg = FinalTemporalWashConfig(
        deflicker_window=7,
        deflicker_gain_bounds=(0.94, 1.06),
        chroma_stabilize_strength=0.35,
        enable_micro_shimmer_polish=True,
        shimmer_blend_alpha=0.16,
        shimmer_diff_thresh=12.0,
        shimmer_neighbor_tol=8.0,
        shimmer_max_flow_px=4.5,
        enable_film_grain=True,
        grain_sigma=1.9,
        grain_seed=1982,
        skip_deflicker_indices=dissolve_local_indices,
        untouched_master_indices=master_local_indices,
    )
    post_wash_frames, wash_stats = apply_final_temporal_wash(
        pre_wash_frames,
        shot_ranges=shot_ranges,
        config=final_wash_cfg,
        flow_fn=_raft_flow_960,
    )

    # Hard verification: untouched HD Master tail is strictly pixel-identical (max_diff == 0)
    master_max_diff = max(
        int(np.max(np.abs(post_wash_frames[idx].astype(np.int16) - master_1920[F_SCENE_START + idx].astype(np.int16))))
        for idx in master_local_indices
    )
    assert master_max_diff == 0, f"Master tail modified! max_diff={master_max_diff}"

    # =========================================================================
    # 3. EXTRACT UNTOUCHED ORIGINAL AUDIO & EXPORT ALL 4 DELIVERABLES
    # =========================================================================
    print("\n[Export] Extracting original untouched audio & encoding 4 deliverables...", flush=True)
    wav_path = PROD_DIR / "scene02_complete_523f_audio.wav"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{F_SCENE_START / FPS:.6f}",
            "-i", str(WP_PATH),
            "-t", f"{(len(all_abs_fs) + 1) / FPS:.6f}",
            "-vn", "-acodec", "pcm_s16le", str(wav_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    dir_standalone = PROD_DIR / "frames_standalone_1920x808"
    dir_orig_vs = PROD_DIR / "frames_orig_vs_restored"
    dir_wash_ab = PROD_DIR / "frames_before_vs_after_wash"
    for d in (dir_standalone, dir_orig_vs, dir_wash_ab):
        d.mkdir(exist_ok=True)

    for i, abs_f in enumerate(all_abs_fs):
        fin = post_wash_frames[i]
        pre = pre_wash_frames[i]
        org = orig_wp_1920[abs_f]
        cv2.imwrite(str(dir_standalone / f"f_{i:04d}.png"), fin)

        # 2-panel stacked 1280x538 per panel -> 1280x1076 clean Full-HD-friendly comparison
        pw, ph = 1280, 538
        tag_shot = "SHOT 1 (Pond)" if abs_f <= F_SHOT1_END else ("SHOT 2 (Jen)" if abs_f <= F_SHOT2_END else ("SHOT 3 (Creature)" if abs_f <= F_DISSOLVE_END else "HD MASTER (Untouched)"))

        p_org = cv2.resize(org, (pw, ph), interpolation=cv2.INTER_AREA)
        p_fin = cv2.resize(fin, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(p_org, f"ORIGINAL WORKPRINT | f={abs_f} ({abs_f/FPS:.2f}s) | {tag_shot}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(p_fin, f"RESTORED MYSTIC VALLEY (Mask-Gated + Final Wash) | f={abs_f}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.imwrite(str(dir_orig_vs / f"f_{i:04d}.png"), np.vstack([p_org, p_fin]))

        p_pre = cv2.resize(pre, (pw, ph), interpolation=cv2.INTER_AREA)
        p_pst = cv2.resize(fin, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(p_pre, f"BEFORE FINAL TEMPORAL WASH | f={abs_f} | {tag_shot}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 190, 255), 2, cv2.LINE_AA)
        cv2.putText(p_pst, f"AFTER FINAL TEMPORAL WASH (Deflicker + Shimmer + 35mm Grain) | f={abs_f}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 255, 100), 2, cv2.LINE_AA)
        cv2.imwrite(str(dir_wash_ab / f"f_{i:04d}.png"), np.vstack([p_pre, p_pst]))

    mp4_standalone = PROD_DIR / "scene02_mystic_valley_complete_523f_restored.mp4"
    mp4_orig_vs = PROD_DIR / "scene02_mystic_valley_complete_523f_orig_vs_restored.mp4"
    mp4_wash_ab = PROD_DIR / "scene02_mystic_valley_complete_523f_before_vs_after_final_wash.mp4"
    mkv_lossless = PROD_DIR / "scene02_mystic_valley_complete_523f_lossless_master.mkv"

    _encode_h264(dir_standalone, wav_path, mp4_standalone, crf=14)
    _encode_h264(dir_orig_vs, wav_path, mp4_orig_vs, crf=15)
    _encode_h264(dir_wash_ab, wav_path, mp4_wash_ab, crf=15)
    _encode_lossless_ffv1(dir_standalone, wav_path, mkv_lossless)

    # =========================================================================
    # 4. FULL AUTONOMOUS QUANTITATIVE QC + MULTI-SHOT VISUAL CONTACT SHEET
    # =========================================================================
    print("\n[QC] Computing complete per-shot temporal & defect QC...", flush=True)
    qc_shots = {}
    for name, s_lo, s_hi in [
        ("shot1_pond_157f", 0, F_SHOT1_END - F_SCENE_START),
        ("shot2_jen_91f", F_SHOT2_START - F_SCENE_START, F_SHOT2_END - F_SCENE_START),
        ("shot3_creature_239f", F_SHOT3_START - F_SCENE_START, F_DISSOLVE_END - F_SCENE_START),
    ]:
        sl_orig = [orig_wp_1920[F_SCENE_START + i] for i in range(s_lo, s_hi + 1)]
        sl_gd = [guides[F_SCENE_START + i] for i in range(s_lo, s_hi + 1)]
        sl_pre = pre_wash_frames[s_lo : s_hi + 1]
        sl_fin = post_wash_frames[s_lo : s_hi + 1]
        t_qc = compute_temporal_qc(
            sl_gd,
            sl_fin,
            raft,
            static_mask=s1_static_lock_1920 if name.startswith("shot1") else None,
            face_roi=(300, 50, 760, 420) if name.startswith("shot2") else None,
        )
        sample_idxs = np.linspace(0, len(sl_fin) - 1, 7, dtype=int)
        d_raw = [measure_source_defect_metrics(sl_orig[k])["defect_severity_score"] for k in sample_idxs]
        d_fin = [measure_source_defect_metrics(sl_fin[k], reference_for_macro_structure=sl_gd[k]) for k in sample_idxs]
        qc_shots[name] = {
            "temporal_qc": t_qc,
            "flicker_before_final_wash": measure_flicker(sl_pre),
            "flicker_after_final_wash": measure_flicker(sl_fin),
            "mean_raw_defect_severity": round(float(np.mean(d_raw)), 4),
            "mean_restored_defect_severity": round(float(np.mean([m["defect_severity_score"] for m in d_fin])), 4),
            "mean_restored_gy_over_gx": round(float(np.mean([m["anisotropy_gy_over_gx"] for m in d_fin])), 4),
            "mean_restored_macro_ncc": round(float(np.mean([m["macro_structure_ncc_lowpass"] for m in d_fin])), 4),
        }

    # Build 12-frame full-sequence visual QC contact sheet (including f=5592, 5718, 5748, 5776, 5808, 5822, 5935, 5958, 6003, 6009, 6030, 6085)
    qc_picks = [5592, 5660, 5718, 5748, 5776, 5792, 5808, 5822, 5935, 5958, 6003, 6030]
    sheet_rows = []
    for r in range(0, len(qc_picks), 3):
        tiles = []
        for pf in qc_picks[r : r + 3]:
            im = cv2.resize(post_wash_frames[pf - F_SCENE_START], (640, 269), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f"FINAL f={pf} ({pf/FPS:.2f}s)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (100, 255, 100), 2, cv2.LINE_AA)
            tiles.append(im)
        sheet_rows.append(np.hstack(tiles))
    qc_sheet_p = PROD_DIR / "scene02_complete_523f_final_qc_contact_sheet.png"
    cv2.imwrite(str(qc_sheet_p), np.vstack(sheet_rows))

    report = {
        "runtime_seconds": round(time.time() - t0, 1),
        "cloud_cost_usd": 0.0,
        "sequence_range": [F_SCENE_START, F_MASTER_END],
        "total_frames": len(all_abs_fs),
        "duration_sec": round(len(all_abs_fs) / FPS, 3),
        "keyframes_used": sorted(keyframes.keys()),
        "master_offset": m_off,
        "master_tail_max_pixel_diff": master_max_diff,
        "final_wash_stats": wash_stats,
        "per_shot_qc": qc_shots,
        "deliverables": {
            "standalone_restored_mp4": str(mp4_standalone.resolve()),
            "orig_vs_restored_mp4": str(mp4_orig_vs.resolve()),
            "before_vs_after_final_wash_mp4": str(mp4_wash_ab.resolve()),
            "lossless_master_mkv": str(mkv_lossless.resolve()),
            "qc_contact_sheet_png": str(qc_sheet_p.resolve()),
        },
    }
    report_p = PROD_DIR / "scene02_complete_523f_production_report.json"
    report_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nPRODUCTION COMPLETE in {report['runtime_seconds']}s! Report: {report_p}", flush=True)
    print(json.dumps(qc_shots, indent=2), flush=True)


if __name__ == "__main__":
    main()
