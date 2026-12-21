#!/usr/bin/env python
"""Prepare and assemble the full 20-second Dark Crystal Cloud A40 Workprint Restoration (00:10-00:30, f=240..719).

Preserves Master Shot 01 (f=0..178) and editorial black (f=179..259) pixel-identically (REQ-01, REQ-02).
Splits the remaining 15 seconds (00:15-00:30, f=360..719) into 4 bounded, seamless, zero-storage A40 jobs
joining on exact verified keyframes (f=360, f=456, shot cut f=506, f=612), each <= 107 frames so lossless
PNG archives stay safely under the 256 MB transfer limit and < 5 minutes GPU runtime.

Modes:
  --mode prepare  (CPU-only, non-billable): packs all 4 remaining work_bundle.tar archives with bundled
                  offline RAFT-Large weights + cloud_a40_worker.py (v2), writes job specs with SHA-256
                  digests, validates each via cloud-gpu-controller, and prints exact worst-case estimates.
  --mode assemble (CPU-only, post-run): stitches untouched Master (f=0..259) + 5s A40 (f=260..359) +
                  all 4 retrieved chunks (f=360..719) into the complete 30-second (720f) master-integrated
                  restoration, lossless FFV1 verification MKV, 4-panel 30s comparison, and full QC report.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from puppet_restore.cloud_a40_restoration import (
    _encode_video_with_audio,
    _label_panel,
    _photometric_stats,
    composite_practical_flames_from_ebsynth,
    compute_sha256,
    validate_gpu_execution_report,
    verify_deliverable_timing_and_audio,
    verify_master_preservation_lossless,
)
from puppet_restore.cloud_gpu_driver import build_a40_restoration_job_spec
from puppet_restore.hybrid_reconstruct_30s import detect_fixed_widescreen_crop_box
from puppet_restore.video_qc_engine import run_video_qc, score_against_calibration
from scripts.run_shot03_and_30s_ebsynth import (
    SHOT03_BG_ROIS,
    SHOT03_FG_ROIS,
    SHOT04_BG_ROIS,
    SHOT04_FG_ROIS,
    _fit_shot03_fullbleed_ecc,
    _warp_to_fullbleed,
)

DEFAULT_OUT = ROOT / "projects" / "puppet-theatre" / "outputs" / "cloud-a40-20s-workprint"
DEFAULT_5S_DIR = ROOT / "projects" / "puppet-theatre" / "outputs" / "cloud-a40-5s-experiment"
CGC_ROOT = Path(r"C:\dev-env\cloud-gpu-controller")
CGC_PYTHON = CGC_ROOT / ".venv" / "Scripts" / "python.exe"


@dataclass(frozen=True)
class ChunkPlan:
    chunk_id: str
    shot: str
    output_start: int
    output_end: int
    guide_start: int
    guide_end: int
    keyframe_indices: tuple[int, ...]
    anchor_frame: int
    harmonize_keyframes: bool
    use_shot03_ecc: bool


REMAINING_CHUNKS: tuple[ChunkPlan, ...] = (
    ChunkPlan(
        chunk_id="s03_b1_f0360_f0455",
        shot="shot03",
        output_start=360,
        output_end=455,
        guide_start=360,
        guide_end=456,
        keyframe_indices=(360, 384, 420, 456),
        anchor_frame=360,
        harmonize_keyframes=True,
        use_shot03_ecc=True,
    ),
    ChunkPlan(
        chunk_id="s03_b2_f0456_f0505",
        shot="shot03",
        output_start=456,
        output_end=505,
        guide_start=456,
        guide_end=505,
        keyframe_indices=(456, 480, 505),
        anchor_frame=456,
        harmonize_keyframes=True,
        use_shot03_ecc=True,
    ),
    ChunkPlan(
        chunk_id="s04_a_f0506_f0612",
        shot="shot04",
        output_start=506,
        output_end=612,
        guide_start=506,
        guide_end=612,
        keyframe_indices=(533, 560, 586, 612),
        anchor_frame=612,
        harmonize_keyframes=False,
        use_shot03_ecc=False,
    ),
    ChunkPlan(
        chunk_id="s04_b_f0613_f0719",
        shot="shot04",
        output_start=613,
        output_end=719,
        guide_start=612,
        guide_end=719,
        keyframe_indices=(612, 639, 692, 719),
        anchor_frame=639,
        harmonize_keyframes=False,
        use_shot03_ecc=False,
    ),
)


def _keyframe_catalog() -> tuple[dict[int, Path], set[int]]:
    """Return authoritative verified keyframe paths across Shot 03 and Shot 04 + set needing Shot 03 m_full warp."""
    outs = ROOT / "projects/puppet-theatre/outputs"
    kf_dir = outs / "cloud-exp-04-funeral-30s/keyframes"
    catalog: dict[int, Path] = {
        296: kf_dir / "s03_f0296_aligned_238.png",
        336: outs / "cloud-exp-02-temporal-consistency/cloud_exp_02_001207_nano_banana_cropped_238.png",
        360: outs / "cloud-exp-01-funeral-google/cloud_exp_01_nano_banana_cropped_238.png",
        384: outs / "cloud-exp-02-temporal-consistency/cloud_exp_02_001209_nano_banana_cropped_238.png",
        420: kf_dir / "s03_f0420_238.png",
        456: kf_dir / "s03_f0456_238.png",
        480: kf_dir / "s03_f0480_238.png",
        505: kf_dir / "s03_f0505_238.png",
    }
    for gi in (533, 560, 586, 612, 639, 692, 719):
        p_r2 = kf_dir / f"s04_f{gi:04d}_r2_238.png"
        catalog[gi] = p_r2 if p_r2.is_file() else (kf_dir / f"s04_f{gi:04d}_238.png")
    s03_needs_warp = {296, 420, 456, 480, 505}
    return catalog, s03_needs_warp


def _read_all_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    finally:
        cap.release()
    return frames


def _cgc_validate_and_estimate(job_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    val = subprocess.run(
        [str(CGC_PYTHON), "-m", "cloud_gpu_controller", "validate", str(job_path)],
        cwd=CGC_ROOT,
        capture_output=True,
        text=True,
    )
    est_code = (
        "import json\nfrom pathlib import Path\n"
        "from cloud_gpu_controller.estimate import estimate_job\n"
        "from cloud_gpu_controller.money import format_usd\n"
        "from cloud_gpu_controller.policy import Policy\n"
        "from cloud_gpu_controller.pricing import PriceBook\n"
        "from cloud_gpu_controller.providers.base import GpuOffer, StorageRates\n"
        "from cloud_gpu_controller.schema import load_job_spec\n"
        f"spec = load_job_spec(Path(r'{job_path}').read_text(encoding='utf-8'))\n"
        "pol = Policy.model_validate_json(Path('examples/live-benchmark/policy.json').read_text(encoding='utf-8'))\n"
        "now = 1_900_000_000\n"
        "out = {}\n"
        "for lbl, rate in [('a40_0.59', 590_000), ('cap_0.75', 750_000)]:\n"
        "    e = estimate_job(spec, pol, PriceBook([GpuOffer('NVIDIA A40', 1, rate, now, 'live')], StorageRates(137, 96, now, 'admin')), now)\n"
        "    out[lbl] = {'total_usd': format_usd(e.total_micros), 'lines_usd': {k: format_usd(v) for k, v in e.lines().items()}, 'billable_seconds': e.billable_seconds, 'window_seconds': e.window_seconds, 'phases': e.phases()}\n"
        "print(json.dumps(out))\n"
    )
    est = subprocess.run([str(CGC_PYTHON), "-c", est_code], cwd=CGC_ROOT, capture_output=True, text=True, check=True)
    return {"exit_code": val.returncode, "output": (val.stdout + val.stderr).strip()}, json.loads(est.stdout)


def _prepare(output_dir: Path) -> dict[str, Any]:
    orig_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"
    exp02_orig360 = next(
        (ROOT / "projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency").rglob("original_001208_f0360.png")
    )
    raw_frames = _read_all_frames(orig_30s)
    if len(raw_frames) < 720:
        raise RuntimeError(f"Expected 720 frames in {orig_30s}, got {len(raw_frames)}")
    y0, y1 = detect_fixed_widescreen_crop_box(raw_frames)
    wp_all = [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_LANCZOS4) for f in raw_frames]
    m_full = _fit_shot03_fullbleed_ecc(wp_all[360], exp02_orig360)

    kf_catalog, s03_needs_warp = _keyframe_catalog()
    worker_src = ROOT / "src" / "puppet_restore" / "cloud_a40_worker.py"
    cached_raft = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    raft_bytes = cached_raft.read_bytes() if cached_raft.is_file() else None
    src_sha = compute_sha256(orig_30s)

    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_summaries: list[dict[str, Any]] = []
    total_est_59 = 0.0
    total_est_75 = 0.0

    for plan in REMAINING_CHUNKS:
        cdir = output_dir / plan.chunk_id
        inputs_dir = cdir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        worker_staged = inputs_dir / "cloud_a40_worker.py"
        shutil.copy2(worker_src, worker_staged)
        bundle_path = inputs_dir / "work_bundle.tar"

        guide_indices = list(range(plan.guide_start, plan.guide_end + 1))
        out_indices = list(range(plan.output_start, plan.output_end + 1))
        if plan.use_shot03_ecc:
            guides = [_warp_to_fullbleed(wp_all[gi], m_full) for gi in guide_indices]
        else:
            guides = [wp_all[gi] for gi in guide_indices]

        kf_entries: dict[str, str] = {}
        kf_hashes: dict[str, str] = {}
        with tarfile.open(bundle_path, "w") as tf:
            for gi, img in zip(guide_indices, guides, strict=True):
                ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                if not ok:
                    raise RuntimeError(f"PNG encode failed for f={gi}")
                raw_b = enc.tobytes()
                ti = tarfile.TarInfo(name=f"workprint/frame_{gi:04d}.png")
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))

            for gi in plan.keyframe_indices:
                kpath = kf_catalog[gi]
                im = cv2.imread(str(kpath))
                if im is None:
                    raise FileNotFoundError(f"Missing keyframe f={gi}: {kpath}")
                im_1920 = cv2.resize(im, (1920, 808), interpolation=cv2.INTER_LANCZOS4)
                if plan.use_shot03_ecc and gi in s03_needs_warp:
                    im_1920 = _warp_to_fullbleed(im_1920, m_full)
                ok, enc = cv2.imencode(".png", im_1920, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                if not ok:
                    raise RuntimeError(f"PNG encode failed for kf f={gi}")
                raw_b = enc.tobytes()
                rel = f"keyframes/kf_{gi:04d}.png"
                kf_entries[str(gi)] = rel
                kf_hashes[str(gi)] = compute_sha256(kpath)
                ti = tarfile.TarInfo(name=rel)
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))

            bundled_raft_rel: str | None = None
            if raft_bytes is not None:
                bundled_raft_rel = "weights/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
                ti = tarfile.TarInfo(name=bundled_raft_rel)
                ti.size = len(raft_bytes)
                tf.addfile(ti, io.BytesIO(raft_bytes))

            meta = {
                "chunk_id": plan.chunk_id,
                "shot": plan.shot,
                "workprint_guide_frame_indices": guide_indices,
                "output_frame_indices": out_indices,
                "authoritative_anchor_frame": plan.anchor_frame,
                "harmonize_keyframes": plan.harmonize_keyframes,
                "fade_envelope": [1.0] * len(guide_indices),
                "keyframes": kf_entries,
                "source_keyframe_sha256": kf_hashes,
                "ecc_affine_matrix": m_full.tolist() if plan.use_shot03_ecc else None,
                "source_workprint_sha256": src_sha,
                "bundled_raft_weights": bundled_raft_rel,
            }
            mb = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
            ti = tarfile.TarInfo(name="bundle_meta.json")
            ti.size = len(mb)
            tf.addfile(ti, io.BytesIO(mb))

        job_spec = build_a40_restoration_job_spec(
            job_name=f"dark-crystal-a40-{plan.chunk_id.replace('_', '-')}",
            project="examples",
            gpu_type="NVIDIA A40",
            max_hourly_rate_usd="0.75",
            max_total_usd="1.00",
            max_runtime_minutes=15,
            bundle_path=bundle_path,
            worker_path=worker_staged,
            command=[
                "python3",
                "../inputs/cloud_a40_worker.py",
                "--bundle",
                "../inputs/work_bundle.tar",
                "--output-dir",
                "../outputs",
                "--require-cuda",
            ],
            container_disk_gb=25,
            max_output_mb=256,
            startup_timeout_minutes=10,
            env={"TORCH_HOME": "/job/work/torch_cache"},
        )
        job_path = cdir / f"job-{plan.chunk_id}.json"
        job_path.write_text(json.dumps(job_spec, indent=2) + "\n", encoding="utf-8")

        val, est = _cgc_validate_and_estimate(job_path)
        if val["exit_code"] != 0:
            raise RuntimeError(f"Validation failed for {job_path}: {val}")
        total_est_59 += float(est["a40_0.59"]["total_usd"])
        total_est_75 += float(est["cap_0.75"]["total_usd"])
        chunk_summaries.append({
            "chunk_id": plan.chunk_id,
            "shot": plan.shot,
            "output_range": [plan.output_start, plan.output_end],
            "output_frames": len(out_indices),
            "keyframes": list(plan.keyframe_indices),
            "bundle_path": str(bundle_path),
            "bundle_bytes": bundle_path.stat().st_size,
            "bundle_sha256": compute_sha256(bundle_path),
            "job_spec_path": str(job_path),
            "cgc_validate": val,
            "worst_case_estimate_usd_a40_059": est["a40_0.59"]["total_usd"],
            "worst_case_estimate_usd_cap_075": est["cap_0.75"]["total_usd"],
        })

    # Also update the staged 5s experiment with the verified v2 worker so it is ready if owner requests v2 re-run
    five_s_inputs = DEFAULT_5S_DIR / "inputs"
    if (five_s_inputs / "work_bundle.tar").is_file() and (DEFAULT_5S_DIR / "cloud-a40-5s-job.json").is_file():
        w5 = five_s_inputs / "cloud_a40_worker.py"
        shutil.copy2(worker_src, w5)
        j5 = DEFAULT_5S_DIR / "cloud-a40-5s-job.json"
        s5 = json.loads(j5.read_text(encoding="utf-8"))
        for item in s5["inputs"]:
            if item["path"] == "cloud_a40_worker.py":
                item["sha256"] = compute_sha256(w5)
                item["size_bytes"] = w5.stat().st_size
        j5.write_text(json.dumps(s5, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "scope": "remaining_15s_0015_0030_plus_5s_v2_worker_sync",
        "master_untouched_frames": [0, 178],
        "editorial_black_untouched_frames": [179, 259],
        "existing_5s_segment_frames": [260, 359],
        "remaining_chunks": chunk_summaries,
        "total_remaining_frames": sum(c["output_frames"] for c in chunk_summaries),
        "sum_worst_case_reservations_usd_a40_059": f"{total_est_59:.6f}",
        "sum_worst_case_reservations_usd_cap_075": f"{total_est_75:.6f}",
        "estimated_actual_runpod_spend_usd_a40_059": "0.35-0.50",
        "worker_sha256": compute_sha256(worker_src),
        "raft_weights_bundled": raft_bytes is not None,
    }
    manifest_path = output_dir / "workflow_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _load_retrieved_chunk(retrieved_dir: Path, expected_indices: list[int]) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    report_path = retrieved_dir / "gpu_execution_report.json"
    tar_path = retrieved_dir / "restored_frames.tar"
    if not report_path.is_file() or not tar_path.is_file():
        raise FileNotFoundError(f"Missing gpu_execution_report.json or restored_frames.tar in {retrieved_dir}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    problems = validate_gpu_execution_report(report)
    if problems:
        raise RuntimeError(f"REQ-08 GPU report invalid in {retrieved_dir}: {problems}")
    frames: dict[int, np.ndarray] = {}
    with tarfile.open(tar_path, "r") as tf:
        for gi in expected_indices:
            name = f"frame_{gi:04d}.png"
            m = tf.extractfile(name)
            if m is None:
                raise FileNotFoundError(f"Missing {name} in {tar_path}")
            arr = np.frombuffer(m.read(), dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError(f"Failed to decode {name} from {tar_path}")
            frames[gi] = im
    return frames, report


def _assemble(output_dir: Path, segment_5s_retrieved: Path, *, flame_fix: bool = False) -> dict[str, Any]:
    orig_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/original-30s.mp4"
    smoke06_30s = ROOT / "projects/puppet-theatre/outputs/smoke-06-funeral/reconstructed-30s.mp4"
    ebsynth_30s = ROOT / "projects/puppet-theatre/outputs/cloud-exp-06-autonomous-30s/funeral_reconstructed_30s_ebsynth_1920x808.mp4"
    exp02_orig360 = next(
        (ROOT / "projects/puppet-theatre/outputs/cloud-exp-02-temporal-consistency").rglob("original_001208_f0360.png")
    )
    cal_path = ROOT / "projects/puppet-theatre/outputs/qc-calibration-and-review/calibration_dataset.json"

    raw_orig = _read_all_frames(orig_30s)
    y0, y1 = detect_fixed_widescreen_crop_box(raw_orig)
    orig_1920 = [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_LANCZOS4) for f in raw_orig]
    m_full = _fit_shot03_fullbleed_ecc(orig_1920[360], exp02_orig360)
    orig_aligned = [
        _warp_to_fullbleed(orig_1920[i], m_full) if 260 <= i <= 505 else orig_1920[i]
        for i in range(720)
    ]

    smoke06_raw = _read_all_frames(smoke06_30s)
    smoke06_1920 = [cv2.resize(f[y0:y1, :], (1920, 808), interpolation=cv2.INTER_LANCZOS4) for f in smoke06_raw]
    ebsynth_1920 = _read_all_frames(ebsynth_30s)

    restored_by_idx: dict[int, np.ndarray] = {}
    gpu_reports: dict[str, Any] = {}

    # 1. Load 5s segment (f=260..359)
    f5, r5 = _load_retrieved_chunk(segment_5s_retrieved, list(range(260, 360)))
    restored_by_idx.update(f5)
    gpu_reports["s03_a_f0260_f0359"] = {k: v for k, v in r5.items() if k != "frame_hashes"}

    # 2. Load remaining 4 chunks (f=360..719)
    for plan in REMAINING_CHUNKS:
        rdir = output_dir / plan.chunk_id / "retrieved"
        fc, rc = _load_retrieved_chunk(rdir, list(range(plan.output_start, plan.output_end + 1)))
        restored_by_idx.update(fc)
        gpu_reports[plan.chunk_id] = {k: v for k, v in rc.items() if k != "frame_hashes"}

    # 3. Compose complete 720-frame sequence: f=0..259 UNTOUCHED master+black verbatim!
    full_restored: list[np.ndarray] = []
    for fi in range(720):
        if 260 <= fi <= 719:
            frame = restored_by_idx[fi]
            if flame_fix:
                frame = composite_practical_flames_from_ebsynth(
                    frame,
                    ebsynth_1920[fi],
                    orig_aligned[fi],
                    min_core_pixels=40 if fi <= 505 else 15,
                )
            full_restored.append(frame)
        else:
            full_restored.append(ebsynth_1920[fi].copy())

    deliv = output_dir / "deliverables"
    deliv.mkdir(parents=True, exist_ok=True)
    sfx = "_flamefix" if flame_fix else ""
    mp4_30s = _encode_video_with_audio(
        frames_bgr=full_restored,
        output_path=deliv / f"restored_funeral_30s_a40{sfx}.mp4",
        fps=24,
        audio_source_video=orig_30s,
        audio_start_sec=0.0,
        audio_duration_sec=30.0,
        lossless=False,
    )
    lossless_30s = _encode_video_with_audio(
        frames_bgr=full_restored,
        output_path=deliv / f"restored_funeral_30s{sfx}_lossless.mkv",
        fps=24,
        audio_source_video=orig_30s,
        audio_start_sec=0.0,
        audio_duration_sec=30.0,
        lossless=True,
    )

    grid_frames: list[np.ndarray] = []
    two_panel_frames: list[np.ndarray] = []
    a40_label = "A40 CUDA v2 + PRACTICAL FIRE (1920px)" if flame_fix else "A40 CUDA RESTORED (1920px)"
    for fi in range(720):
        tag_zone = "MASTER (UNTOUCHED)" if fi < 260 else ("SHOT 03" if fi <= 505 else "SHOT 04")
        tl = _label_panel(orig_aligned[fi], f"ORIGINAL {tag_zone} f={fi} ({fi / 24.0:.2f}s)", (960, 404))
        tr = _label_panel(smoke06_1920[fi], f"SMOKE 06 (Wan2.2) f={fi}", (960, 404))
        bl = _label_panel(ebsynth_1920[fi], f"EBSYNTH (CPU 640px) f={fi}", (960, 404))
        br = _label_panel(full_restored[fi], f"{a40_label} f={fi}", (960, 404))
        grid_frames.append(np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])]))
        if flame_fix:
            two_panel_frames.append(np.hstack([tl, br]))
    comp_30s = _encode_video_with_audio(
        frames_bgr=grid_frames,
        output_path=deliv / f"comparison_4panel_30s_a40{sfx}.mp4",
        fps=24,
        audio_source_video=orig_30s,
        audio_start_sec=0.0,
        audio_duration_sec=30.0,
        lossless=False,
    )
    comp_2panel: Path | None = None
    if flame_fix:
        comp_2panel = _encode_video_with_audio(
            frames_bgr=two_panel_frames,
            output_path=deliv / "comparison_2panel_30s_orig_vs_a40_flamefix.mp4",
            fps=24,
            audio_source_video=orig_30s,
            audio_start_sec=0.0,
            audio_duration_sec=30.0,
            lossless=False,
        )

    req01 = verify_master_preservation_lossless(
        lossless_transition_path=lossless_30s,
        expected_preserved_frames={fi: ebsynth_1920[fi] for fi in range(260)},
        expected_modified_indices=list(range(260, 720)),
    )
    timing = {
        "restored_30s": verify_deliverable_timing_and_audio(mp4_30s, expected_frames=720, expected_fps=24, expected_size=(1920, 808)),
        "comparison_4panel_30s": verify_deliverable_timing_and_audio(comp_30s, expected_frames=720, expected_fps=24, expected_size=(1920, 856)),
    }

    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.is_file() else None
    qc_s03 = run_video_qc(
        orig_frames=orig_aligned[275:506],
        cand_frames=full_restored[275:506],
        start_frame_index=275,
        foreground_rois=SHOT03_FG_ROIS,
        background_rois=SHOT03_BG_ROIS,
        keyframe_indices=[296, 336, 360, 384, 420, 456, 480],
    )
    qc_s04 = run_video_qc(
        orig_frames=orig_aligned[506:720],
        cand_frames=full_restored[506:720],
        start_frame_index=506,
        foreground_rois=SHOT04_FG_ROIS,
        background_rois=SHOT04_BG_ROIS,
        keyframe_indices=[533, 560, 586, 612, 639, 692],
    )
    report: dict[str, Any] = {
        "flame_fix_enabled": flame_fix,
        "deliverables": {
            "restored_30s": str(mp4_30s),
            "restored_30s_lossless": str(lossless_30s),
            "comparison_4panel_30s": str(comp_30s),
            **({"comparison_2panel_30s": str(comp_2panel)} if comp_2panel is not None else {}),
        },
        "req01_master_preservation": req01,
        "req03_req04_req07_timing_and_audio": timing,
        "req05_req06_quality": {
            "shot03_headline": qc_s03["headline"],
            "shot04_headline": qc_s04["headline"],
            "shot03_calibration": None if cal is None else score_against_calibration(qc_s03, cal),
            "shot04_calibration": None if cal is None else score_against_calibration(qc_s04, cal),
            "photometric_shot03": {
                "master_reference": _photometric_stats(ebsynth_1920[0:136]),
                "candidate": _photometric_stats(full_restored[275:506]),
                "ebsynth": _photometric_stats(ebsynth_1920[275:506]),
                "smoke06": _photometric_stats(smoke06_1920[275:506]),
            },
            "photometric_shot04": {
                "master_reference": _photometric_stats(ebsynth_1920[0:136]),
                "candidate": _photometric_stats(full_restored[506:720]),
                "ebsynth": _photometric_stats(ebsynth_1920[506:720]),
                "smoke06": _photometric_stats(smoke06_1920[506:720]),
            },
        },
        "req08_gpu_execution_by_chunk": gpu_reports,
    }
    (deliv / f"full_30s{sfx}_quality_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare/assemble full 20s Dark Crystal A40 workprint restoration.")
    parser.add_argument("--mode", choices=["prepare", "assemble"], required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--segment-5s-retrieved",
        type=Path,
        default=DEFAULT_5S_DIR / "retrieved",
        help="Retrieved directory for f=260..359 segment (--mode assemble).",
    )
    parser.add_argument(
        "--flame-fix",
        action="store_true",
        help="Composite workprint-seeded EbSynth practical flames cleanly onto A40 v2 frames ($0 local post-process).",
    )
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        res = _prepare(args.output_dir)
    else:
        res = _assemble(args.output_dir, args.segment_5s_retrieved, flame_fix=args.flame_fix)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
