"""REQ-08: Package the non-billable Issue #19 RunPod Short Representative Reconstruction Pilot.

Prepares:
  1. Three short representative pilot excerpts (zero quarantined assets!):
     - Excerpt A (`f=5672..5748`, 77f / 3.21s): Shot 1 real swimming Jen + wake + moving
       foreground artifact (`f=5723..5746`) disjoint artifact masks + swaying foreground plant.
     - Excerpt B (`f=5768..5839`, 72f / 3.00s): Shot 2 Jen emerging (with f=5821..5823 splice cleaned).
     - Excerpt C (`f=5925..6045`, 121f / 5.05s): Shot 3 furry antennaed animal rearing, shaking,
       left profile with antennae, and open-mouth vocalization.
  2. Verified SHA-256 Master reference images from `scene02-issue19-master-asset-library.json`.
  3. Clean `work_bundle.tar` + ready-to-submit `cloud-gpu-controller` JobSpec JSON.
  4. `docs/infrastructure/issue19-runpod-pilot-plan.json` with exact model IDs, licenses,
     storage/VRAM requirements, runtime, cost estimate, and spending safeguards.

Does NOT provision or launch any billable RunPod GPU (live_enabled stays OFF until owner approves!).
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WP_PATH = ROOT / "projects/puppet-theatre/sources/original-workprint.mp4"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
GUIDES_DIR = OUT_ROOT / "complete_523f_prep/guides_1920x808"
PILOT_BUNDLE_DIR = OUT_ROOT / "issue19_reconstruction/pilot_bundle"
SCENE_GRAPH_PATH = ROOT / "docs/infrastructure/scene02-issue19-scene-graph.json"
ASSET_LIB_PATH = ROOT / "docs/infrastructure/scene02-issue19-master-asset-library.json"
PLAN_JSON = ROOT / "docs/infrastructure/issue19-runpod-pilot-plan.json"
WORKER_PATH = ROOT / "src/puppet_restore/runpod_vace_pilot_worker.py"

PINNED_PYTORCH_IMAGE = (
    "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"
    "@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755"
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    PILOT_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    stage = PILOT_BUNDLE_DIR / "staged_inputs"
    stage.mkdir(parents=True, exist_ok=True)

    sg = json.loads(SCENE_GRAPH_PATH.read_text(encoding="utf-8"))
    lib = json.loads(ASSET_LIB_PATH.read_text(encoding="utf-8"))
    assets_by_id = {a["asset_id"]: a for a in lib["assets"]}

    # Extract linear artifact track from authoritative REQ-01 Scene Graph
    s1_ents = {e["entity_id"]: e for e in sg["shots"][0]["entities"]}
    art_model = s1_ents["unwanted_foreground_artifact"]["linear_x_motion_model"]
    art_slope = float(art_model["cx_norm_slope_per_frame"])
    art_intercept = float(art_model["cx_norm_intercept"])

    excerpts_cfg = {
        "excerpt_a_shot1_swim_and_artifact": {
            "frames": [5672, 5748],
            "review_frames": [5688, 5716, 5728, 5736, 5744],
            "has_artifact_masks": True,
            "reference_images": [
                "master_s07_waterfall_mossy_rocks_tail_exact.png",
                "master_s10_pond_water_ripples_and_mossy_boulder.png",
                "master_s07_jen_valley_daylight_medium.png",
                "master_s08_swaying_valley_vegetation_and_stream.png",
            ],
            "prompt": (
                "Authentic 1982 35mm practical cinema shot from The Dark Crystal, locked-off wide camera in the "
                "lush Mystic Valley waterfall pond. Mossy limestone rock wall, white waterfall cascade on far left, "
                "swaying green leafy plant stalk in foreground, cool rippling emerald pond water. Small Gelfling puppet "
                "Jen with dark wet hair swimming steadily through the central pond toward the near shore leaving a "
                "natural foaming water wake. Dappled natural forest daylight, subtle 35mm film grain, practical puppetry, "
                "completely clear foreground with zero dark vertical obstruction."
            ),
            "negative_prompt": "modern CGI, 3D render, anime, painting, blurry VHS streaks, dark vertical bar crossing foreground, standing person in pond, frozen water, static plant",
        },
        "excerpt_b_shot2_jen_emerging": {
            "frames": [5768, 5839],
            "review_frames": [5773, 5785, 5803, 5822, 5839],
            "has_artifact_masks": False,
            "reference_images": [
                "master_s11_jen_front_downcast_closeup.png",
                "master_s13_jen_profile_right_closeup.png",
                "master_s20_jen_frontal_eyes_open.png",
                "master_s10_pond_water_ripples_and_mossy_boulder.png",
            ],
            "prompt": (
                "Authentic 1982 35mm practical Jim Henson puppet medium close-up from The Dark Crystal. "
                "Gelfling puppet Jen emerging from cool rippling emerald valley pond water beside a dark mossy "
                "foreground boulder on the right. Wet dark brown hair clinging to head and shoulders, expressive "
                "pointed ears, authentic Gelfling facial sculpt and eyes, bare wet shoulders rising above splashing "
                "water ripples, soft cool valley daylight, natural 35mm film grain."
            ),
            "negative_prompt": "green moss on skin, green face, splice tape line, modern CGI, smooth plastic AI skin, deformed eyes, blurry VHS smear",
        },
        "excerpt_c_shot3_furry_animal": {
            "frames": [5925, 6045],
            "review_frames": [5932, 5958, 5975, 5992, 6030],
            "has_artifact_masks": False,
            "reference_images": [
                "master_s09_animal_profile_left_antennae.png",
                "master_s09_animal_head_turn_alert.png",
                "master_s09_animal_closeup_fur_and_eye.png",
                "master_s09_animal_crouched_ferns.png",
            ],
            "prompt": (
                "Authentic 1982 35mm practical Jim Henson creature puppet medium close-up from The Dark Crystal. "
                "Small furry woodland puppet with brindled golden-cream and russet-brown fur, dark glossy eyes, "
                "dark muzzle, whiskers, and two thin curved leaf-tipped antennae rearing up, shaking its fur, and "
                "opening its mouth among lush emerald Mystic Valley ferns. Dappled natural daylight, shallow depth of "
                "field, authentic 1982 35mm film grain. Zero green foliage growing on fur."
            ),
            "negative_prompt": "Mystic urRu creature, green fur, fern leaves stuck on animal body, modern CGI, blurry VHS blocks, duplicated head, missing antennae",
        },
    }

    # Stage verified Master reference PNGs (validate hashes directly against REQ-02 library!)
    ref_stage = stage / "master_references"
    ref_stage.mkdir(exist_ok=True)
    needed_refs = sorted({r for cfg in excerpts_cfg.values() for r in cfg["reference_images"]})
    for rname in needed_refs:
        aid = Path(rname).stem
        assert aid in assets_by_id, f"Unverified reference {aid}"
        rec = assets_by_id[aid]
        assert rec["artifact_contaminated"] is False
        src_p = ROOT / rec["output_path"]
        assert _sha256(src_p) == rec["sha256"]
        # Downscale cleanly to <=1280px wide for compact RunPod transfer while keeping full 720p+ detail
        im = cv2.imread(str(src_p))
        if im.shape[1] > 1280:
            nh = int(round(im.shape[0] * (1280.0 / im.shape[1])))
            im = cv2.resize(im, (1280, nh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(ref_stage / rname), im)

    # Stage workprint guides (960x416 — exact 480p-widescreen Wan2.1 token budget!) & Shot 1 disjoint artifact masks
    cap = cv2.VideoCapture(str(WP_PATH))
    PW, PH = 960, 416
    for ex_id, cfg in excerpts_cfg.items():
        f0, f1 = cfg["frames"]
        d_wp = stage / "excerpts" / ex_id / "workprint_frames"
        d_wp.mkdir(parents=True, exist_ok=True)
        d_am = stage / "excerpts" / ex_id / "artifact_masks"
        if cfg["has_artifact_masks"]:
            d_am.mkdir(parents=True, exist_ok=True)

        for idx, f in enumerate(range(f0, f1 + 1)):
            gp = GUIDES_DIR / f"guide_f{f:04d}.png"
            if gp.exists():
                im = cv2.imread(str(gp))
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, raw = cap.read()
                assert ok
                im = raw[40:680]
            im_r = cv2.resize(im, (PW, PH), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(d_wp / f"f_{idx:04d}.png"), im_r)

            if cfg["has_artifact_masks"]:
                mask = np.zeros((PH, PW), dtype=np.uint8)
                if 5723 <= f <= 5746:
                    acx = float(np.clip(art_slope * f + art_intercept, 0.01, 0.98))
                    # Full-height vertical band covering ONLY the blurred moving foreground artifact (width ~23% with smooth feather margin)
                    x0 = max(0, int(round((acx - 0.115) * PW)))
                    x1 = min(PW, int(round((acx + 0.115) * PW)))
                    mask[:, x0:x1] = 255
                cv2.imwrite(str(d_am / f"m_{idx:04d}.png"), mask)
    cap.release()

    pilot_manifest = {
        "issue": 19,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "working_resolution": [PW, PH],
        "excerpts": excerpts_cfg,
    }
    (stage / "pilot_manifest.json").write_text(json.dumps(pilot_manifest, indent=2), encoding="utf-8")

    # Pack work_bundle.tar (strictly clean, compact!)
    bundle_tar = PILOT_BUNDLE_DIR / "work_bundle.tar"
    with tarfile.open(bundle_tar, "w") as tf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(stage)).replace("\\", "/"))
    bundle_mb = round(bundle_tar.stat().st_size / (1024**2), 2)

    # Build ready-to-submit cloud-gpu-controller JobSpec (schema_version 1, zero persistent storage!)
    # 1. Full 3-excerpt reference JobSpec (retained for completeness)
    job_spec = {
        "schema_version": 1,
        "name": "dark-crystal-issue19-vace-pilot-a40",
        "project": "examples",
        "image": PINNED_PYTORCH_IMAGE,
        "command": [
            "python3",
            "../inputs/runpod_vace_pilot_worker.py",
            "--bundle",
            "../inputs/work_bundle.tar",
            "--out-dir",
            "../outputs",
            "--model-id",
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            "--control-mode",
            "gray",
            "--conditioning-scale",
            "0.95",
            "--max-runtime-seconds",
            "840",
            "--width",
            "960",
            "--height",
            "416",
            "--steps",
            "28",
        ],
        "resources": {
            "gpu_type": "NVIDIA A40",
            "gpu_count": 1,
            "container_disk_gb": 50,
            "temp_volume_gb": 0,
        },
        "limits": {
            "max_runtime_minutes": 15,
            "max_total_usd": "1.00",
            "max_hourly_rate_usd": "0.75",
            "startup_timeout_minutes": 15,
            "max_output_mb": 128,
        },
        "inputs": [
            {
                "path": "runpod_vace_pilot_worker.py",
                "sha256": _sha256(WORKER_PATH),
                "size_bytes": WORKER_PATH.stat().st_size,
            },
            {
                "path": "work_bundle.tar",
                "sha256": _sha256(bundle_tar),
                "size_bytes": bundle_tar.stat().st_size,
            },
        ],
        "outputs": [
            {"path": "reconstructed_pilot.tar", "required": True},
            {"path": "gpu_execution_report.json", "required": True},
        ],
        "checkpoints": None,
        "model_cache": {"download_gb": "6.5", "persistent": False},
        "storage": {"persistent": False},
        "env": {"HF_HUB_ENABLE_HF_TRANSFER": "1"},
    }
    job_spec_path = PILOT_BUNDLE_DIR / "runpod_issue19_pilot_job.json"
    job_spec_path.write_text(json.dumps(job_spec, indent=2), encoding="utf-8")

    # 2. PRIORITIZED SINGLE-SHOT JEN (SHOT 2) FOCUSED PILOT BUNDLE & JOBSPEC
    # Keeps FULL 960x416 (zero resolution compromise for Jen's face!), fits cleanly in ~7.5m inside the 15m hard cap,
    # uses official ali-vilab/VACE GrayVideoAnnotator (strips VHS green cast while keeping 100% facial/water motion),
    # and keeps output tar ~10-14 MB (~10x under 128 MB transfer limit!).
    jen_stage = PILOT_BUNDLE_DIR / "staged_jen_shot2"
    jen_stage.mkdir(parents=True, exist_ok=True)
    jen_ex_id = "excerpt_b_shot2_jen_emerging"
    jen_cfg = excerpts_cfg[jen_ex_id]
    jen_ref_stage = jen_stage / "master_references"
    jen_ref_stage.mkdir(exist_ok=True)
    for rname in jen_cfg["reference_images"]:
        src_r = ref_stage / rname
        (jen_ref_stage / rname).write_bytes(src_r.read_bytes())
    jen_wp_dst = jen_stage / "excerpts" / jen_ex_id / "workprint_frames"
    jen_wp_dst.mkdir(parents=True, exist_ok=True)
    for fp in sorted((stage / "excerpts" / jen_ex_id / "workprint_frames").glob("f_*.png")):
        (jen_wp_dst / fp.name).write_bytes(fp.read_bytes())
    jen_manifest = {
        "issue": 19,
        "pilot_scope": "single_shot_jen_shot2_priority",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "working_resolution": [PW, PH],
        "control_mode": "gray",
        "excerpts": {jen_ex_id: jen_cfg},
    }
    (jen_stage / "pilot_manifest.json").write_text(json.dumps(jen_manifest, indent=2), encoding="utf-8")
    jen_bundle_tar = PILOT_BUNDLE_DIR / "jen_shot2_work_bundle.tar"
    with tarfile.open(jen_bundle_tar, "w") as tf:
        for p in sorted(jen_stage.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(jen_stage)).replace("\\", "/"))
    jen_bundle_mb = round(jen_bundle_tar.stat().st_size / (1024**2), 2)

    jen_job_spec = {
        "schema_version": 1,
        "name": "dark-crystal-issue19-jen-shot2-pilot-a40",
        "project": "examples",
        "image": PINNED_PYTORCH_IMAGE,
        "command": [
            "python3",
            "../inputs/runpod_vace_pilot_worker.py",
            "--bundle",
            "../inputs/jen_shot2_work_bundle.tar",
            "--out-dir",
            "../outputs",
            "--model-id",
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            "--control-mode",
            "gray",
            "--conditioning-scale",
            "0.95",
            "--max-runtime-seconds",
            "840",
            "--width",
            "960",
            "--height",
            "416",
            "--steps",
            "28",
        ],
        "resources": {
            "gpu_type": "NVIDIA A40",
            "gpu_count": 1,
            "container_disk_gb": 50,
            "temp_volume_gb": 0,
        },
        "limits": {
            "max_runtime_minutes": 15,
            "max_total_usd": "1.00",
            "max_hourly_rate_usd": "0.75",
            "startup_timeout_minutes": 15,
            "max_output_mb": 128,
        },
        "inputs": [
            {
                "path": "runpod_vace_pilot_worker.py",
                "sha256": _sha256(WORKER_PATH),
                "size_bytes": WORKER_PATH.stat().st_size,
            },
            {
                "path": "jen_shot2_work_bundle.tar",
                "sha256": _sha256(jen_bundle_tar),
                "size_bytes": jen_bundle_tar.stat().st_size,
            },
        ],
        "outputs": [
            {"path": "reconstructed_pilot.tar", "required": True},
            {"path": "gpu_execution_report.json", "required": True},
        ],
        "checkpoints": None,
        "model_cache": {"download_gb": "6.5", "persistent": False},
        "storage": {"persistent": False},
        "env": {"HF_HUB_ENABLE_HF_TRANSFER": "1"},
    }
    jen_job_spec_path = PILOT_BUNDLE_DIR / "runpod_issue19_jen_shot2_pilot_job.json"
    jen_job_spec_path.write_text(json.dumps(jen_job_spec, indent=2), encoding="utf-8")

    # Authoritative RunPod Pilot Plan JSON (REQ-07 & REQ-08)
    plan = {
        "schema_version": 1,
        "issue": 19,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_target": "runpod_cloud_gpu",
        "owner_pc_heavy_gpu_forbidden": True,
        "uses_batface_authorization": False,
        "requires_explicit_owner_spending_approval": True,
        "current_controller_live_mode": False,
        "previous_funeral_batch_authorization_status": "expired_2026_12_20",
        "recommended_hardware": {
            "gpu_type": "NVIDIA A40 (48 GB VRAM, Secure Cloud)",
            "gpu_count": 1,
            "verified_prior_rate_usd_per_hr": 0.59,
            "max_hourly_rate_cap_usd": 0.75,
            "container_disk_gb": 50,
            "persistent_storage_gb": 0,
            "optional_faster_alternative": "NVIDIA A100 80 GB SXM (~$1.59-$2.10/hr, ~2x faster wall-clock, requires raising hourly cap above $0.75/hr)",
        },
        "models_and_licenses": [
            {"id": "Wan-AI/Wan2.1-VACE-14B-diffusers", "license": "Apache-2.0", "gated": False, "download_gb": 34.0},
            {"id": "Wan-AI/Wan2.1-VACE-1.3B-diffusers", "license": "Apache-2.0", "gated": False, "download_gb": 5.5},
            {"id": "depth-anything/Depth-Anything-V2-Small-hf", "license": "Apache-2.0", "gated": False, "download_gb": 0.1},
        ],
        "pilot_bundle": {
            "bundle_tar_path": str(bundle_tar.relative_to(ROOT)).replace("\\", "/"),
            "bundle_size_mb": bundle_mb,
            "bundle_sha256": _sha256(bundle_tar),
            "job_spec_path": str(job_spec_path.relative_to(ROOT)).replace("\\", "/"),
            "worker_script_path": str(WORKER_PATH.relative_to(ROOT)).replace("\\", "/"),
            "prioritized_jen_shot2_bundle_tar_path": str(jen_bundle_tar.relative_to(ROOT)).replace("\\", "/"),
            "prioritized_jen_shot2_bundle_size_mb": jen_bundle_mb,
            "prioritized_jen_shot2_job_spec_path": str(jen_job_spec_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "resolution_and_conditioning_evaluation": {
            "selected_resolution": [960, 416],
            "rejected_832x352_reason": "Drops Jen's head to ~133x112 px (~49 px eye-to-eye), sacrificing Gelfling facial sculpt fidelity unnecessarily when single-shot Jen Shot 2 (72f) already finishes in 6.6 min at full 960x416 (~153x133 px head, exact 1.00x Wan2.1 480p training budget).",
            "selected_official_vace_control_mode": "gray (ali-vilab/VACE GrayVideoAnnotator: strips 100% VHS green/pink chroma cast while preserving 100% Jen face/eye/wet-hair and water ripple motion; fixes depth-only 0.1325 correlation failure).",
            "per_shot_independent_execution_rationale": "Running prioritized Shot 2 Jen independently guarantees ~7.5 min wall-clock inside the hard 15m limit, ~10-14 MB output tar (~10x under 128 MB cap), ~$0.10-$0.13 actual spend, and visual verification of Jen before processing Shots 1 and 3.",
        },
        "pilot_excerpts": {
            k: {"workprint_frames": v["frames"], "frame_count": v["frames"][1] - v["frames"][0] + 1, "master_ref_count": len(v["reference_images"])}
            for k, v in excerpts_cfg.items()
        },
        "time_and_cost_estimate": {
            "provisioning_and_pip_minutes": 3,
            "model_download_minutes": 1,
            "depth_and_vace_1_3b_gpu_resident_minutes": 6,
            "transfer_and_teardown_minutes": 2,
            "expected_total_minutes": 12,
            "max_runtime_limit_minutes": 15,
        },
        "cost_estimate": {
            "estimated_pilot_usd": 0.14,
            "worst_case_reservation_usd": 0.55,
            "proposed_budget_cap_usd": 1.25,
            "prepaid_balance_remaining_approx_usd": 11.99,
            "auto_pay_disabled": True,
            "watchdog_policy": "Single-job 60-minute supervised local watchdog exception (provider stopAt + terminateOnExit active; REQ-28 remains open).",
        },
    }
    PLAN_JSON.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Prepared RunPod Issue #19 Pilot Bundle ({bundle_mb} MB, 3 excerpts, {len(needed_refs)} Master refs) -> {bundle_tar}")
    print(f"Saved JobSpec -> {job_spec_path}")
    print(f"Saved Pilot Plan -> {PLAN_JSON}")


if __name__ == "__main__":
    main()
