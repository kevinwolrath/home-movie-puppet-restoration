"""Smoke 06 runner: execute unattended 30-second multi-character funeral reconstruction (Issue #9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from puppet_restore.funeral_rebuild import (
    FuneralShotPlan,
    Smoke06Config,
    build_smoke06_source_resolution,
    run_smoke06_pipeline,
)
from puppet_restore.media import compute_sha256, verify_source_hashes
from puppet_restore.scene_rebuild import MasterAssetSpec, build_reference_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 06: 30s multi-character funeral reconstruction")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--directors-cut", type=Path, required=True)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--bgm-workprint", type=Path, default=None)
    parser.add_argument("--start-seconds", type=float, default=713.0)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--assets-config", type=Path, required=True)
    parser.add_argument("--shots-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--comfyui-dir", type=Path, required=True)
    parser.add_argument("--depth-model-dir", type=Path, default=None)
    parser.add_argument("--baseline-provenance", type=Path, default=None)
    parser.add_argument("--smoke05-report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. REQ-01 source resolution manifest
    src_manifest_path = args.manifests_dir / "smoke-06-source-manifest.json"
    src_manifest = build_smoke06_source_resolution(
        project_id=args.project_id,
        directors_cut_path=args.directors_cut,
        master_path=args.master,
        start_seconds=args.start_seconds,
        duration_seconds=args.duration_seconds,
        nominal_label="00:11:53-00:12:23",
        bgm_workprint_path=args.bgm_workprint,
        out_path=src_manifest_path,
    )

    # 2. REQ-04 per-character, costume, prop & chamber master reference manifest
    specs_raw = json.loads(args.assets_config.read_text(encoding="utf-8"))
    asset_specs = [MasterAssetSpec(**item) for item in specs_raw]
    ref_manifest_path = args.manifests_dir / "smoke-06-reference-manifest.json"
    build_reference_manifest(
        master_path=args.master,
        output_dir=args.output_dir / "master_assets",
        asset_specs=asset_specs,
        manifest_out_path=ref_manifest_path,
        depth_model_dir=args.depth_model_dir,
        use_neural_depth=args.depth_model_dir is not None and args.depth_model_dir.exists(),
    )

    shots_raw = json.loads(args.shots_config.read_text(encoding="utf-8"))
    shots = [FuneralShotPlan(**item) for item in shots_raw]

    # Collect prior Smoke 01-05 baselines for REQ-06 hash preservation check.
    baselines: dict[str, dict[str, Any]] = {}
    if args.baseline_provenance and args.baseline_provenance.exists():
        prov = json.loads(args.baseline_provenance.read_text(encoding="utf-8"))
        for k, meta in prov.get("outputs", {}).items():
            baselines[k] = {"path": meta["path"], "sha256": meta["sha256"]}
    if args.smoke05_report and args.smoke05_report.exists():
        s5 = json.loads(args.smoke05_report.read_text(encoding="utf-8"))
        best_p = Path(s5["artifacts"]["selected_best_frame"])
        if best_p.exists():
            baselines["smoke05_selected_best"] = {"path": str(best_p), "sha256": compute_sha256(best_p)}

    cfg = Smoke06Config(
        directors_cut_path=args.directors_cut,
        master_path=args.master,
        reference_manifest_path=ref_manifest_path,
        output_dir=args.output_dir,
        start_seconds=args.start_seconds,
        duration_seconds=args.duration_seconds,
        comfyui_dir=args.comfyui_dir,
        shots=shots,
        baseline_outputs_to_verify=baselines or None,
    )

    result = run_smoke06_pipeline(cfg)
    src_post = verify_source_hashes(src_manifest["sources"])
    print(
        json.dumps(
            {
                "sources_unchanged_after": src_post["all_unchanged"],
                "baselines_unchanged": result["baseline_regression_check"]["all_unchanged"],
                "cfr_passed": result["cfr_verification"]["passed"],
                "video_frames": result["cfr_verification"]["video_frames"],
                "audio_correlation": result["audio_verification"]["correlation"],
                "reference_traceability": result["reference_traceability"],
                "telemetry": result["telemetry"],
                "shots_summary": [
                    {
                        "shot_id": s["shot_id"],
                        "method": s["method"],
                        "status": s["status"],
                        "peak_vram_mb": s.get("peak_vram_mb"),
                        "runtime_s": s.get("runtime_seconds"),
                    }
                    for s in result["shots"]
                ],
                "artifacts": result["artifacts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
