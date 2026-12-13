"""Smoke 05 Stage 1 runner: build source/reference manifests and produce three Stage 1 candidates.

Executes Stage 1 ONLY and halts at the human visual approval gate before any video stage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from puppet_restore.media import compute_sha256, verify_source_hashes
from puppet_restore.scene_rebuild import (
    MasterAssetSpec,
    Stage1Config,
    build_reference_manifest,
    build_smoke05_source_manifest,
    run_stage1_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 05 Stage 1: master-asset frame reconstruction")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--directors-cut", type=Path, required=True)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--archive-workprint", type=Path, default=None)
    parser.add_argument("--script-pdf", type=Path, default=None)
    parser.add_argument("--script-ocr", type=Path, default=None)
    parser.add_argument("--target-timestamp", type=float, required=True)
    parser.add_argument("--sequence-start", type=float, required=True)
    parser.add_argument("--sequence-duration", type=float, default=10.0)
    parser.add_argument("--assets-config", type=Path, required=True)
    parser.add_argument("--master-comparison-asset-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--comfyui-dir", type=Path, required=True)
    parser.add_argument("--depth-model-dir", type=Path, default=None)
    parser.add_argument("--baseline-provenance", type=Path, default=None)
    parser.add_argument("--gen-width", type=int, default=1536)
    parser.add_argument("--gen-height", type=int, default=640)
    parser.add_argument("--steps-b", type=int, default=28)
    parser.add_argument("--steps-c", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifests_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build REQ-01 source manifest with updated hierarchy & pre-run source hashes.
    src_manifest_path = args.manifests_dir / "smoke-05-source-manifest.json"
    src_manifest = build_smoke05_source_manifest(
        project_id=args.project_id,
        directors_cut_path=args.directors_cut,
        master_path=args.master,
        target_timestamp_seconds=args.target_timestamp,
        sequence_start_seconds=args.sequence_start,
        sequence_duration_seconds=args.sequence_duration,
        archive_workprint_path=args.archive_workprint,
        script_pdf_path=args.script_pdf,
        script_ocr_path=args.script_ocr,
        manifest_out_path=src_manifest_path,
    )

    # 2. Extract exact target degraded frame from Director's Cut.
    raw_target_png = args.output_dir / "target_raw_directors_cut.png"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{args.target_timestamp:.6f}",
            "-i",
            str(args.directors_cut),
            "-frames:v",
            "1",
            str(raw_target_png),
        ],
        check=True,
    )

    # 3. Extract, segment, and index master assets into REQ-02 reference manifest.
    specs_raw = json.loads(args.assets_config.read_text(encoding="utf-8"))
    asset_specs = [MasterAssetSpec(**item) for item in specs_raw]
    ref_manifest_path = args.manifests_dir / "smoke-05-reference-manifest.json"
    ref_manifest = build_reference_manifest(
        master_path=args.master,
        output_dir=args.output_dir / "master_assets",
        asset_specs=asset_specs,
        manifest_out_path=ref_manifest_path,
        depth_model_dir=args.depth_model_dir,
        use_neural_depth=args.depth_model_dir is not None and args.depth_model_dir.exists(),
    )

    master_cmp_asset = next(
        a for a in ref_manifest["assets"] if a["asset_id"] == args.master_comparison_asset_id
    )

    # Load Smoke 01-04 baseline hashes for REQ-09 regression check.
    baselines: dict[str, dict[str, Any]] = {}
    if args.baseline_provenance and args.baseline_provenance.exists():
        prov = json.loads(args.baseline_provenance.read_text(encoding="utf-8"))
        for k, meta in prov.get("outputs", {}).items():
            baselines[k] = {"path": meta["path"], "sha256": meta["sha256"]}

    cfg = Stage1Config(
        target_frame_path=raw_target_png,
        reference_manifest_path=ref_manifest_path,
        master_comparison_frame_path=Path(master_cmp_asset["frame_path"]),
        output_dir=args.output_dir,
        output_width=1920,
        output_height=808,
        gen_width=args.gen_width,
        gen_height=args.gen_height,
        steps_b=args.steps_b,
        steps_c=args.steps_c,
        comfyui_dir=args.comfyui_dir,
        depth_model_dir=args.depth_model_dir,
        use_neural_depth=args.depth_model_dir is not None and args.depth_model_dir.exists(),
        baseline_outputs_to_verify=baselines or None,
    )

    report = run_stage1_reconstruction(cfg)
    post_source_check = verify_source_hashes(src_manifest["sources"])

    # Verify target raw hash + print concise summary.
    summary = {
        "stage": "stage_1_frame",
        "source_manifest": str(src_manifest_path.resolve()),
        "reference_manifest": str(ref_manifest_path.resolve()),
        "sources_unchanged_after": post_source_check["all_unchanged"],
        "baselines_unchanged": report["baseline_regression_check"]["all_unchanged"],
        "reference_traceability": report["reference_traceability"],
        "telemetry": report["telemetry"],
        "artifacts": report["artifacts"],
        "raw_target_sha256": compute_sha256(raw_target_png),
        "approval_gate": report["approval_gate"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
