"""Smoke 08 CLI runner (Issue #14): Single-frame Emperor's funeral PoC using corrected canonical assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from puppet_restore.media import compute_sha256
from puppet_restore.smoke08_poc import (
    PoseCompositeAlignment,
    Smoke08RegionSpec,
    run_smoke08_still_poc,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 08 (Issue #14): single-frame funeral PoC")
    parser.add_argument("--directors-cut-30s", type=Path, required=True)
    parser.add_argument("--failed-smoke06-30s", type=Path, required=True)
    parser.add_argument("--prior-smoke07-frame", type=Path, required=True)
    parser.add_argument("--smoke07-original-frame", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--poc-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comfyui-dir", type=Path, required=True)
    parser.add_argument("--sources-manifest", type=Path, default=None)
    parser.add_argument("--flux-steps", type=int, default=36)
    parser.add_argument("--include-candidate-c", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.poc_config.read_text(encoding="utf-8"))
    reg_data = json.loads(args.registry.read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in reg_data.get("assets", [])}

    baselines: dict[str, dict[str, Any]] = {}
    if args.sources_manifest and args.sources_manifest.exists():
        sm = json.loads(args.sources_manifest.read_text(encoding="utf-8"))
        for k, meta in sm.get("sources", {}).items():
            baselines[f"source_{k}"] = {"path": meta["path"], "sha256": meta["sha256"]}
    for key, path in (
        ("smoke06_original_30s", args.directors_cut_30s),
        ("smoke06_reconstructed_30s", args.failed_smoke06_30s),
        ("smoke07_original_frame", args.smoke07_original_frame),
        ("smoke07_new_candidate_frame", args.prior_smoke07_frame),
    ):
        if path.exists():
            baselines[key] = {"path": str(path.resolve()), "sha256": compute_sha256(path)}

    regions: list[Smoke08RegionSpec] = []
    for r in cfg["regions"]:
        pa = None
        if r.get("pose_alignment"):
            pa = PoseCompositeAlignment(**r["pose_alignment"])
        regions.append(
            Smoke08RegionSpec(
                region_id=r["region_id"],
                entity_id=r["entity_id"],
                entity_kind=r["entity_kind"],
                identity_status=r["identity_status"],
                evidence=r["evidence"],
                bbox=r["bbox"],
                mask_path=Path(r["mask_path"]),
                view_hint=r["view_hint"],
                prompt=r.get("prompt", ""),
                reference_asset_ids=r.get("reference_asset_ids", []),
                preserve_source_only=bool(r.get("preserve_source_only", False)),
                pose_alignment=pa,
                flux_denoise_hybrid=r.get("flux_denoise_hybrid"),
                flux_denoise_direct=r.get("flux_denoise_direct"),
            )
        )

    master_cmp_aid = cfg["master_comparison_asset_id"]
    if master_cmp_aid not in by_id:
        raise ValueError(f"master_comparison_asset_id not found in corrected registry: {master_cmp_aid}")
    master_cmp_frame_path = Path(by_id[master_cmp_aid]["original_frame_path"])

    report = run_smoke08_still_poc(
        directors_cut_path=args.directors_cut_30s,
        failed_smoke06_path=args.failed_smoke06_30s,
        prior_smoke07_frame_path=args.prior_smoke07_frame,
        smoke07_original_frame_path=args.smoke07_original_frame,
        master_comparison_frame_path=master_cmp_frame_path,
        registry_path=args.registry,
        target_frame_index=int(cfg["target_frame_index"]),
        target_dc_timestamp_seconds=float(cfg["target_dc_timestamp_seconds"]),
        regions=regions,
        output_dir=args.output_dir,
        comfyui_dir=args.comfyui_dir,
        baseline_outputs_to_verify=baselines or None,
        include_candidate_c_direct_flux2=bool(args.include_candidate_c),
        flux_steps=int(args.flux_steps),
        crop_dc_active=True,
    )

    print(
        json.dumps(
            {
                "matches_smoke07_target": report["target"]["matches_smoke07_target"],
                "region_validation_valid": report["region_validation"]["valid"],
                "reference_validation_valid": report["reference_validation"]["valid"],
                "candidate_distinctness": report["candidate_distinctness"],
                "candidates": {
                    k: {
                        "outside_mask_passed": v["outside_mask_preservation"]["passed"],
                        "unknown_region_passed": v["unknown_region_preservation"]["passed"],
                        "screening_flags": v["fidelity_screening"]["flags"],
                        "final_path": v["final_path"],
                    }
                    for k, v in report["candidates"].items()
                },
                "baseline_all_unchanged": report["baseline_regression_check"]["all_unchanged"],
                "telemetry": report["telemetry"],
                "artifacts": report["artifacts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
