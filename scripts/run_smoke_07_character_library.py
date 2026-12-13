"""Smoke 07 CLI runner: canonical digital puppet library, identity benchmark, 3D proxy test & 00:12:08 still benchmark."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from puppet_restore.character_library import (
    ALL_PRINCIPAL_REQUIRED_VIEWS,
    AssetRecord,
    CanonicalIdentityIndex,
    CharacterInventoryEntry,
    HeldOutSample,
    PropEnvironmentEntry,
    audit_character_catalogue,
    build_character_inventory,
    evaluate_identifier_on_held_out,
    extract_canonical_asset,
    render_character_catalogue_overview,
    render_character_turnaround_sheet,
    reproduce_and_compare_observed_crops,
    scan_master_shot_index,
    validate_asset_registry,
    verify_sheets_match_manifest,
)
from puppet_restore.identity_reconstruct import (
    RegionAssignment,
    build_depth_textured_proxy_benchmark,
    run_smoke07_still_benchmark,
)
from puppet_restore.media import compute_sha256, verify_source_hashes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 07: canonical puppet asset library & still benchmark")
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--directors-cut-30s", type=Path, default=None)
    parser.add_argument("--failed-smoke06-30s", type=Path, default=None)
    parser.add_argument("--library-config", type=Path, required=True)
    parser.add_argument("--benchmark-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--comfyui-dir", type=Path, default=None)
    parser.add_argument("--depth-model-dir", type=Path, default=None)
    parser.add_argument("--embedding-model-dir", type=Path, default=None)
    parser.add_argument("--sources-manifest", type=Path, default=None)
    parser.add_argument("--baseline-provenance", type=Path, default=None)
    parser.add_argument("--smoke05-report", type=Path, default=None)
    parser.add_argument("--smoke06-manifest", type=Path, default=None)
    parser.add_argument("--skip-shot-scan", action="store_true")
    parser.add_argument("--skip-still-benchmark", action="store_true")
    parser.add_argument("--skip-proxy-benchmark", action="store_true")
    parser.add_argument("--catalogue-only", action="store_true", help="Extract assets, run REQ-01..REQ-06 audit, render sheets and overview without reconstruction or proxy generation.")
    parser.add_argument("--repro-sample-limit", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifests_dir.mkdir(parents=True, exist_ok=True)

    # Record pre-run source & Smoke 01-06 baseline hashes (REQ-09)
    baselines: dict[str, dict[str, Any]] = {}
    if args.sources_manifest and args.sources_manifest.exists():
        sm = json.loads(args.sources_manifest.read_text(encoding="utf-8"))
        for k, meta in sm.get("sources", {}).items():
            baselines[f"source_{k}"] = {"path": meta["path"], "sha256": meta["sha256"]}
    if args.baseline_provenance and args.baseline_provenance.exists():
        prov = json.loads(args.baseline_provenance.read_text(encoding="utf-8"))
        for k, meta in prov.get("outputs", {}).items():
            baselines[f"smoke01_04_{k}"] = {"path": meta["path"], "sha256": meta["sha256"]}
    if args.smoke05_report and args.smoke05_report.exists():
        s5 = json.loads(args.smoke05_report.read_text(encoding="utf-8"))
        best_p = Path(s5["artifacts"]["selected_best_frame"])
        if best_p.exists():
            baselines["smoke05_selected_best"] = {"path": str(best_p), "sha256": compute_sha256(best_p)}
    if args.smoke06_manifest and args.smoke06_manifest.exists():
        s6 = json.loads(args.smoke06_manifest.read_text(encoding="utf-8"))
        for key in ("original_30s", "reconstructed_30s", "side_by_side_30s"):
            p = Path(s6["artifacts"][key])
            if p.exists():
                baselines[f"smoke06_{key}"] = {"path": str(p), "sha256": compute_sha256(p)}

    # 1. Full master shot index (Implementation Step 1)
    shot_index_path = args.manifests_dir / "smoke-07-master-shot-index.json"
    if not args.catalogue_only and not args.skip_shot_scan and not shot_index_path.exists():
        scan_master_shot_index(args.master, shot_index_path, sample_interval_seconds=2.0, cut_threshold=22.0)

    # 2. Build character inventory, prop/env catalogue, and extract observed master assets (REQ-01..04)
    lib_cfg = json.loads(args.library_config.read_text(encoding="utf-8"))
    inventory_entries = [CharacterInventoryEntry(**item) for item in lib_cfg["characters"]]
    props_envs = [PropEnvironmentEntry(**item) for item in lib_cfg["props_and_environments"]]

    inv_path = args.manifests_dir / "smoke-07-character-inventory.json"
    inv_payload = build_character_inventory(inventory_entries, inv_path)

    asset_lib_root = args.output_dir / "asset_library"
    extracted_assets: list[AssetRecord] = []
    for spec in lib_cfg["observed_assets"]:
        rec = extract_canonical_asset(
            master_path=args.master,
            entity_id=spec["entity_id"],
            entity_kind=spec["entity_kind"],
            view=spec["view"],
            timestamp_seconds=float(spec["timestamp_seconds"]),
            crop_box=spec["crop_box"],
            output_root=asset_lib_root,
            lighting=spec.get("lighting", "observed_master"),
            costume_variant=spec.get("costume_variant", "default"),
            notes=spec.get("notes", ""),
            asset_id=spec.get("asset_id"),
            target_subject_box=spec.get("target_subject_box"),
            contains_other_characters=bool(spec.get("contains_other_characters", False)),
        )
        extracted_assets.append(rec)

    # 3. Benchmark 3D textured proxy on ONE principal character (skipped in --catalogue-only / --skip-proxy-benchmark)
    proxy_bench_report: dict[str, Any] | None = None
    proxy_asset_id = lib_cfg.get("proxy_benchmark_asset_id")
    if not args.catalogue_only and not args.skip_proxy_benchmark and proxy_asset_id and args.depth_model_dir is not None:
        obs_match = [a for a in extracted_assets if a.asset_id == proxy_asset_id]
        if obs_match:
            proxy_bench_report = build_depth_textured_proxy_benchmark(
                observed_asset=obs_match[0],
                depth_model_dir=args.depth_model_dir,
                asset_library_root=asset_lib_root,
                out_dir=args.output_dir / "benchmarks" / "proxy_3d",
            )
            synth_dict = proxy_bench_report["registered_synthetic_asset"]
            extracted_assets.append(AssetRecord(**synth_dict))
            (args.output_dir / "benchmarks" / "proxy_3d" / "proxy_benchmark_report.json").write_text(
                json.dumps(proxy_bench_report, indent=2), encoding="utf-8"
            )

    # 4. Validate registry, run REQ-01..REQ-04 audit, reproduce sample crops, and render turnaround sheets + overview (REQ-01..05)
    validation = validate_asset_registry(inventory_entries, props_envs, extracted_assets)
    catalogue_audit = audit_character_catalogue(inventory_entries, props_envs, extracted_assets)
    crop_repro = reproduce_and_compare_observed_crops(
        extracted_assets,
        sample_limit=args.repro_sample_limit if args.repro_sample_limit > 0 else None,
    )

    sheets_dir = args.output_dir / "turnaround_sheets"
    sheet_paths: dict[str, str] = {}
    sheet_metadata: dict[str, dict[str, Any]] = {}
    for ch in inventory_entries:
        has_obs = any(a.entity_id == ch.character_id for a in extracted_assets)
        if ch.role == "principal" or has_obs or ch.coverage_status == "unresolved":
            p, meta = render_character_turnaround_sheet(
                entity_id=ch.character_id,
                display_name=ch.display_name,
                required_views=list(ALL_PRINCIPAL_REQUIRED_VIEWS) if ch.role == "principal" else ["front", "three_quarter", "costume"],
                unavailable_views=ch.unavailable_views,
                missing_view_statuses=ch.missing_view_statuses,
                identity_review_state=ch.identity_review_state,
                assets=extracted_assets,
                out_png=sheets_dir / f"{ch.character_id}_sheet.png",
                return_metadata=True,
            )
            sheet_paths[ch.character_id] = str(p.resolve())
            sheet_metadata[ch.character_id] = meta
    for pe in props_envs:
        p, meta = render_character_turnaround_sheet(
            entity_id=pe.entity_id,
            display_name=pe.display_name,
            required_views=pe.required_views,
            unavailable_views=pe.unavailable_views,
            assets=extracted_assets,
            out_png=sheets_dir / f"{pe.entity_id}_sheet.png",
            return_metadata=True,
        )
        sheet_paths[pe.entity_id] = str(p.resolve())
        sheet_metadata[pe.entity_id] = meta

    overview_png, overview_meta = render_character_catalogue_overview(
        inventory=inventory_entries,
        assets=extracted_assets,
        out_png=sheets_dir / "character_catalogue_overview.png",
        return_metadata=True,
    )
    sheet_agreement = verify_sheets_match_manifest(
        inventory=inventory_entries,
        assets=extracted_assets,
        sheet_metadata=sheet_metadata,
        overview_metadata=overview_meta,
    )

    # 5. Held-out identification evaluation & confusion matrix (REQ-05)
    id_index = CanonicalIdentityIndex.from_assets(extracted_assets, embedding_model_dir=args.embedding_model_dir)
    held_out_eval: dict[str, Any] | None = None
    held_out_specs = lib_cfg.get("held_out_evaluation_specs", [])
    if held_out_specs:
        ho_root = args.output_dir / "benchmarks" / "held_out_crops"
        ho_samples: list[HeldOutSample] = []
        for hs in held_out_specs:
            tmp_rec = extract_canonical_asset(
                master_path=args.master,
                entity_id=f"_heldout_{hs['sample_id']}",
                entity_kind="character",
                view="heldout",
                timestamp_seconds=float(hs["timestamp_seconds"]),
                crop_box=hs["crop_box"],
                output_root=ho_root,
            )
            ho_samples.append(
                HeldOutSample(
                    sample_id=hs["sample_id"],
                    image_path=Path(tmp_rec.derived_crop_path),
                    expected_entity_id=hs["expected_entity_id"],
                )
            )
        held_out_eval = evaluate_identifier_on_held_out(id_index, ho_samples, min_similarity=0.58, min_margin=0.02)
        (args.output_dir / "benchmarks" / "held_out_id_report.json").write_text(
            json.dumps(held_out_eval, indent=2), encoding="utf-8"
        )

    # Save machine-readable asset registry + coverage & audit report
    registry_path = args.manifests_dir / "smoke-07-asset-registry.json"
    registry_payload: dict[str, Any] = {
        "schema_version": "1.1",
        "inventory_path": str(inv_path.resolve()),
        "shot_index_path": str(shot_index_path.resolve()) if shot_index_path.exists() else None,
        "props_and_environments": [asdict(pe) for pe in props_envs],
        "assets": [asdict(a) for a in extracted_assets],
        "validation": validation,
        "catalogue_audit": catalogue_audit,
        "crop_reproduction": crop_repro,
        "turnaround_sheets": sheet_paths,
        "turnaround_sheet_metadata": sheet_metadata,
        "catalogue_overview": overview_meta,
        "sheet_manifest_agreement": sheet_agreement,
        "held_out_identification": held_out_eval,
        "proxy_3d_benchmark": proxy_bench_report,
    }
    registry_path.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")

    # 6. Execute 00:12:08 still benchmark (REQ-06..09)
    bench_result: dict[str, Any] | None = None
    if not args.catalogue_only and not args.skip_still_benchmark:
        if args.benchmark_config is None or args.directors_cut_30s is None or args.failed_smoke06_30s is None or args.comfyui_dir is None:
            raise ValueError("Still benchmark requires --benchmark-config, --directors-cut-30s, --failed-smoke06-30s, and --comfyui-dir")
        bcfg = json.loads(args.benchmark_config.read_text(encoding="utf-8"))
        assignments = [
            RegionAssignment(
                region_id=r["region_id"],
                entity_id=r["entity_id"],
                entity_kind=r["entity_kind"],
                bbox=r["bbox"],
                mask_path=Path(r["mask_path"]),
                view_hint=r["view_hint"],
                confidence=float(r["confidence"]),
                source=r["source"],
                prompt=r["prompt"],
                reference_asset_ids=r["reference_asset_ids"],
            )
            for r in bcfg["region_assignments"]
        ]
        # Persist manual identity overrides cleanly (REQ-05)
        ov_path = args.manifests_dir / "smoke-07-identity-overrides.json"
        for r in assignments:
            if r.source == "manual_override":
                CanonicalIdentityIndex.save_manual_override(
                    ov_path,
                    region_key=f"dc_{bcfg['target_dc_timestamp_seconds']}_{r.region_id}",
                    entity_id=r.entity_id,
                    reviewer="smoke07_visual_curation",
                    reason=f"Verified visually against 1080p master canonical sheet ({r.view_hint})",
                )

        master_cmp_aid = bcfg["master_comparison_asset_id"]
        master_cmp_matches = [a for a in extracted_assets if a.asset_id == master_cmp_aid]
        if not master_cmp_matches:
            raise ValueError(f"Master comparison asset_id not found: {master_cmp_aid}")

        bench_result = run_smoke07_still_benchmark(
            directors_cut_path=args.directors_cut_30s,
            failed_smoke06_path=args.failed_smoke06_30s,
            master_comparison_frame_path=Path(master_cmp_matches[0].original_frame_path),
            target_frame_index=int(bcfg["target_frame_index"]),
            target_dc_timestamp_seconds=float(bcfg["target_dc_timestamp_seconds"]),
            region_assignments=assignments,
            all_assets=extracted_assets,
            output_dir=args.output_dir / "still_benchmark_001208",
            comfyui_dir=args.comfyui_dir,
            baseline_outputs_to_verify=baselines or None,
            crop_dc_active=True,
        )

    post_check = verify_source_hashes(baselines) if baselines else {"all_unchanged": True}
    print(
        json.dumps(
            {
                "inventory_total_characters": inv_payload["total_characters"],
                "review_state_counts": inv_payload["review_state_counts"],
                "unresolved_characters": inv_payload["unresolved_character_ids"],
                "registry_valid": validation["valid"],
                "catalogue_audit_valid": catalogue_audit["valid"],
                "crop_reproduction_matched": crop_repro["all_matched"],
                "sheet_manifest_agreement_valid": sheet_agreement["valid"],
                "catalogue_overview_path": str(overview_png.resolve()),
                "total_assets": validation["total_assets"],
                "authoritative_assets": validation["authoritative_asset_count"],
                "synthetic_unapproved": validation["synthetic_unapproved_ids"],
                "turnaround_sheets_rendered": len(sheet_paths),
                "held_out_id_summary": (
                    {
                        "known_accuracy": held_out_eval["known_accuracy"],
                        "unknown_abstention_accuracy": held_out_eval["unknown_abstention_accuracy"],
                        "leakage_detected": held_out_eval["train_test_leakage_detected"],
                    }
                    if held_out_eval
                    else None
                ),
                "proxy_3d_benchmark_ran": proxy_bench_report is not None,
                "still_benchmark": (
                    {
                        "outside_mask_passed": bench_result["reconstruction"]["outside_mask_preservation"]["passed"],
                        "fidelity_new_flags": bench_result["fidelity_screening_new_smoke07"]["flags"],
                        "fidelity_rejected_smoke06_flags": bench_result["fidelity_screening_rejected_smoke06"]["flags"],
                        "telemetry": bench_result["telemetry"],
                        "artifacts": bench_result["artifacts"],
                    }
                    if bench_result
                    else None
                ),
                "all_sources_and_baselines_unchanged": post_check["all_unchanged"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
