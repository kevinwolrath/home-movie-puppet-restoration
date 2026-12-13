#!/usr/bin/env python
"""Single-command CLI for Smoke 09 (Issue #15): research-led reconstruction benchmark.

Modes:
- Default / --check-deps (CPU-only, safe while GPU is busy): audits local ComfyUI nodes,
  weights, upstream repos, baseline hashes, and corrected catalogue references; writes
  readiness & method-matrix reports without running GPU inference or fabricating results.
- --bootstrap-deps (CPU/network only): downloads missing open-source model weights and
  clones pinned TAPE repo into gitignored models/ and work/ directories.
- --execute (GPU mode — run ONLY when RTX 4070 8 GB is available): runs the sequential
  Smoke 09 comparative benchmark (still keyframe & restoration diagnostics by default;
  2s/5s reconstruction stages enforce persisted human approval gates).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from puppet_restore.media import compute_sha256
from puppet_restore.smoke09_benchmark import (
    bootstrap_smoke09_dependencies,
    create_smoke09_readiness_report,
    execute_smoke09_benchmark,
    snapshot_smoke09_baselines,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    root = _repo_root()
    parser = argparse.ArgumentParser(
        description="Smoke 09 (Issue #15) research-led reconstruction benchmark CLI",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "projects" / "puppet-theatre" / "manifests" / "smoke-09-benchmark-config.json",
        help="Path to Smoke 09 project benchmark configuration JSON.",
    )
    parser.add_argument(
        "--comfyui-dir",
        type=Path,
        default=root / "work" / "ComfyUI",
        help="Local ComfyUI installation directory.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=root / "models",
        help="Local gitignored models directory.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=root / "work",
        help="Local gitignored work directory (ComfyUI, TAPE, optional ebsynth).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "projects" / "puppet-theatre" / "outputs" / "smoke-09-research-benchmark",
        help="Output directory for Smoke 09 readiness reports, candidates, and comparisons.",
    )
    parser.add_argument(
        "--comfyui-url",
        type=str,
        default="http://127.0.0.1:8188",
        help="Local ComfyUI HTTP endpoint.",
    )
    parser.add_argument(
        "--check-deps",
        action="store_true",
        help="CPU-only readiness & dependency audit (default when --execute is not set).",
    )
    parser.add_argument(
        "--bootstrap-deps",
        action="store_true",
        help="Download missing required open-source weights and clone pinned TAPE repo (CPU/network only).",
    )
    parser.add_argument(
        "--include-optional-large-weights",
        action="store_true",
        help="Also download optional experimental 7B/14B quantized weights during --bootstrap-deps.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute GPU/rendering benchmarks (DO NOT use while GPU is reserved).",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="still_and_diagnostics",
        choices=[
            "still_and_diagnostics",
            "keyframe_propagation",
            "reconstruction_2s",
            "reconstruction_5s",
        ],
        help="Benchmark stage to run under --execute (higher stages enforce human approval gates).",
    )
    args = parser.parse_args(argv)

    if args.bootstrap_deps:
        dl = bootstrap_smoke09_dependencies(
            comfyui_dir=args.comfyui_dir,
            models_dir=args.models_dir,
            work_dir=args.work_dir,
            include_optional_large_weights=args.include_optional_large_weights,
        )
        print(json.dumps(dl, indent=2))
        if not args.execute and not args.check_deps:
            return 0

    if args.execute:
        if not args.config.exists():
            raise FileNotFoundError(f"Smoke 09 benchmark config not found: {args.config}")
        report = execute_smoke09_benchmark(
            config_path=args.config,
            comfyui_dir=args.comfyui_dir,
            models_dir=args.models_dir,
            work_dir=args.work_dir,
            output_dir=args.output_dir,
            comfyui_url=args.comfyui_url,
            stage=args.stage,
        )
        print(json.dumps({"completed_at_utc": report["completed_at_utc"], "stage": report["stage"], "comparisons": report["comparisons"]}, indent=2))
        return 0

    # Default / --check-deps: strictly CPU-only readiness audit (never invokes GPU or fabricates results)
    baseline_hashes: dict[str, Any] = {}
    catalogue_sha = "not_configured"
    if args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        existing_baselines = {k: Path(v) for k, v in cfg.get("baselines", {}).items() if Path(v).exists()}
        if existing_baselines:
            baseline_hashes = snapshot_smoke09_baselines(existing_baselines)
        reg_path = Path(cfg.get("asset_registry_path", ""))
        if reg_path.exists():
            catalogue_sha = compute_sha256(reg_path)

    readiness = create_smoke09_readiness_report(
        comfyui_dir=args.comfyui_dir,
        models_dir=args.models_dir,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        baseline_hashes=baseline_hashes,
        verified_catalogue_sha256=catalogue_sha,
        repo_root=root,
    )
    summary = {
        "execution_state": readiness["execution_state"],
        "gpu_execution_performed": readiness["gpu_execution_performed"],
        "verified_catalogue_sha256": readiness["verified_catalogue_sha256"],
        "git_exclusions_valid": readiness["git_exclusions"]["valid"],
        "methods": {
            mid: {
                "status": m["status"],
                "available_for_gpu_run": m["available_for_gpu_run"],
                "missing_count": len(m.get("missing_items", [])),
            }
            for mid, m in readiness["dependency_audit"]["methods"].items()
        },
        "report_json_path": readiness["report_json_path"],
        "report_md_path": readiness["report_md_path"],
        "launch_command": readiness["launch_command"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
