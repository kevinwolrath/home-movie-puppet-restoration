"""Smoke 04 runner: assemble exact 120-second playable preview, provenance, and review report."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from puppet_restore.assemble import AssemblyConfig, assemble_two_minute_preview
from puppet_restore.smoke_manifest import load_smoke_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 04: assemble 120s preview and review report")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--clip-a", type=Path, required=True)
    parser.add_argument("--clip-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comparisons", type=Path, nargs="*", default=[])
    parser.add_argument("--restoration-report", type=Path, default=None)
    parser.add_argument("--reconstruction-report", type=Path, default=None)
    parser.add_argument("--archive-report", type=Path, default=None)
    parser.add_argument("--shot-catalogue", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_smoke_manifest(args.manifest)
    target_fps = round(float(Fraction(manifest.target_cfr)))

    cfg = AssemblyConfig(
        manifest_path=args.manifest,
        clip_a_path=args.clip_a,
        clip_b_path=args.clip_b,
        output_dir=args.output_dir,
        comparison_paths=list(args.comparisons),
        restoration_report_path=args.restoration_report,
        reconstruction_report_path=args.reconstruction_report,
        archive_report_path=args.archive_report,
        shot_catalogue_path=args.shot_catalogue,
        target_fps=target_fps,
        expected_a_seconds=manifest.sequence_a.duration_seconds,
        expected_b_seconds=manifest.sequence_b.duration_seconds,
    )
    res = assemble_two_minute_preview(cfg)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
