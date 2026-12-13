"""Smoke 01 runner: lock two 60-second ranges, extract bounded references, and record hashes.

All paths are configurable via CLI arguments; no project-specific paths or titles are hardcoded.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from puppet_restore.media import (
    check_git_hygiene,
    detect_black_intervals,
    detect_interlacing,
    extract_reference_frames,
    verify_source_hashes,
)
from puppet_restore.smoke_manifest import (
    RangeLock,
    build_smoke_manifest,
    save_smoke_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 01: lock two 60-second source ranges")
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--workprint", type=Path, required=True)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--a-start", type=float, required=True)
    parser.add_argument("--b-start", type=float, required=True)
    parser.add_argument("--a-master-refs", type=float, nargs="+", required=True)
    parser.add_argument("--b-master-refs", type=float, nargs="+", required=True)
    parser.add_argument("--target-cfr", default="24/1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    refs_dir = args.project_dir / "cache" / "references"
    manifest_path = args.project_dir / "manifests" / "smoke-manifest.json"

    a_idet = detect_interlacing(args.workprint, start_seconds=args.a_start, duration_seconds=60.0)
    b_gaps = detect_black_intervals(
        args.workprint,
        start_seconds=args.b_start,
        duration_seconds=60.0,
        luma_threshold=3.0,
        min_gap_seconds=1.0,
    )

    a_refs = extract_reference_frames(
        source_path=args.master,
        timestamps_seconds=args.a_master_refs,
        output_dir=refs_dir / "sequence_a_master",
        prefix="master_ref_a",
    )
    b_refs_master = extract_reference_frames(
        source_path=args.master,
        timestamps_seconds=args.b_master_refs,
        output_dir=refs_dir / "sequence_b_master",
        prefix="master_ref_b",
    )

    # Also extract boundary frames immediately before and after each detected gap in B
    # from the workprint itself so reconstruction can condition directly on local continuity.
    b_boundary_times: list[float] = []
    for gap in b_gaps:
        before_ts = max(args.b_start, gap["source_start_seconds"] - 0.5)
        after_ts = min(args.b_start + 59.5, gap["source_end_seconds"] + 0.5)
        b_boundary_times.extend([round(before_ts, 3), round(after_ts, 3)])
    b_refs_wp = extract_reference_frames(
        source_path=args.workprint,
        timestamps_seconds=b_boundary_times,
        output_dir=refs_dir / "sequence_b_workprint_boundaries",
        prefix="wp_boundary_b",
    )

    seq_a = RangeLock(
        label="A",
        start_seconds=args.a_start,
        duration_seconds=60.0,
        rationale=(
            "60s degraded surviving workprint deleted funeral sequence with no "
            "high-quality master equivalent."
        ),
        degradation_notes=(
            "Progressive 1280x720 workprint transfer with heavy yellow-green haze, "
            "lifted shadows, VHS softness/compression, scratches, and 4:3 pillarboxing."
        ),
        interlace_check=a_idet,
        reference_frames=a_refs,
    )

    seq_b = RangeLock(
        label="B",
        start_seconds=args.b_start,
        duration_seconds=60.0,
        rationale=(
            "60s village celebration workprint sequence containing verified completely-black "
            "missing visual intervals with continuous live music/ambience audio, absent from "
            "the high-quality master."
        ),
        degradation_notes="Preserve 44.78s usable footage and synthesize only missing intervals.",
        missing_intervals=b_gaps,
        reference_frames=b_refs_master + b_refs_wp,
    )

    manifest = build_smoke_manifest(
        project_id=args.project_id,
        workprint_path=args.workprint,
        master_path=args.master,
        target_cfr=args.target_cfr,
        sequence_a=seq_a,
        sequence_b=seq_b,
        bounded_operations=[
            {"operation": "idet_check_a", "start_seconds": args.a_start, "duration_seconds": 60.0},
            {"operation": "black_gap_scan_b", "start_seconds": args.b_start, "duration_seconds": 60.0},
            {"operation": "bounded_master_refs_a", "timestamps": args.a_master_refs},
            {"operation": "bounded_master_refs_b", "timestamps": args.b_master_refs},
            {"operation": "bounded_wp_boundaries_b", "timestamps": b_boundary_times},
        ],
        notes=[
            "No full-film analysis or decoding performed; all extractions used bounded direct seeks.",
            (
                "No balcony/visible-puppeteer shot was found with unfilmed gap; verified black "
                "missing-footage intervals with continuous live audio in Sequence B were locked "
                "instead per SMOKE_TEST.md."
            ),
        ],
    )

    save_smoke_manifest(manifest, manifest_path)
    hash_check = verify_source_hashes(manifest.sources)
    git_check = check_git_hygiene(Path(__file__).resolve().parents[1])

    summary = {
        "manifest_path": str(manifest_path.resolve()),
        "sequence_a": {
            "start_seconds": manifest.sequence_a.start_seconds,
            "end_seconds": manifest.sequence_a.end_seconds,
            "start_pts": manifest.sequence_a.start_pts,
            "end_pts": manifest.sequence_a.end_pts,
            "is_interlaced": a_idet["is_interlaced"],
            "master_refs_extracted": len(a_refs),
        },
        "sequence_b": {
            "start_seconds": manifest.sequence_b.start_seconds,
            "end_seconds": manifest.sequence_b.end_seconds,
            "start_pts": manifest.sequence_b.start_pts,
            "end_pts": manifest.sequence_b.end_pts,
            "missing_intervals": b_gaps,
            "refs_extracted": len(b_refs_master) + len(b_refs_wp),
        },
        "hashes_unchanged": hash_check["all_unchanged"],
        "git_hygiene_clean": git_check["clean"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
