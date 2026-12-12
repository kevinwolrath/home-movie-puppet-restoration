"""Smoke 02 runner: execute local reversible restoration on locked Sequence A."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from puppet_restore.media import verify_source_hashes
from puppet_restore.restore import RestorationConfig, run_restoration_pipeline
from puppet_restore.smoke_manifest import load_smoke_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 02: restore locked 60-second Sequence A")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--target-width", type=int, default=1920)
    parser.add_argument("--target-height", type=int, default=1080)
    parser.add_argument("--pre-upscale-width", type=int, default=640)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--color-strength", type=float, default=0.72)
    parser.add_argument("--dehaze-strength", type=float, default=0.55)
    parser.add_argument("--disable-color", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_smoke_manifest(args.manifest)
    target_fps = round(float(Fraction(manifest.target_cfr)))
    wp_path = Path(manifest.sources["workprint"]["path"])
    ref_paths = [Path(r["path"]) for r in manifest.sequence_a.reference_frames]

    cfg = RestorationConfig(
        source_path=wp_path,
        output_dir=args.output_dir,
        start_seconds=manifest.sequence_a.start_seconds,
        duration_seconds=manifest.sequence_a.duration_seconds,
        target_fps=target_fps,
        target_width=args.target_width,
        target_height=args.target_height,
        reference_frame_paths=ref_paths,
        enable_color_restore=not args.disable_color,
        color_strength=args.color_strength,
        dehaze_strength=args.dehaze_strength,
        upscale_backend="spandrel",
        upscale_weights_path=args.weights,
        pre_upscale_width=args.pre_upscale_width,
        tile_size=args.tile_size,
    )
    report = run_restoration_pipeline(cfg)
    hash_check = verify_source_hashes(manifest.sources)
    summary = {
        "final_restored": report["artifacts"]["final_restored"],
        "before_after_comparison": report["artifacts"]["before_after_comparison"],
        "cfr_passed": report["cfr_verification"]["passed"],
        "video_frames": report["cfr_verification"]["video_frames"],
        "audio_duration_seconds": report["cfr_verification"]["audio_duration_seconds"],
        "audio_correlation": report["audio_verification"]["correlation"],
        "peak_vram_mb": report["stages"]["stage2_upscale"].get("peak_vram_mb"),
        "total_runtime_seconds": report["total_runtime_seconds"],
        "sources_unchanged": hash_check["all_unchanged"],
        "keyframes": report["comparison"]["keyframes"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
