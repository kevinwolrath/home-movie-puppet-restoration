"""Smoke 03 runner: reconstruct verified missing visual intervals in locked Sequence B via ComfyUI."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from puppet_restore.media import verify_source_hashes
from puppet_restore.reconstruct import ReconstructionConfig, run_reconstruction_pipeline
from puppet_restore.smoke_manifest import load_smoke_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke 03: reconstruct missing intervals in Sequence B")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--comfyui-dir", type=Path, required=True)
    parser.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    parser.add_argument("--target-width", type=int, default=1920)
    parser.add_argument("--target-height", type=int, default=1080)
    parser.add_argument("--gen-width", type=int, default=896)
    parser.add_argument("--gen-height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--max-shot-seconds", type=float, default=3.7)
    parser.add_argument("--shot-refs", type=Path, nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_smoke_manifest(args.manifest)
    target_fps = round(float(Fraction(manifest.target_cfr)))
    wp_path = Path(manifest.sources["workprint"]["path"])
    ref_paths = [Path(r["path"]) for r in manifest.sequence_b.reference_frames]

    if not manifest.sequence_b.missing_intervals:
        raise RuntimeError(
            "Manifest sequence_b contains no verified missing_intervals; refusing to fabricate a gap."
        )

    cfg = ReconstructionConfig(
        source_path=wp_path,
        output_dir=args.output_dir,
        start_seconds=manifest.sequence_b.start_seconds,
        duration_seconds=manifest.sequence_b.duration_seconds,
        missing_intervals=manifest.sequence_b.missing_intervals,
        reference_frame_paths=ref_paths,
        target_fps=target_fps,
        target_width=args.target_width,
        target_height=args.target_height,
        gen_width=args.gen_width,
        gen_height=args.gen_height,
        max_shot_seconds=args.max_shot_seconds,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        comfyui_dir=args.comfyui_dir,
        comfyui_url=args.comfyui_url,
        shot_reference_overrides=list(args.shot_refs),
    )

    report = run_reconstruction_pipeline(cfg)
    hash_check = verify_source_hashes(manifest.sources)
    summary = {
        "final_reconstructed": report["artifacts"]["final_reconstructed"],
        "before_after_comparison": report["artifacts"]["before_after_comparison"],
        "cfr_passed": report["cfr_verification"]["passed"],
        "video_frames": report["cfr_verification"]["video_frames"],
        "usable_frames_preserved": report["usable_frames_preserved"],
        "generated_frames_spliced": report["generated_frames_spliced"],
        "shots_count": len(report["generated_shots"]),
        "peak_vram_mb": report["peak_vram_mb"],
        "audio_correlation": report["audio_verification"]["correlation"],
        "total_runtime_seconds": report["total_runtime_seconds"],
        "sources_unchanged": hash_check["all_unchanged"],
        "keyframes": report["comparison"]["keyframes"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
