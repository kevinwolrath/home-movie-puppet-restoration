#!/usr/bin/env python
"""Model-independent CLI for deterministic reference-sheet packing, letterboxing, and cropping.

Usage examples:
  python scripts/pack_reference_sheets.py pack --spec config/reference-sheet-pack.example.json --output-dir projects/.../packed
  python scripts/pack_reference_sheets.py letterbox --input frame.png --output frame_16x9.png --width 1920 --height 1080
  python scripts/pack_reference_sheets.py crop --input generated_16x9.jpg --padding-json padding.json --output cropped_238.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from puppet_restore.reference_sheet_packer import (
    ReferencePanel,
    crop_from_letterbox,
    letterbox_frame_to_aspect,
    pack_reference_sheet,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic model-independent reference-sheet packer CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lb = sub.add_parser("letterbox", help="Letterbox a frame to target aspect ratio without stretching")
    p_lb.add_argument("--input", type=Path, required=True)
    p_lb.add_argument("--output", type=Path, required=True)
    p_lb.add_argument("--width", type=int, default=1920)
    p_lb.add_argument("--height", type=int, default=1080)
    p_lb.add_argument("--padding-json", type=Path, default=None)

    p_crop = sub.add_parser("crop", help="Crop a letterboxed generated output back to original aspect ratio")
    p_crop.add_argument("--input", type=Path, required=True)
    p_crop.add_argument("--padding-json", type=Path, required=True)
    p_crop.add_argument("--output", type=Path, required=True)

    p_pack = sub.add_parser("pack", help="Pack reference sheets from a JSON specification")
    p_pack.add_argument("--spec", type=Path, required=True)
    p_pack.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "letterbox":
        rec = letterbox_frame_to_aspect(args.input, target_size=(args.width, args.height), output_path=args.output)
        if args.padding_json is not None:
            args.padding_json.parent.mkdir(parents=True, exist_ok=True)
            args.padding_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rec, indent=2))
        return 0

    if args.command == "crop":
        pad_rec = json.loads(args.padding_json.read_text(encoding="utf-8"))
        res = crop_from_letterbox(args.input, pad_rec, output_path=args.output)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "pack":
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        out_dir: Path = args.output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {"spec_path": str(args.spec.resolve()), "sheets": []}
        for sheet_cfg in spec.get("sheets", []):
            panels = [ReferencePanel(label=p["label"], path=Path(p["path"])) for p in sheet_cfg["panels"]]
            anchor_cfg = sheet_cfg.get("continuity_anchor")
            anchor = ReferencePanel(label=anchor_cfg["label"], path=Path(anchor_cfg["path"])) if anchor_cfg else None
            res = pack_reference_sheet(
                panels=panels,
                output_path=out_dir / sheet_cfg["output_filename"],
                canvas_size=(int(sheet_cfg["canvas_size"][0]), int(sheet_cfg["canvas_size"][1])),
                banner_text=str(sheet_cfg.get("banner_text", "REFERENCE CATALOGUE ONLY — NOT COMPOSITION")),
                layout=str(sheet_cfg.get("layout", "auto")),
                continuity_anchor=anchor,
            )
            manifest["sheets"].append(res)
        manifest_path = out_dir / "packed_sheets_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"manifest_path": str(manifest_path), "sheet_count": len(manifest["sheets"])}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
