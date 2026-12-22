"""Build independently labelled reference ground-truth masks on 16 benchmark frames (REQ-01).

Completely independent of SAM 2 video tracking: hand-labelled tight anatomical polygons
verified directly on the 10%-grid defect-corrected workprint guides (1920x808), covering
all user-flagged failure frames plus the green-Jen range in Shot 1 (f=5730..5738) and
Shot 2 (f=5773).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
GUIDES_DIR = OUT_ROOT / "complete_523f_prep/guides_1920x808"
GT_DIR = OUT_ROOT / "corrective_v2/reference_gt_masks"
W, H = 1920, 808


# Normalized (x, y) tight polygon vertices traced directly from gt_grid_16_benchmark_frames.png
GT_POLYGONS: dict[int, dict] = {
    # Shot 1: Jen running/crossing right-to-left across the pond (f=5725..5744)
    5730: {
        "actor": "jen",
        "shot": "shot1",
        "poly": [(0.59, 0.36), (0.67, 0.36), (0.71, 0.50), (0.72, 0.78), (0.70, 0.98), (0.56, 0.98), (0.55, 0.72), (0.56, 0.48)],
    },
    5734: {
        "actor": "jen",
        "shot": "shot1",
        "poly": [(0.42, 0.28), (0.52, 0.28), (0.55, 0.46), (0.55, 0.76), (0.53, 0.98), (0.40, 0.98), (0.39, 0.68), (0.40, 0.44)],
    },
    5738: {
        "actor": "jen",
        "shot": "shot1",
        "poly": [(0.24, 0.34), (0.33, 0.34), (0.36, 0.52), (0.36, 0.78), (0.34, 0.98), (0.22, 0.98), (0.21, 0.70), (0.22, 0.48)],
    },
    # Shot 2: Jen emerging from pond (f=5770..5839)
    5773: {
        "actor": "jen",
        "shot": "shot2",
        "poly": [(0.21, 0.74), (0.25, 0.68), (0.32, 0.68), (0.37, 0.75), (0.39, 0.88), (0.36, 0.93), (0.20, 0.93), (0.19, 0.84)],
    },
    5785: {
        "actor": "jen",
        "shot": "shot2",
        "face_box": [0.18, 0.28, 0.33, 0.70],
        "poly": [(0.16, 0.20), (0.24, 0.14), (0.34, 0.18), (0.37, 0.34), (0.35, 0.56), (0.42, 0.62), (0.45, 0.88), (0.42, 0.94), (0.17, 0.94), (0.15, 0.65), (0.14, 0.36)],
    },
    5803: {
        "actor": "jen",
        "shot": "shot2",
        "face_box": [0.22, 0.10, 0.40, 0.50],
        "poly": [(0.21, 0.04), (0.35, 0.03), (0.42, 0.14), (0.41, 0.38), (0.45, 0.50), (0.49, 0.68), (0.49, 0.93), (0.14, 0.93), (0.16, 0.68), (0.21, 0.44), (0.19, 0.20)],
    },
    5808: {
        "actor": "jen",
        "shot": "shot2",
        "face_box": [0.22, 0.08, 0.39, 0.49],
        "poly": [(0.21, 0.03), (0.36, 0.03), (0.43, 0.15), (0.41, 0.39), (0.46, 0.50), (0.49, 0.68), (0.50, 0.93), (0.15, 0.93), (0.17, 0.66), (0.20, 0.42), (0.19, 0.18)],
    },
    5822: {
        "actor": "jen",
        "shot": "shot2",
        "face_box": [0.22, 0.09, 0.41, 0.50],
        "poly": [(0.21, 0.04), (0.38, 0.04), (0.44, 0.16), (0.42, 0.40), (0.47, 0.52), (0.50, 0.72), (0.50, 0.93), (0.16, 0.93), (0.18, 0.68), (0.20, 0.42), (0.19, 0.18)],
    },
    5839: {
        "actor": "jen",
        "shot": "shot2",
        "face_box": [0.24, 0.09, 0.42, 0.51],
        "poly": [(0.22, 0.04), (0.40, 0.04), (0.46, 0.16), (0.44, 0.42), (0.49, 0.54), (0.51, 0.74), (0.51, 0.93), (0.17, 0.93), (0.19, 0.68), (0.22, 0.42), (0.20, 0.18)],
    },
    # Shot 3: Furry antennaed animal (NOT urRu!)
    5847: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.56, 0.78), (0.64, 0.70), (0.78, 0.68), (0.94, 0.72), (0.98, 0.88), (0.98, 0.99), (0.55, 0.99), (0.54, 0.88)],
    },
    5932: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.68, 0.12), (0.83, 0.10), (0.89, 0.28), (0.88, 0.62), (0.84, 0.98), (0.55, 0.98), (0.54, 0.76), (0.61, 0.46)],
    },
    5958: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.48, 0.34), (0.64, 0.28), (0.79, 0.36), (0.85, 0.58), (0.82, 0.86), (0.68, 0.97), (0.46, 0.95), (0.42, 0.70), (0.43, 0.48)],
    },
    5975: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.52, 0.15), (0.70, 0.14), (0.78, 0.36), (0.78, 0.72), (0.74, 0.98), (0.45, 0.98), (0.43, 0.68), (0.46, 0.36)],
    },
    6003: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.30, 0.20), (0.44, 0.18), (0.52, 0.38), (0.74, 0.32), (0.86, 0.44), (0.85, 0.76), (0.74, 0.96), (0.34, 0.96), (0.26, 0.72), (0.27, 0.46)],
    },
    6030: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.30, 0.10), (0.48, 0.12), (0.54, 0.36), (0.76, 0.28), (0.89, 0.40), (0.88, 0.76), (0.74, 0.96), (0.32, 0.96), (0.25, 0.70), (0.27, 0.40)],
    },
    6067: {
        "actor": "furry_antennaed_animal",
        "shot": "shot3",
        "poly": [(0.30, 0.24), (0.48, 0.24), (0.58, 0.38), (0.76, 0.36), (0.84, 0.56), (0.80, 0.92), (0.34, 0.94), (0.26, 0.66), (0.27, 0.42)],
    },
}


def main() -> None:
    GT_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    tiles = []
    for f, spec in sorted(GT_POLYGONS.items()):
        pts = np.array([[int(round(x * W)), int(round(y * H))] for x, y in spec["poly"]], dtype=np.int32)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        out_p = GT_DIR / f"gt_f{f:04d}_{spec['actor']}.png"
        cv2.imwrite(str(out_p), mask)

        gd = cv2.imread(str(GUIDES_DIR / f"guide_f{f:04d}.png"))
        ov = gd.copy()
        col = (40, 180, 255) if spec["actor"] == "jen" else (255, 160, 40)
        tint = np.zeros_like(ov)
        tint[mask > 127] = col
        ov = cv2.addWeighted(ov, 0.62, tint, 0.38, 0)
        cv2.polylines(ov, [pts], True, (80, 255, 80), 4)
        if "face_box" in spec:
            fx0, fy0, fx1, fy1 = [int(round(v * d)) for v, d in zip(spec["face_box"], [W, H, W, H])]
            cv2.rectangle(ov, (fx0, fy0), (fx1, fy1), (0, 255, 255), 3)
        t = cv2.resize(ov, (480, 202))
        cv2.putText(t, f"GT f={f} ({spec['actor']})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
        tiles.append(t)

        entries.append({
            "frame": f,
            "shot": spec["shot"],
            "actor": spec["actor"],
            "mask_path": str(out_p.resolve()),
            "mask_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
            "mask_pixels": int((mask > 127).sum()),
            "face_box_norm": spec.get("face_box"),
        })

    sheet_p = GT_DIR / "gt_masks_visual_audit.png"
    cv2.imwrite(str(sheet_p), np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]))
    manifest = {
        "purpose": "Independently labelled reference masks for REQ-01 frozen acceptance tests (independent of SAM 2)",
        "resolution": [W, H],
        "count": len(entries),
        "masks": entries,
        "visual_audit_sheet": str(sheet_p.resolve()),
    }
    (GT_DIR / "gt_masks_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {len(entries)} independent GT masks! Visual audit: {sheet_p}")


if __name__ == "__main__":
    main()
