"""REQ-03: Build separate authentic Master reference packs for Jen and the furry antennaed animal.

Strictly reuses visually verified, untouched 1920x808 theatrical Master frames from
`master_assets/` (zero AI-generated content, zero Mystic/urRu references).
Records exact source frame indices, timestamps, SHA-256 hashes, viewing angles,
distinguishing anatomy, and measured intrinsic CIE Lab colour envelopes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
MASTER_DIR = OUT_ROOT / "master_assets"
REF_DIR = OUT_ROOT / "corrective_v2/reference_packs"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measure_intrinsic_lab(bgr_crop: np.ndarray, *, exclude_green_bg: bool = True) -> dict:
    """Measure authentic CIE Lab & RGB statistics of genuine puppet pixels (excluding background ferns)."""
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    B, G, R = bgr_crop[..., 0].astype(np.float32), bgr_crop[..., 1].astype(np.float32), bgr_crop[..., 2].astype(np.float32)
    valid = (L > 12.0) & (L < 245.0)
    if exclude_green_bg:
        # Exclude out-of-subject bright green background foliage around the crop border
        valid = valid & ~((a < -3.5) & ((G - R) > 8.0))
    if valid.sum() < 50:
        valid = np.ones_like(L, dtype=bool)
    return {
        "n_pixels": int(valid.sum()),
        "L_p10_p50_p90": [round(float(x), 2) for x in np.percentile(L[valid], [10, 50, 90])],
        "a_p05_p50_p95": [round(float(x), 2) for x in np.percentile(a[valid], [5, 50, 95])],
        "b_p05_p50_p95": [round(float(x), 2) for x in np.percentile(b[valid], [5, 50, 95])],
        "a_mean": round(float(a[valid].mean()), 2),
        "b_mean": round(float(b[valid].mean()), 2),
        "g_minus_r_mean": round(float((G - R)[valid].mean()), 2),
        "green_pixel_pct": round(100.0 * float(((a < -2.5) & ((G - R) > 5.0))[valid].mean()), 2),
    }


def make_panel(img: np.ndarray, title: str, subtitle: str, size: tuple[int, int] = (460, 340)) -> np.ndarray:
    tw, th = size
    ih, iw = img.shape[:2]
    scale = min(tw / iw, (th - 46) / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    panel = np.full((th, tw, 3), 22, dtype=np.uint8)
    y_off = 46 + (th - 46 - nh) // 2
    x_off = (tw - nw) // 2
    panel[y_off : y_off + nh, x_off : x_off + nw] = resized
    cv2.rectangle(panel, (0, 0), (tw, 46), (16, 18, 22), -1)
    cv2.putText(panel, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(panel, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 215, 255), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (tw - 1, th - 1), (70, 75, 85), 1)
    return panel


def build_pack(
    actor_id: str,
    display_name: str,
    canonical_status: str,
    anatomy_notes: list[str],
    crop_specs: list[dict],
    sheet_path: Path,
    json_path: Path,
    master_manifest: dict,
) -> dict:
    by_name = {a["name"]: a for a in master_manifest["assets"]}
    crops_dir = REF_DIR / actor_id / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    entries = []
    all_samples = []
    for spec in crop_specs:
        src_meta = by_name[spec["source_asset"]]
        src_path = Path(src_meta["path"])
        im = cv2.imread(str(src_path))
        assert im is not None, f"Missing {src_path}"
        x0, y0, x1, y1 = spec["bbox_xyxy"]
        crop = im[y0:y1, x0:x1].copy()
        crop_p = crops_dir / f"{spec['crop_id']}.png"
        cv2.imwrite(str(crop_p), crop)

        lab_stats = measure_intrinsic_lab(crop, exclude_green_bg=spec.get("exclude_green_bg", True))
        if spec.get("include_in_intrinsic_palette", True):
            all_samples.append(crop)

        entries.append({
            "crop_id": spec["crop_id"],
            "viewing_angle": spec["viewing_angle"],
            "feature_focus": spec["feature_focus"],
            "source_master_asset": spec["source_asset"],
            "source_master_frame": src_meta["frame"],
            "source_timestamp": src_meta["timestamp"],
            "source_sha256": src_meta["sha256"],
            "bbox_xyxy": [x0, y0, x1, y1],
            "crop_path": str(crop_p.resolve()),
            "crop_sha256": sha256_file(crop_p),
            "intrinsic_lab_stats": lab_stats,
        })
        panels.append(
            make_panel(
                crop,
                f"{spec['viewing_angle']} — {spec['feature_focus']}",
                f"Master f={src_meta['frame']} ({src_meta['timestamp']}) | a*={lab_stats['a_mean']:+.1f} b*={lab_stats['b_mean']:+.1f}",
            )
        )

    # Combine swatches to compute unified actor intrinsic Lab statistics
    stacked = np.vstack([cv2.resize(c, (200, 160)) for c in all_samples])
    overall_lab = measure_intrinsic_lab(stacked, exclude_green_bg=True)

    # Compose readable 2x3 reference sheet with banner header
    while len(panels) % 3 != 0:
        panels.append(np.full_like(panels[0], 22))
    grid = np.vstack([np.hstack(panels[i : i + 3]) for i in range(0, len(panels), 3)])
    banner_h = 84
    banner = np.full((banner_h, grid.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(banner, f"CANONICAL MASTER REFERENCE PACK: {display_name}", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (120, 245, 160), 2, cv2.LINE_AA)
    cv2.putText(banner, f"ID: {actor_id} | Status: {canonical_status} | Source: good-quality-master.mp4 (0% AI, 0% urRu/Mystic)", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 225, 235), 1, cv2.LINE_AA)
    cv2.putText(
        banner,
        f"Intrinsic Master Lab: a*={overall_lab['a_mean']:+.1f} (p5..p95 {overall_lab['a_p05_p50_p95'][0]:+.1f}..{overall_lab['a_p05_p50_p95'][2]:+.1f}), b*={overall_lab['b_mean']:+.1f}, G-R={overall_lab['g_minus_r_mean']:+.1f}",
        (18, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (150, 220, 255),
        1,
        cv2.LINE_AA,
    )
    sheet = np.vstack([banner, grid])
    cv2.imwrite(str(sheet_path), sheet)

    pack = {
        "actor_id": actor_id,
        "display_name": display_name,
        "canonical_identity_status": canonical_status,
        "explicit_exclusions": [
            "NOT an urRu (Mystic) — Mystic Valley is the scene location only; never use urRu references.",
            "No AI-generated frames included in canonical observed reference pack.",
        ],
        "distinguishing_features": anatomy_notes,
        "overall_intrinsic_lab": overall_lab,
        "observed_master_references": entries,
        "reference_sheet_path": str(sheet_path.resolve()),
        "reference_sheet_sha256": sha256_file(sheet_path),
    }
    json_path.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    return pack


def main() -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    master_manifest = json.loads((MASTER_DIR / "master_assets_manifest.json").read_text(encoding="utf-8"))

    # 1. JEN REFERENCE PACK (exact Master Gelfling puppet from Mystic Valley pond + temple portraits)
    jen_specs = [
        {
            "crop_id": "jen_pond_bare_chest_0534",
            "source_asset": "master_valley_pond_jen_0534",
            "viewing_angle": "3/4 Seated by Pond",
            "feature_focus": "Wet hair & bare sunlit skin",
            "bbox_xyxy": [1100, 175, 1470, 620],
        },
        {
            "crop_id": "jen_waterfall_closeup_0531",
            "source_asset": "master_valley_jen_close_0531",
            "viewing_angle": "Side-3/4 by Waterfall",
            "feature_focus": "Bare shoulders in valley light",
            "bbox_xyxy": [1060, 440, 1470, 808],
        },
        {
            "crop_id": "jen_face_frontal_0643",
            "source_asset": "master_jen_face_frontal_0643",
            "viewing_angle": "Frontal Portrait",
            "feature_focus": "Eyes, nose, lips & bangs",
            "bbox_xyxy": [880, 30, 1460, 560],
        },
        {
            "crop_id": "jen_face_3q_right_0642",
            "source_asset": "master_jen_face_3q_right_0642",
            "viewing_angle": "3/4 Right Portrait",
            "feature_focus": "Cheekbone & eye profile",
            "bbox_xyxy": [980, 15, 1560, 540],
        },
        {
            "crop_id": "jen_face_3q_left_06433",
            "source_asset": "master_jen_face_3q_left_06433",
            "viewing_angle": "3/4 Left Portrait",
            "feature_focus": "Brow, jaw & hair silhouette",
            "bbox_xyxy": [700, 40, 1220, 560],
        },
        {
            "crop_id": "jen_valley_wide_scale_0618",
            "source_asset": "master_valley_pond_wide_0618",
            "viewing_angle": "Wide Valley Scale",
            "feature_focus": "Skin vs mossy rocks & ferns",
            "bbox_xyxy": [640, 220, 1160, 660],
            "include_in_intrinsic_palette": False,
        },
    ]
    jen_pack = build_pack(
        actor_id="jen",
        display_name="Jen (Gelfling Protagonist — Mystic Valley Pond)",
        canonical_status="confirmed_canonical_character",
        anatomy_notes=[
            "Practical 1982 Jim Henson Gelfling puppet (foam-latex warm tan-peach skin, subtle pores & hand-painted blush).",
            "Long straight dark umber-brown hair (wet, clumped into dark glossy strands in pond Shots 1 & 2).",
            "Large expressive dark glass eyes under straight forehead bangs; broad gentle nose bridge; articulated mouth.",
            "Slender pointed horizontal ears protruding through wet hair.",
            "Bare wet chest, shoulders, and slender arms in Shot 1 (crossing pond f=5725..5744) & Shot 2 (emerging f=5770..5839).",
            "Intrinsic skin & hair Lab a* is strictly warm/neutral (never foliage green).",
        ],
        crop_specs=jen_specs,
        sheet_path=REF_DIR / "jen_master_reference_sheet.png",
        json_path=REF_DIR / "jen_reference_pack.json",
        master_manifest=master_manifest,
    )

    # 2. FURRY ANTENNAED ANIMAL REFERENCE PACK (unnamed 1982 Mystic Valley woodland puppet — NOT urRu!)
    animal_specs = [
        {
            "crop_id": "animal_upright_06207",
            "source_asset": "master_creature_upright_06207",
            "viewing_angle": "Upright 3/4 Portrait",
            "feature_focus": "Eyes, snout, antennae & paws",
            "bbox_xyxy": [460, 20, 1180, 740],
        },
        {
            "crop_id": "animal_frontal_06204",
            "source_asset": "master_creature_frontal_06204",
            "viewing_angle": "Frontal Head",
            "feature_focus": "Glass eyes & facial fur ruff",
            "bbox_xyxy": [540, 110, 1260, 760],
        },
        {
            "crop_id": "animal_look_left_06202",
            "source_asset": "master_creature_look_left_06202",
            "viewing_angle": "Left 3/4 Profile",
            "feature_focus": "Profile matching f=5992..6058",
            "bbox_xyxy": [540, 130, 1260, 770],
        },
        {
            "crop_id": "animal_low_turn_0620",
            "source_asset": "master_creature_low_0620",
            "viewing_angle": "Low Turning Pose",
            "feature_focus": "Shaggy tan/cream back fur",
            "bbox_xyxy": [540, 200, 1340, 780],
        },
        {
            "crop_id": "animal_crouched_back_0619",
            "source_asset": "master_creature_crouched_0619",
            "viewing_angle": "Crouched Back",
            "feature_focus": "Russet & cream flank fur",
            "bbox_xyxy": [540, 220, 1360, 790],
        },
        {
            "crop_id": "animal_fern_contrast_06207",
            "source_asset": "master_creature_upright_06207",
            "viewing_angle": "Full Context",
            "feature_focus": "Warm fur vs emerald ferns",
            "bbox_xyxy": [250, 60, 1650, 790],
            "include_in_intrinsic_palette": False,
        },
    ]
    animal_pack = build_pack(
        actor_id="furry_antennaed_animal",
        display_name="Furry Antennaed Animal (Mystic Valley Woodland Puppet — NOT urRu)",
        canonical_status="descriptive_identifier_retained_no_verified_canonical_species_name",
        anatomy_notes=[
            "Small practical 1982 Jim Henson woodland puppet seen in Mystic Valley ferns (NOT a Mystic/urRu, NOT Fizzgig).",
            "Shaggy two-tone fur coat: warm russet/chestnut brown undercoat & face ruff with pale golden-cream back/flank fur.",
            "Two slender curved reddish-brown antennae with small flat leaf-like tips rising above the forehead.",
            "Large glossy dark-brown/black glass eyes, small dark wet nose, wide articulated mouth with muted pink interior.",
            "Small rounded furry side ears.",
            "Intrinsic fur/head/antennae Lab a* is strictly warm russet/tan/neutral (never deep fern green).",
        ],
        crop_specs=animal_specs,
        sheet_path=REF_DIR / "furry_antennaed_animal_master_reference_sheet.png",
        json_path=REF_DIR / "furry_antennaed_animal_reference_pack.json",
        master_manifest=master_manifest,
    )

    print(json.dumps({
        "jen_intrinsic_lab": jen_pack["overall_intrinsic_lab"],
        "animal_intrinsic_lab": animal_pack["overall_intrinsic_lab"],
        "jen_sheet": jen_pack["reference_sheet_path"],
        "animal_sheet": animal_pack["reference_sheet_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
