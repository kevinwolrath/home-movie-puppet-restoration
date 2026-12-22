"""REQ-05: Quarantine incorrect isolated_jen_neutral_bg.mp4 and dependent assets that mislabelled
the blurred brown vertical foreground artifact (Shot 1 f=5723..5746) as Jen.

Also audits furry_antennaed_animal extraction and all other Scene 02 actor assignments.
Preserves all files recoverably inside `quarantine_issue19_artifact_mislabelled_as_jen/`
with SHA-256 hashes and provenance while keeping archived pre-Issue-19 rejected baselines intact.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
QUAR_DIR = OUT_ROOT / "quarantine_issue19_artifact_mislabelled_as_jen"
MANIFEST_PATH = QUAR_DIR / "QUARANTINE_MANIFEST.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    QUAR_DIR.mkdir(parents=True, exist_ok=True)

    # Files that directly mislabelled the Shot 1 blurred foreground artifact (f=5723..5746) as Jen
    move_targets = [
        (
            OUT_ROOT / "corrective_v2/isolated_puppet_layers/isolated_jen_neutral_bg.mp4",
            "Shot 1 segment (f=5725..5744) isolated the unwanted blurred foreground vertical artifact as Jen instead of real swimming Jen (f=5644..5748).",
        ),
        (
            OUT_ROOT / "corrective_v2/isolated_puppet_layers/segmentation_overlay_shot1_and_shot2_jen.mp4",
            "Shot 1 overlay highlights unwanted foreground artifact (f=5725..5744) as Jen.",
        ),
        (
            OUT_ROOT / "corrective_v2/isolated_puppet_layers/audit_isolated_jen_boundaries.png",
            "Top 3 rows (f=5730, 5734, 5738) depict the unwanted foreground artifact mislabelled as Jen.",
        ),
        (
            OUT_ROOT / "complete_523f_prep/verified_keyframes_1920x808/kf_f5730.png",
            "Hallucinated a standing/wading Jen on top of the blurred foreground artifact at f=5730.",
        ),
    ]

    # Dependent directory caches that propagated kf_f5730 onto the foreground artifact
    move_dirs = [
        (
            OUT_ROOT / "corrective_v2/production_523f_corrected/cache_regional/shot1_jen_puppet",
            "Dependent Shot 1 regional cache driven by quarantined kf_f5730 artifact-as-Jen keyframe.",
        ),
        (
            OUT_ROOT / "corrective_v2/production_523f_corrected/cache_regional/shot1_jen_puppet_v2",
            "Dependent Shot 1 regional cache v2 driven by quarantined kf_f5730 artifact-as-Jen keyframe.",
        ),
        (
            OUT_ROOT / "corrective_v2/production_523f_corrected/cache_regional/shot1_jen_puppet_v3",
            "Dependent Shot 1 regional cache v3 driven by quarantined kf_f5730 artifact-as-Jen keyframe.",
        ),
        (
            OUT_ROOT / "corrective_v2/production_523f_corrected/cache_regional/shot1_jen_puppet_v4",
            "Dependent Shot 1 regional cache v4 driven by quarantined kf_f5730 artifact-as-Jen keyframe.",
        ),
        (
            OUT_ROOT / "corrective_v2/isolated_puppet_layers/tmp_jen_neutral",
            "Temporary frame sequence for quarantined isolated_jen_neutral_bg.mp4.",
        ),
        (
            OUT_ROOT / "corrective_v2/isolated_puppet_layers/tmp_jen_overlay",
            "Temporary frame sequence for quarantined segmentation_overlay_shot1_and_shot2_jen.mp4.",
        ),
    ]

    # Additional corrupted keyframe caught in visual audit (hallucinated ferns over animal rump)
    move_targets.append(
        (
            OUT_ROOT / "complete_523f_prep/verified_keyframes_1920x808/kf_f6058.png",
            "Visual audit confirmed hallucinated green ferns over the furry animal's right rump/back.",
        )
    )

    quarantined_files = []
    for src, reason in move_targets:
        rel = src.relative_to(OUT_ROOT)
        dst = QUAR_DIR / rel
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        if dst.exists():
            quarantined_files.append(
                {
                    "original_path": str(src.relative_to(ROOT)).replace("\\", "/"),
                    "quarantined_path": str(dst.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": _sha256(dst),
                    "size_bytes": dst.stat().st_size,
                    "reason": reason,
                    "active_path_removed": not src.exists(),
                }
            )

    quarantined_dirs = []
    for src_d, reason in move_dirs:
        rel = src_d.relative_to(OUT_ROOT)
        dst_d = QUAR_DIR / rel
        if src_d.exists():
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            if dst_d.exists():
                shutil.rmtree(dst_d)
            shutil.move(str(src_d), str(dst_d))
        if dst_d.exists():
            n_files = sum(1 for _ in dst_d.rglob("*") if _.is_file())
            quarantined_dirs.append(
                {
                    "original_path": str(src_d.relative_to(ROOT)).replace("\\", "/"),
                    "quarantined_path": str(dst_d.relative_to(ROOT)).replace("\\", "/"),
                    "file_count": n_files,
                    "reason": reason,
                    "active_path_removed": not src_d.exists(),
                }
            )

    # Archived pre-Issue-19 files kept read-only solely so pre-existing frozen tests stay runnable,
    # explicitly marked FORBIDDEN for Issue #19 reconstruction!
    archived_forbidden_for_issue19 = [
        {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/masks_1920x808/mask_f5725_jen.png..mask_f5744_jen.png",
            "status": "archived_do_not_use_in_issue19",
            "reason": "Shot 1 pre-Issue-19 masks tracked the foreground artifact (f=5725..5744) as Jen; kept read-only for archived pre-Issue-19 test fixture only. Issue #19 tracks real swimming Jen (f=5644..5748) and foreground artifact (f=5723..5746) as strictly disjoint masks.",
        },
        {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/reference_gt_masks/gt_f5730_jen.png, gt_f5734_jen.png, gt_f5738_jen.png",
            "status": "archived_do_not_use_in_issue19",
            "reason": "Pre-Issue-19 polygons enclosed the Shot 1 foreground artifact; superseded by Issue #19 authoritative scene graph and swimming-Jen/artifact disjoint fixtures.",
        },
        {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/",
            "status": "rejected_hybrid_baseline_preserved_for_comparison",
            "reason": "Rejected hybrid restoration preserved untouched for REQ-08 Original vs Rejected Hybrid vs Reconstructed comparison.",
        },
        {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/production_523f_corrected/",
            "status": "rejected_hybrid_baseline_v2_preserved_for_comparison",
            "reason": "Rejected hybrid corrective restoration (still hybrid PatchMatch + Shot 1 artifact mislabelled as Jen) preserved untouched for audit.",
        },
    ]

    # Audit of remaining actor extractions & reference packs (REQ-05)
    actor_audit = {
        "jen_master_reference_pack": {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/reference_packs/jen_reference_pack.json",
            "status": "PASS_clean_observed_master",
            "notes": "All 6 images extracted directly from untouched good-quality-master.mp4 (0% workprint, 0% foreground artifact, 0% AI).",
        },
        "furry_antennaed_animal_master_reference_pack": {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/reference_packs/furry_antennaed_animal_reference_pack.json",
            "status": "PASS_clean_observed_master_identity_unverified_descriptive_retained",
            "notes": "All 6 images extracted from untouched good-quality-master.mp4 (f=9080..9135); zero urRu/Mystic refs, zero foreground artifact. Canonical species name not assumed (Teberfroc noted only as unverified Bestiary candidate).",
        },
        "isolated_furry_animal_neutral_bg_mp4": {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/isolated_furry_animal_neutral_bg.mp4",
            "status": "PASS_legitimate_actor_minor_edge_gaps_noted",
            "notes": "Full-span 12-frame visual audit (f=5840..6067) confirmed genuine tracking of ONLY the furry antennaed animal with zero Jen or Shot 1 foreground artifact leakage. Minor edge softness on f=5985 left paw and f=6067 dissolve will be superseded by SAM 2.1 Large + MatAnyone in Issue #19.",
        },
        "shot2_jen_masks_f5770_5839": {
            "path": "projects/puppet-theatre/outputs/scene-02-0358-0413/corrective_v2/isolated_puppet_layers/masks_1920x808/mask_f5770_jen.png..mask_f5839_jen.png",
            "status": "PASS_genuine_emerging_jen",
            "notes": "Tracks authentic emerging Jen in Shot 2 pond (f=5770..5839); unaffected by Shot 1 foreground artifact.",
        },
    }

    manifest = {
        "issue": 19,
        "requirement": "REQ-05",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": "Quarantined incorrect isolated_jen_neutral_bg.mp4, kf_f5730.png, kf_f6058.png, and dependent Shot 1 caches that mislabelled the blurred vertical foreground artifact (f=5723..5746) as Jen.",
        "quarantined_files": quarantined_files,
        "quarantined_directories": quarantined_dirs,
        "archived_forbidden_for_issue19": archived_forbidden_for_issue19,
        "actor_extraction_audit": actor_audit,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Quarantined {len(quarantined_files)} files and {len(quarantined_dirs)} directories -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
