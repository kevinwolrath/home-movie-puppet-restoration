"""Frozen deterministic acceptance checks for Scene 02 (Mystic Valley 00:03:58-00:04:15)
Zero-AI Photographic Master-Asset Restoration Baseline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
MANIFEST_PATH = OUT_ROOT / "master_assets/master_assets_manifest.json"
METRICS_PATH = OUT_ROOT / "zero_ai_restoration/scene02_zero_ai_metrics.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.skipif(not MANIFEST_PATH.exists(), reason="Scene 02 master assets not generated locally")
def test_scene02_verified_master_asset_provenance() -> None:
    """Every extracted Master asset must exist, be 1920x808, and match its recorded SHA-256."""
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert data.get("verified_visually") is True
    assets = data["assets"]
    assert len(assets) >= 10
    for asset in assets:
        p = Path(asset["path"])
        assert p.exists(), f"Missing Master asset: {p}"
        assert asset["shape"] == [808, 1920, 3]
        assert _sha256(p) == asset["sha256"]


@pytest.mark.skipif(not METRICS_PATH.exists(), reason="Scene 02 zero-AI restoration baseline not rendered yet")
def test_scene02_zero_ai_baseline_acceptance() -> None:
    """Verify Master-first constraints: exact Master tail preservation, timing, motion fidelity, $0 cost."""
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    # REQ-01: Direct untouched Master footage preserved pixel-identically on 04:13.5-04:15.0 tail
    assert m["master_tail_pixel_identical_max_diff"] == 0
    assert m["dissolve_alignment"]["mean_ncc"] >= 0.70

    # REQ-02: Zero generative AI, zero external uploads, $0.00 cloud spend for baseline
    assert m["generative_ai_used"] is False
    assert m["external_uploads"] == 0
    assert m["cloud_cost_usd"] == 0.0

    # REQ-03: Exact frame count, timing, resolution
    assert m["frame_range"] == [5706, 6114]
    assert m["total_frames"] == 409
    assert m["output_resolution"] == [1920, 808]
    assert abs(m["fps"] - 23.976) < 0.02

    # REQ-04: Shot 2 physical splice tape cleaned across affected sweep
    assert m["shot2_splice_bar_cleaned_frames"] >= 15

    # REQ-05: Source performance & motion preserved (high frame-to-frame motion correlation)
    assert m["motion_correlation_vs_workprint"] >= 0.88

    # REQ-06: Playable outputs and visual audit sheet exist
    for key in ("standalone_mp4", "comparison_2panel_mp4", "audit_sheet_png"):
        out_p = Path(m["outputs"][key])
        assert out_p.exists() and out_p.stat().st_size > 100_000, f"Invalid output {key}: {out_p}"
