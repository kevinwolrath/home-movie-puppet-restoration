"""Frozen deterministic acceptance tests for Source Defect Recognition & Removal.

Covers:
  - Policy integration in AGENTS.md and TECHNIQUE.md (mandatory source defect recognition,
    defect-corrected workprint guide before propagation, prohibition on sharpening transfer defects).
  - Calibrated defect-specific QC separation between authentic photography, synthetically degraded
    workprint-like frames, and naively sharpened degraded frames (proving metrics do NOT reward
    preserving or sharpening horizontal smearing/macroblocking).
  - Shot 1 f=5718 PoC defect removal verification (once generated).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from puppet_restore.source_defect_qc import (
    calibrate_defect_thresholds,
    measure_source_defect_metrics,
    synthesize_controlled_workprint_degradation,
)


ROOT = Path(__file__).resolve().parents[1]
SHOT1_POC_REPORT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413/source_defect_poc_shot1/shot1_defect_removal_poc_report.json"


def _make_isotropic_synthetic_nature_frame(seed: int = 42, w: int = 640, h: int = 320) -> np.ndarray:
    """Generate a deterministic isotropic organic texture (multi-scale noise + angled foliage strokes)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(128.0, 40.0, (h, w, 3)).astype(np.float32)
    layer1 = cv2.GaussianBlur(base, (0, 0), 1.8)
    layer2 = cv2.GaussianBlur(rng.normal(0.0, 55.0, (h, w, 3)).astype(np.float32), (0, 0), 7.0)
    img = np.clip(layer1 * 0.7 + layer2 * 0.6 + 15.0, 0, 255).astype(np.uint8)
    # Add isotropic diagonal strokes at balanced angles (0..180 deg)
    for _ in range(180):
        x0 = int(rng.integers(0, w))
        y0 = int(rng.integers(0, h))
        ang = float(rng.uniform(0, np.pi))
        ln = float(rng.uniform(10, 32))
        x1 = int(np.clip(x0 + np.cos(ang) * ln, 0, w - 1))
        y1 = int(np.clip(y0 + np.sin(ang) * ln, 0, h - 1))
        col = tuple(int(c) for c in rng.integers(30, 220, size=3))
        cv2.line(img, (x0, y0), (x1, y1), col, int(rng.integers(1, 3)), cv2.LINE_AA)
    return img


def test_defect_qc_separates_authentic_from_synthetic_degradation_and_rejects_sharpening() -> None:
    """Defect-specific QC must cleanly separate authentic isotropic frames from horizontally
    smeared/macroblocked frames and must NOT reward naive sharpening of artifacts."""
    authentic = [_make_isotropic_synthetic_nature_frame(seed=100 + i) for i in range(3)]
    cal = calibrate_defect_thresholds(authentic)

    assert cal["authentic_max_anisotropy"] < 1.35
    assert cal["degraded_min_anisotropy"] > 1.70
    assert cal["authentic_max_defect_severity"] < 0.25
    assert cal["degraded_min_defect_severity"] > 0.75
    # Naive sharpening of degraded footage MUST remain flagged as defective (never rewarded!)
    assert cal["sharpened_degraded_min_defect_severity"] > 0.75

    # Genuine anisotropic defect suppression must lower defect_severity while keeping macro structure
    deg = synthesize_controlled_workprint_degradation(authentic[0], seed=777)
    m_deg = measure_source_defect_metrics(deg, reference_for_macro_structure=authentic[0])
    # Smoothly recover isotropic low-frequency structure
    iso_guide = cv2.GaussianBlur(deg, (0, 0), sigmaX=1.0, sigmaY=4.0)
    m_iso = measure_source_defect_metrics(iso_guide, reference_for_macro_structure=authentic[0])
    assert m_iso["anisotropy_gy_over_gx"] < m_deg["anisotropy_gy_over_gx"]
    assert m_iso["defect_severity_score"] < m_deg["defect_severity_score"]
    assert m_iso["macro_structure_ncc_lowpass"] >= 0.95


def test_agents_md_and_technique_md_enforce_source_defect_recognition() -> None:
    """AGENTS.md and TECHNIQUE.md must permanently mandate source defect recognition and removal."""
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8").lower()
    tech = (ROOT / "TECHNIQUE.md").read_text(encoding="utf-8").lower()

    for doc_name, txt in (("AGENTS.md", agents), ("TECHNIQUE.md", tech)):
        assert "source defect" in txt, f"{doc_name} must document mandatory source defect recognition"
        assert "horizontal" in txt and ("smear" in txt or "anisotropic" in txt), (
            f"{doc_name} must explicitly guard against horizontal smearing / anisotropic distortion"
        )
        assert "defect-corrected workprint guide" in txt or "corrected workprint guide" in txt, (
            f"{doc_name} must require a defect-corrected workprint guide before propagation/generation"
        )
        assert "not the defects" in txt or "not authentic photographic" in txt, (
            f"{doc_name} must state that transfer/compression defects are not authentic film content"
        )
        assert "ghosting" in txt and "inconsistent illumination" in txt, (
            f"{doc_name} must include compositing coherence, ghosting and inconsistent illumination in visual QC"
        )


@pytest.mark.skipif(not SHOT1_POC_REPORT.exists(), reason="Shot 1 defect removal PoC not generated locally")
def test_shot1_f5718_defect_removal_poc_improves_defect_metrics_over_workprint_and_v2() -> None:
    """Verify Shot 1 f=5718 defect-corrected guide and new restored candidate genuinely eliminate
    horizontal smearing/banding compared to both raw workprint and v2 restoration."""
    rep = json.loads(SHOT1_POC_REPORT.read_text(encoding="utf-8"))
    wp = rep["metrics"]["original_workprint"]
    v2 = rep["metrics"]["refined_v2_preserved"]
    guide = rep["metrics"]["defect_corrected_guide"]
    new_cand = rep["metrics"]["new_restored_candidate"]

    # Defect-corrected guide must dramatically reduce anisotropy & defect severity while keeping macro layout
    assert guide["anisotropy_gy_over_gx"] < wp["anisotropy_gy_over_gx"] - 0.70
    assert guide["defect_severity_score"] < wp["defect_severity_score"] * 0.45
    assert guide["macro_structure_ncc_lowpass"] >= 0.95

    # New restored candidate must dramatically outperform BOTH raw workprint and v2 on horizontal artifacts!
    assert new_cand["anisotropy_gy_over_gx"] < 1.65
    assert new_cand["anisotropy_gy_over_gx"] < v2["anisotropy_gy_over_gx"] - 0.50
    assert new_cand["fft_hstripe_ratio"] < v2["fft_hstripe_ratio"] * 0.65
    assert new_cand["defect_severity_score"] < v2["defect_severity_score"] * 0.40
    assert new_cand["macro_structure_ncc_lowpass"] >= 0.85

    # 5-panel comparison & 1:1 close-up crops must exist on disk
    for key in ("five_panel_comparison_png", "closeup_crops_1to1_png"):
        p = Path(rep["outputs"][key])
        assert p.exists() and p.stat().st_size > 150_000, f"Missing output {key}: {p}"
