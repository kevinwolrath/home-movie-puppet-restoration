"""Frozen deterministic acceptance contract for Issue #19:
Mystic Valley — Source-Guided Scene Reconstruction Using High-Quality Replacement Assets.

Maps every requirement REQ-01 through REQ-08 to executable assertions.
Pre-execution preparation gates (REQ-01, REQ-02, REQ-03, REQ-05, REQ-07, pilot bundle readiness)
run immediately; GPU reconstruction output assertions (REQ-04, REQ-06, REQ-08 outputs) skip cleanly
until RunPod pilot/full outputs are genuinely produced (no mocked or fabricated evidence).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "docs/issue19-scene02-reconstruction-frozen-acceptance.json"
OUT_ROOT = ROOT / "projects/puppet-theatre/outputs/scene-02-0358-0413"
ISSUE19_DIR = OUT_ROOT / "issue19_reconstruction"
PILOT_OUT_DIR = ISSUE19_DIR / "pilot_outputs"
FULL_OUT_DIR = ISSUE19_DIR / "full_523f_reconstructed"
MS_PATH = ROOT / "projects/puppet-theatre/sources/good-quality-master.mp4"


def _load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# REQ-01: Authoritative Scene Graph, Frame Mapping & Artifact-vs-Jen Fixture
# =============================================================================

def test_req01_scene_graph_authoritative_semantics_and_artifact_disjointness() -> None:
    c = _load_contract()
    sg_p = ROOT / c["authoritative_artifacts"]["scene_graph_json"]
    assert sg_p.exists(), f"Missing REQ-01 scene graph: {sg_p}"
    sg = json.loads(sg_p.read_text(encoding="utf-8"))

    # Editorial frame count & exact shot continuity
    ed = sg["editorial_metadata"]["target_output"]
    assert ed["scene_start_frame"] == 5592
    assert ed["scene_end_frame"] == 6114
    assert ed["total_frames"] == 523
    assert ed["width"] == 1920 and ed["height"] == 808

    shots = {s["shot_id"]: s for s in sg["shots"]}
    assert set(shots.keys()) == {
        "shot_01_pond_wide_swim",
        "shot_02_jen_emerging",
        "shot_03_furry_antennaed_animal",
        "shot_04_protected_master_tail",
    }
    assert sum(s["frame_count"] for s in sg["shots"]) == 523

    # Shot 1: Real swimming Jen + wake protected; blurred vertical foreground object is artifact, NEVER Jen!
    s1_ents = {e["entity_id"]: e for e in shots["shot_01_pond_wide_swim"]["entities"]}
    assert "actor_jen_swimming" in s1_ents
    assert "unwanted_foreground_artifact" in s1_ents
    assert "env_swaying_foreground_plant_stalk" in s1_ents

    jen_s1 = s1_ents["actor_jen_swimming"]
    art_s1 = s1_ents["unwanted_foreground_artifact"]
    assert jen_s1["protected"] is True
    assert jen_s1["frame_range"][0] <= 5688 <= jen_s1["frame_range"][1], "Clip 00:04 (f=5688) must fall inside swimming Jen range"
    assert art_s1["is_actor"] is False
    assert "jen" in art_s1["never_assign_to_actor"]
    assert art_s1["action"] == "track_remove_and_reconstruct_occluded_scene"
    assert art_s1["linear_x_motion_model"]["direction"] == "right_to_left"
    assert art_s1["linear_x_motion_model"]["cx_norm_slope_per_frame"] < -0.02

    # Disjointness fixture: on non-occluded frames where both exist (e.g. f=5728, f=5744),
    # artifact X-band and swimming Jen box must NOT overlap!
    slope = art_s1["linear_x_motion_model"]["cx_norm_slope_per_frame"]
    intercept = art_s1["linear_x_motion_model"]["cx_norm_intercept"]
    jen_by_f = {r["frame"]: r for r in jen_s1["sampled_trajectory"]}
    for check_f in (5728, 5744):
        assert check_f in jen_by_f
        jx0, _, jx1, _ = jen_by_f[check_f]["jen_head_and_wake_bbox_norm"]
        acx = slope * check_f + intercept
        ax0, ax1 = acx - 0.08, acx + 0.08
        overlap = max(0.0, min(jx1, ax1) - max(jx0, ax0))
        assert overlap == 0.0, f"Artifact and swimming Jen wrongly overlap at non-occluded f={check_f}"

    # Shot 3: Furry antennaed animal is NOT urRu/Mystic and canonical species is NOT blindly assumed
    s3_ents = {e["entity_id"]: e for e in shots["shot_03_furry_antennaed_animal"]["entities"]}
    an = s3_ents["actor_furry_antennaed_animal"]
    assert an["is_urru_mystic"] is False
    assert an["protected"] is True
    assert "unverified" in an["identity_confidence"]


# =============================================================================
# REQ-02: Master Reference Asset Library Provenance, Hashes & Cleanliness
# =============================================================================

def test_req02_master_asset_library_provenance_hashes_and_cleanliness() -> None:
    c = _load_contract()
    th = c["thresholds"]
    lib_p = ROOT / c["authoritative_artifacts"]["master_asset_library_json"]
    assert lib_p.exists(), f"Missing REQ-02 asset library: {lib_p}"
    lib = json.loads(lib_p.read_text(encoding="utf-8"))

    assets = lib["assets"]
    assert len(assets) >= th["min_master_assets"]
    exact_cnt = sum(1 for a in assets if a["match_tier"] == "exact_match")
    assert exact_cnt >= th["min_exact_match_assets"]
    assert len(lib["inferred_synthesis_gaps"]) >= 3

    cats = {a["category"] for a in assets}
    assert {"actor_jen", "actor_furry_antennaed_animal", "environment_waterfall_rocks_foliage", "environment_water_and_boulder"}.issubset(cats)

    for a in assets:
        assert a["artifact_contaminated"] is False
        assert a["is_synthetic"] is False
        assert a["match_tier"] in {"exact_match", "analogous_replacement"}
        assert "urru" not in a["asset_id"].lower() and "mystic_creature" not in a["asset_id"].lower()
        # Reject cave/Mystics frames from S07 waterfall slot (must be >= f=7798 in valley)
        if a["category"] == "environment_waterfall_rocks_foliage":
            assert a["master_frame"] >= 7790, f"Cave frame leaked into valley asset: {a['asset_id']} f={a['master_frame']}"
        p = ROOT / a["output_path"]
        assert p.exists(), f"Missing extracted asset file: {p}"
        assert _sha256(p) == a["sha256"], f"SHA-256 mismatch for {a['asset_id']}"

    assert (ROOT / lib["overview_sheet"]).exists()


# =============================================================================
# REQ-05: Quarantine of Incorrect isolated_jen_neutral_bg.mp4 & Dependent Assets
# =============================================================================

def test_req05_quarantine_enforced_and_actor_extractions_audited() -> None:
    c = _load_contract()
    qm_p = ROOT / c["authoritative_artifacts"]["quarantine_manifest_json"]
    assert qm_p.exists(), f"Missing REQ-05 quarantine manifest: {qm_p}"
    qm = json.loads(qm_p.read_text(encoding="utf-8"))

    # Every quarantined contaminated file must be REMOVED from active path and preserved in quarantine!
    for rel_active in c["forbidden_quarantined_active_paths"]:
        assert not (ROOT / rel_active).exists(), f"Contaminated asset still present at active path: {rel_active}"

    assert len(qm["quarantined_files"]) >= 4
    for qf in qm["quarantined_files"]:
        qp = ROOT / qf["quarantined_path"]
        assert qp.exists(), f"Quarantined file missing from archive: {qp}"
        assert _sha256(qp) == qf["sha256"]
        assert qf["active_path_removed"] is True

    # Furry animal extraction must have an explicit audit entry
    assert "isolated_furry_animal_neutral_bg_mp4" in qm["actor_extraction_audit"]


# =============================================================================
# REQ-03: Specialist Tool Evaluation & Replacement Rationale
# =============================================================================

def test_req03_specialist_tool_evaluation_and_replacement_decisions() -> None:
    c = _load_contract()
    tm_p = ROOT / c["authoritative_artifacts"]["specialist_tool_matrix_json"]
    md_p = ROOT / c["authoritative_artifacts"]["specialist_tool_evaluation_md"]
    assert tm_p.exists(), f"Missing REQ-03 tool matrix: {tm_p}"
    assert md_p.exists(), f"Missing REQ-03 evaluation doc: {md_p}"

    tm = json.loads(tm_p.read_text(encoding="utf-8"))
    tools = {t["tool_id"]: t for t in tm["evaluated_tools"]}
    # Must evaluate real specialist implementations across all required categories
    required_categories = {
        "reference_conditioned_video_generation",
        "video_object_removal_inpainting",
        "video_segmentation_and_matting",
        "temporal_depth_and_point_tracking",
    }
    assert required_categories.issubset({t["category"] for t in tm["evaluated_tools"]})
    assert "wan2_1_vace_14b" in tools
    assert tm["deprecated_replaced_approaches"], "Must document replacement of rejected hybrid PatchMatch approach"
    for t in tm["evaluated_tools"]:
        assert t.get("upstream_repo") and t.get("license") and t.get("decision") in {"selected_primary", "selected_auxiliary", "evaluated_comparator", "rejected_replaced"}


# =============================================================================
# REQ-07: Editorial Preservation Contract & RunPod Pilot Readiness
# =============================================================================

def test_req07_editorial_metadata_and_runpod_pilot_readiness() -> None:
    c = _load_contract()
    pp_p = ROOT / c["authoritative_artifacts"]["runpod_pilot_plan_json"]
    assert pp_p.exists(), f"Missing RunPod pilot plan: {pp_p}"
    pp = json.loads(pp_p.read_text(encoding="utf-8"))

    assert pp["execution_target"] == "runpod_cloud_gpu"
    assert pp["owner_pc_heavy_gpu_forbidden"] is True
    assert pp["uses_batface_authorization"] is False
    assert pp["requires_explicit_owner_spending_approval"] is True
    assert set(pp["pilot_excerpts"].keys()) == set(c["pilot_excerpts"].keys())
    assert pp["cost_estimate"]["estimated_pilot_usd"] > 0.0
    assert pp["cost_estimate"]["proposed_budget_cap_usd"] >= pp["cost_estimate"]["worst_case_reservation_usd"]


# =============================================================================
# REQ-04, REQ-05, REQ-06, REQ-08: RunPod Pilot & Full Reconstruction Output Gates
# (Strictly skipped until actual RunPod GPU pilot/full outputs exist — never stubbed!)
# =============================================================================

@pytest.mark.skipif(not (PILOT_OUT_DIR / "pilot_report.json").exists(), reason="RunPod pilot not executed yet (awaiting owner RunPod budget authorization)")
def test_req04_req05_req06_pilot_reconstruction_correspondence_and_artifact_removal() -> None:
    c = _load_contract()
    th = c["thresholds"]
    rep = json.loads((PILOT_OUT_DIR / "pilot_report.json").read_text(encoding="utf-8"))
    assert rep["executed_on_runpod_cuda"] is True

    # Excerpt A: Artifact removed cleanly, swimming Jen + wake preserved, swaying plant NOT frozen
    ea = rep["excerpts"]["excerpt_a_shot1_swim_and_artifact"]
    assert ea["artifact_upper_band_max_residual_diff"] <= th["artifact_upper_band_max_residual_diff"]
    assert ea["jen_wake_temporal_motion_mad"] >= th["shot1_jen_wake_min_temporal_motion_mad"]
    assert ea["swaying_plant_motion_mad"] >= th["shot1_swaying_plant_min_motion_mad"]
    assert ea["max_frozen_frame_run"] <= th["max_frozen_frame_run"]

    # Excerpts B & C: Motion correspondence, coherence, and zero frozen frames
    for k in ("excerpt_b_shot2_jen_emerging", "excerpt_c_shot3_furry_animal"):
        ek = rep["excerpts"][k]
        assert ek["motion_correlation_vs_workprint"] >= th["pilot_min_motion_correlation_vs_workprint"]
        assert ek["max_frozen_frame_run"] <= th["max_frozen_frame_run"]
        assert ek["luma_flicker_rms"] <= th["max_interframe_luma_flicker_rms"]

    # Required REQ-08 pilot visual comparison deliverables exist
    for rel in rep["deliverables"].values():
        assert Path(rel).exists(), f"Missing pilot deliverable: {rel}"


@pytest.mark.skipif(not (FULL_OUT_DIR / "scene02_issue19_523f_lossless_master.mkv").exists(), reason="Full 523f reconstruction gated on owner visual approval of RunPod pilot (REQ-08)")
def test_req07_req08_full_523f_editorial_preservation_and_master_tail() -> None:
    c = _load_contract()
    ed = c["editorial_contract"]
    mkv = FULL_OUT_DIR / "scene02_issue19_523f_lossless_master.mkv"
    frames_dir = FULL_OUT_DIR / "frames_standalone_1920x808"
    assert frames_dir.exists()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", str(mkv)],
        check=True, capture_output=True, text=True,
    )
    st = json.loads(probe.stdout)["streams"][0]
    assert int(st["width"]) == ed["target_width"]
    assert int(st["height"]) == ed["target_height"]
    assert st["r_frame_rate"] == ed["target_fps_rational"]
    assert int(st["nb_read_frames"]) == ed["total_frames"]

    # Pixel-identical Master tail preservation f=6079..6114 (offset +1719, max_diff == 0)
    ms_cap = cv2.VideoCapture(str(MS_PATH))
    lo, hi = ed["master_tail_workprint_range"]
    off = ed["master_tail_offset"]
    ms_cap.set(cv2.CAP_PROP_POS_FRAMES, lo + off)
    max_diff = 0
    for f in range(lo, hi + 1):
        ok, ms_im = ms_cap.read()
        assert ok
        out_im = cv2.imread(str(frames_dir / f"f_{f - ed['scene_start_frame']:04d}.png"))
        assert out_im is not None
        d = int(np.max(np.abs(out_im.astype(np.int16) - ms_im.astype(np.int16))))
        max_diff = max(max_diff, d)
    ms_cap.release()
    assert max_diff == ed["master_tail_max_pixel_diff"]
