"""Deterministic unit tests for reusable Initial and Final Temporal Film Restoration Washes."""
from __future__ import annotations

import cv2
import numpy as np

from src.puppet_restore.temporal_film_wash import (
    FinalTemporalWashConfig,
    InitialTemporalWashConfig,
    apply_final_temporal_wash,
    apply_initial_temporal_wash,
    measure_flicker,
    measure_gate_weave,
)


def _zero_flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.zeros((a.shape[0], a.shape[1], 2), dtype=np.float32)


def _make_textured_base(h: int = 128, w: int = 192, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(120.0, 35.0, size=(h, w)).astype(np.float32)
    base = cv2.GaussianBlur(base, (5, 5), 1.2)
    cv2.circle(base, (w // 3, h // 2), 20, 210.0, -1)
    cv2.rectangle(base, (w - 60, 20), (w - 15, h - 20), 65.0, -1)
    return np.clip(base, 15, 240).astype(np.uint8)


def test_initial_temporal_wash_reduces_weave_flashes_and_1frame_scratch_while_preserving_ramp() -> None:
    base = _make_textured_base()
    h, w = base.shape
    rng = np.random.default_rng(42)
    frames = []
    for i in range(15):
        # Inject +/- 1.5px sub-pixel weave + genuine smooth +12% lighting ramp on frames 9..14
        dx = float(rng.uniform(-1.5, 1.5))
        dy = float(rng.uniform(-1.2, 1.2))
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        fr = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if i >= 9:
            ramp = 1.0 + 0.12 * ((i - 9) / 5.0)
            fr = np.clip(fr.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
        frames.append(fr)

    # Inject 1-frame +28% transient flash on frame 4 and 1-frame white horizontal scratch on frame 7
    frames[4] = np.clip(frames[4].astype(np.float32) * 1.28, 0, 255).astype(np.uint8)
    frames[7][40:43, 20:140] = 250

    roi = (20, 16, 172, 112)
    cfg = InitialTemporalWashConfig(
        weave_roi=roi,
        enable_anisotropic_fft=False,
        dirt_outlier_thresh=36.0,
    )
    cleaned, stats = apply_initial_temporal_wash(frames, _zero_flow, cfg)

    assert len(cleaned) == len(frames)
    assert stats["weave_after"]["hf_jitter_x_rms"] < stats["weave_before"]["hf_jitter_x_rms"] * 0.5
    assert stats["flicker_after"]["flicker_max_spike"] < stats["flicker_before"]["flicker_max_spike"] * 0.25
    # Verify 1-frame scratch at frame 7 was detected & erased
    assert any(d["local_idx"] == 7 for d in stats["dirt_detections"])
    assert float(cleaned[7][40:43, 20:140].mean()) < 190.0
    # Verify genuine smooth lighting ramp at end of shot was preserved (brighter than start)
    assert float(cleaned[14].mean()) > float(cleaned[1].mean()) + 6.0


def test_final_temporal_wash_preserves_master_frames_pixel_identically_and_isolates_shots() -> None:
    base = _make_textured_base()
    shot_a = [cv2.cvtColor(base, cv2.COLOR_GRAY2BGR) for _ in range(8)]
    # Add small +/- 4% frame-to-frame luminance wobble in restored shot A
    for k in range(len(shot_a)):
        gain = 1.04 if k % 2 == 0 else 0.96
        shot_a[k] = np.clip(shot_a[k].astype(np.float32) * gain, 0, 255).astype(np.uint8)

    # Master tail frames (indices 8..11) with distinct colour signature
    master_tail = [np.full_like(shot_a[0], (40, 120, 200), dtype=np.uint8) for _ in range(4)]
    combined = shot_a + master_tail
    master_indices = {8, 9, 10, 11}

    cfg = FinalTemporalWashConfig(
        deflicker_window=5,
        enable_micro_shimmer_polish=True,
        enable_film_grain=True,
        grain_sigma=1.5,
        untouched_master_indices=master_indices,
    )
    washed, report = apply_final_temporal_wash(
        combined,
        shot_ranges=[(0, 7), (8, 11)],
        config=cfg,
        flow_fn=_zero_flow,
    )

    assert len(washed) == len(combined)
    # Untouched master frames MUST be strictly pixel-identical (max_diff == 0)
    for idx in master_indices:
        assert int(np.max(np.abs(washed[idx].astype(np.int16) - combined[idx].astype(np.int16)))) == 0
    # Restored shot A flicker must drop measurably
    fl_before = measure_flicker(shot_a)["flicker_rms"]
    fl_after = measure_flicker(washed[:8])["flicker_rms"]
    assert fl_after < fl_before * 0.65
    assert report["untouched_master_count"] == 4
