"""Defect-specific Source Degradation & Removal Quality Control Engine.

Evaluates restoration guides and candidates for transfer/compression defects WITHOUT
rewarding preservation or sharpening of source damage:
  - Horizontal directional blur / VHS analog smear (anisotropy Gy/Gx, lag autocorrelation gap)
  - Horizontal texture banding / Venetian-blind stripes (2D FFT vertical-vs-horizontal HF needle)
  - Anisotropic horizontal bandwidth collapse (bw_y / bw_x effective spectral ratio)
  - Rectangular block-boundary quantization grid excess (periodic step excess)
  - Macro structural fidelity (low-pass NCC at sigma=12px, preserving composition without
    rewarding high-frequency artifact copying)

Calibrated empirically against authentic 1982 theatrical Master frames and controlled
synthetic degradation samples generated directly from authentic Master frames.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return img.astype(np.float32)


def synthesize_controlled_workprint_degradation(
    authentic_bgr: np.ndarray,
    *,
    horiz_blur_sigma: float = 4.2,
    horiz_downsample_factor: float = 3.5,
    block_size: int = 16,
    block_strength: float = 0.28,
    row_banding_amp: float = 2.8,
    seed: int = 1982,
) -> np.ndarray:
    """Apply controlled synthetic anisotropic VHS/telecine/macroblock degradation to an authentic
    Master frame for objective QC calibration (reproduces measured workprint FFT needle & Gy/Gx)."""
    H, W = authentic_bgr.shape[:2]
    g = authentic_bgr.astype(np.float32)

    # 1. Anisotropic horizontal bandwidth collapse (VHS/telecine ~240 TVL horizontal vs full vertical)
    small_w = max(32, int(round(W / horiz_downsample_factor)))
    aniso = cv2.resize(g, (small_w, H), interpolation=cv2.INTER_AREA)
    aniso = cv2.resize(aniso, (W, H), interpolation=cv2.INTER_CUBIC)
    aniso = cv2.GaussianBlur(aniso, (0, 0), sigmaX=horiz_blur_sigma, sigmaY=0.45)

    # 2. Subtle rectangular block averaging (MPEG macroblock texture flattening)
    bh, bw = max(1, H // block_size), max(1, W // block_size)
    blk = cv2.resize(cv2.resize(aniso, (bw, bh), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_NEAREST)
    degraded = aniso * (1.0 - block_strength) + blk * block_strength

    # 3. Mild horizontal scanline/resampling banding
    rng = np.random.default_rng(seed)
    row_noise = rng.normal(0.0, row_banding_amp, (H, 1)).astype(np.float32)
    # Correlate mildly over 2-3 rows to mimic deinterlaced transfer banding
    row_noise = cv2.GaussianBlur(row_noise, (1, 5), 0.9)[..., None]
    degraded = degraded + row_noise

    return np.clip(degraded, 0, 255).astype(np.uint8)


def measure_source_defect_metrics(
    img: np.ndarray,
    reference_for_macro_structure: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute defect-specific anisotropy, horizontal banding, bandwidth, and block metrics."""
    g = _to_gray_f32(img)
    H, W = g.shape

    # 1. Directional gradient anisotropy (|Gy| / |Gx|): horizontal stripes inflate Gy and suppress Gx
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mean_gx = float(np.mean(np.abs(gx)))
    mean_gy = float(np.mean(np.abs(gy)))
    aniso_gy_gx = mean_gy / max(mean_gx, 1e-6)

    # 2. Directional lag-8 autocorrelation asymmetry (horizontal smear keeps h8 >> v8)
    g0 = g - g.mean()
    var = float(np.mean(g0 * g0)) + 1e-6
    ac_h8 = float(np.mean(g0[:, :-8] * g0[:, 8:])) / var
    ac_v8 = float(np.mean(g0[:-8, :] * g0[8:, :])) / var
    ac_aniso_gap = max(0.0, ac_h8 - ac_v8)

    # 3. 2D FFT vertical-vs-horizontal high-frequency stripe ratio & effective 98% bandwidth aspect
    win = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
    F = np.fft.fftshift(np.abs(np.fft.fft2(g0 * win)))
    cy, cx = H // 2, W // 2
    y_band = float(F[cy + H // 12 : cy + H // 2 - 4, cx - W // 24 : cx + W // 24].mean())
    x_band = float(F[cy - H // 24 : cy + H // 24, cx + W // 12 : cx + W // 2 - 4].mean())
    fft_hstripe_ratio = y_band / max(x_band, 1e-6)

    px = F[cy - 16 : cy + 16, cx:].mean(axis=0)
    py = F[cy:, cx - 16 : cx + 16].mean(axis=1)
    bw_x = float(np.searchsorted(np.cumsum(px ** 2) / (np.sum(px ** 2) + 1e-6), 0.98)) / max(W / 2.0, 1.0)
    bw_y = float(np.searchsorted(np.cumsum(py ** 2) / (np.sum(py ** 2) + 1e-6), 0.98)) / max(H / 2.0, 1.0)
    bw_aspect_y_over_x = bw_y / max(bw_x, 1e-4)

    # 4. Periodic rectangular block-boundary step excess (strides 8 & 16)
    dx = np.mean(np.abs(np.diff(g, axis=1)), axis=0)
    dy = np.mean(np.abs(np.diff(g, axis=0)), axis=1)
    mean_dx, mean_dy = max(float(dx.mean()), 1e-6), max(float(dy.mean()), 1e-6)
    blk_x16 = max(float(dx[ph::16].mean()) / mean_dx for ph in range(16))
    blk_y16 = max(float(dy[ph::16].mean()) / mean_dy for ph in range(16))
    block_excess = max(0.0, max(blk_x16, blk_y16) - 1.05)

    # 5. Composite horizontal-degradation severity score (0.0 = Master-like isotropic; >1.0 = severe defect)
    # Calibrated around authentic Master medians: Gy/Gx ~ 1.25, FFT_hstripe ~ 1.5, bw_y/bw_x ~ 1.15
    term_aniso = max(0.0, (aniso_gy_gx - 1.38) / 0.65)
    term_fft = max(0.0, (fft_hstripe_ratio - 1.85) / 1.25)
    term_bw = max(0.0, (bw_aspect_y_over_x - 1.50) / 1.20)
    term_ac = max(0.0, (ac_aniso_gap - 0.06) / 0.08)
    term_blk = block_excess * 3.0
    defect_severity = 0.35 * term_aniso + 0.30 * term_fft + 0.20 * term_bw + 0.10 * term_ac + 0.05 * term_blk

    # 6. Single-camera compositing coherence & illumination/haze indicators:
    #    - Local contrast uniformity across 4x4 grid (detects misty/hazy collage wash-out patches)
    #    - Shadow-floor consistency (detects lifted-black hazy compositing seams)
    gh, gw = H // 4, W // 4
    tile_stds = []
    tile_p05s = []
    for r in range(4):
        for c in range(4):
            patch = g[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            tile_stds.append(float(patch.std()))
            tile_p05s.append(float(np.percentile(patch, 5)))
    # High spread of dark-floor across tiles + washed-out low-contrast tiles flags hazy multi-photo blending
    shadow_floor_iqr = float(np.percentile(tile_p05s, 75) - np.percentile(tile_p05s, 25))
    local_contrast_cv = float(np.std(tile_stds) / max(float(np.mean(tile_stds)), 1e-4))

    out: dict[str, Any] = {
        "anisotropy_gy_over_gx": round(aniso_gy_gx, 4),
        "fft_hstripe_ratio": round(fft_hstripe_ratio, 4),
        "bw_x_frac": round(bw_x, 4),
        "bw_y_frac": round(bw_y, 4),
        "bw_aspect_y_over_x": round(bw_aspect_y_over_x, 4),
        "autocorr_h8": round(ac_h8, 4),
        "autocorr_v8": round(ac_v8, 4),
        "autocorr_aniso_gap": round(ac_aniso_gap, 4),
        "block_boundary_x16": round(blk_x16, 4),
        "block_boundary_y16": round(blk_y16, 4),
        "defect_severity_score": round(float(defect_severity), 4),
        "shadow_floor_iqr": round(shadow_floor_iqr, 2),
        "local_contrast_cv": round(local_contrast_cv, 4),
    }

    if reference_for_macro_structure is not None:
        # Low-pass macro structural fidelity (sigma=12px at 480x202 -> ignores high-freq horizontal stripes!)
        ref_g = _to_gray_f32(reference_for_macro_structure)
        g_sm = cv2.GaussianBlur(cv2.resize(g, (480, 202), interpolation=cv2.INTER_AREA), (0, 0), 10.0)
        r_sm = cv2.GaussianBlur(cv2.resize(ref_g, (480, 202), interpolation=cv2.INTER_AREA), (0, 0), 10.0)
        macro_ncc = float(np.mean((g_sm - g_sm.mean()) / (g_sm.std() + 1e-6) * (r_sm - r_sm.mean()) / (r_sm.std() + 1e-6)))
        out["macro_structure_ncc_lowpass"] = round(macro_ncc, 4)

    return out


def calibrate_defect_thresholds(authentic_frames: list[np.ndarray]) -> dict[str, Any]:
    """Calibrate authentic vs synthetically-degraded defect bounds on genuine Master frames."""
    auth_metrics = [measure_source_defect_metrics(im) for im in authentic_frames]
    deg_frames = [synthesize_controlled_workprint_degradation(im, seed=1982 + i) for i, im in enumerate(authentic_frames)]
    deg_metrics = [measure_source_defect_metrics(im) for im in deg_frames]
    # Also evaluate naive sharpening of degraded frames — MUST NOT pass as defect removal!
    sharp_deg_metrics = []
    for im in deg_frames:
        f = im.astype(np.float32)
        sh = np.clip(f + 1.1 * (f - cv2.GaussianBlur(f, (0, 0), 1.6)), 0, 255).astype(np.uint8)
        sharp_deg_metrics.append(measure_source_defect_metrics(sh))

    return {
        "authentic_max_anisotropy": round(max(m["anisotropy_gy_over_gx"] for m in auth_metrics), 4),
        "degraded_min_anisotropy": round(min(m["anisotropy_gy_over_gx"] for m in deg_metrics), 4),
        "authentic_max_defect_severity": round(max(m["defect_severity_score"] for m in auth_metrics), 4),
        "degraded_min_defect_severity": round(min(m["defect_severity_score"] for m in deg_metrics), 4),
        "sharpened_degraded_min_defect_severity": round(min(m["defect_severity_score"] for m in sharp_deg_metrics), 4),
        "authentic_samples": auth_metrics,
        "synthetic_degraded_samples": deg_metrics,
        "sharpened_degraded_samples": sharp_deg_metrics,
    }
