# Source Degradation Audit: Emperor's Funeral vs Mystic Valley

**Date:** 2026-12-21  
**Evaluator:** `src/puppet_restore/source_defect_qc.py` (calibrated on authentic 1982 Master frames vs controlled synthetic degradation)  
**Scope:** Read-only forensic inspection of completed Emperor's Funeral workprint (`original-30s.mp4`, Shots 01/03/04) and standalone restoration (`restored_funeral_30s_a40_flamefix.mp4`) compared against Mystic Valley (`original-workprint.mp4`, Shots 1–3). Zero completed outputs modified.

## Summary Finding

**No — the Emperor's Funeral workprint does NOT suffer from Mystic Valley's severe 4× horizontal analog bandwidth collapse (`Gy/Gx = 2.82`, `bw_y/bw_x = 4.01×`).**  
Instead, the two deleted sequences exhibit **distinct dominant transfer/compression defects**:

| Sequence & Shot | `Gy/Gx` Anisotropy | `FFT_hstripe` Needle | `bw_y / bw_x` Ratio | `blkX16` Block Grid | `Defect Severity` | Dominant Source Defect |
|---|---|---|---|---|---|---|
| **Authentic Master** (`06:17.75`, `05:33.79`, `06:20.21`) | `1.05–1.30` | `1.13–1.83` | `0.80–1.28×` | `1.02–1.06` | `0.00–0.02` | Reference baseline (isotropic 35mm) |
| **Funeral Shot 01** (Exact Master `f=40`) | `1.194` | `1.482` | `1.20×` | `1.032` | `0.035` | None (Master footage) |
| **Funeral Shot 03 WP** (`f=296, 360, 456`) | `1.19–1.39` | `1.73–2.63` | `0.94–1.51×` | **`1.32–1.64`** | `0.09–0.24` | **Heavy 16×16 MPEG macroblocking**, nearly isotropic bandwidth |
| **Funeral Shot 04 WP** (`f=533, 612, 692`) | `1.39–1.44` | `2.21–2.37` | `1.37–1.64×` | **`1.31–1.40`** | `0.17–0.20` | **Heavy 16×16 MPEG macroblocking** + mild horizontal softening |
| **Funeral Completed A40 Flamefix** (`f=360, 612`) | `1.35–1.47` | `1.97–2.00` | — | `1.07–1.14` | `0.05–0.06` | Macroblocking suppressed; remains isotropic (untouched) |
| **Mystic Valley Shot 1 WP** (`f=5718`) | **`2.822`** | **`3.921`** | **`4.01×`** | `1.039` | **`1.761`** | **Severe 4× horizontal VHS bandwidth collapse + scanline banding** |
| **Mystic Valley Shot 2 WP** (`f=5808`) | **`1.816`** | **`2.650`** | `1.75×` | `1.077` | `0.62` | Moderate horizontal VHS smear + physical splice tape (`f=5817–5839`) |
| **Mystic Valley Shot 3 WP** (`f=6030`) | `1.535` | **`3.113`** | `1.50×` | `1.186` | `0.58` | Horizontal smear/banding + 1-frame film hair (`f=6009`) + macroblocks |

## Architectural Implication

1. **Completed Emperor's Funeral (`restored_funeral_30s_a40_flamefix.mp4`) does NOT require reprocessing for horizontal bandwidth collapse.** Its source was already nearly isotropic (`0.94–1.64×`), and the A40 v2 propagation already eliminated the `1.32–1.64` MPEG block grid down to near-Master levels (`1.07–1.14`).
2. **Per-shot forensic characterization (`REQ-08`) is essential** because Mystic Valley Shots 1, 2, and 3 themselves have different horizontal-smear severities (`Gy/Gx = 2.82` on Shot 1 vs `1.82` on Shot 2 vs `1.54` on Shot 3) and therefore require **per-shot calibrated anisotropic guide correction** rather than a single blind filter strength.
