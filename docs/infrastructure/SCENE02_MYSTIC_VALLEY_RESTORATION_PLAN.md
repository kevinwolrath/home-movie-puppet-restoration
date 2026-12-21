# Scene 02 — Mystic Valley Pond & Furry Creature (`00:03:58–00:04:15`)
## Asset-First Restoration Plan & Zero-AI Baseline Audit

**Date:** 2026-12-21  
**Source clip:** `projects/puppet-theatre/sources/original-workprint.mp4` (`f=5706..6114`, `00:03:57.99–00:04:15.05`, 409 frames at `23.976 fps`)  
**Master asset source:** `projects/puppet-theatre/sources/good-quality-master.mp4` (`1920×808` native scope, `23.976 fps`)  
**Policy:** Theatrical Master is the **primary source of reusable photographic visual assets**, not merely a reference. Generative AI is restricted strictly to detail gaps that authentic Master footage, photographic asset warping/compositing, and workprint recovery cannot restore.

---

## 1. Mandatory Source Asset Reuse Hierarchy (Applied to Scene 02)

Governed by the permanent **Source Asset Reuse and Restoration Policy** (`AGENTS.md`, `TECHNIQUE.md`) and recorded in [scene02-mystic-valley-restoration-manifest.json](scene02-mystic-valley-restoration-manifest.json):

1. **Directly substitute exact matching footage** from `good-quality-master.mp4` (`f=6079..6114` pixel-identical HD Master + mathematical cross-dissolve tail `f=6060..6078`).
2. **Extract and reuse genuine photographic assets** from the theatrical master (`13` audited, SHA-256 hashed `1920×808` frames covering bare-chested Jen, Jen frontal/3-4 faces, the exact furry antennaed creature from 5 angles, pond shimmer, mossy rocks, and Mystic Valley ferns).
3. **Align, warp, track and composite** extracted Master assets into workprint frames using RAFT optical flow, edge-snapping guided filters, direct Master face/creature registration, and high-frequency Master photographic texture transfer — adapting Master assets to the workprint performance, never the reverse.
4. **Conventional restoration** (clean flanking-frame RAFT splice-tape removal across Shot 2 `f=5817..5839`, 3-frame motion-compensated temporal denoising, Master-matched tonal/contrast recovery, restrained sharpening, and 1982-matched 35mm fine grain).
5. **Source-guided texture and appearance propagation** (local CPU/CUDA Guided PatchMatch / EbSynth-class propagation where temporal texture propagation is required).
6. **Selective generative assistance** only for remaining localized, masked deficiencies where steps 1–5 are demonstrably insufficient, with written manifest justification and explicit authorization (currently `$0.00`, `0` external uploads, deferred pending PoC review).

---

## 2. Frame-Accurate Shot Map & Direct Master Reuse Breakdown

| Segment | Workprint Frames (`23.976 fps`) | Timecode | Duration | Master Match Status | Direct Photographic Master Assets Reused |
|---|---|---|---|---|---|
| **Shot 1** — Jen by pond/stream bank | `f=5706..5748` | `03:58.00–03:59.74` | 43 f (1.8 s) | Exclusive deleted B&W (`NCC=0.439`) | `f=8293`, `f=9057` (wide Mystic Valley pond/bank/ferns/bare-chested Jen), `f=8003` (pond shimmer), `f=7811` (mossy rock) |
| **Shot 2** — Bare-chested Jen rising from pond | `f=5749..5839` | `03:59.78–04:03.54` | 91 f (3.8 s) | Exclusive deleted B&W (`NCC=0.371`); **physical film splice tape `f=5817..5839`** | `f=9656` (direct Master Jen frontal face registration, Valley-graded), `f=7940` & `f=8003` (bare-chested sunlit Jen skin, wet hair, pond shimmer), `f=7811` (mossy rock bank) |
| **Shot 3** — Furry antennaed creature in ferns | `f=5840..6059` | `04:03.58–04:12.71` | 220 f (9.2 s) | Exclusive deleted B&W (`NCC=0.368`) | **`f=9084`, `f=9108`, `f=9116`, `f=9120`, `f=9128` (exact same furry antennaed puppet & Mystic Valley ferns in HD colour!)** |
| **Editorial Cross-Dissolve** | `f=6060..6078` | `04:12.75–04:13.50` | 19 f (0.8 s) | Mathematical cross-dissolve into **exact Master `f=7779..7797`** | Measured workprint dissolve alpha curve blended directly into untouched HD Master (`offset = +1719`) |
| **Master Tail** — Waterfall pan-down | `f=6079..6114` | `04:13.54–04:15.00` | 36 f (1.5 s) | **100% Direct Untouched Master (`f=7798..7833`, `mean NCC = 0.8948`)** | **Pixel-identical (`max_diff = 0`) direct HD Master reuse** |

### Verified Source Comparison Note
`original-workprint.mp4` (`1280×720`, `23.976 fps`, active B&W `y=[40..679]`, active colour `y=[90..629]`) is strictly superior to `TDC - BGM Test Workprint.mp4` (`704×352`, `25 fps` PAL speedup). Both originate from the same B&W telecine transfer; `original-workprint.mp4` is used exclusively.

---

## 3. Visually Verified Master Photographic Asset Bank

All 13 assets live in `projects/puppet-theatre/outputs/scene-02-0358-0413/master_assets/` (gitignored) with recorded SHA-256 provenance in `master_assets_manifest.json` (`1920×808` untouched native scope):

- `master_dissolve_anchor_0526.png` (`f=7811`, `05:25.78`) — Exact waterfall/mossy rock/ferns match for dissolve tail.
- `master_valley_jen_close_0531.png` (`f=7940`, `05:31.16`) — Sunlit bare-chested Jen medium close-up by waterfall & ferns.
- `master_valley_pond_jen_0534.png` (`f=8003`, `05:33.79`) — Bare-chested Jen sitting by shimmering pond & mossy rocks.
- `master_valley_pond_wide_0546.png` (`f=8293`, `05:45.89`) & `master_valley_pond_wide_0618.png` (`f=9057`, `06:17.75`) — Wide Mystic Valley pond bank, ferns, rocks, and bare-chested Jen.
- `master_creature_crouched_0619.png` (`f=9084`), `master_creature_low_0620.png` (`f=9108`), `master_creature_look_left_06202.png` (`f=9116`), `master_creature_frontal_06204.png` (`f=9120`), `master_creature_upright_06207.png` (`f=9128`) — **Exact same furry antennaed creature** from crouched back to left-facing and upright poses in the exact Mystic Valley ferns.
- `master_jen_face_3q_right_0642.png` (`f=9644`), `master_jen_face_frontal_0643.png` (`f=9656`), `master_jen_face_3q_left_06433.png` (`f=9670`) — Jen HD head/face portraits.

---

## 4. Completed Zero-AI Baseline Results (`$0.00`, Zero Generative AI, Local CUDA)

Executed via `scripts/run_scene02_zero_ai_master_restore.py` and verified by frozen acceptance tests in `tests/test_scene02_zero_ai_acceptance.py` (`2 passed`):

- **Cost / External Uploads / AI:** `$0.00` cloud spend, `0` external uploads, `0` generative AI calls (local RTX 4070 CUDA RAFT-Large optical flow + Master asset reuse, `452.3 s`).
- **Master Tail Preservation (`REQ-01`):** `master_tail_pixel_identical_max_diff = 0` (`f=6079..6114` locked 1:1 to Master `f=7798..7833` at `offset = +1719`, `mean NCC = 0.8948`).
- **Shot 2 Splice-Tape Cleanup (`REQ-04`):** Clean flanking-frame RAFT interpolation (`f-4` & `f+4`, never computing flow on the corrupted frame itself) removed the sweeping dark physical splice bar across 22 frames (`f=5817..5839`) with zero bright vertical streaks and preserved Jen's live facial performance.
- **Performance & Motion Preservation (`REQ-05`):** `motion_correlation_vs_workprint = 0.9863` across Shots 1–3 (`mean_frame_diff_orig = 7.502`, `mean_frame_diff_restored = 6.942`), preserving Shot 2 rising water motion and Shot 3 rapid creature shake (`f=5926..5975`) and wide chirp/yawn (`f=6030`).
- **Playable Outputs (gitignored under `projects/puppet-theatre/outputs/scene-02-0358-0413/zero_ai_restoration/`):**
  - `scene02_zero_ai_master_restored_17s.mp4` (`1920×808`, `23.976 fps`, untouched original audio)
  - `scene02_comparison_2panel_orig_vs_zero_ai.mp4` (2-panel Original vs Zero-AI Restoration, untouched original audio)
  - `scene02_zero_ai_audit_sheet.png` & `scene02_zero_ai_extra_check.png`

---

## 5. Honest Visual Assessment & Remaining Detail Gaps

Visual inspection of `scene02_zero_ai_audit_sheet.png` and `scene02_zero_ai_extra_check.png` shows that **direct Master asset reuse + workprint recovery already achieves**:
- Authentic 1982 Mystic Valley colour grading across all 3 B&W shots (warm sunlit Gelfling skin separated cleanly from wet dark hair, olive-silver pond water, damp mossy rock, emerald ferns, and russet/cream creature fur).
- Near-complete removal of Shot 2's sweeping film splice bar (`f=5821..5837`).
- Seamless photographic cross-dissolve into pixel-identical HD Master footage at `04:13.5`.

- **4-Way Policy Proof-of-Concept Comparison (`scripts/run_scene02_poc_comparison.py`):**
  - Compares side-by-side across Shots 1, 2 (`f=5808` & worst splice bar `f=5822`), 3 (`f=5994` & wide chirp `f=6030`), and Master Tail (`f=6092`):
    1. **Original Workprint**
    2. **Conventional Restoration** (Step 4 only — splice cleanup + temporal denoising + contrast recovery, zero Master assets)
    3. **Direct Master Asset Reuse & Compositing** (Steps 1–4 — real photographic Master face & exact furry creature alignment, mossy rock & fern high-frequency Master texture compositing, neutral cream fur highlight fix, widened `f=5822` jaw splice cleanup, and pixel-identical HD Master tail)
    4. **Selective Generative Gap Assessment** (Step 6 diagnostic — explicitly identifies the narrow localized sub-regions where optional masked AI could add sharpness vs shots/regions confirmed 100% solved with 0% AI).
  - Outputs saved under `projects/puppet-theatre/outputs/scene-02-0358-0413/poc_4way_comparison/scene02_poc_4way_policy_comparison.png` (plus full-resolution 2×2 plates per frame).

### Genuine Remaining Gaps (Honest Ceiling of Pure Colour/Luminance Recovery)
1. **Effective ~360p B&W telecine softness vs 1080p HD Master:** Pure luminance denoising/sharpening and chromatic asset transfer cannot reconstruct fine high-frequency textures destroyed in the low-res B&W workprint:
   - **Shot 1 (`f=5706..5748`):** Heavy macroblocking and soft fern/bark/distant-Jen detail.
   - **Shot 2 (`f=5749..5839`):** Soft wet hair strands, soft eye highlights, and low micro-detail on water ripples and the mossy rock bank; plus a tiny residual dark edge on Jen's lower-right jaw strictly on `f=5822` (~1 frame).
   - **Shot 3 (`f=5840..6059`):** Soft individual fur strands and blurry fern fronds compared to `master_creature_upright_06207.png`; bright fur highlights (`L > 170`) also carry a mild pinkish tint that should be cooled to neutral cream-ivory.

---

## 6. Recommended Next-Step Paths (Pending Owner Visual Review of Zero-AI Baseline)

No paid cloud GPU or generative AI has been executed. After reviewing `scene02_comparison_2panel_orig_vs_zero_ai.mp4`, choose one of three concrete next steps:

- **Option 1 — Pure Zero-AI Refinement (`$0.00`, Local GPU, Zero Generative AI):**
  - Fix the two small local issues (`f=5822` lower-jaw splice edge margin + cool bright Shot 3 fur highlights from pinkish to neutral cream-ivory).
  - Test direct **Master-Patch Texture Transfer** (CUDA Guided PatchMatch sourcing real photographic micro-texture patches directly from our 13 HD Master frames) to sharpen ferns, mossy rock, pond water, and creature fur using **100% genuine Master photography** with zero generative AI.
- **Option 2 — Surgical Master-Guided Enhancement (Hybrid: Zero-AI Baseline + Sparse Targeted Keyframes + A40 PatchMatch):**
  - Start from the **already colour-authentic, splice-cleaned Zero-AI frames** (never raw B&W!) so geometry, palette, and framing are locked.
  - Use **3–4 sparse, tightly constrained keyframes** (paired with our verified HD Master asset sheets) ONLY to recover missing fine photographic micro-detail (e.g., Shot 2 Jen face/wet hair `f=5808`, Shot 3 fur/eyes/open mouth `f=5994` & `f=6030`, Shot 1 crisp ferns `f=5718`), then propagate strictly from workprint motion via our proven v2 CUDA RAFT + Guided PatchMatch pipeline (est. `~$0.30–$0.45` on a single A40 if cloud propagation is desired, or `$0.00` locally at `960px` working res).
  - Keep the `04:13.5–04:15.0` HD Master tail 100% untouched.
- **Option 3 — Accept Zero-AI Baseline (+ Minor Polish Only):**
  - Apply the 2 quick `$0.00` fixes (`f=5822` jaw edge + Shot 3 neutral cream fur highlights) and preserve this clip as an authentic, modest zero-AI archival restoration with zero generative intervention.
