# Mystic Valley (Scene 02) — Forensic Root-Cause Diagnosis & Funeral/Kiner Comparison

**Status:** Rejected baseline `production_complete_523f/` preserved untouched as immutable diagnostic reference (`REQ-08`).  
**Scope:** Full 523-frame (`f=5592..6114`, `21.81s`) forensic audit (`REQ-02`, `REQ-05`, `REQ-06`, `REQ-07`).

---

## 1. Exact Actors Present & Complete Defect Inventory (`REQ-02`)

There are **two** puppet actors in this sequence — **Jen** and the **furry antennaed animal** (an unnamed 1982 Jim Henson woodland/valley puppet; **NOT** a Mystic/urRu — zero urRu references are permitted).

| Shot & Range | Actors Actually Present | Exact Defect Frames in Rejected Restoration | Forensic Root Cause |
|---|---|---|---|
| **Shot 1** (`f=5592..5748`, `157f`) | Empty pond/stalk (`5592..5724`), then **Jen crossing right-to-left across pond (`f=5725..5744`)** | **`f=5726..5744` — EXACT GREEN-JEN SECTION:** Jen's entire moving figure turned solid green vegetation/moss | Shot 1 was falsely assumed puppet-free; single `f=5718` keyframe (pre-entry) + zero Jen mask caused PatchMatch to paint green ferns over Jen's entire body |
| **Shot 2** (`f=5749..5839`, `91f`) | Empty pond (`5749..5769`), then **Jen emerging (`f=5770..5839`)** | **`f=5771..5774` (incl. `f=5773`):** Jen's emerging dark head turned olive-green moss/algae | Hand-drawn `jen_mask` was `0` pixels before `f=5775`, so PatchMatch copied empty green pond water (`f=5749`) onto Jen's rising head |
| **Shot 2** | **Jen** | **`f=5782..5787` (incl. `f=5785`):** Facial features severely blurred/smeared | Bidirectional fusion blended `f=5776` (back of head/hair) straight over `f=5793` (newly disoccluded face) |
| **Shot 2** | **Jen** | **`f=5801..5805`:** Facial Laplacian sharpness plunged **5×** (`118.2 → 20.8`) between keyframes | Half-res (`960×404`) propagation + misaligned 50/50 bidirectional averaging across moving facial features |
| **Shot 3** (`f=5840..6078`, `239f`) | **Furry antennaed animal** | **`f=5847` (`32.5%` green):** Green fern stripes across animal's back | Oversized coarse oval mask mixed ferns & fur + soft `w_sem` PatchMatch penalty allowed fern pixels as fur donors |
| **Shot 3** | **Furry antennaed animal** | **`f=5932` (`22.5%` green):** Rearing animal outline swallowed by greenish smear | Static bottom-right ellipse missed the upward-rearing body completely |
| **Shot 3** | **Furry antennaed animal** | **`f=5942..5982` (incl. `5957..5982`, up to `62.5%` green, `Lab a* = -8.1`):** Severe smearing & green fern chunks | Giant crude ellipse (`766k` px = 50% of frame) + soft PatchMatch donor cost + 85-frame keyframe gap (`5945..6030`) |
| **Shot 3** | **Furry antennaed animal** | **`f=6067` (`37.5%` green):** Muddy dark-brown/green animal outline during dissolve | 37-frame gap from `f=6030` + darkened dissolve workprint guide matched dark green background shadows |

---

## 2. Pipeline Stage Isolation: Exact First Stage Where Contamination Enters (`REQ-05`)

Comparing intermediate outputs (`guides_1920x808` → `masks_960x404` → `verified_keyframes` → `cache_prewash` → `post_wash`):

1. **Initial Temporal Wash (`guides_1920x808`):** Grayscale B&W only — zero colour contamination; successfully removed horizontal VHS stripes, weave, `f=6009` scratch, and `f=5822` splice bar.
2. **Character Segmentation (`masks_960x404`) — FIRST CONTAMINATION ORIGIN:** Crude hand-drawn soft ellipses missed Jen in Shot 1 (`f=5725..5744`) and early Shot 2 (`f=5770..5774`), missed the rearing animal at `f=5932`, and swallowed huge fern/water margins (`50%` of frame area) inside the animal mask.
3. **PatchMatch Propagation (`cache_prewash`) — PRIMARY AMPLIFICATION ORIGIN:**
   - `pre_wash_green_pct` already matched `post_wash_green_pct` (`f=5847: 32.3% vs 32.5%`; `f=5950: 63.1% vs 62.5%`; `f=5975: 53.7% vs 52.1%`).
   - Using a *soft* `w_sem = 0.44..0.48` semantic channel weight allowed PatchMatch to freely sample green fern/water patches as texture donors for puppet interiors whenever B&W workprint luminance matched.
   - Running at `960×404` (4× fewer pixels than native `1920×808`) and 50/50 averaging misaligned bidirectional warps caused the `5×` facial sharpness collapse (`118 → 20.8`) on `f=5785` and `f=5801..5805`.
4. **Final Temporal Wash (`post_wash`):** Did **NOT** introduce green contamination (deltas within `±1.5%`).

---

## 3. Why Emperor's Funeral Looked Substantially Better (`REQ-07`) & Felix Kiner Architectural Lessons (`REQ-06`)

| Dimension | Emperor's Funeral (Approved Visual Benchmark) | Rejected Mystic Valley (`production_complete_523f`) | Corrective Mystic Valley Architecture (`corrective_v2`) |
|---|---|---|---|
| **Effective puppet resolution** | Native **`1920×808`** CUDA PatchMatch on A40 | Downscaled **`960×404`** (4× fewer pixels on faces) | **Full native `1920×808`** regional ROI crop propagation (Felix Kiner bounding-box zoom -> fits easily in 8 GB RTX 4070 VRAM!) |
| **Source colour separation** | Colour RGB workprint separated robes/skin/flames from dark stone | B&W workprint: green ferns & tan fur have **identical grayscale luminance** | **SAM 2 Video Tracking (`Sam2VideoModel`) + Fine-Edge Matting** isolates Jen & furry animal onto clean moving layers BEFORE restoration |
| **Cross-region donor isolation** | Natural RGB distance prevented background-to-puppet patch sampling | Soft `w_sem` penalty allowed massive green fern/water donor bleed | **Independent Regional Restoration:** (1) Clean background plate restored separately; (2) Puppet restored with **background erased + hard mathematical donor wall (`cost += 1e6` outside puppet mask)** — 0% background donors possible! |
| **Inter-keyframe sharpness** | Tight keyframe cadence + minimal cross-disocclusion averaging | Blind 50/50 averaging across disocclusion (`f=5776` hair + `f=5793` face) | Occlusion- & error-gated winner-take-most fusion (`sharpness-preserving`, never blending back-of-head over revealed face!) + complete disocclusion keyframe coverage |
| **Colour consistency** | Colour workprint anchored hue | Unconstrained PatchMatch drifted puppet Lab `a*` to `-8.1` (green) | Master reference-pack intrinsic Lab colour guardrails + non-destructive edge-aware compositing (Felix Kiner Lab measurement & edge despill) |
