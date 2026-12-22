# Issue #19 (REQ-03) — Specialist Tool Evaluation & Replacement Decisions

## 1. Why the Rejected Hybrid Restoration Pipeline Is Replaced

Our previous Mystic Valley iterations (`production_complete_523f/` and `corrective_v2/`) relied on **hybrid restoration** (custom CUDA/CPU Guided PatchMatch + optical flow warping from static keyframes + manual mask/despill heuristics). That paradigm is **formally retired as the production approach** for Issue #19 because:
1. PatchMatch can only copy/warp pixels from a sparse set of static 2D keyframes — it cannot synthesize genuine 3D puppet articulation, splashing swimming wakes, swaying foliage, or viewpoints absent from keyframes.
2. Mask-boundary tuning and luminance locks inevitably leak workprint degradation or create patchwork seams ("enhanced VHS" rather than coherent 1982 photographic footage).
3. On Shot 1, treating the moving foreground vertical obstruction (`f=5723..5746`) as a puppet actor corrupted the entire Shot 1 pipeline and ignored real swimming Jen (`f=5644..5748`, peaking at clip `00:04 = f=5688`).

---

## 2. Evaluated Specialist Implementations

| Category | Tool / Upstream Repo | Model ID | License | RunPod VRAM | Decision |
|---|---|---|---|---|---|
| **Reference-Conditioned Video Generation (V2V / R2V)** | **Wan2.1-VACE 14B** (`ali-vilab/VACE` via `diffusers.WanVACEPipeline`) | `Wan-AI/Wan2.1-VACE-14B-diffusers` | **Apache-2.0** (code + weights, ungated) | ~41 GB on A40 48 GB (with T5 CPU offload) | **Selected Primary** |
| **Fast Video Generation Comparator** | **Wan2.1-VACE 1.3B** (`ali-vilab/VACE`) | `Wan-AI/Wan2.1-VACE-1.3B-diffusers` | **Apache-2.0** | ~14 GB | **Pilot Comparator** (side-by-side quality vs 14B) |
| **Video Object Removal / Inpainting** | **Wan2.1-VACE Native Masked Inpainting** (`video` + `mask` + Master refs) | `Wan-AI/Wan2.1-VACE-14B-diffusers` | **Apache-2.0** (shared weights) | Shared | **Selected Primary** (for `f=5723..5746` foreground artifact) |
| **Video Object Removal Comparator** | **ProPainter** (`sczhou/ProPainter`) / **DiffuEraser** (`lixiaowen-xw/DiffuEraser`) | ProPainter ICCV 2023 + DiffuEraser | **NTU S-Lab 1.0 (Non-Commercial)** | 8–14 GB | **Evaluated Comparator** (strong flow-guided prior; non-commercial license flagged) |
| **Temporal Video Depth Control** | **Video Depth Anything** (`DepthAnything/Video-Depth-Anything`) / Depth Anything V2 Small | `depth-anything/Depth-Anything-V2-Small-hf` + temporal smoothing / `Video-Depth-Anything-Small` | **Apache-2.0** (Small weights; Large is CC-BY-NC-4.0) | 4–8 GB | **Selected Auxiliary** (zero-texture 3D layout/motion guide into VACE) |
| **Segmentation & Tracking** | **SAM 2.1 Hiera-Large** (`facebookresearch/sam2`) | `facebook/sam2.1-hiera-large` | **Apache-2.0** | 6–10 GB | **Selected Auxiliary** (disjoint artifact vs swimming Jen vs animal masks) |
| **Fine-Edge Video Matting** | **MatAnyone** (`pq-yang/MatAnyone`) | `MatAnyone` / `MatAnyone-E` | **NTU S-Lab 1.0 (Non-Commercial)** | 4–8 GB | **Evaluated Comparator** (optional if selective compositing needed) |
| **Motion / Landmark Tracking QC** | **RAFT-Large** (`torchvision`) & **CoTracker3** (`facebookresearch/co-tracker`) | `raft_large` (BSD-3-Clause); CoTracker3 (CC-BY-NC-4.0) | BSD-3-Clause / CC-BY-NC-4.0 | 2–6 GB | **Selected Auxiliary** (`raft_large` permissive; CoTracker3 flagged non-commercial) |

---

## 3. Selected Source-Guided Scene Reconstruction Architecture (RunPod Pilot)

Instead of blending workprint textures into Master assets, the workprint drives **ONLY layout, depth, motion, occlusion, and timing**:

1. **Stage 1 — Clean Disjoint Masking & Foreground Artifact Removal (Shot 1 `f=5723..5746`):**
   - Track the unwanted blurred vertical foreground artifact (`f=5723..5746`, `vx ≈ -78.8 px/f`) with a strictly disjoint mask that NEVER includes real swimming Jen + wake (`f=5644..5748`) except during the exact 7-frame occlusion crossing (`f=5733..5739`).
   - Run **temporal background/actor infill + Wan2.1-VACE masked video inpainting** over the artifact mask so the occluded rock wall, swaying plant stalk, pond water, and swimming Jen are reconstructed cleanly **before** depth extraction (preventing any artifact depth ghost!).
2. **Stage 2 — Zero-Texture Structural & Motion Guidance:**
   - Extract temporally consistent monocular depth maps (`Depth Anything V2 Small` + temporal EMA/flow-guided smoothing / `Video-Depth-Anything-Small`) from the artifact-free workprint excerpts (and splice-clean Shot 2 `f=5821..5823`).
   - These depth/motion videos encode 100% of the original swaying plant motion, Jen's swimming & wake trajectory, Jen's emergence, and the furry animal's rearing/shaking/vocalization — with **0% degraded VHS texture**.
3. **Stage 3 — Reference-Conditioned Video Reconstruction (`Wan2.1-VACE-14B` + `1.3B` Comparator on RunPod A40):**
   - Feed `WanVACEPipeline` (`Wan-AI/Wan2.1-VACE-14B-diffusers`):
     - `video`: Temporally consistent structural/depth control sequence (for layout, perspective, occlusion, and motion).
     - `reference_images`: Our SHA-256-verified **1982 Master photographic assets** from `scene02-issue19-master-asset-library.json` (Master S07 waterfall/rocks/ferns + S10 water + S07/S11/S13 Jen for Excerpts A & B; exact Master S09 furry antennaed animal & emerald ferns for Excerpt C).
     - `prompt`: Period-authentic 1982 Jim Henson 35mm practical puppet film photography matching the theatrical Master (never CGI, never modern fantasy).
   - Compare **1.3B vs 14B** on the pilot excerpts (`REQ-03` practical visual comparison), then upscale/harmonize to `1920×808` (`24000/1001 fps`) with untouched workprint audio sync and zero modification to the protected HD Master tail (`f=6079..6114`).
