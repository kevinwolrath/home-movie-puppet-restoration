# Next task — Scene 02 (Mystic Valley) Complete 523-Frame Visual Review & Optional Shot 3 Mid-Turn Polish

## Objective

Owner reviews the complete 523-frame (`21.81s`, `f=5592..6114`) Mystic Valley production deliverables (standalone restored MP4, Original vs Restored comparison, Before vs After Final Temporal Wash comparison, and FFV1 lossless master) and decides whether to:
1. Approve Scene 02 as complete and move on to the next scene in the film, or
2. After the rolling Nano Banana quota resets, generate the `4` deferred Shot 3 mid-turn keyframes (`f=5958, 5971, 5992, 6058`) and re-run Shot 3 propagation only (Shots 1 & 2 are cached under `production_complete_523f/cache_prewash/`) to sharpen the rapid creature shake between `f=5945` and `f=6030`.

## Required inputs and scope

- Reusable temporal washes & methodology: `src/puppet_restore/temporal_film_wash.py`, `TECHNIQUE.md`, `AGENTS.md`.
- Production scripts:
  - `scripts/build_scene02_complete_523f_guides_and_masks.py`
  - `scripts/fix_shot2_f5822_seamless_crisp.py`
  - `scripts/prepare_scene02_keyframe_slots.py`
  - `scripts/run_scene02_complete_523f_production.py`
- Deliverables (gitignored under `projects/puppet-theatre/outputs/scene-02-0358-0413/production_complete_523f/`):
  - `scene02_mystic_valley_complete_523f_restored.mp4`
  - `scene02_mystic_valley_complete_523f_orig_vs_restored.mp4`
  - `scene02_mystic_valley_complete_523f_before_vs_after_final_wash.mp4`
  - `scene02_mystic_valley_complete_523f_lossless_master.mkv`
  - `scene02_complete_523f_production_report.json`
  - `scene02_complete_523f_final_qc_contact_sheet.png`

## Acceptance criteria

- All 21 frozen acceptance and temporal wash unit tests pass.
- Exact `523` frames (`24000/1001 fps`), `1920×808` standalone/lossless resolution, untouched original audio, and pixel-identical HD Master tail (`f=6079..6114`, `max_diff == 0`).
- Visual review confirms authentic 1982 photographic quality, natural water/puppet motion, zero splice seam at `f=5822`, zero fern-on-creature bleed, and seamless integration into the untouched theatrical Master tail.

## Completion condition

Owner approves the completed 523-frame Mystic Valley scene or requests targeted Shot 3 mid-turn keyframe polish (`f=5958, 5971, 5992, 6058`) once quota resets.
