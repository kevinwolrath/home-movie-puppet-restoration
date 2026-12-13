"""Identity-constrained masked reconstruction, independent fidelity checks, 3D proxy benchmark & Smoke 07 still runner."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from puppet_restore.character_library import (
    AssetRecord,
    extract_identity_embedding,
    query_authoritative_assets,
    register_synthetic_asset,
)
from puppet_restore.funeral_rebuild import _add_subtle_35mm_grain, _crop_active_cinema_region
from puppet_restore.media import compute_sha256, verify_source_hashes
from puppet_restore.scene_rebuild import (
    ComfyUILocalClient,
    _match_lab_palette,
    _query_gpu_vram_mb,
    _save_labeled_comparison,
)


@dataclass
class RegionAssignment:
    region_id: str
    entity_id: str
    entity_kind: str  # "character" | "prop" | "environment"
    bbox: list[int]  # [x, y, w, h]
    mask_path: Path
    view_hint: str
    confidence: float
    source: str  # "auto_identified" | "manual_override"
    prompt: str
    reference_asset_ids: list[str] = field(default_factory=list)


RegionReconstructorFn = Callable[
    [RegionAssignment, np.ndarray, np.ndarray, list[Path]],
    tuple[np.ndarray, dict[str, Any]],
]


def verify_unchanged_outside_mask(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    union_mask: np.ndarray,
) -> dict[str, Any]:
    """Assert pixel-exact preservation outside permitted masks before final grading (REQ-06)."""
    if before_bgr.shape != after_bgr.shape:
        raise ValueError(f"Shape mismatch: {before_bgr.shape} vs {after_bgr.shape}")
    outside = union_mask == 0
    outside_pixels = int(outside.sum())
    if outside_pixels == 0:
        return {"passed": True, "outside_pixel_count": 0, "changed_outside_pixels": 0, "max_abs_diff_outside": 0}

    diff = np.abs(before_bgr.astype(np.int16) - after_bgr.astype(np.int16))
    max_per_px = diff.max(axis=2)
    out_vals = max_per_px[outside]
    changed = int((out_vals > 0).sum())
    max_diff = int(out_vals.max()) if out_vals.size > 0 else 0
    return {
        "passed": max_diff == 0 and changed == 0,
        "outside_pixel_count": outside_pixels,
        "changed_outside_pixels": changed,
        "max_abs_diff_outside": max_diff,
    }


def _build_flux2_img2img_region_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    base_patch_name: str,
    reference_image_names: list[str],
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    denoise: float,
    cfg: float,
    seed: int,
    filename_prefix: str,
) -> dict[str, Any]:
    """Build FLUX.2 Klein 4B img2img workflow anchored to VAEEncode(base_patch) + canonical ReferenceLatent."""
    w = max(64, round(width / 32) * 32)
    h = max(64, round(height / 32) * 32)
    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": positive_prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": negative_prompt}},
        "60": {"class_type": "LoadImage", "inputs": {"image": base_patch_name}},
        "61": {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["60", 0],
                "upscale_method": "lanczos",
                "width": w,
                "height": h,
                "crop": "disabled",
            },
        },
        "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["61", 0], "vae": ["3", 0]}},
        "7": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["1", 0],
                "scheduler": "simple",
                "steps": int(steps),
                "denoise": float(denoise),
            },
        },
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    pos_ref: list[Any] = ["4", 0]
    neg_ref: list[Any] = ["5", 0]
    nid = 20
    for img_name in reference_image_names:
        load_id = str(nid)
        scale_id = str(nid + 1)
        enc_id = str(nid + 2)
        pos_rl_id = str(nid + 3)
        neg_rl_id = str(nid + 4)
        nid += 5
        wf[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
        wf[scale_id] = {
            "class_type": "ImageScaleToTotalPixels",
            "inputs": {
                "image": [load_id, 0],
                "upscale_method": "lanczos",
                "megapixels": 0.75,
                "resolution_steps": 16,
            },
        }
        wf[enc_id] = {"class_type": "VAEEncode", "inputs": {"pixels": [scale_id, 0], "vae": ["3", 0]}}
        wf[pos_rl_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_ref, "latent": [enc_id, 0]}}
        wf[neg_rl_id] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_ref, "latent": [enc_id, 0]}}
        pos_ref = [pos_rl_id, 0]
        neg_ref = [neg_rl_id, 0]

    wf["100"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": ["1", 0], "positive": pos_ref, "negative": neg_ref, "cfg": float(cfg)},
    }
    wf["101"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["9", 0],
            "guider": ["100", 0],
            "sampler": ["8", 0],
            "sigmas": ["7", 0],
            "latent_image": ["6", 0],
        },
    }
    wf["102"] = {"class_type": "VAEDecode", "inputs": {"samples": ["101", 0], "vae": ["3", 0]}}
    wf["103"] = {"class_type": "SaveImage", "inputs": {"images": ["102", 0], "filename_prefix": filename_prefix}}
    return wf


def _live_flux2_masked_region_pass(
    *,
    region: RegionAssignment,
    src_bgr: np.ndarray,
    mask_u8: np.ndarray,
    ref_paths: list[Path],
    output_dir: Path,
    comfyui_dir: Path,
    comfyui_url: str,
    seed: int,
    steps: int = 24,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run local FLUX.2-klein-4B img2img (VAEEncode + partial denoise) strictly inside mask_u8."""
    import requests

    t0 = time.perf_counter()
    h, w = src_bgr.shape[:2]
    x, y, bw, bh = [int(v) for v in region.bbox]
    pad_x = max(56, round(bw * 0.25))
    pad_y = max(44, round(bh * 0.25))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)

    patch_bgr = src_bgr[y1:y2, x1:x2].copy()
    ph, pw = patch_bgr.shape[:2]
    aspect = pw / max(float(ph), 1.0)
    if aspect >= 1.5:
        gen_w, gen_h = 1024, max(448, min(704, round(1024 / aspect / 32) * 32))
    elif aspect <= 0.75:
        gen_h, gen_w = 960, max(448, min(704, round(960 * aspect / 32) * 32))
    else:
        gen_w, gen_h = 960, max(448, min(960, round(960 / aspect / 32) * 32))

    reg_dir = output_dir / "regions" / region.region_id
    reg_dir.mkdir(parents=True, exist_ok=True)

    # Mild denoise + gentle Lab alignment toward observed canonical reference so img2img starts clean
    clean_patch = cv2.fastNlMeansDenoisingColored(patch_bgr, None, 4, 4, 7, 15)
    ref0 = cv2.imread(str(ref_paths[0]))
    if ref0 is not None and "flame" not in region.region_id.lower() and "brazier" not in region.region_id.lower():
        clean_patch = _match_lab_palette(clean_patch, ref0, strength=0.22)
    patch_anchor_png = reg_dir / "source_patch_anchor.png"
    cv2.imwrite(str(patch_anchor_png), clean_patch)

    # Choose conservative entity-appropriate denoise so exact geometry/silhouettes NEVER collapse
    if region.entity_kind == "character":
        denoise = 0.56
        neg = (
            "stone statue, grey rock skin, plastic rubber, smooth cgi, cartoon, modern 3d render, "
            "human face, invented armour, extra characters, blurry, text, watermark"
        )
        flux_prompt = (
            f"Restore and sharpen the physical 1982 practical sculpted foam-latex puppet in this crop at 35mm Blu-ray quality, "
            f"strictly matching the weathered skin, beak, eye, and organic costume materials of the canonical reference images. "
            f"{region.prompt}. Keep the exact silhouette, head angle, and dark shadowed background unchanged."
        )
    elif "flame" in region.region_id.lower() or "brazier" in region.region_id.lower():
        denoise = 0.30
        neg = (
            "face, person, man, human, portrait, eyes, nose, mouth, creature, puppet, animal, "
            "statue, stone, solid rock, text, watermark"
        )
        flux_prompt = (
            f"Sharpen ONLY the real flickering orange-yellow fire flame in the dark stone brazier to 1982 35mm film clarity. "
            f"{region.prompt}. Strictly pure translucent firelight and dark smoke with zero faces, people, or objects."
        )
    elif "pole" in region.region_id.lower():
        denoise = 0.34
        neg = (
            "face, person, human, hand, goblin, creature, puppet, extra objects, modern metal, text, watermark"
        )
        flux_prompt = (
            f"Sharpen ONLY the dark carved wooden carrying pole and hanging antique gold fabric tassels against the dark shadow "
            f"to 1982 35mm film quality. {region.prompt}. Zero faces, hands, or extra figures."
        )
    else:
        denoise = 0.46
        neg = (
            "bed headboard, brass furniture, creature face, human face, puppet head, solid stone block, "
            "modern cgi, smooth plastic, extra characters, text, watermark"
        )
        flux_prompt = (
            f"Restore and sharpen ONLY the ornate 1982 studio funeral bier woodwork, tarnished antique bronze scrollwork, "
            f"and open filigree side railing to 35mm Blu-ray quality while keeping EVERY contour, curve, and open dark cutout "
            f"in the exact position shown. {region.prompt}."
        )

    input_dir = comfyui_dir / "input"
    comfy_out_dir = comfyui_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)

    staged_base = f"s07_{region.region_id}_base.png"
    cv2.imwrite(str(input_dir / staged_base), clean_patch)

    staged_refs: list[str] = []
    consumed_inputs: list[dict[str, str]] = [
        {"path": str(patch_anchor_png.resolve()), "sha256": compute_sha256(patch_anchor_png)}
    ]
    for r_idx, rp in enumerate(ref_paths[:3]):
        im_r = cv2.imread(str(rp))
        if im_r is None:
            continue
        rname = f"s07_{region.region_id}_ref{r_idx}.png"
        cv2.imwrite(str(input_dir / rname), im_r)
        staged_refs.append(rname)
        consumed_inputs.append({"path": str(rp.resolve()), "sha256": compute_sha256(rp)})

    wf = _build_flux2_img2img_region_workflow(
        unet_name="flux-2-klein-base-4b-fp8.safetensors",
        clip_name="qwen_3_4b_fp8_mixed.safetensors",
        vae_name="full_encoder_small_decoder.safetensors",
        base_patch_name=staged_base,
        reference_image_names=staged_refs,
        positive_prompt=flux_prompt,
        negative_prompt=neg,
        width=gen_w,
        height=gen_h,
        steps=steps,
        denoise=denoise,
        cfg=4.0,
        seed=seed,
        filename_prefix=f"s07_{region.region_id}_{seed}",
    )
    wf_path = reg_dir / "flux2_region_workflow.json"
    wf_path.write_text(json.dumps(wf, indent=2), encoding="utf-8")

    flux_out_png = reg_dir / "flux2_region_raw.png"
    peak_vram = 0.0
    client = ComfyUILocalClient(comfyui_dir=comfyui_dir, base_url=comfyui_url, lowvram=True)
    try:
        client.ensure_running(output_dir / "comfyui_smoke07.log")
        resp = requests.post(f"{client.base_url}/prompt", json={"prompt": wf}, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"ComfyUI rejected FLUX.2 img2img region ({resp.status_code}): {resp.text}")
        prompt_id = resp.json()["prompt_id"]
        peak_vram = _query_gpu_vram_mb()
        deadline = time.perf_counter() + 900.0
        entry: dict[str, Any] | None = None
        while time.perf_counter() < deadline:
            peak_vram = max(peak_vram, _query_gpu_vram_mb())
            hr = requests.get(f"{client.base_url}/history/{prompt_id}", timeout=15)
            if hr.status_code == 200:
                hj = hr.json()
                if prompt_id in hj:
                    entry = hj[prompt_id]
                    st = entry.get("status", {})
                    if st.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI FLUX.2 img2img error ({region.region_id}): {st}")
                    if st.get("completed", False) or entry.get("outputs"):
                        break
            time.sleep(2.0)
        if entry is None:
            raise TimeoutError(f"ComfyUI FLUX.2 img2img timed out on {region.region_id}")
        imgs = entry.get("outputs", {}).get("103", {}).get("images", [])
        if not imgs:
            raise RuntimeError(f"No output image from ComfyUI for {region.region_id}: {entry.get('outputs')}")
        it = imgs[0]
        src_gen = (comfy_out_dir / it.get("subfolder", "") / it["filename"]) if it.get("subfolder") else (comfy_out_dir / it["filename"])
        gen_patch = cv2.imread(str(src_gen))
        if gen_patch is None:
            raise RuntimeError(f"Failed reading ComfyUI output {src_gen}")
        cv2.imwrite(str(flux_out_png), gen_patch)
        client.free_vram()
    finally:
        client.close()

    gen_patch = cv2.resize(gen_patch, (pw, ph), interpolation=cv2.INTER_LANCZOS4)

    # Soft feather strictly INSIDE mask_u8 (outside mask_u8 alpha is EXACTLY 0.0 -> 0 pixel diff!)
    mask_patch = mask_u8[y1:y2, x1:x2]
    dist = cv2.distanceTransform((mask_patch > 0).astype(np.uint8), cv2.DIST_L2, 5)
    feather = np.clip(dist / 16.0, 0.0, 1.0).astype(np.float32)
    feather[mask_patch == 0] = 0.0
    alpha3 = feather[:, :, None]

    blended_patch = np.clip(
        gen_patch.astype(np.float32) * alpha3 + patch_bgr.astype(np.float32) * (1.0 - alpha3),
        0.0,
        255.0,
    ).astype(np.uint8)

    out_full = src_bgr.copy()
    out_full[y1:y2, x1:x2] = blended_patch
    out_full[mask_u8 == 0] = src_bgr[mask_u8 == 0]
    exec_meta = {
        "backend": "comfyui_flux2_klein_4b_img2img_masked",
        "denoise": denoise,
        "steps": steps,
        "peak_vram_mb": round(peak_vram, 2),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "workflow_path": str(wf_path.resolve()),
        "consumed_inputs": consumed_inputs,
    }
    return out_full, exec_meta


def reconstruct_frame_identity_constrained(
    *,
    source_bgr: np.ndarray,
    region_assignments: list[RegionAssignment],
    all_assets: list[AssetRecord],
    output_dir: Path,
    comfyui_dir: Path | None = None,
    comfyui_url: str = "http://127.0.0.1:8188",
    base_seed: int = 20260701,
    flux_steps: int = 28,
    region_reconstructor: RegionReconstructorFn | None = None,
) -> dict[str, Any]:
    """Reconstruct only masked character/prop regions using authoritative canonical assets (REQ-06)."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = source_bgr.shape[:2]

    by_id = {a.asset_id: a for a in all_assets}
    auth_ids = {a.asset_id for a in query_authoritative_assets(all_assets)}
    auth_hash_to_id = {a.derived_crop_sha256: a.asset_id for a in query_authoritative_assets(all_assets)}

    union_mask = np.zeros((h, w), dtype=np.uint8)
    working = source_bgr.copy()
    consumed_asset_ids: set[str] = set()
    untraced_inputs: list[str] = []
    region_reports: list[dict[str, Any]] = []
    peak_vram = 0.0

    for idx, region in enumerate(region_assignments):
        if not region.reference_asset_ids:
            raise ValueError(f"Region {region.region_id} ({region.entity_id}) has no canonical reference_asset_ids")

        ref_paths: list[Path] = []
        for aid in region.reference_asset_ids:
            if aid not in by_id:
                raise ValueError(f"Unknown reference asset_id '{aid}' for region {region.region_id}")
            if aid not in auth_ids:
                raise ValueError(
                    f"Refusing unapproved synthetic/non-authoritative asset '{aid}' for region {region.region_id}"
                )
            ref_paths.append(Path(by_id[aid].derived_crop_path))

        mask_im = cv2.imread(str(region.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_im is None:
            raise FileNotFoundError(f"Region mask unreadable: {region.mask_path}")
        if mask_im.shape[:2] != (h, w):
            mask_im = cv2.resize(mask_im, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = np.where(mask_im > 127, 255, 0).astype(np.uint8)
        union_mask = np.maximum(union_mask, mask_bin)

        if region_reconstructor is not None:
            updated, meta = region_reconstructor(region, working, mask_bin, ref_paths)
        else:
            if comfyui_dir is None:
                raise ValueError("comfyui_dir required for live identity-constrained reconstruction")
            updated, meta = _live_flux2_masked_region_pass(
                region=region,
                src_bgr=working,
                mask_u8=mask_bin,
                ref_paths=ref_paths,
                output_dir=output_dir,
                comfyui_dir=comfyui_dir,
                comfyui_url=comfyui_url,
                seed=base_seed + idx * 71,
                steps=flux_steps,
            )

        # Enforce strict mask isolation per pass
        working[mask_bin > 0] = updated[mask_bin > 0]
        peak_vram = max(peak_vram, float(meta.get("peak_vram_mb", 0.0)))

        for item in meta.get("consumed_inputs", []):
            sha = item.get("sha256", "")
            p_name = Path(item.get("path", "")).name
            if sha in auth_hash_to_id:
                consumed_asset_ids.add(auth_hash_to_id[sha])
            elif not p_name.startswith("source_patch_anchor"):
                untraced_inputs.append(item.get("path", ""))

        region_reports.append(
            {
                "region_id": region.region_id,
                "entity_id": region.entity_id,
                "entity_kind": region.entity_kind,
                "bbox": region.bbox,
                "mask_path": str(region.mask_path.resolve()),
                "mask_sha256": compute_sha256(region.mask_path),
                "reference_asset_ids": region.reference_asset_ids,
                "source": region.source,
                "confidence": region.confidence,
                "execution": meta,
            }
        )

    outside_check = verify_unchanged_outside_mask(source_bgr, working, union_mask)
    pre_grade_path = output_dir / "pre_grade_candidate.png"
    cv2.imwrite(str(pre_grade_path), working)

    # Final subtle 35mm film grain harmonization inside active region (kept strictly separate from pre_grade_candidate!)
    final_img = working.copy()
    if region_reconstructor is None:
        grained = _add_subtle_35mm_grain(working, sigma=1.8, seed=base_seed)
        final_img[union_mask > 0] = grained[union_mask > 0]
    final_path = output_dir / "new_candidate_frame.png"
    cv2.imwrite(str(final_path), final_img)

    union_mask_path = output_dir / "permitted_union_mask.png"
    cv2.imwrite(str(union_mask_path), union_mask)

    return {
        "pre_grade_candidate_path": str(pre_grade_path.resolve()),
        "final_candidate_path": str(final_path.resolve()),
        "union_mask_path": str(union_mask_path.resolve()),
        "outside_mask_preservation": outside_check,
        "reference_traceability": {
            "consumed_asset_ids": sorted(consumed_asset_ids),
            "untraced_inputs": untraced_inputs,
            "all_traced_to_authoritative_registry": len(untraced_inputs) == 0 and len(consumed_asset_ids) > 0,
        },
        "regions": region_reports,
        "telemetry": {
            "local_only": True,
            "external_uploads": False,
            "peak_vram_mb": round(peak_vram, 2),
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        },
    }


# ---------------------------------------------------------------------------
# REQ-07: Independent Fidelity Verification
# ---------------------------------------------------------------------------


def _mean_lab_chroma(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(a * a + b * b)
    if mask is not None and int((mask > 0).sum()) > 16:
        return float(chroma[mask > 0].mean())
    return float(chroma.mean())


def _structural_edge_similarity(src_crop: np.ndarray, cand_crop: np.ndarray, mask_crop: np.ndarray) -> float:
    g1 = cv2.cvtColor(src_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(cand_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e1 = np.sqrt(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3) ** 2)
    e2 = np.sqrt(cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3) ** 2)
    # Slight Gaussian tolerance (~2px) so sharpening improves edges without penalizing sub-pixel shifts
    e1 = cv2.GaussianBlur(e1, (5, 5), 1.2)
    e2 = cv2.GaussianBlur(e2, (5, 5), 1.2)
    valid = mask_crop > 0
    if int(valid.sum()) < 16:
        return 1.0
    v1 = e1[valid]
    v2 = e2[valid]
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
    return float(np.dot(v1, v2) / denom)


def verify_reconstruction_fidelity(
    source_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    region_assignments: list[RegionAssignment],
    registry_assets: list[AssetRecord],
    union_mask: np.ndarray,
) -> dict[str, Any]:
    """Independent screening checks for identity, occupancy, prop geometry, and stone-like substitution (REQ-07)."""
    h, w = source_bgr.shape[:2]
    auth_assets = query_authoritative_assets(registry_assets)

    # Precompute embeddings and canonical chroma per entity from authoritative observed assets
    entity_embs: dict[str, list[np.ndarray]] = {}
    entity_chroma: dict[str, list[float]] = {}
    entity_kind_map: dict[str, str] = {}
    for a in auth_assets:
        im = cv2.imread(a.derived_crop_path)
        if im is None:
            continue
        m_im = cv2.imread(a.mask_path, cv2.IMREAD_GRAYSCALE) if Path(a.mask_path).exists() else None
        entity_embs.setdefault(a.entity_id, []).append(extract_identity_embedding(im, mask=m_im))
        entity_chroma.setdefault(a.entity_id, []).append(_mean_lab_chroma(im, mask=m_im))
        entity_kind_map[a.entity_id] = a.entity_kind

    flags: set[str] = set()
    region_checks: list[dict[str, Any]] = []

    for region in region_assignments:
        mask_im = cv2.imread(str(region.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_im is None:
            continue
        if mask_im.shape[:2] != (h, w):
            mask_im = cv2.resize(mask_im, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bin = np.where(mask_im > 127, 255, 0).astype(np.uint8)

        x, y, bw, bh = [int(v) for v in region.bbox]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        src_crop = source_bgr[y1:y2, x1:x2]
        cand_crop = candidate_bgr[y1:y2, x1:x2]
        m_crop = mask_bin[y1:y2, x1:x2]

        r_flags: list[str] = []

        # 1. Occupancy / missing character check
        src_gray = cv2.cvtColor(src_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cand_gray = cv2.cvtColor(cand_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        valid = m_crop > 0
        src_std = float(src_gray[valid].std()) if int(valid.sum()) > 16 else 0.0
        cand_std = float(cand_gray[valid].std()) if int(valid.sum()) > 16 else 0.0
        if src_std > 8.0 and cand_std < 0.42 * src_std:
            r_flags.append("missing_character_suspected")

        # 2. Structural geometry check (prop/bier/costume contour alignment)
        geom_sim = _structural_edge_similarity(src_crop, cand_crop, m_crop)
        if geom_sim < 0.48:
            r_flags.append("altered_geometry_suspected")

        # 3. Stone-like desaturated material substitution check
        cand_chroma = _mean_lab_chroma(cand_crop, mask=m_crop)
        src_chroma = _mean_lab_chroma(src_crop, mask=m_crop)
        ref_chromas = entity_chroma.get(region.entity_id, [])
        ref_chroma = float(np.mean(ref_chromas)) if ref_chromas else src_chroma
        if ref_chroma > 12.0 and cand_chroma < 0.45 * ref_chroma and cand_chroma < 9.5:
            r_flags.append("stone_like_material_substitution")

        # 4. Wrong character substitution check (compare against assigned entity vs other characters)
        cand_emb = extract_identity_embedding(cand_crop, mask=m_crop)
        assigned_sims = [float(np.dot(cand_emb, e)) for e in entity_embs.get(region.entity_id, [])]
        sim_assigned = max(assigned_sims) if assigned_sims else 0.0

        best_other_id: str | None = None
        best_other_sim = 0.0
        if region.entity_kind == "character":
            for other_id, embs in entity_embs.items():
                if other_id == region.entity_id or entity_kind_map.get(other_id) != "character":
                    continue
                s = max(float(np.dot(cand_emb, e)) for e in embs)
                if s > best_other_sim:
                    best_other_sim = s
                    best_other_id = other_id
            if (best_other_id is not None and best_other_sim > sim_assigned + 0.04) or (
                assigned_sims and sim_assigned < 0.42
            ):
                r_flags.append("wrong_character_suspected")

        flags.update(r_flags)
        region_checks.append(
            {
                "region_id": region.region_id,
                "entity_id": region.entity_id,
                "assigned_identity_similarity": round(sim_assigned, 4),
                "best_other_character_id": best_other_id,
                "best_other_character_similarity": round(best_other_sim, 4),
                "geometry_edge_similarity": round(geom_sim, 4),
                "candidate_lab_chroma": round(cand_chroma, 2),
                "reference_lab_chroma": round(ref_chroma, 2),
                "source_luma_std": round(src_std, 2),
                "candidate_luma_std": round(cand_std, 2),
                "flags": r_flags,
            }
        )

    # 5. Extra hallucinated character check outside permitted union mask!
    outside = union_mask == 0
    outside_diff = np.abs(source_bgr.astype(np.int16) - candidate_bgr.astype(np.int16)).max(axis=2)
    changed_outside_ratio = float(((outside_diff > 28) & outside).sum()) / float(max(int(outside.sum()), 1))
    if changed_outside_ratio > 0.015:
        flags.add("extra_character_suspected")

    sorted_flags = sorted(flags)
    return {
        "automated_scores_are_screening_only": True,
        "passed_screening": len(sorted_flags) == 0,
        "requires_human_review": True,
        "flags": sorted_flags,
        "outside_high_diff_ratio": round(changed_outside_ratio, 5),
        "region_checks": region_checks,
    }


# ---------------------------------------------------------------------------
# Implementation Step 2: Single-Character 3D Textured Proxy Benchmark
# ---------------------------------------------------------------------------


def build_depth_textured_proxy_benchmark(
    *,
    observed_asset: AssetRecord,
    depth_model_dir: Path,
    asset_library_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Benchmark a single-character 3D textured proxy using Depth-Anything-V2, strictly labelled synthetic/unapproved."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    im_bgr = cv2.imread(observed_asset.derived_crop_path)
    if im_bgr is None:
        raise FileNotFoundError(f"Missing observed asset crop: {observed_asset.derived_crop_path}")
    mask_im = cv2.imread(observed_asset.mask_path, cv2.IMREAD_GRAYSCALE)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(str(depth_model_dir), local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(str(depth_model_dir), local_files_only=True).to(device)
    model.eval()

    pil_im = Image.fromarray(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_im, return_tensors="pt").to(device)
    with torch.no_grad():
        depth_raw = model(**inputs).predicted_depth
    depth_np = depth_raw.squeeze().detach().cpu().numpy().astype(np.float32)
    del model, processor, inputs, depth_raw
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    h, w = im_bgr.shape[:2]
    depth = cv2.resize(depth_np, (w, h), interpolation=cv2.INTER_CUBIC)
    d_min, d_max = float(depth.min()), float(depth.max())
    depth_norm = (depth - d_min) / max(d_max - d_min, 1e-6)

    # Export a downsampled Wavefront OBJ textured proxy mesh strictly under derived/inferred_3d_proxy/
    grid_w, grid_h = 96, max(48, round(96 * h / max(w, 1)))
    d_small = cv2.resize(depth_norm, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
    m_small = (
        cv2.resize(mask_im, (grid_w, grid_h), interpolation=cv2.INTER_NEAREST)
        if mask_im is not None
        else np.full((grid_h, grid_w), 255, dtype=np.uint8)
    )

    obj_path = out_dir / f"{observed_asset.entity_id}_depth_proxy.obj"
    lines = [f"# Inferred 3D proxy benchmark for {observed_asset.entity_id} (NOT observed factual geometry)"]
    for gy in range(grid_h):
        for gx in range(grid_w):
            vx = (gx / max(grid_w - 1, 1) - 0.5) * 2.0
            vy = -(gy / max(grid_h - 1, 1) - 0.5) * 2.0 * (h / max(w, 1))
            vz = float(d_small[gy, gx]) * 0.65
            lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")
            lines.append(f"vt {gx / max(grid_w - 1, 1):.4f} {1.0 - gy / max(grid_h - 1, 1):.4f}")
    face_count = 0
    for gy in range(grid_h - 1):
        for gx in range(grid_w - 1):
            if int(m_small[gy, gx]) == 0:
                continue
            i0 = gy * grid_w + gx + 1
            i1 = i0 + 1
            i2 = (gy + 1) * grid_w + gx + 1
            i3 = i2 + 1
            lines.append(f"f {i0}/{i0} {i2}/{i2} {i1}/{i1}")
            lines.append(f"f {i1}/{i1} {i2}/{i2} {i3}/{i3}")
            face_count += 2
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Render a subtle 12-degree parallax novel-angle preview via depth-guided horizontal disparity warp
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    shift_px = (depth_norm - 0.5) * (w * 0.08)
    warped = cv2.remap(im_bgr, map_x + shift_px, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    preview_png = out_dir / f"{observed_asset.entity_id}_proxy_novel_view_preview.png"
    cv2.imwrite(str(preview_png), warped)

    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    depth_png = out_dir / f"{observed_asset.entity_id}_proxy_depth.png"
    cv2.imwrite(str(depth_png), depth_vis)

    synth_rec = register_synthetic_asset(
        entity_id=observed_asset.entity_id,
        entity_kind=observed_asset.entity_kind,
        view="three_quarter_proxy_benchmark",
        source_image_path=preview_png,
        output_root=asset_library_root,
        generator_note="Depth-Anything-V2 2.5D parallax proxy benchmark (unapproved inferred geometry)",
        master_source_sha256=observed_asset.master_source_sha256,
        approved=False,
    )

    return {
        "benchmark_entity_id": observed_asset.entity_id,
        "source_observed_asset_id": observed_asset.asset_id,
        "provenance_kind": "inferred_synthetic",
        "approved_for_authoritative_use": False,
        "mesh_obj_path": str(obj_path.resolve()),
        "mesh_vertices": grid_w * grid_h,
        "mesh_faces": face_count,
        "novel_view_preview_path": str(preview_png.resolve()),
        "depth_map_path": str(depth_png.resolve()),
        "registered_synthetic_asset": asdict(synth_rec),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "assessment": (
            "Single-view Depth-Anything-V2 2.5D proxy yields usable small-angle (~10-15 deg) parallax relief "
            "but suffers disocclusion stretching on side/rear turns and cannot replace observed master frames. "
            "Multi-view observed master turnaround sheets + masked FLUX.2 conditioning are preferred as primary "
            "authoritative references; 3D proxies and LoRAs remain optional supplementary tools."
        ),
    }


# ---------------------------------------------------------------------------
# REQ-08 & REQ-09: Smoke 07 Still Benchmark & Video Approval Gate
# ---------------------------------------------------------------------------


def assert_smoke07_video_gate_approved(gate_path: Path) -> None:
    """Hard gate refusing video generation until Smoke 07 single-frame reconstruction is explicitly approved (REQ-08)."""
    if not gate_path.exists():
        raise PermissionError(f"Smoke 07 video approval gate missing: {gate_path}")
    data = json.loads(gate_path.read_text(encoding="utf-8"))
    if not data.get("approved_for_video_generation", False):
        raise PermissionError(
            "Smoke 07 video generation blocked pending explicit human visual approval of the 00:12:08 still benchmark."
        )


def _render_identity_overlay(
    source_bgr: np.ndarray,
    assignments: list[RegionAssignment],
    out_png: Path,
) -> Path:
    vis = source_bgr.copy()
    palette = [(80, 235, 130), (80, 195, 255), (255, 175, 90), (225, 120, 255), (120, 255, 240)]
    h, w = vis.shape[:2]
    for idx, reg in enumerate(assignments):
        col = palette[idx % len(palette)]
        m = cv2.imread(str(reg.mask_path), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            if m.shape[:2] != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            tint = np.zeros_like(vis)
            tint[m > 127] = col
            vis = cv2.addWeighted(vis, 1.0, tint, 0.24, 0.0)
            contours, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, col, 2)
        x, y, bw, bh = [int(v) for v in reg.bbox]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), col, 2)
        lbl = f"{reg.entity_id} [{reg.source} {reg.confidence:.2f}]"
        ly = max(24, y - 6)
        cv2.rectangle(vis, (x, ly - 18), (min(w - 2, x + len(lbl) * 9 + 12), ly + 4), (0, 0, 0), -1)
        cv2.putText(vis, lbl, (x + 5, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), vis)
    return out_png


def _render_canonical_refs_panel(
    assignments: list[RegionAssignment],
    all_assets: list[AssetRecord],
    out_png: Path,
) -> Path:
    by_id = {a.asset_id: a for a in all_assets}
    tile_w, tile_h = 360, 260
    tiles: list[np.ndarray] = []
    seen: set[str] = set()
    for reg in assignments:
        for aid in reg.reference_asset_ids:
            if aid in seen or aid not in by_id:
                continue
            seen.add(aid)
            asset = by_id[aid]
            im = cv2.imread(asset.derived_crop_path)
            tile = np.full((tile_h, tile_w, 3), (20, 22, 26), dtype=np.uint8)
            if im is not None:
                ih, iw = im.shape[:2]
                avail_h = tile_h - 46
                sc = min((tile_w - 14) / max(iw, 1), avail_h / max(ih, 1))
                nw, nh = max(1, round(iw * sc)), max(1, round(ih * sc))
                rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LANCZOS4)
                ox, oy = (tile_w - nw) // 2, 40 + (avail_h - nh) // 2
                tile[oy : oy + nh, ox : ox + nw] = rs
            cv2.rectangle(tile, (0, 0), (tile_w, 36), (32, 72, 46), -1)
            hdr = f"{asset.entity_id} | {asset.view} (t={asset.timestamp_seconds}s)"
            cv2.putText(tile, hdr[:42], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 240), 1, cv2.LINE_AA)
            tiles.append(tile)
    if not tiles:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    cols = min(4, len(tiles))
    while len(tiles) % cols != 0:
        tiles.append(np.full((tile_h, tile_w, 3), (16, 16, 20), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    return out_png


def run_smoke07_still_benchmark(
    *,
    directors_cut_path: Path,
    failed_smoke06_path: Path,
    master_comparison_frame_path: Path,
    target_frame_index: int,
    target_dc_timestamp_seconds: float,
    region_assignments: list[RegionAssignment],
    all_assets: list[AssetRecord],
    output_dir: Path,
    comfyui_dir: Path | None = None,
    comfyui_url: str = "http://127.0.0.1:8188",
    baseline_outputs_to_verify: dict[str, dict[str, Any]] | None = None,
    region_reconstructor: RegionReconstructorFn | None = None,
    crop_dc_active: bool = False,
) -> dict[str, Any]:
    """Execute the Smoke 07 single-frame funeral benchmark, comparisons, fidelity check, and approval gate (REQ-08..09)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmp_dir = output_dir / "comparisons"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    # Extract target frame from Director's Cut clip and exact matching frame from failed Smoke 06 clip
    cap_dc = cv2.VideoCapture(str(directors_cut_path))
    cap_dc.set(cv2.CAP_PROP_POS_FRAMES, target_frame_index)
    ok_dc, orig_bgr = cap_dc.read()
    cap_dc.release()
    if not ok_dc or orig_bgr is None:
        raise RuntimeError(f"Failed reading frame {target_frame_index} from {directors_cut_path}")

    cap_s06 = cv2.VideoCapture(str(failed_smoke06_path))
    cap_s06.set(cv2.CAP_PROP_POS_FRAMES, target_frame_index)
    ok_s06, failed_bgr = cap_s06.read()
    cap_s06.release()
    if not ok_s06 or failed_bgr is None:
        raise RuntimeError(f"Failed reading frame {target_frame_index} from {failed_smoke06_path}")

    if crop_dc_active:
        orig_bgr = _crop_active_cinema_region(orig_bgr)
        orig_bgr = cv2.resize(orig_bgr, (failed_bgr.shape[1], failed_bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    elif orig_bgr.shape[:2] != failed_bgr.shape[:2]:
        failed_bgr = cv2.resize(failed_bgr, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    orig_png = output_dir / "original_frame.png"
    failed_png = output_dir / "failed_smoke06_frame.png"
    cv2.imwrite(str(orig_png), orig_bgr)
    cv2.imwrite(str(failed_png), failed_bgr)

    # Run identity-constrained masked reconstruction (REQ-06)
    recon = reconstruct_frame_identity_constrained(
        source_bgr=orig_bgr,
        region_assignments=region_assignments,
        all_assets=all_assets,
        output_dir=output_dir,
        comfyui_dir=comfyui_dir,
        comfyui_url=comfyui_url,
        region_reconstructor=region_reconstructor,
    )

    cand_bgr = cv2.imread(recon["final_candidate_path"])
    pre_grade_bgr = cv2.imread(recon["pre_grade_candidate_path"])
    union_mask = cv2.imread(recon["union_mask_path"], cv2.IMREAD_GRAYSCALE)
    assert cand_bgr is not None and pre_grade_bgr is not None and union_mask is not None

    # Run independent fidelity checks on BOTH the failed Smoke 06 frame and new Smoke 07 candidate (REQ-07)
    fidelity_new = verify_reconstruction_fidelity(orig_bgr, pre_grade_bgr, region_assignments, all_assets, union_mask)
    fidelity_failed_s06 = verify_reconstruction_fidelity(orig_bgr, failed_bgr, region_assignments, all_assets, union_mask)

    # Render required visual review panels (REQ-08)
    overlay_png = _render_identity_overlay(orig_bgr, region_assignments, output_dir / "identity_labeled_overlay.png")
    refs_panel_png = _render_canonical_refs_panel(region_assignments, all_assets, output_dir / "canonical_references_panel.png")

    # 3-way vertical comparison: Original vs Failed Smoke 06 vs New Smoke 07
    panel_w = min(1280, orig_bgr.shape[1])
    panel_h = round(panel_w * orig_bgr.shape[0] / float(orig_bgr.shape[1]))
    panels = []
    for img, title, col in (
        (orig_bgr, f"1. ORIGINAL DIRECTOR'S CUT (DC {target_dc_timestamp_seconds:.2f}s / f={target_frame_index})", (240, 240, 240)),
        (failed_bgr, "2. REJECTED SMOKE 06 (Unrestricted full-scene generation)", (110, 145, 255)),
        (cand_bgr, "3. NEW SMOKE 07 (Character-first identity-constrained masked reconstruction)", (125, 255, 160)),
    ):
        rs = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(rs, (8, 8), (min(panel_w - 8, 860), 42), (0, 0, 0), -1)
        cv2.putText(rs, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        panels.append(rs)
    tri_cmp_png = cmp_dir / "comparison_orig_smoke06_smoke07.png"
    cv2.imwrite(str(tri_cmp_png), np.vstack(panels))

    # Equal-display-size master comparison
    ms_im = cv2.imread(str(master_comparison_frame_path))
    if ms_im is None:
        raise FileNotFoundError(f"Master comparison frame unreadable: {master_comparison_frame_path}")
    ms_eq = cv2.resize(ms_im, (cand_bgr.shape[1], cand_bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    master_cmp_png = cmp_dir / "comparison_master_equal_size.png"
    _save_labeled_comparison(
        ms_eq,
        cand_bgr,
        left_label="GOOD-QUALITY 1080P MASTER REFERENCE",
        right_label="SMOKE 07 IDENTITY-CONSTRAINED CANDIDATE",
        out_path=master_cmp_png,
    )

    baseline_check = (
        verify_source_hashes(baseline_outputs_to_verify)
        if baseline_outputs_to_verify
        else {"all_unchanged": True, "entries": {}}
    )

    # Hard approval gate blocking any video generation until explicit human sign-off!
    gate_path = output_dir / "smoke07-approval-gate.json"
    gate_payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "approved_for_video_generation": False,
        "reviewer": None,
        "notes": "Video generation strictly blocked until human review approves Smoke 07 00:12:08 still benchmark.",
    }
    gate_path.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")

    report_path = output_dir / "smoke07-benchmark-report.json"
    md_path = output_dir / "smoke07-report.md"

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "target_frame_index": target_frame_index,
        "target_dc_timestamp_seconds": target_dc_timestamp_seconds,
        "reconstruction": recon,
        "fidelity_screening_new_smoke07": fidelity_new,
        "fidelity_screening_rejected_smoke06": fidelity_failed_s06,
        "baseline_regression_check": baseline_check,
        "telemetry": recon["telemetry"],
        "human_visual_review_required": True,
        "artifacts": {
            "original_frame": str(orig_png.resolve()),
            "failed_smoke06_frame": str(failed_png.resolve()),
            "new_candidate_frame": recon["final_candidate_path"],
            "pre_grade_candidate_frame": recon["pre_grade_candidate_path"],
            "identity_labeled_overlay": str(overlay_png.resolve()),
            "canonical_references_panel": str(refs_panel_png.resolve()),
            "comparison_orig_smoke06_smoke07": str(tri_cmp_png.resolve()),
            "comparison_master_equal_size": str(master_cmp_png.resolve()),
            "benchmark_report": str(report_path.resolve()),
            "approval_gate": str(gate_path.resolve()),
            "markdown_report": str(md_path.resolve()),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    md_lines = [
        "# Smoke 07 Benchmark Report — Canonical Puppet Library & Identity-Constrained Reconstruction",
        "",
        f"- **Completed (UTC):** {report['completed_at_utc']}",
        f"- **Target Frame:** Director's Cut `{target_dc_timestamp_seconds:.2f}s` (Smoke 06 frame `{target_frame_index}`)",
        f"- **Outside-Mask Pixel Preservation (pre-grade):** `passed={recon['outside_mask_preservation']['passed']}`, `max_abs_diff_outside={recon['outside_mask_preservation']['max_abs_diff_outside']}`",
        f"- **Fidelity Screening (New Smoke 07):** `passed_screening={fidelity_new['passed_screening']}`, `flags={fidelity_new['flags']}` (screening only — human review required)",
        f"- **Fidelity Screening (Rejected Smoke 06):** `passed_screening={fidelity_failed_s06['passed_screening']}`, `flags={fidelity_failed_s06['flags']}`",
        f"- **Local Telemetry:** Peak VRAM = `{recon['telemetry']['peak_vram_mb']} MB`, Runtime = `{recon['telemetry']['runtime_seconds']}s`, `local_only=True`",
        "- **Video Generation Gate:** `approved_for_video_generation=False` (stopped for human visual review)",
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return report
