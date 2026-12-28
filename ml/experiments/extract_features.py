"""Cached feature extraction pipeline with leak-free target stain fitting.

Usage:
    python -m ml.experiments.extract_features --backbones resnet50_imagenet densenet121_imagenet phikon --stain-modes raw macenko_norm reinhard_norm stain_aug
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from ml.config import (
    ALL_CENTERS, ARTIFACTS_DIR,
    FEATURES_DIR,
    PATCHES_DIR,
    RESULTS_DIR,
    STAIN_MODES,
)
from ml.data.dataset import load_manifest
from ml.models.extractors import check_model_availability, load_extractor
from ml.stain.analysis import compute_multicentre_stain_stats
from ml.stain.transforms import MacenkoNormalizer, ReinhardNormalizer, apply_stain_mode

from ml.data.protocol import NORMALIZED, reference_rows, fold_key, feature_dir

NORMALIZERS_PATH = ARTIFACTS_DIR / "stain_normalizers.json"
STAIN_STATS_PATH = RESULTS_DIR / "stain_stats.json"


def fit_and_save_normalizers(df, force: bool = False, held_out=None) -> tuple[MacenkoNormalizer, ReinhardNormalizer]:
    key = fold_key(df, held_out)
    path = NORMALIZERS_PATH if held_out is None else ARTIFACTS_DIR / f"{key}.json"
    if path.exists() and not force:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("fold") == key:
            return MacenkoNormalizer.from_dict(raw["macenko"]), ReinhardNormalizer.from_dict(raw["reinhard"])
    refs = reference_rows(df, held_out)
    ref_imgs = [np.asarray(Image.open(PATCHES_DIR / fn).convert("RGB")) for fn in refs.filename]
    mac = MacenkoNormalizer().fit(ref_imgs)
    rei = ReinhardNormalizer().fit(ref_imgs)
    path.write_text(
        json.dumps(
            {
                "fold": key,
                "reference_image_ids": refs.image_id.tolist(),
                "reference_centers": sorted(refs.center.unique().tolist()),
                "n_reference_patches": len(ref_imgs),
                "macenko": mac.to_dict(),
                "reinhard": rei.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {key} stain normalizers to {path}")
    return mac, rei


def extract_for_backbone(
    backbone_id: str,
    stain_modes: List[str],
    df,
    mac: MacenkoNormalizer,
    rei: ReinhardNormalizer,
    batch_size: int = 32,
    device: str = "cpu",
    aug_seed: int = 42,
    force: bool = False,
    held_out=None,
) -> Dict[str, dict]:
    if aug_seed != 42:
        raise ValueError("Current cache recipe requires augmentation seed 42")
    dirs = {feature_dir(df, backbone_id, m, held_out) for m in stain_modes}
    if len(dirs) != 1:
        raise ValueError("Extract shared and fold-specific modes separately")
    out_dir = dirs.pop()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, dict] = {}

    needed = [m for m in stain_modes if force or not (out_dir / f"{m}.npz").exists()]
    if not needed:
        print(f"[{backbone_id}] All requested stain embeddings already cached.")
        for m in stain_modes:
            mp = out_dir / f"{m}.json"
            if mp.exists():
                summary[m] = json.loads(mp.read_text(encoding="utf-8"))
        return summary

    avail = check_model_availability(backbone_id)
    if avail["status"] == "gated_requires_token":
        print(f"[{backbone_id}] SKIPPED — {avail['status_detail']}")
        for m in stain_modes:
            summary[m] = {"status": "gated_requires_token", "detail": avail["status_detail"]}
        return summary

    print(f"[{backbone_id}] Loading backbone on {device} ...")
    t_load = time.time()
    extractor = load_extractor(backbone_id, device=device)
    print(f"[{backbone_id}] Loaded (dim={extractor.embedding_dim}) in {time.time() - t_load:.1f}s")

    image_ids = df["image_id"].to_numpy(dtype=np.int64)
    labels = df["label"].to_numpy(dtype=np.int64)
    centers = df["center"].to_numpy(dtype=np.int64)
    slides = df["slide"].to_numpy(dtype=np.int64)
    patients = df["patient"].to_numpy(dtype=np.int64)
    nodes = df["node"].to_numpy(dtype=np.int64)
    filenames = df["filename"].tolist()

    for mode in needed:
        t0 = time.time()
        rng = np.random.default_rng(aug_seed)
        feats_list: List[np.ndarray] = []
        n = len(filenames)
        for start in range(0, n, batch_size):
            batch_fns = filenames[start : start + batch_size]
            imgs = []
            for fn in batch_fns:
                raw_img = Image.open(PATCHES_DIR / str(fn)).convert("RGB")
                imgs.append(apply_stain_mode(raw_img, mode, macenko=mac, reinhard=rei, rng=rng))
            fb = extractor.extract_batch(imgs)
            feats_list.append(fb)
            if (start // batch_size) % 8 == 0 or start + batch_size >= n:
                print(f"  [{backbone_id}/{mode}] {min(start + batch_size, n)}/{n} ({time.time() - t0:.1f}s)")

        feats = np.concatenate(feats_list, axis=0).astype(np.float32)
        elapsed = round(time.time() - t0, 2)
        npz_path = out_dir / f"{mode}.npz"
        np.savez_compressed(
            npz_path,
            identity=out_dir.parent.name,
            features=feats,
            image_id=image_ids,
            label=labels,
            center=centers,
            slide=slides,
            patient=patients,
            node=nodes,
        )
        meta = {
            "identity": out_dir.parent.name,
            "held_out": held_out,
            "status": "completed",
            "backbone": backbone_id,
            "stain_mode": mode,
            "n_patches": int(feats.shape[0]),
            "embedding_dim": int(feats.shape[1]),
            "device": device,
            "batch_size": batch_size,
            "elapsed_seconds": elapsed,
            "mean_l2_norm": round(float(np.linalg.norm(feats, axis=1).mean()), 4),
            "aug_seed": aug_seed if mode == "stain_aug" else None,
            "command": " ".join(sys.argv),
        }
        (out_dir / f"{mode}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary[mode] = meta
        print(f"  -> Saved {npz_path} {feats.shape} in {elapsed}s")

    del extractor
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["resnet50_imagenet", "densenet121_imagenet", "phikon"],
    )
    parser.add_argument("--stain-modes", nargs="+", default=STAIN_MODES)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--official-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--references-only", action="store_true")
    args = parser.parse_args()

    df = load_manifest()
    if args.references_only:
        for fold in [None, *ALL_CENTERS]:
            fit_and_save_normalizers(df, force=args.force, held_out=fold)
        return
    print(f"Loaded manifest: {len(df)} real WILDS-Camelyon17 patches across {df['center'].nunique()} centres.")


    if args.force or not STAIN_STATS_PATH.exists():
        print("Computing genuine multi-centre RGB/LAB/OD stain shift statistics...")
        stats = compute_multicentre_stain_stats(df, PATCHES_DIR, max_per_centre=240)
        STAIN_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"Saved stain statistics to {STAIN_STATS_PATH}")

    all_summary: Dict[str, dict] = {}
    shared = [m for m in args.stain_modes if m not in NORMALIZED]
    normalized = [m for m in args.stain_modes if m in NORMALIZED]
    for fold in ([None] if args.official_only else [None, *ALL_CENTERS]):
        if fold is not None and not normalized:
            break
        mac, rei = fit_and_save_normalizers(df, force=args.force, held_out=fold)
        for mode in (shared + normalized if fold is None else normalized):
            modes = [mode]
            if not modes:
                continue
            for bb in args.backbones:
                all_summary.setdefault(str(fold), {}).setdefault(bb, {}).update(extract_for_backbone(
                    bb, modes, df, mac, rei, batch_size=args.batch_size, device=args.device,
                    force=args.force, held_out=fold))
    manifest_out = ARTIFACTS_DIR / f"extraction_{time.time_ns()}.json"
    manifest_out.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
    print(f"\nExtraction summary saved to {manifest_out}")


if __name__ == "__main__":
    main()
