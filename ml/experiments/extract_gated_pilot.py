"""Extract cached MD6 protocol_v2 pilot embeddings from verified local .gated UNI/CONCH weights.

Keeps baseline extractor modules untouched so full_raw's resume identity stays unchanged.
Runs completely offline using SHA-256-verified checkpoints stored under .gated/.

Usage:
    .venv\\Scripts\\python.exe -u -m ml.experiments.extract_gated_pilot --backbones conch uni --stain-modes raw stain_aug
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
from PIL import Image
import torch

from ml.config import PATCHES_DIR, STAIN_MODES, WILDS_ROOT
from ml.data.dataset import load_manifest
from ml.data.protocol import NORMALIZED, feature_dir
from ml.experiments.extract_features import fit_and_save_normalizers
from ml.models.gated_store import STORE, WEIGHTS
from ml.models.gated_test import encoder
from ml.stain.transforms import apply_stain_mode


def extract_gated_backbone(
    backbone_id: str,
    stain_modes: List[str],
    df,
    batch_size: int = 16,
    threads: int = 2,
    aug_seed: int = 42,
    force: bool = False,
    held_out=None,
) -> Dict[str, dict]:
    if WILDS_ROOT:
        raise RuntimeError("Unset MD6_WILDS_DIR before running the 1,200-patch pilot extractor.")
    if aug_seed != 42:
        raise ValueError("Protocol v2 cache recipe requires aug_seed=42")
    if backbone_id not in ("conch", "uni"):
        raise ValueError(f"Unsupported gated backbone: {backbone_id}")

    gate_name = backbone_id.upper()
    if not (STORE / gate_name / "sample_test.json").is_file():
        raise FileNotFoundError(f"Run ml.models.gated_test {gate_name} before pilot extraction.")

    needed = []
    mode_dirs = {}
    for m in stain_modes:
        out_dir = feature_dir(df, backbone_id, m, held_out)
        mode_dirs[m] = out_dir
        if force or not (out_dir / f"{m}.npz").exists():
            needed.append(m)

    summary: Dict[str, dict] = {}
    if not needed:
        print(f"[{backbone_id}] All requested modes already cached.", flush=True)
        for m in stain_modes:
            mp = mode_dirs[m] / f"{m}.json"
            if mp.exists():
                summary[m] = json.loads(mp.read_text(encoding="utf-8"))
        return summary

    mac = rei = None
    if any(m in NORMALIZED for m in needed):
        mac, rei = fit_and_save_normalizers(df, force=False, held_out=held_out)

    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(STORE / "packages"))
    torch.set_num_threads(threads)
    torch.manual_seed(42)

    print(f"[{backbone_id}] Verifying SHA-256 and loading local .gated/{gate_name} weights (threads={threads}) ...", flush=True)
    t_load = time.time()
    run_fn, transform = encoder(gate_name, dry=False)
    print(f"[{backbone_id}] Loaded offline in {time.time() - t_load:.1f}s", flush=True)

    image_ids = df["image_id"].to_numpy(dtype=np.int64)
    labels = df["label"].to_numpy(dtype=np.int64)
    centers = df["center"].to_numpy(dtype=np.int64)
    slides = df["slide"].to_numpy(dtype=np.int64)
    patients = df["patient"].to_numpy(dtype=np.int64)
    nodes = df["node"].to_numpy(dtype=np.int64)
    filenames = df["filename"].tolist()
    n = len(filenames)

    with torch.inference_mode():
        for mode in needed:
            out_dir = mode_dirs[mode]
            out_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rng = np.random.default_rng(aug_seed)
            feats_list: List[np.ndarray] = []

            for start in range(0, n, batch_size):
                done = min(start + batch_size, n)
                chunk_dir = out_dir / f".chunks_{mode}"
                chunk_dir.mkdir(exist_ok=True)
                chunk_file = chunk_dir / f"{start}_{done}.npy"
                if chunk_file.exists():
                    feats_list.append(np.load(chunk_file))
                    continue
                batch_fns = filenames[start : start + batch_size]
                chunk_rng = np.random.default_rng(aug_seed + start)
                tensors = []
                for fn in batch_fns:
                    with Image.open(PATCHES_DIR / str(fn)) as raw_f:
                        raw_img = raw_f.convert("RGB")
                    proc = apply_stain_mode(raw_img, mode, macenko=mac, reinhard=rei, rng=chunk_rng)
                    tensors.append(transform(proc))
                batch_t = torch.stack(tensors)
                fb = run_fn(batch_t).cpu().numpy().astype(np.float32)
                if not np.isfinite(fb).all():
                    raise ValueError(f"Non-finite feature detected in {backbone_id}/{mode} at row {start}")
                np.save(chunk_file, fb)
                feats_list.append(fb)
                if (start // batch_size) % 3 == 0 or done == n:
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1e-6)
                    print(f"  [{backbone_id}/{mode}] {done}/{n} ({elapsed:.1f}s, {rate:.2f} patches/s)", flush=True)

            feats = np.concatenate(feats_list, axis=0).astype(np.float32)
            for cf in (out_dir / f".chunks_{mode}").glob("*.npy"):
                cf.unlink()
            (out_dir / f".chunks_{mode}").rmdir()
            elapsed = round(time.time() - t0, 2)
            npz_path = out_dir / f"{mode}.npz"
            tmp_path = out_dir / f"{mode}.tmp.npz"
            np.savez_compressed(
                tmp_path,
                identity=out_dir.parent.name,
                features=feats,
                image_id=image_ids,
                label=labels,
                center=centers,
                slide=slides,
                patient=patients,
                node=nodes,
            )
            tmp_path.replace(npz_path)

            meta = {
                "identity": out_dir.parent.name,
                "held_out": held_out,
                "status": "completed",
                "backbone": backbone_id,
                "source": f"local_gated_verified:.gated/{gate_name}",
                "verified_sha256": WEIGHTS[gate_name][1],
                "stain_mode": mode,
                "n_patches": int(feats.shape[0]),
                "embedding_dim": int(feats.shape[1]),
                "device": "cpu",
                "threads": threads,
                "batch_size": batch_size,
                "elapsed_seconds": elapsed,
                "mean_l2_norm": round(float(np.linalg.norm(feats, axis=1).mean()), 4),
                "aug_seed": aug_seed if mode == "stain_aug" else None,
                "command": " ".join(sys.argv),
            }
            (out_dir / f"{mode}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            summary[mode] = meta
            print(f"  -> Saved {npz_path} {feats.shape} in {elapsed}s", flush=True)

    del run_fn
    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=["conch", "uni"], choices=["conch", "uni"])
    parser.add_argument("--stain-modes", nargs="+", default=["raw"], choices=STAIN_MODES)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--held-out", type=int, default=None)
    args = parser.parse_args()

    df = load_manifest()
    print(f"Loaded pilot manifest: {len(df)} patches across {df['center'].nunique()} centres", flush=True)
    for bb in args.backbones:
        extract_gated_backbone(
            backbone_id=bb,
            stain_modes=args.stain_modes,
            df=df,
            batch_size=args.batch_size,
            threads=args.threads,
            force=args.force,
            held_out=args.held_out,
        )


if __name__ == "__main__":
    main()
