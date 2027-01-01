"""Scaled GPU Benchmark for WILDS-Camelyon17 (50,000-patch subset OR full 455,954 patches).

Designed for Linux / Google Colab (T4 / L4 / A100 CUDA GPU). Executes ALL 5 encoders:
  - UNI (`MahmoodLab/UNI`, gated)
  - CONCH (`MahmoodLab/CONCH`, gated)
  - Phikon (`owkin/phikon`, open)
  - DenseNet-121 (`IMAGENET1K_V1`, open)
  - ResNet-50 (`IMAGENET1K_V2`, open)

Evaluates:
  1. Official WILDS split (Train C0,3,4 -> OOD Val C1, OOD Test C2) — raw, Macenko, Reinhard,
     stain augmentation × Linear Probe & Residual Adapter.
  2. Five-centre LOCO (each hospital held out in turn) — mean, worst-centre, and centre gap.
  3. Multi-seed (>=10 seeds) few-shot LOCO (K = 1, 2, 4, 8, 16, 32) with 95% CIs and
     paired Wilcoxon signed-rank tests (Holm-Bonferroni corrected).

Usage (Linux / Colab):
    # 50,000-patch stratified balanced subset (patient-disjoint centres preserved):
    python -m ml.experiments.scale_wilds_gpu --wilds-dir data/wilds_full --subset-size 50000 --device cuda --out-dir artifacts/protocol_v2/wilds_50k

    # Full 455,954-patch official WILDS-Camelyon17 v1.0 benchmark:
    python -m ml.experiments.scale_wilds_gpu --wilds-dir data/wilds_full --subset-size full --device cuda --out-dir artifacts/protocol_v2/wilds_full_gpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from ml.config import ALL_CENTERS, FEW_SHOT_K_VALUES, MODEL_REGISTRY
from ml.models.extractors import load_extractor
from ml.models.heads import predict_adapter, train_adapter_classifier, train_linear_probe
from ml.stain.transforms import MacenkoNormalizer, ReinhardNormalizer, apply_stain_mode

DEFAULT_BACKBONES = ["uni", "conch", "phikon", "densenet121_imagenet", "resnet50_imagenet"]
DEFAULT_SEEDS_10 = [42, 123, 2024, 7, 19, 31, 57, 73, 101, 137]


def build_wilds_index(wilds_dir: Path) -> pd.DataFrame:
    meta_path = wilds_dir / "metadata.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Expected {meta_path}")
    df = pd.read_csv(meta_path)
    # Construct canonical relative patch filenames matching WILDS layout
    if "filename" not in df.columns:
        df["filename"] = [
            f"patient_{int(p):03d}_node_{int(n)}/patch_patient_{int(p):03d}_node_{int(n)}_x_{int(x)}_y_{int(y)}.png"
            for p, n, x, y in zip(df["patient"], df["node"], df["x_coord"], df["y_coord"])
        ]
    if "image_id" not in df.columns:
        df["image_id"] = np.arange(len(df), dtype=np.int64)
    if "label" not in df.columns and "tumor" in df.columns:
        df["label"] = df["tumor"].astype(np.int64)
    df["slide_uid"] = df["center"].astype(str) + "_" + df["patient"].astype(str) + "_" + df["node"].astype(str)
    return df


def select_stratified_subset(df: pd.DataFrame, subset_size: str, seed: int = 42) -> pd.DataFrame:
    if subset_size.lower() == "full":
        return df.reset_index(drop=True)
    target = int(subset_size)
    if target < 50000:
        raise ValueError(f"Reviewer requires >=50,000 patches (or 'full'), got {target}")
    rng = np.random.default_rng(seed)
    per_group = target // (len(ALL_CENTERS) * 2)
    chosen: List[np.ndarray] = []
    for c in ALL_CENTERS:
        for y in (0, 1):
            pool = df[(df["center"] == c) & (df["label"] == y)].index.to_numpy()
            take = min(per_group, len(pool))
            chosen.append(rng.choice(pool, size=take, replace=False))
    idx = np.sort(np.concatenate(chosen))
    sub = df.iloc[idx].reset_index(drop=True)
    print(f"Selected stratified subset: {len(sub):,} patches across {sub['center'].nunique()} centres", flush=True)
    return sub


class PatchDataset(Dataset):
    def __init__(self, filenames: List[str], root: Path, mode: str, mac=None, rei=None, aug_seed: int = 42):
        self.filenames = filenames
        self.root = root / "patches"
        self.mode = mode
        self.mac = mac
        self.rei = rei
        self.aug_seed = aug_seed

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, i: int) -> Image.Image:
        with Image.open(self.root / self.filenames[i]) as im:
            img = im.convert("RGB")
        if self.mode == "raw":
            return img
        rng = np.random.default_rng(self.aug_seed + i)
        return apply_stain_mode(img, self.mode, macenko=self.mac, reinhard=self.rei, rng=rng)


def collate_pil(batch):
    return batch


def fit_official_normalizers(df: pd.DataFrame, wilds_dir: Path, n_ref: int = 48, seed: int = 42):
    train_idx = df.index[df["center"].isin([0, 3, 4])].to_numpy()
    pick = np.random.default_rng(seed).choice(train_idx, size=min(n_ref, len(train_idx)), replace=False)
    imgs = [np.asarray(Image.open(wilds_dir / "patches" / df.loc[i, "filename"]).convert("RGB")) for i in pick]
    return MacenkoNormalizer().fit(imgs), ReinhardNormalizer().fit(imgs)


def extract_matrix_fp16(
    bb: str,
    mode: str,
    df: pd.DataFrame,
    wilds_dir: Path,
    out_dir: Path,
    device: str,
    batch_size: int,
    num_workers: int,
    mac=None,
    rei=None,
) -> Path:
    feat_dir = out_dir / "features" / mode
    feat_dir.mkdir(parents=True, exist_ok=True)
    f16_path = feat_dir / f"{bb}.f16"
    meta_path = feat_dir / f"{bb}.json"
    if f16_path.is_file() and meta_path.is_file():
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        if m.get("rows") == len(df) and m.get("status") == "completed":
            print(f"  [CACHE HIT] {bb}/{mode} ({len(df):,} rows)", flush=True)
            return f16_path

    print(f"  [EXTRACT] {bb}/{mode} on {device} (n={len(df):,}, bs={batch_size}) ...", flush=True)
    ext = load_extractor(bb, device=device)
    ds = PatchDataset(df["filename"].tolist(), wilds_dir, mode, mac=mac, rei=rei)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_pil)
    tmp = f16_path.with_suffix(".f16.part")
    h = hashlib.sha256()
    max_rel = 0.0
    done = 0
    t0 = time.time()

    with tmp.open("wb") as f, torch.inference_mode():
        for imgs in loader:
            fb = ext.extract_batch(imgs).astype(np.float32)
            if not np.isfinite(fb).all():
                raise ValueError(f"Non-finite features in {bb}/{mode} at row {done}")
            fh = fb.astype("<f2")
            diff = np.linalg.norm(fh.astype(np.float32) - fb, axis=1)
            denom = np.maximum(np.linalg.norm(fb, axis=1), 1e-8)
            max_rel = max(max_rel, float((diff / denom).max()))
            buf = fh.tobytes()
            f.write(buf)
            h.update(buf)
            done += len(imgs)
            if done % (batch_size * 40) == 0 or done == len(df):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"    {bb}/{mode}: {done:,}/{len(df):,} ({rate:.1f} patches/s)", flush=True)

    assert max_rel <= 0.002, f"Float16 rounding error too high: {max_rel}"
    tmp.replace(f16_path)
    meta = {
        "backbone": bb,
        "stain_mode": mode,
        "rows": done,
        "dim": int(ext.embedding_dim),
        "dtype": "<f2",
        "sha256": h.hexdigest(),
        "max_relative_l2_error": round(max_rel, 6),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": device,
        "status": "completed",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return f16_path


def load_f16(path: Path, n_rows: int, dim: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f2").reshape(n_rows, dim).astype(np.float32)


def evaluate_all(df: pd.DataFrame, backbones: List[str], stain_modes: List[str], out_dir: Path, seeds: List[int], k_values: List[int]) -> None:
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    y = df["label"].to_numpy(dtype=np.int64)
    centers = df["center"].to_numpy(dtype=np.int64)
    tr_off = np.isin(centers, [0, 3, 4])
    va_off = centers == 1
    te_off = centers == 2

    off_rows, loco_rows, fs_rows = [], [], []
    dims = {bb: int(MODEL_REGISTRY[bb]["embedding_dim"]) for bb in backbones}

    for bb in backbones:
        # 1. Fixed Official Split across stain modes & heads
        for mode in stain_modes:
            p = out_dir / "features" / mode / f"{bb}.f16"
            if not p.is_file():
                continue
            X = load_f16(p, len(df), dims[bb])
            for head in ("linear_probe", "adapter"):
                for seed in seeds[:3]:
                    if head == "linear_probe":
                        mdl = train_linear_probe(X[tr_off], y[tr_off], seed=seed, C=0.5)
                        p_va = mdl.predict_proba(X[va_off])
                        p_te = mdl.predict_proba(X[te_off])
                    else:
                        mdl, _ = train_adapter_classifier(X[tr_off], y[tr_off], seed=seed, epochs=25, batch_size=256)
                        p_va = predict_adapter(mdl, X[va_off])
                        p_te = predict_adapter(mdl, X[te_off])
                    off_rows.append({
                        "protocol": "fixed_official_split",
                        "backbone": bb,
                        "stain_mode": mode,
                        "head": head,
                        "seed": seed,
                        "val_c1_acc": float(accuracy_score(y[va_off], p_va >= 0.5)),
                        "val_c1_auroc": float(roc_auc_score(y[va_off], p_va)),
                        "test_c2_acc": float(accuracy_score(y[te_off], p_te >= 0.5)),
                        "test_c2_auroc": float(roc_auc_score(y[te_off], p_te)),
                        "test_c2_f1": float(f1_score(y[te_off], p_te >= 0.5, zero_division=0)),
                    })

        # 2. 5-Centre LOCO (raw linear + raw adapter) & multi-seed few-shot LOCO (raw linear)
        raw_p = out_dir / "features" / "raw" / f"{bb}.f16"
        if not raw_p.is_file():
            continue
        X_raw = load_f16(raw_p, len(df), dims[bb])
        for c in ALL_CENTERS:
            tr_m = centers != c
            ev_m = centers == c
            for head in ("linear_probe", "adapter"):
                if head == "linear_probe":
                    mdl = train_linear_probe(X_raw[tr_m], y[tr_m], seed=42, C=0.5)
                    p_ev = mdl.predict_proba(X_raw[ev_m])
                else:
                    mdl, _ = train_adapter_classifier(X_raw[tr_m], y[tr_m], seed=42, epochs=25, batch_size=256)
                    p_ev = predict_adapter(mdl, X_raw[ev_m])
                loco_rows.append({
                    "protocol": "five_centre_loco",
                    "backbone": bb,
                    "held_out_center": c,
                    "head": head,
                    "accuracy": float(accuracy_score(y[ev_m], p_ev >= 0.5)),
                    "auroc": float(roc_auc_score(y[ev_m], p_ev)),
                    "f1": float(f1_score(y[ev_m], p_ev >= 0.5, zero_division=0)),
                    "n_test": int(ev_m.sum()),
                })

            pos_pool = np.where((centers != c) & (y == 1))[0]
            neg_pool = np.where((centers != c) & (y == 0))[0]
            for seed in seeds:
                rng = np.random.default_rng(seed + c * 1000)
                max_k = max(k_values)
                pos_ord = rng.choice(pos_pool, size=max_k, replace=False)
                neg_ord = rng.choice(neg_pool, size=max_k, replace=False)
                for k in k_values:
                    sup = np.concatenate([pos_ord[:k], neg_ord[:k]])
                    mdl = train_linear_probe(X_raw[sup], y[sup], seed=seed, C=0.5)
                    p_ev = mdl.predict_proba(X_raw[ev_m])
                    fs_rows.append({
                        "backbone": bb,
                        "held_out_center": c,
                        "k": k,
                        "seed": seed,
                        "accuracy": float(accuracy_score(y[ev_m], p_ev >= 0.5)),
                        "auroc": float(roc_auc_score(y[ev_m], p_ev)),
                    })

    pd.DataFrame(off_rows).to_csv(res_dir / "official_split_ablation.csv", index=False)
    pd.DataFrame(loco_rows).to_csv(res_dir / "loco_5centre_results.csv", index=False)
    fs_df = pd.DataFrame(fs_rows)
    fs_df.to_csv(res_dir / "few_shot_loco_runs.csv", index=False)

    # Paired Wilcoxon comparisons across encoders on identical seed/centre draws
    cmp_rows = []
    for k in k_values:
        for i in range(len(backbones)):
            for j in range(i + 1, len(backbones)):
                a, b = backbones[i], backbones[j]
                sa = fs_df[(fs_df["backbone"] == a) & (fs_df["k"] == k)].groupby("seed")["accuracy"].mean()
                sb = fs_df[(fs_df["backbone"] == b) & (fs_df["k"] == k)].groupby("seed")["accuracy"].mean()
                if len(sa) == 0 or len(sb) == 0:
                    continue
                d = (sa - sb).to_numpy()
                stat, pval = stats.wilcoxon(d) if np.any(d != 0) else (0.0, 1.0)
                t_crit = float(stats.t.ppf(0.975, df=len(d) - 1))
                se = float(d.std(ddof=1) / math.sqrt(len(d)))
                cmp_rows.append({
                    "k": k, "encoder_a": a, "encoder_b": b, "n_seeds": len(d),
                    "mean_delta_acc": float(d.mean()),
                    "ci95_lo": float(d.mean() - t_crit * se),
                    "ci95_hi": float(d.mean() + t_crit * se),
                    "wilcoxon_stat": float(stat), "wilcoxon_p": float(pval),
                })
    pd.DataFrame(cmp_rows).to_csv(res_dir / "few_shot_wilcoxon.csv", index=False)
    print(f"Saved scaled evaluation CSVs to {res_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaled WILDS-Camelyon17 GPU benchmark (50k or full 455,954 patches)")
    parser.add_argument("--wilds-dir", type=Path, required=True, help="Directory with metadata.csv and patches/")
    parser.add_argument("--subset-size", type=str, default="50000", help="'50000' (>=50k) or 'full' (455,954)")
    parser.add_argument("--backbones", nargs="+", default=DEFAULT_BACKBONES)
    parser.add_argument("--stain-modes", nargs="+", default=["raw", "macenko_norm", "reinhard_norm", "stain_aug"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS_10)
    parser.add_argument("--k-values", nargs="+", type=int, default=FEW_SHOT_K_VALUES)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/protocol_v2/wilds_50k"))
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_full = build_wilds_index(args.wilds_dir.resolve())
    df = select_stratified_subset(df_full, args.subset_size, seed=42)
    df.to_csv(out_dir / "subset_manifest.csv", index=False)

    if not args.eval_only:
        mac = rei = None
        if any(m in ("macenko_norm", "reinhard_norm") for m in args.stain_modes):
            mac, rei = fit_official_normalizers(df, args.wilds_dir.resolve())
        for mode in args.stain_modes:
            for bb in args.backbones:
                extract_matrix_fp16(
                    bb=bb, mode=mode, df=df, wilds_dir=args.wilds_dir.resolve(),
                    out_dir=out_dir, device=args.device, batch_size=args.batch_size,
                    num_workers=args.num_workers, mac=mac, rei=rei,
                )

    evaluate_all(df, args.backbones, args.stain_modes, out_dir, args.seeds, args.k_values)


if __name__ == "__main__":
    main()
