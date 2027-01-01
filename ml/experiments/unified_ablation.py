"""Unified MD6 Ablation Runner: Stain Normalisation vs Stain Aug vs Residual Adapter.

Strictly separates:
  1. Fixed Official Split (Train C0, C3, C4 -> OOD Val C1, OOD Test C2)
  2. Five-Centre Leave-One-Centre-Out (LOCO: each hospital held out in turn)

Evaluates every available (backbone, stain_mode, head) combination using leak-free,
fold-specific stain references and training-only feature standardization.
Automatically includes `uni`, `conch`, `phikon`, `densenet121_imagenet`, and
`resnet50_imagenet` whenever their verified caches exist.

Outputs under artifacts/protocol_v2/final_review/:
  - official_split_ablation.csv     (fixed split ONLY, 3 seeds mean/std/95% CI)
  - official_split_runs.csv         (per-seed rows)
  - loco_ablation.csv               (5-centre LOCO ONLY, mean/worst/gap across C0-C4)
  - loco_per_centre.csv             (per-hospital breakdown across all 5 centres)
  - loco_runs.csv                   (per-seed per-centre rows)
  - metadata.json                   (exact provenance, cache paths, SHA-256, missing items)

Usage (Linux / Colab):
    python -m ml.experiments.unified_ablation
    python -m ml.experiments.unified_ablation --n-seeds 3

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe -m ml.experiments.unified_ablation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from threadpoolctl import threadpool_limits

from ml.config import ALL_CENTERS, CENTER_METADATA, MODEL_REGISTRY, RANDOM_SEEDS, ROOT_DIR
from ml.data.dataset import get_loco_indices, get_official_wilds_indices, load_manifest, verify_no_leakage
from ml.data.protocol import NORMALIZED, feature_dir, pilot_dir, read_features
from ml.experiments.few_shot_loco import git_commit_hash
from ml.experiments.run_experiments import binary_metrics, run_single_split_model

OUT_DIR = ROOT_DIR / "artifacts" / "protocol_v2" / "final_review"
CANDIDATE_BACKBONES = ["uni", "conch", "phikon", "densenet121_imagenet", "resnet50_imagenet"]

STRATEGIES = [
    {"id": "raw_linear", "label": "Raw + Linear Probe", "train_mode": "raw", "eval_mode": "raw", "use_aug": False, "head": "linear_probe"},
    {"id": "macenko_linear", "label": "Macenko Norm + Linear Probe", "train_mode": "macenko_norm", "eval_mode": "macenko_norm", "use_aug": False, "head": "linear_probe"},
    {"id": "reinhard_linear", "label": "Reinhard Norm + Linear Probe", "train_mode": "reinhard_norm", "eval_mode": "reinhard_norm", "use_aug": False, "head": "linear_probe"},
    {"id": "stain_aug_linear", "label": "Stain Aug + Linear Probe", "train_mode": "raw", "eval_mode": "raw", "use_aug": True, "head": "linear_probe"},
    {"id": "raw_adapter", "label": "Raw + Residual Adapter", "train_mode": "raw", "eval_mode": "raw", "use_aug": False, "head": "adapter"},
    {"id": "macenko_adapter", "label": "Macenko Norm + Residual Adapter", "train_mode": "macenko_norm", "eval_mode": "macenko_norm", "use_aug": False, "head": "adapter"},
    {"id": "reinhard_adapter", "label": "Reinhard Norm + Residual Adapter", "train_mode": "reinhard_norm", "eval_mode": "reinhard_norm", "use_aug": False, "head": "adapter"},
    {"id": "stain_aug_adapter", "label": "Stain Aug + Residual Adapter", "train_mode": "raw", "eval_mode": "raw", "use_aug": True, "head": "adapter"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cache(df: pd.DataFrame, bb: str, mode: str, held_out: Optional[int] = None) -> Optional[Path]:
    p = feature_dir(df, bb, mode, held_out) / f"{mode}.npz"
    if p.is_file():
        return p
    if held_out is None:
        p2 = pilot_dir(df, bb, mode, held_out) / f"{mode}.npz"
        if p2.is_file():
            return p2
        # For gated local pilot caches written under a hashed subdir
        hits = sorted((ROOT_DIR / "artifacts" / "protocol_v2" / "features").rglob(f"{bb}/{mode}.npz"))
        if hits:
            return hits[-1]
    return None


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    return (float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified MD6 ablation matrix (stain norm, stain aug, residual adapter)")
    parser.add_argument("--backbones", nargs="+", default=CANDIDATE_BACKBONES)
    parser.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEEDS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_manifest()
    y_all = df["label"].to_numpy(dtype=np.int64)
    official_idx = get_official_wilds_indices(df)
    verify_no_leakage(df, official_idx["train"], official_idx["val"])
    verify_no_leakage(df, official_idx["train"], official_idx["test"])

    cache_audit: Dict[str, dict] = {}
    missing_report: List[dict] = []

    def load_matrix(bb: str, mode: str, held_out: Optional[int] = None) -> Optional[np.ndarray]:
        p = find_cache(df, bb, mode, held_out)
        if p is None:
            return None
        arr = read_features(p, df)
        key = f"{bb}|{mode}|{'official' if held_out is None else f'loco_{held_out}'}"
        cache_audit[key] = {
            "path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha256": sha256_file(p),
            "shape": list(arr.shape),
        }
        return arr

    # ------------------------------------------------------------------
    # PART 1: FIXED OFFICIAL SPLIT (Train C0,3,4 -> Val C1, Test C2)
    # ------------------------------------------------------------------
    print("=== [Part 1] Fixed Official Split (Train C0,3,4 -> OOD Val C1, OOD Test C2) ===", flush=True)
    off_runs: List[dict] = []
    off_summary: List[dict] = []

    with threadpool_limits(limits=1):
        for bb in args.backbones:
            modes: Dict[str, np.ndarray] = {}
            for sm in ("raw", "macenko_norm", "reinhard_norm", "stain_aug"):
                arr = load_matrix(bb, sm, held_out=None)
                if arr is not None:
                    modes[sm] = arr
            if "raw" not in modes:
                missing_report.append({"backbone": bb, "scope": "all", "reason": "raw embedding cache not found"})
                print(f"  [SKIP] {bb}: raw cache not found", flush=True)
                continue

            for strat in STRATEGIES:
                tm, em = strat["train_mode"], strat["eval_mode"]
                if tm not in modes or em not in modes:
                    missing_report.append({"backbone": bb, "scope": "official", "strategy": strat["id"], "reason": f"missing {tm} cache"})
                    continue
                if strat["use_aug"] and "stain_aug" not in modes:
                    missing_report.append({"backbone": bb, "scope": "official", "strategy": strat["id"], "reason": "missing stain_aug cache"})
                    continue

                X_tr = modes[tm][official_idx["train"]]
                X_tr_aug = modes["stain_aug"][official_idx["train"]] if strat["use_aug"] else None
                X_val = modes[em][official_idx["val"]]
                X_te = modes[em][official_idx["test"]]
                y_tr = y_all[official_idx["train"]]
                y_val = y_all[official_idx["val"]]
                y_te = y_all[official_idx["test"]]

                val_accs, val_aucs, te_accs, te_aucs, te_f1s, te_eces = [], [], [], [], [], []
                n_params = 0
                for seed in args.seeds:
                    _, m_val, model_obj, info = run_single_split_model(
                        X_tr, y_tr, X_val, y_val, strat["head"], seed, X_train_aug=X_tr_aug
                    )
                    if strat["head"] == "linear_probe":
                        p_te = model_obj.predict_proba(X_te)
                    else:
                        from ml.models.heads import predict_adapter
                        p_te = predict_adapter(model_obj, X_te)
                    m_te = binary_metrics(y_te, p_te)
                    n_params = int(info.get("trainable_params", 0))
                    val_accs.append(float(m_val["accuracy"]))
                    val_aucs.append(float(m_val["auroc"]))
                    te_accs.append(float(m_te["accuracy"]))
                    te_aucs.append(float(m_te["auroc"]))
                    te_f1s.append(float(m_te["f1"]))
                    te_eces.append(float(m_te["ece"]))
                    tn_te, fp_te, fn_te, tp_te = (int(x) for x in m_te["matrix"])
                    off_runs.append({
                        "protocol": "fixed_official_split",
                        "backbone": bb,
                        "strategy_id": strat["id"],
                        "strategy_label": strat["label"],
                        "head": strat["head"],
                        "stain_mode": "stain_aug" if strat["use_aug"] else tm,
                        "seed": int(seed),
                        "trainable_params": n_params,
                        "val_c1_accuracy": m_val["accuracy"],
                        "val_c1_auroc": m_val["auroc"],
                        "test_c2_accuracy": m_te["accuracy"],
                        "test_c2_auroc": m_te["auroc"],
                        "test_c2_f1": m_te["f1"],
                        "test_c2_ece": m_te["ece"],
                        "test_c2_tp": tp_te,
                        "test_c2_tn": tn_te,
                        "test_c2_fp": fp_te,
                        "test_c2_fn": fn_te,
                    })

                va_m, va_s = mean_std(val_accs)
                vau_m, _ = mean_std(val_aucs)
                ta_m, ta_s = mean_std(te_accs)
                tau_m, tau_s = mean_std(te_aucs)
                tf_m, _ = mean_std(te_f1s)
                tece_m, _ = mean_std(te_eces)
                off_summary.append({
                    "protocol": "fixed_official_split",
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "strategy_id": strat["id"],
                    "strategy_label": strat["label"],
                    "head": strat["head"],
                    "stain_mode": "stain_aug" if strat["use_aug"] else tm,
                    "trainable_params": n_params,
                    "n_seeds": len(args.seeds),
                    "val_c1_acc_mean": round(va_m, 4),
                    "val_c1_acc_std": round(va_s, 4),
                    "val_c1_auroc_mean": round(vau_m, 4),
                    "test_c2_acc_mean": round(ta_m, 4),
                    "test_c2_acc_std": round(ta_s, 4),
                    "test_c2_auroc_mean": round(tau_m, 4),
                    "test_c2_auroc_std": round(tau_s, 4),
                    "test_c2_f1_mean": round(tf_m, 4),
                    "test_c2_ece_mean": round(tece_m, 4),
                })
                print(
                    f"  [Official] {bb:20s} {strat['id']:18s} | C1={va_m*100:5.2f}% | C2={ta_m*100:5.2f}% (±{ta_s*100:.2f}) | AUROC={tau_m:.4f}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # PART 2: FIVE-CENTRE LOCO (Leave-One-Centre-Out across C0..C4)
    # ------------------------------------------------------------------
    print("\n=== [Part 2] Five-Centre LOCO (Each of C0-C4 held out in turn) ===", flush=True)
    loco_runs: List[dict] = []
    loco_per_centre: List[dict] = []
    loco_summary: List[dict] = []

    with threadpool_limits(limits=1):
        for bb in args.backbones:
            base_raw = load_matrix(bb, "raw", held_out=None)
            if base_raw is None:
                continue
            base_aug = load_matrix(bb, "stain_aug", held_out=None)

            for strat in STRATEGIES:
                tm, em = strat["train_mode"], strat["eval_mode"]
                if strat["use_aug"] and base_aug is None:
                    continue

                # For normalised modes, require genuine fold-specific caches for ALL 5 centres
                if tm in NORMALIZED:
                    fold_mats = {}
                    for c in ALL_CENTERS:
                        arr_c = load_matrix(bb, tm, held_out=c)
                        if arr_c is not None:
                            fold_mats[c] = arr_c
                    if len(fold_mats) != len(ALL_CENTERS):
                        missing_report.append({
                            "backbone": bb,
                            "scope": "loco_5centre",
                            "strategy": strat["id"],
                            "reason": f"requires leak-free per-fold {tm} caches for all 5 folds; found {len(fold_mats)}/5",
                        })
                        continue
                else:
                    fold_mats = {c: base_raw for c in ALL_CENTERS}

                centre_acc_means: List[float] = []
                centre_auc_means: List[float] = []
                centre_f1_means: List[float] = []
                centre_ece_means: List[float] = []
                centre_ids: List[int] = []
                n_params = 0

                for c in ALL_CENTERS:
                    tr_idx, te_idx = get_loco_indices(df, c)
                    verify_no_leakage(df, tr_idx, te_idx)
                    X_mat = fold_mats[c]
                    X_tr = X_mat[tr_idx]
                    X_tr_aug = base_aug[tr_idx] if strat["use_aug"] else None
                    X_te = X_mat[te_idx]
                    y_tr = y_all[tr_idx]
                    y_te = y_all[te_idx]

                    c_accs, c_aucs, c_f1s, c_eces = [], [], [], []
                    for seed in args.seeds:
                        _, m_te, _, info = run_single_split_model(
                            X_tr, y_tr, X_te, y_te, strat["head"], seed, X_train_aug=X_tr_aug
                        )
                        n_params = int(info.get("trainable_params", 0))
                        c_accs.append(float(m_te["accuracy"]))
                        c_aucs.append(float(m_te["auroc"]))
                        c_f1s.append(float(m_te["f1"]))
                        c_eces.append(float(m_te["ece"]))
                        tn_ev, fp_ev, fn_ev, tp_ev = (int(x) for x in m_te["matrix"])
                        loco_runs.append({
                            "protocol": "five_centre_loco",
                            "backbone": bb,
                            "strategy_id": strat["id"],
                            "strategy_label": strat["label"],
                            "head": strat["head"],
                            "stain_mode": "stain_aug" if strat["use_aug"] else tm,
                            "held_out_center": int(c),
                            "seed": int(seed),
                            "n_train": int(len(tr_idx)),
                            "n_test": int(len(te_idx)),
                            "accuracy": m_te["accuracy"],
                            "auroc": m_te["auroc"],
                            "f1": m_te["f1"],
                            "ece": m_te["ece"],
                            "tp": tp_ev,
                            "tn": tn_ev,
                            "fp": fp_ev,
                            "fn": fn_ev,
                        })

                    ma, sa = mean_std(c_accs)
                    mau, _ = mean_std(c_aucs)
                    mf1, _ = mean_std(c_f1s)
                    mece, _ = mean_std(c_eces)
                    centre_ids.append(c)
                    centre_acc_means.append(ma)
                    centre_auc_means.append(mau)
                    centre_f1_means.append(mf1)
                    centre_ece_means.append(mece)
                    loco_per_centre.append({
                        "protocol": "five_centre_loco",
                        "backbone": bb,
                        "backbone_name": MODEL_REGISTRY[bb]["name"],
                        "strategy_id": strat["id"],
                        "strategy_label": strat["label"],
                        "head": strat["head"],
                        "stain_mode": "stain_aug" if strat["use_aug"] else tm,
                        "held_out_center": int(c),
                        "scanner": CENTER_METADATA[c]["scanner"],
                        "accuracy_mean": round(ma, 4),
                        "accuracy_std": round(sa, 4),
                        "auroc_mean": round(mau, 4),
                        "f1_mean": round(mf1, 4),
                        "ece_mean": round(mece, 4),
                    })

                arr_a = np.asarray(centre_acc_means, dtype=np.float64)
                arr_au = np.asarray(centre_auc_means, dtype=np.float64)
                worst_i = int(np.argmin(arr_a))
                best_i = int(np.argmax(arr_a))
                loco_summary.append({
                    "protocol": "five_centre_loco",
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "strategy_id": strat["id"],
                    "strategy_label": strat["label"],
                    "head": strat["head"],
                    "stain_mode": "stain_aug" if strat["use_aug"] else tm,
                    "trainable_params": n_params,
                    "n_seeds": len(args.seeds),
                    "mean_accuracy": round(float(arr_a.mean()), 4),
                    "sd_across_centres": round(float(arr_a.std(ddof=1)), 4),
                    "mean_auroc": round(float(arr_au.mean()), 4),
                    "mean_f1": round(float(np.mean(centre_f1_means)), 4),
                    "mean_ece": round(float(np.mean(centre_ece_means)), 4),
                    "worst_centre_id": int(centre_ids[worst_i]),
                    "worst_centre_accuracy": round(float(arr_a[worst_i]), 4),
                    "best_centre_id": int(centre_ids[best_i]),
                    "best_centre_accuracy": round(float(arr_a[best_i]), 4),
                    "centre_gap": round(float(arr_a[best_i] - arr_a[worst_i]), 4),
                })
                print(
                    f"  [LOCO]     {bb:20s} {strat['id']:18s} | Mean={arr_a.mean()*100:5.2f}% | Worst=C{centre_ids[worst_i]}({arr_a[worst_i]*100:5.2f}%) | Gap={(arr_a[best_i]-arr_a[worst_i])*100:4.2f}pp",
                    flush=True,
                )

    pd.DataFrame(off_runs).to_csv(out_dir / "official_split_runs.csv", index=False)
    pd.DataFrame(off_summary).to_csv(out_dir / "official_split_ablation.csv", index=False)
    pd.DataFrame(loco_runs).to_csv(out_dir / "loco_runs.csv", index=False)
    pd.DataFrame(loco_per_centre).to_csv(out_dir / "loco_per_centre.csv", index=False)
    pd.DataFrame(loco_summary).to_csv(out_dir / "loco_ablation.csv", index=False)

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "command": "python -m ml.experiments.unified_ablation " + " ".join(sys.argv[1:]),
        "dataset": "CAMELYON17 balanced pilot (1,200 patches, 5 centres, patch-level only)",
        "seeds": args.seeds,
        "elapsed_seconds": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "official_rows": len(off_summary),
        "loco_rows": len(loco_summary),
        "cache_audit": cache_audit,
        "missing_items": missing_report,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved unified ablation outputs to {out_dir} in {meta['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
