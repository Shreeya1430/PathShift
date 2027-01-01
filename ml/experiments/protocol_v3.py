"""Protocol v3 (Phase 1): Cache Audit, Residual Adapter Reconstruction,
10-Seed Protocol A & B Few-Shot Runs, 10,000-Replication Hierarchical Bootstrap CIs,
and Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction.

Strictly preserves all existing artifacts under `artifacts/protocol_v2/`.
Writes ONLY to `artifacts/protocol_v3/`.
Executes lightweight CPU-only workloads using cached embeddings (zero GPU required).

Exact deterministic seeds (10 seeds; retains original 3: 42, 123, 2024):
    [42, 123, 2024, 7, 21, 101, 256, 512, 1024, 4096]

Usage (Linux / Colab / WSL):
    python3 -m ml.experiments.protocol_v3 --smoke
    python3 -m ml.experiments.protocol_v3 --all --resume

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe -m ml.experiments.protocol_v3 --smoke
    .venv\\Scripts\\python.exe -m ml.experiments.protocol_v3 --all --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from ml.config import ALL_CENTERS, CENTER_METADATA, DATA_DIR, FEW_SHOT_K_VALUES, MODEL_REGISTRY, ROOT_DIR
from ml.data.dataset import get_loco_indices, get_official_wilds_indices, load_manifest, verify_no_leakage
from ml.data.protocol import read_features
from ml.experiments.evidence import support as build_nested_support
from ml.experiments.few_shot_loco import ENCODER_DIMS, git_commit_hash, sha256_file
from ml.models.heads import train_linear_probe

# Deterministic constants (documented explicitly for reproducibility)
SEEDS_10: List[int] = [42, 123, 2024, 7, 21, 101, 256, 512, 1024, 4096]
BOOTSTRAP_REPS: int = 10000
BOOTSTRAP_SEED: int = 20261230

CANDIDATE_ENCODERS: List[str] = [
    "phikon",
    "conch",
    "densenet121_imagenet",
    "resnet50_imagenet",
    "uni",
]
COMPARISON_PAIRS: List[Tuple[str, str]] = [
    ("phikon", "resnet50_imagenet"),
    ("phikon", "densenet121_imagenet"),
    ("phikon", "conch"),
    ("phikon", "uni"),
    ("conch", "uni"),
]
CORE_STRATEGIES: List[str] = [
    "raw_linear",
    "stain_aug_linear",
    "raw_adapter",
    "stain_aug_adapter",
]

V3_DIR = ROOT_DIR / "artifacts" / "protocol_v3"
AUDIT_DIR = V3_DIR / "audit"
ADAPTER_DIR = V3_DIR / "adapter_reconstruction"
PROTO_A_DIR = V3_DIR / "protocol_a_few_shot"
PROTO_B_DIR = V3_DIR / "protocol_b_few_shot"
STATS_DIR = V3_DIR / "statistics"

V2_PRED_PRIMARY = ROOT_DIR / "artifacts" / "protocol_v2" / "runs" / "20261228_052429_0892c606" / "results" / "patch_predictions.csv"
V2_PRED_BASE = ROOT_DIR / "artifacts" / "protocol_v2" / "results" / "patch_predictions.csv"
V2_ABL_PRIMARY = ROOT_DIR / "artifacts" / "protocol_v2" / "runs" / "20261228_052429_0892c606" / "results" / "ablations_summary.csv"
V2_LOCO_PRIMARY = ROOT_DIR / "artifacts" / "protocol_v2" / "runs" / "20261228_052429_0892c606" / "results" / "loco_results.json"


# ---------------------------------------------------------------------------
# Helpers & Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, object]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0 or not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Invalid probability vector")
    preds = (p >= 0.5).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel())
    both = len(np.unique(y)) == 2
    n = len(y)
    sens = tp / (tp + fn) if (tp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    bal = (sens + spec) / 2.0 if (sens is not None and spec is not None) else None
    auroc = float(roc_auc_score(y, p)) if both else None
    return {
        "n_eval": int(n),
        "accuracy": float((tp + tn) / n),
        "balanced_accuracy": float(bal) if bal is not None else None,
        "auroc": auroc,
        "precision": float(prec) if prec is not None else None,
        "recall": float(sens) if sens is not None else None,
        "sensitivity": float(sens) if sens is not None else None,
        "specificity": float(spec) if spec is not None else None,
        "f1": float(f1) if f1 is not None else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def trainable_param_count(encoder: str, head: str) -> int:
    dim = ENCODER_DIMS[encoder]
    if head == "linear_probe":
        return int(dim + 1)
    if head == "adapter":
        # ResidualAdapterClassifier(in_dim=dim, bottleneck_dim=128):
        # norm1 (2*dim) + down (dim*128+128) + up (128*dim+dim) + res_scale (1) + norm2 (2*dim) + head (dim+1)
        return int(2 * dim + (dim * 128 + 128) + (128 * dim + dim) + 1 + 2 * dim + (dim + 1))
    raise ValueError(f"Unknown head: {head}")


def resolve_raw_cache(enc: str) -> Optional[Path]:
    if enc in ("conch", "uni"):
        hits = sorted((ROOT_DIR / "artifacts" / "protocol_v2" / "features").rglob(f"{enc}/raw.npz"))
        return hits[-1] if hits else None
    p = ROOT_DIR / "artifacts" / "features" / enc / "raw.npz"
    return p if p.is_file() else None


def find_all_feature_caches() -> List[Dict[str, object]]:
    rows = []
    for base in (ROOT_DIR / "artifacts" / "features", ROOT_DIR / "artifacts" / "protocol_v2" / "features"):
        if not base.exists():
            continue
        for npz in sorted(base.rglob("*.npz")):
            meta_p = npz.with_suffix(".json")
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
            rows.append({
                "path": str(npz.relative_to(ROOT_DIR)).replace("\\", "/"),
                "backbone": npz.parent.name,
                "stain_mode": npz.stem,
                "size_bytes": int(npz.stat().st_size),
                "sha256": sha256_file(npz),
                "held_out": meta.get("held_out"),
                "source": meta.get("source", "legacy_or_open"),
                "embedding_dim": meta.get("embedding_dim"),
                "n_patches": meta.get("n_patches"),
            })
    return rows


# ---------------------------------------------------------------------------
# Stage 1: Cache & Manifest Audit
# ---------------------------------------------------------------------------
def run_cache_audit(df: pd.DataFrame) -> Dict[str, object]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_sha = sha256_file(DATA_DIR / "manifest.csv")
    stages_sha = sha256_file(DATA_DIR / "stages.csv")

    all_caches = find_all_feature_caches()
    raw_status: Dict[str, dict] = {}
    for enc in CANDIDATE_ENCODERS:
        p = resolve_raw_cache(enc)
        if p is None:
            raw_status[enc] = {
                "available": False,
                "expected_dim": ENCODER_DIMS[enc],
                "reason": (
                    "Gated model weights exist locally in .gated/UNI (compressed chunks, SHA-256 verified), "
                    "but 1,200-patch pilot embedding extraction has not been run on GPU yet (Phase 2)."
                    if enc == "uni"
                    else f"Raw cache missing for {enc}"
                ),
            }
            continue
        X = read_features(p, df)
        unique_rows = len({r.tobytes() for r in X})
        raw_status[enc] = {
            "available": True,
            "path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "sha256": sha256_file(p),
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "finite": bool(np.isfinite(X).all()),
            "manifest_aligned": True,
            "unique_feature_rows": int(unique_rows),
            "duplicate_feature_rows": int(len(X) - unique_rows),
            "mean_l2_norm": round(float(np.linalg.norm(X, axis=1).mean()), 4),
            "zero_variance_rows": int((X.std(axis=1) <= 0).sum()),
        }

    # Check official_test & loco split integrity
    official = get_official_wilds_indices(df)
    loco_sizes = {str(c): {"train": int(len(get_loco_indices(df, c)[0])), "test": int(len(get_loco_indices(df, c)[1]))} for c in ALL_CENTERS}

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "dataset": "CAMELYON17 balanced pilot (1,200 patches, 5 centres, 43 patient-centre pairs, 50 slides)",
        "study_unit": "patch-level only (0 negative slides in pilot; binary slide-level MIL withheld)",
        "manifest_sha256": manifest_sha,
        "stages_sha256": stages_sha,
        "official_split_counts": {k: int(len(v)) for k, v in official.items()},
        "loco_split_counts": loco_sizes,
        "raw_encoder_status": raw_status,
        "all_discovered_npz_caches": all_caches,
        "available_raw_encoders": [e for e, st in raw_status.items() if st["available"]],
        "missing_raw_encoders": [e for e, st in raw_status.items() if not st["available"]],
    }
    (AUDIT_DIR / "cache_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[Audit] Available raw encoders: {audit['available_raw_encoders']} | Missing: {audit['missing_raw_encoders']}", flush=True)
    return audit


# ---------------------------------------------------------------------------
# Stage 2: Residual Adapter vs Linear Probe Reconstruction (from saved CSVs)
# ---------------------------------------------------------------------------
def run_adapter_reconstruction(df: pd.DataFrame) -> Dict[str, object]:
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(V2_PRED_PRIMARY)
    base_pred = pd.read_csv(V2_PRED_BASE)

    # Verify overlapping 51,840 rows match saved baseline release cleanly
    join_cols = ["protocol", "backbone", "strategy", "seed", "image_id"]
    ov = pred.merge(base_pred, on=join_cols, suffixes=("_v2r", "_base"))
    max_prob_diff = float((ov["probability_v2r"] - ov["probability_base"]).abs().max())
    label_match = bool((ov["label_v2r"] == ov["label_base"]).all())
    if not label_match:
        raise AssertionError("Label mismatch between baseline and expanded v2 prediction files!")

    # Verify every prediction matches manifest image_id -> (label, center)
    m_idx = df.set_index("image_id")
    src = m_idx.loc[pred["image_id"].to_numpy()]
    if not np.array_equal(src["label"].to_numpy(), pred["label"].to_numpy()):
        raise AssertionError("Prediction labels do not match manifest!")
    if not np.array_equal(src["center"].to_numpy(), pred["center"].to_numpy()):
        raise AssertionError("Prediction centres do not match manifest!")

    # Per-(protocol, backbone, strategy, center, seed) exact metrics from raw probabilities
    run_rows = []
    for (proto, bb, strat, c, seed), grp in pred.groupby(["protocol", "backbone", "strategy", "center", "seed"], sort=True):
        m = compute_metrics(grp["label"].to_numpy(), grp["probability"].to_numpy())
        head = "adapter" if strat.endswith("_adapter") else "linear_probe"
        prep = (
            "stain_aug" if strat.startswith("stain_aug")
            else "macenko_norm" if strat.startswith("macenko")
            else "reinhard_norm" if strat.startswith("reinhard")
            else "raw"
        )
        run_rows.append({
            "protocol": proto,
            "backbone": bb,
            "backbone_name": MODEL_REGISTRY[bb]["name"],
            "strategy_id": strat,
            "head": head,
            "preprocessing": prep,
            "trainable_params": trainable_param_count(bb, head),
            "held_out_center": int(c),
            "seed": int(seed),
            **m,
        })
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(ADAPTER_DIR / "reconstructed_runs.csv", index=False)

    # Cross-check against saved ablations_summary.csv (within rounding tolerance)
    abl_ref = pd.read_csv(V2_ABL_PRIMARY)
    max_ref_err = 0.0
    for r in abl_ref.itertuples(index=False):
        sub = runs_df[(runs_df["protocol"] == "official_test") & (runs_df["backbone"] == r.backbone) & (runs_df["strategy_id"] == r.strategy_id)]
        if len(sub) == 0:
            continue
        diff = abs(float(sub["accuracy"].mean()) - float(r.test_c2_acc_mean))
        max_ref_err = max(max_ref_err, diff)
    assert max_ref_err < 0.001, f"Reconstructed official_test accuracy diverges from saved CSV: {max_ref_err}"

    metric_cols = ["accuracy", "balanced_accuracy", "auroc", "precision", "recall", "f1", "sensitivity", "specificity", "fp", "fn"]

    # A. Fixed-split (Protocol A, full training, Centre 2 ONLY) — strictly separated
    off_rows = []
    off_sub = runs_df[runs_df["protocol"] == "official_test"]
    for (bb, strat), grp in off_sub.groupby(["backbone", "strategy_id"], sort=True):
        row = {
            "protocol": "Protocol_A_Fixed_Split",
            "backbone": bb,
            "backbone_name": MODEL_REGISTRY[bb]["name"],
            "strategy_id": strat,
            "head": grp["head"].iloc[0],
            "preprocessing": grp["preprocessing"].iloc[0],
            "is_core_strategy": strat in CORE_STRATEGIES,
            "trainable_params": int(grp["trainable_params"].iloc[0]),
            "n_seeds": int(grp["seed"].nunique()),
            "held_out_center": 2,
            "n_eval": int(grp["n_eval"].iloc[0]),
        }
        for mc in metric_cols:
            vals = grp[mc].dropna().to_numpy(dtype=np.float64)
            row[f"{mc}_mean"] = round(float(vals.mean()), 6)
            row[f"{mc}_sd_seeds"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)
        row["fp_total_across_seeds"] = int(grp["fp"].sum())
        row["fn_total_across_seeds"] = int(grp["fn"].sum())
        off_rows.append(row)
    off_df = pd.DataFrame(off_rows).sort_values(["is_core_strategy", "accuracy_mean"], ascending=[False, False]).reset_index(drop=True)
    off_df.to_csv(ADAPTER_DIR / "fixed_split_summary.csv", index=False)

    # B. Five-centre LOCO (Protocol B, full training): aggregate seeds WITHIN each hospital FIRST
    loco_sub = runs_df[runs_df["protocol"] == "loco"]
    hosp_rows = []
    for (bb, strat, c), grp in loco_sub.groupby(["backbone", "strategy_id", "held_out_center"], sort=True):
        row = {
            "protocol": "Protocol_B_LOCO_5Centre",
            "backbone": bb,
            "backbone_name": MODEL_REGISTRY[bb]["name"],
            "strategy_id": strat,
            "head": grp["head"].iloc[0],
            "preprocessing": grp["preprocessing"].iloc[0],
            "trainable_params": int(grp["trainable_params"].iloc[0]),
            "held_out_center": int(c),
            "n_seeds": int(grp["seed"].nunique()),
            "n_eval": int(grp["n_eval"].iloc[0]),
        }
        for mc in metric_cols:
            vals = grp[mc].dropna().to_numpy(dtype=np.float64)
            row[f"{mc}_mean"] = round(float(vals.mean()), 6)
            row[f"{mc}_sd_seeds"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)
        hosp_rows.append(row)
    hosp_df = pd.DataFrame(hosp_rows)
    hosp_df.to_csv(ADAPTER_DIR / "loco_per_hospital.csv", index=False)

    loco_rows = []
    for (bb, strat), grp in hosp_df.groupby(["backbone", "strategy_id"], sort=True):
        grp = grp.sort_values("held_out_center")
        worst_i = grp["accuracy_mean"].idxmin()
        best_i = grp["accuracy_mean"].idxmax()
        row = {
            "protocol": "Protocol_B_LOCO_5Centre",
            "backbone": bb,
            "backbone_name": MODEL_REGISTRY[bb]["name"],
            "strategy_id": strat,
            "head": grp["head"].iloc[0],
            "preprocessing": grp["preprocessing"].iloc[0],
            "is_core_strategy": strat in CORE_STRATEGIES,
            "trainable_params": int(grp["trainable_params"].iloc[0]),
            "n_hospitals": int(len(grp)),
            "n_seeds": int(grp["n_seeds"].iloc[0]),
            "worst_hospital_id": int(grp.loc[worst_i, "held_out_center"]),
            "worst_hospital_accuracy": round(float(grp.loc[worst_i, "accuracy_mean"]), 6),
            "best_hospital_id": int(grp.loc[best_i, "held_out_center"]),
            "best_hospital_accuracy": round(float(grp.loc[best_i, "accuracy_mean"]), 6),
            "hospital_gap": round(float(grp.loc[best_i, "accuracy_mean"] - grp.loc[worst_i, "accuracy_mean"]), 6),
        }
        for mc in metric_cols:
            vals = grp[f"{mc}_mean"].to_numpy(dtype=np.float64)
            row[f"{mc}_mean"] = round(float(vals.mean()), 6)
            row[f"{mc}_sd_hospitals"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 6)
            row[f"{mc}_mean_seed_sd"] = round(float(grp[f"{mc}_sd_seeds"].mean()), 6)
        row["fp_sum_mean_per_seed"] = round(float(grp["fp_mean"].sum()), 4)
        row["fn_sum_mean_per_seed"] = round(float(grp["fn_mean"].sum()), 4)
        loco_rows.append(row)
    loco_df = pd.DataFrame(loco_rows).sort_values(["worst_hospital_accuracy", "accuracy_mean"], ascending=[False, False]).reset_index(drop=True)
    loco_df.to_csv(ADAPTER_DIR / "loco_summary.csv", index=False)

    # Paired Adapter vs Linear comparison table (within each protocol separately!)
    delta_rows = []
    for bb in sorted(off_df["backbone"].unique()):
        for prep in ("raw", "stain_aug"):
            lin_s, ada_s = f"{prep}_linear", f"{prep}_adapter"
            # Fixed split
            lo = off_df[(off_df["backbone"] == bb) & (off_df["strategy_id"] == lin_s)]
            ao = off_df[(off_df["backbone"] == bb) & (off_df["strategy_id"] == ada_s)]
            if len(lo) == 1 and len(ao) == 1:
                delta_rows.append({
                    "protocol": "Protocol_A_Fixed_Split",
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "preprocessing": prep,
                    "linear_mean_acc": float(lo["accuracy_mean"].iloc[0]),
                    "adapter_mean_acc": float(ao["accuracy_mean"].iloc[0]),
                    "delta_mean_acc": round(float(ao["accuracy_mean"].iloc[0] - lo["accuracy_mean"].iloc[0]), 6),
                    "linear_worst_hosp_acc": None,
                    "adapter_worst_hosp_acc": None,
                    "delta_worst_hosp_acc": None,
                    "linear_gap": None,
                    "adapter_gap": None,
                    "delta_gap": None,
                    "linear_auroc": float(lo["auroc_mean"].iloc[0]),
                    "adapter_auroc": float(ao["auroc_mean"].iloc[0]),
                    "delta_auroc": round(float(ao["auroc_mean"].iloc[0] - lo["auroc_mean"].iloc[0]), 6),
                    "linear_params": int(lo["trainable_params"].iloc[0]),
                    "adapter_params": int(ao["trainable_params"].iloc[0]),
                })
            # LOCO
            ll = loco_df[(loco_df["backbone"] == bb) & (loco_df["strategy_id"] == lin_s)]
            al = loco_df[(loco_df["backbone"] == bb) & (loco_df["strategy_id"] == ada_s)]
            if len(ll) == 1 and len(al) == 1:
                delta_rows.append({
                    "protocol": "Protocol_B_LOCO_5Centre",
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "preprocessing": prep,
                    "linear_mean_acc": float(ll["accuracy_mean"].iloc[0]),
                    "adapter_mean_acc": float(al["accuracy_mean"].iloc[0]),
                    "delta_mean_acc": round(float(al["accuracy_mean"].iloc[0] - ll["accuracy_mean"].iloc[0]), 6),
                    "linear_worst_hosp_acc": float(ll["worst_hospital_accuracy"].iloc[0]),
                    "adapter_worst_hosp_acc": float(al["worst_hospital_accuracy"].iloc[0]),
                    "delta_worst_hosp_acc": round(float(al["worst_hospital_accuracy"].iloc[0] - ll["worst_hospital_accuracy"].iloc[0]), 6),
                    "linear_gap": float(ll["hospital_gap"].iloc[0]),
                    "adapter_gap": float(al["hospital_gap"].iloc[0]),
                    "delta_gap": round(float(al["hospital_gap"].iloc[0] - ll["hospital_gap"].iloc[0]), 6),
                    "linear_auroc": float(ll["auroc_mean"].iloc[0]),
                    "adapter_auroc": float(al["auroc_mean"].iloc[0]),
                    "delta_auroc": round(float(al["auroc_mean"].iloc[0] - ll["auroc_mean"].iloc[0]), 6),
                    "linear_params": int(ll["trainable_params"].iloc[0]),
                    "adapter_params": int(al["trainable_params"].iloc[0]),
                })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(ADAPTER_DIR / "adapter_vs_linear_delta.csv", index=False)

    top_worst = loco_df.iloc[0]
    ver = {
        "source_primary_csv": str(V2_PRED_PRIMARY.relative_to(ROOT_DIR)).replace("\\", "/"),
        "source_primary_sha256": sha256_file(V2_PRED_PRIMARY),
        "source_base_csv": str(V2_PRED_BASE.relative_to(ROOT_DIR)).replace("\\", "/"),
        "source_primary_rows": int(len(pred)),
        "overlap_rows_with_base": int(len(ov)),
        "overlap_max_prob_diff": max_prob_diff,
        "overlap_labels_identical": label_match,
        "max_diff_vs_saved_ablations_csv": max_ref_err,
        "best_worst_hospital_config": {
            "backbone": str(top_worst["backbone"]),
            "strategy_id": str(top_worst["strategy_id"]),
            "mean_accuracy": float(top_worst["accuracy_mean"]),
            "worst_hospital_id": int(top_worst["worst_hospital_id"]),
            "worst_hospital_accuracy": float(top_worst["worst_hospital_accuracy"]),
            "hospital_gap": float(top_worst["hospital_gap"]),
            "is_phikon_adapter": bool(top_worst["backbone"] == "phikon" and top_worst["head"] == "adapter"),
        },
        "note": "Reconstructed strictly from saved prediction probabilities; seeds aggregated inside each hospital before hospital-level summaries.",
    }
    (ADAPTER_DIR / "verification.json").write_text(json.dumps(ver, indent=2), encoding="utf-8")
    print(
        f"[Adapter] Verified {len(pred)} predictions | Best worst-hospital LOCO: "
        f"{top_worst['backbone']} {top_worst['strategy_id']} "
        f"(mean={top_worst['accuracy_mean']*100:.2f}%, worst=C{int(top_worst['worst_hospital_id'])} {top_worst['worst_hospital_accuracy']*100:.2f}%, gap={top_worst['hospital_gap']*100:.2f}pp)",
        flush=True,
    )
    return ver


# ---------------------------------------------------------------------------
# Stage 3: Expanded 10-Seed Few-Shot Runs (Protocol A & Protocol B)
# ---------------------------------------------------------------------------
def verify_support(df: pd.DataFrame, sup_idx: np.ndarray, tr_pool: np.ndarray, te_idx: np.ndarray, k: int, held_out_center: Optional[int]) -> dict:
    assert len(sup_idx) == 2 * k, f"Expected {2*k} support samples, got {len(sup_idx)}"
    assert len(set(sup_idx.tolist())) == len(sup_idx), "Duplicate support index"
    assert set(sup_idx.tolist()).issubset(set(tr_pool.tolist())), "Support outside train pool"
    sdf, tdf = df.iloc[sup_idx], df.iloc[te_idx]
    assert int((sdf["label"] == 0).sum()) == k and int((sdf["label"] == 1).sum()) == k, "Imbalanced support"
    if held_out_center is not None:
        assert not (sdf["center"] == held_out_center).any(), "Held-out centre leaked into support"
    assert not (set(sdf["image_id"]) & set(tdf["image_id"])), "image_id overlap"
    assert not (set(sdf["slide_uid"]) & set(tdf["slide_uid"])), "slide_uid overlap"
    sp = set(zip(sdf["center"].tolist(), sdf["patient"].tolist()))
    tp = set(zip(tdf["center"].tolist(), tdf["patient"].tolist()))
    assert not (sp & tp), "(center, patient) overlap"
    return {
        "n_support": int(len(sup_idx)),
        "n_pos": int(k),
        "n_neg": int(k),
        "n_unique_patients": int(len(sp)),
        "n_unique_slides": int(sdf["slide_uid"].nunique()),
        "n_unique_centres": int(sdf["center"].nunique()),
        "support_centre_counts": {str(int(c)): int(v) for c, v in sdf["center"].value_counts().sort_index().items()},
    }


def run_few_shot_protocol(
    df: pd.DataFrame,
    protocol_id: str,
    out_dir: Path,
    encoders: List[str],
    centres: List[int],
    k_values: List[int],
    seeds: List[int],
    resume: bool = True,
    is_protocol_a: bool = False,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Load validated features once per encoder (compact RAM: ~3-10 MB each)
    feats: Dict[str, np.ndarray] = {}
    cache_hashes: Dict[str, str] = {}
    for enc in encoders:
        p = resolve_raw_cache(enc)
        if p is None:
            continue
        feats[enc] = read_features(p, df)
        cache_hashes[enc] = sha256_file(p)

    active_encs = list(feats.keys())
    official = get_official_wilds_indices(df)
    folds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if is_protocol_a:
        # Fixed split: 581 train patches -> Centre 2 (240 test patches)
        tr_a, te_a = official["train"], official["test"]
        assert len(tr_a) == 581 and len(te_a) == 240
        verify_no_leakage(df, tr_a, te_a)
        folds[2] = (tr_a, te_a)
        centres = [2]
    else:
        for c in centres:
            tr_c, te_c = get_loco_indices(df, c)
            assert len(tr_c) == 960 and len(te_c) == 240
            folds[c] = (tr_c, te_c)

    # Pre-generate & audit identical nested support sets across ALL encoders
    support_map: Dict[Tuple[int, int, int], np.ndarray] = {}
    support_records: List[dict] = []
    for c in centres:
        tr_pool, te_idx = folds[c]
        for seed in seeds:
            prev_ids: set = set()
            for k in sorted(k_values):
                sup_idx = build_nested_support(df, tr_pool, k, seed)
                audit = verify_support(df, sup_idx, tr_pool, te_idx, k, held_out_center=c)
                cur_ids = set(df.iloc[sup_idx]["image_id"].astype(int).tolist())
                assert prev_ids.issubset(cur_ids), f"Nestedness violated: {protocol_id} C{c} s={seed} K={k}"
                prev_ids = cur_ids
                support_map[(c, k, seed)] = sup_idx
                support_records.append({
                    "protocol": protocol_id,
                    "held_out_center": int(c),
                    "k": int(k),
                    "seed": int(seed),
                    "support_image_ids": df.iloc[sup_idx]["image_id"].astype(int).tolist(),
                    "support_labels": df.iloc[sup_idx]["label"].astype(int).tolist(),
                    "support_centers": df.iloc[sup_idx]["center"].astype(int).tolist(),
                    **audit,
                })

    runs_path = out_dir / "runs.csv"
    preds_path = out_dir / "predictions.csv.gz"
    done_keys: set = set()
    run_rows: List[dict] = []
    pred_chunks: List[pd.DataFrame] = []

    if resume and runs_path.exists() and preds_path.exists():
        prev_r = pd.read_csv(runs_path)
        prev_p = pd.read_csv(preds_path)
        run_rows = prev_r.to_dict("records")
        pred_chunks.append(prev_p)
        done_keys = set(zip(prev_r["backbone"].astype(str), prev_r["held_out_center"].astype(int), prev_r["k"].astype(int), prev_r["seed"].astype(int)))
        print(f"  [{protocol_id}] Resuming from {len(done_keys)} completed runs", flush=True)

    y_all = df["label"].to_numpy(dtype=np.int64)
    total_expected = len(active_encs) * len(centres) * len(k_values) * len(seeds)
    sup_lookup = {(r["held_out_center"], r["k"], r["seed"]): r for r in support_records}
    failed: List[dict] = []
    warning_count = 0

    with threadpool_limits(limits=1):
        for enc in active_encs:
            X_enc = feats[enc]
            enc_added = 0
            for c in centres:
                _, te_idx = folds[c]
                X_te = X_enc[te_idx]
                y_te = y_all[te_idx]
                te_ids = df.iloc[te_idx]["image_id"].astype(int).to_numpy()
                te_pat = df.iloc[te_idx]["patient"].astype(int).to_numpy()
                te_slide = df.iloc[te_idx]["slide_uid"].astype(str).to_numpy()
                for k in sorted(k_values):
                    for seed in seeds:
                        key = (enc, int(c), int(k), int(seed))
                        if key in done_keys:
                            continue
                        sup_idx = support_map[(c, k, seed)]
                        sup_info = sup_lookup[(c, k, seed)]
                        run_id = f"{protocol_id}_{enc}_c{c}_k{k}_s{seed}"
                        try:
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always", ConvergenceWarning)
                                bundle = train_linear_probe(X_enc[sup_idx], y_all[sup_idx], seed=seed, C=0.5, max_iter=1000)
                                probs = bundle.predict_proba(X_te)
                            c_warns = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
                            warning_count += len(c_warns)
                            m = compute_metrics(y_te, probs)
                            run_rows.append({
                                "run_id": run_id,
                                "protocol": protocol_id,
                                "backbone": enc,
                                "backbone_name": MODEL_REGISTRY[enc]["name"],
                                "strategy_id": "raw_linear",
                                "scaler_fit_on": "2K_support_only",
                                "held_out_center": int(c),
                                "k": int(k),
                                "seed": int(seed),
                                "n_train": int(2 * k),
                                "n_support_patients": int(sup_info["n_unique_patients"]),
                                "n_support_slides": int(sup_info["n_unique_slides"]),
                                "n_support_centres": int(sup_info["n_unique_centres"]),
                                "converged": len(c_warns) == 0,
                                "status": "completed",
                                **m,
                            })
                            pred_chunks.append(pd.DataFrame({
                                "run_id": run_id,
                                "backbone": enc,
                                "held_out_center": int(c),
                                "k": int(k),
                                "seed": int(seed),
                                "image_id": te_ids,
                                "patient": te_pat,
                                "slide_uid": te_slide,
                                "label": y_te,
                                "probability": probs.astype(np.float32),
                            }))
                            done_keys.add(key)
                            enc_added += 1
                        except Exception as exc:
                            failed.append({"run_id": run_id, "error": str(exc)})
            if enc_added > 0:
                pd.DataFrame(run_rows).drop_duplicates("run_id", keep="last").to_csv(runs_path, index=False)
                pd.concat(pred_chunks, ignore_index=True).drop_duplicates(["run_id", "image_id"], keep="last").to_csv(
                    preds_path, index=False, compression="gzip"
                )
            print(f"  [{protocol_id}] {enc:20s}: {len(done_keys)}/{total_expected} runs saved ({time.time()-t0:.1f}s)", flush=True)

    runs_df = pd.DataFrame(run_rows).drop_duplicates("run_id", keep="last").sort_values(
        ["backbone", "held_out_center", "k", "seed"]
    ).reset_index(drop=True)
    runs_df.to_csv(runs_path, index=False)
    (out_dir / "support_sets.json").write_text(json.dumps(support_records, indent=2), encoding="utf-8")

    # Verify independent recomputation on predictions
    preds_df = pd.read_csv(preds_path).drop_duplicates(["run_id", "image_id"], keep="last")
    assert len(runs_df) == total_expected, f"{protocol_id}: expected {total_expected} runs, got {len(runs_df)}"
    assert len(preds_df) == total_expected * 240, f"{protocol_id}: expected {total_expected*240} preds, got {len(preds_df)}"

    # Check exact agreement on a deterministic audit sample (and full check!)
    max_acc_err = 0.0
    max_auc_err = 0.0
    grp_map = runs_df.set_index("run_id")
    for rid, g in preds_df.groupby("run_id", sort=False):
        m = compute_metrics(g["label"].to_numpy(), g["probability"].to_numpy())
        max_acc_err = max(max_acc_err, abs(m["accuracy"] - float(grp_map.loc[rid, "accuracy"])))
        max_auc_err = max(max_auc_err, abs(m["auroc"] - float(grp_map.loc[rid, "auroc"])))
    assert max_acc_err < 1e-6 and max_auc_err < 1e-6, f"Metric mismatch: acc={max_acc_err}, auc={max_auc_err}"

    meta = {
        "protocol_id": protocol_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "encoders": active_encs,
        "unavailable_encoders": [e for e in encoders if e not in active_encs],
        "centres": centres,
        "k_values": sorted(k_values),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "n_expected_runs": int(total_expected),
        "n_completed_runs": int(len(runs_df)),
        "n_predictions": int(len(preds_df)),
        "failed_runs": failed,
        "convergence_warnings": int(warning_count),
        "max_recomputed_acc_error": max_acc_err,
        "max_recomputed_auroc_error": max_auc_err,
        "feature_cache_sha256": cache_hashes,
        "all_leakage_checks_passed": True,
        "identical_support_sets_across_encoders": True,
        "nested_supports_verified": True,
        "scaler_fitted_on_2k_only": True,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Stage 4: 10,000-Rep Hierarchical/Cluster Bootstrap CIs & Paired Wilcoxon
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(d: np.ndarray, n_boot: int, rng: np.random.Generator) -> Tuple[float, float]:
    n = len(d)
    if n <= 1:
        return (float(d[0]), float(d[0])) if n == 1 else (float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def rank_biserial_and_dz(d: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (None, None)
    sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    dz = float(d.mean() / sd) if sd > 0 else None
    nz = d[d != 0.0]
    if len(nz) == 0:
        return (0.0, dz)
    ranks = stats.rankdata(np.abs(nz))
    w_pos = float(ranks[nz > 0].sum())
    w_neg = float(ranks[nz < 0].sum())
    denom = w_pos + w_neg
    rb = (w_pos - w_neg) / denom if denom > 0 else 0.0
    return (float(rb), dz)


def safe_wilcoxon(d: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    nz = d[np.isfinite(d) & (d != 0.0)]
    if len(nz) == 0:
        return (0.0, 1.0)
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact" if len(nz) <= 25 else "auto")
    return (float(res.statistic), float(res.pvalue))


def holm_adjust(pvals: List[Optional[float]]) -> List[Optional[float]]:
    idx = [(i, p) for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    if not idx:
        return out
    idx.sort(key=lambda x: x[1])
    m = len(idx)
    running = 0.0
    for r, (orig_i, p) in enumerate(idx):
        adj = min(1.0, (m - r) * p)
        running = max(running, adj)
        out[orig_i] = running
    return out


def compute_patient_accuracy_matrix(preds_df: pd.DataFrame) -> Dict[Tuple[str, int, int], np.ndarray]:
    """Return per-(backbone, center, k) array of shape [n_patients, 2] holding (correct_sum, n_obs) summed across seeds."""
    dfp = preds_df.copy()
    dfp["correct"] = ((dfp["probability"] >= 0.5).astype(np.int64) == dfp["label"].astype(np.int64)).astype(np.int64)
    out: Dict[Tuple[str, int, int], np.ndarray] = {}
    for (bb, c, k), g in dfp.groupby(["backbone", "held_out_center", "k"], sort=False):
        agg = g.groupby("patient")["correct"].agg(["sum", "size"]).to_numpy(dtype=np.float64)
        out[(str(bb), int(c), int(k))] = agg
    return out


def run_statistical_analysis(n_boot: int = BOOTSTRAP_REPS, boot_seed: int = BOOTSTRAP_SEED) -> Dict[str, object]:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(boot_seed)

    ra = pd.read_csv(PROTO_A_DIR / "runs.csv")
    rb = pd.read_csv(PROTO_B_DIR / "runs.csv")
    pa = pd.read_csv(PROTO_A_DIR / "predictions.csv.gz")
    pb = pd.read_csv(PROTO_B_DIR / "predictions.csv.gz")

    pat_a = compute_patient_accuracy_matrix(pa)
    pat_b = compute_patient_accuracy_matrix(pb)

    active_encs = sorted(rb["backbone"].unique().tolist(), key=lambda x: CANDIDATE_ENCODERS.index(x))
    k_vals = sorted(rb["k"].unique().tolist())

    # 1. Protocol A summary (fixed split, Centre 2 ONLY — seed uncertainty vs C2 patient uncertainty)
    proto_a_rows = []
    for enc in active_encs:
        for k in k_vals:
            sub = ra[(ra["backbone"] == enc) & (ra["k"] == k)].sort_values("seed")
            accs = sub["accuracy"].to_numpy(dtype=np.float64)
            aucs = sub["auroc"].to_numpy(dtype=np.float64)
            f1s = sub["f1"].dropna().to_numpy(dtype=np.float64)
            s_lo, s_hi = paired_bootstrap_ci(accs, n_boot, rng)
            au_lo, au_hi = paired_bootstrap_ci(aucs, n_boot, rng)
            # Within-C2 patient-cluster bootstrap (preserves all patches per patient together)
            pmat = pat_a[(enc, 2, k)]
            n_p = len(pmat)
            p_idx = rng.integers(0, n_p, size=(n_boot, n_p))
            p_accs = pmat[p_idx, 0].sum(axis=1) / pmat[p_idx, 1].sum(axis=1)
            pat_lo, pat_hi = np.percentile(p_accs, [2.5, 97.5])
            proto_a_rows.append({
                "protocol": "Protocol_A_Fixed_Split",
                "backbone": enc,
                "backbone_name": MODEL_REGISTRY[enc]["name"],
                "k": int(k),
                "n_train": int(2 * k),
                "n_seeds": int(len(accs)),
                "n_eval_patches": 240,
                "n_eval_patients": int(n_p),
                "accuracy_mean": round(float(accs.mean()), 6),
                "accuracy_sd_seeds": round(float(accs.std(ddof=1)), 6),
                "acc_ci95_lo_seed_boot": round(s_lo, 6),
                "acc_ci95_hi_seed_boot": round(s_hi, 6),
                "acc_ci95_lo_c2_patient_boot": round(float(pat_lo), 6),
                "acc_ci95_hi_c2_patient_boot": round(float(pat_hi), 6),
                "auroc_mean": round(float(aucs.mean()), 6),
                "auroc_sd_seeds": round(float(aucs.std(ddof=1)), 6),
                "auroc_ci95_lo_seed_boot": round(au_lo, 6),
                "auroc_ci95_hi_seed_boot": round(au_hi, 6),
                "f1_mean": round(float(f1s.mean()), 6) if len(f1s) else None,
                "bootstrap_reps": int(n_boot),
                "bootstrap_seed": int(boot_seed),
                "uncertainty_note": "Single held-out hospital (C2). Seed CI measures training-draw variability; patient CI resamples 9 C2 patients. Neither estimates cross-hospital variance.",
            })
    proto_a_df = pd.DataFrame(proto_a_rows)
    proto_a_df.to_csv(STATS_DIR / "protocol_a_summary_ci.csv", index=False)

    # 2. Protocol B hospital-specific summary (10 seeds per hospital)
    hosp_b_rows = []
    for enc in active_encs:
        for c in ALL_CENTERS:
            for k in k_vals:
                sub = rb[(rb["backbone"] == enc) & (rb["held_out_center"] == c) & (rb["k"] == k)].sort_values("seed")
                accs = sub["accuracy"].to_numpy(dtype=np.float64)
                aucs = sub["auroc"].to_numpy(dtype=np.float64)
                s_lo, s_hi = paired_bootstrap_ci(accs, n_boot, rng)
                pmat = pat_b[(enc, c, k)]
                n_p = len(pmat)
                p_idx = rng.integers(0, n_p, size=(n_boot, n_p))
                p_accs = pmat[p_idx, 0].sum(axis=1) / pmat[p_idx, 1].sum(axis=1)
                pat_lo, pat_hi = np.percentile(p_accs, [2.5, 97.5])
                hosp_b_rows.append({
                    "protocol": "Protocol_B_LOCO_5Centre",
                    "backbone": enc,
                    "backbone_name": MODEL_REGISTRY[enc]["name"],
                    "held_out_center": int(c),
                    "k": int(k),
                    "n_seeds": int(len(accs)),
                    "n_patients": int(n_p),
                    "accuracy_mean": round(float(accs.mean()), 6),
                    "accuracy_sd_seeds": round(float(accs.std(ddof=1)), 6),
                    "acc_ci95_lo_seed_boot": round(s_lo, 6),
                    "acc_ci95_hi_seed_boot": round(s_hi, 6),
                    "acc_ci95_lo_patient_boot": round(float(pat_lo), 6),
                    "acc_ci95_hi_patient_boot": round(float(pat_hi), 6),
                    "auroc_mean": round(float(aucs.mean()), 6),
                    "auroc_sd_seeds": round(float(aucs.std(ddof=1)), 6),
                    "f1_mean": round(float(sub["f1"].dropna().mean()), 6),
                    "fp_mean": round(float(sub["fp"].mean()), 4),
                    "fn_mean": round(float(sub["fn"].mean()), 4),
                })
    hosp_b_df = pd.DataFrame(hosp_b_rows)
    hosp_b_df.to_csv(STATS_DIR / "protocol_b_hospital_summary.csv", index=False)

    # 3. Protocol B macro summary with hierarchical, hospital-cluster, patient-cluster & seed bootstraps
    proto_b_rows = []
    for enc in active_encs:
        for k in k_vals:
            sub = rb[(rb["backbone"] == enc) & (rb["k"] == k)].sort_values(["held_out_center", "seed"])
            # Matrix shape [5 hospitals, 10 seeds]
            acc_mat = sub.pivot(index="held_out_center", columns="seed", values="accuracy").to_numpy(dtype=np.float64)
            auc_mat = sub.pivot(index="held_out_center", columns="seed", values="auroc").to_numpy(dtype=np.float64)
            hosp_acc = acc_mat.mean(axis=1)  # 5 hospital means
            hosp_auc = auc_mat.mean(axis=1)
            seed_macro_acc = acc_mat.mean(axis=0)  # 10 seed means across 5 hospitals
            seed_macro_auc = auc_mat.mean(axis=0)

            n_h, n_s = acc_mat.shape
            # (a) Hospital-cluster bootstrap (resamples 5 hospitals, keeping seed mean)
            h_idx = rng.integers(0, n_h, size=(n_boot, n_h))
            hb_means = hosp_acc[h_idx].mean(axis=1)
            hb_lo, hb_hi = np.percentile(hb_means, [2.5, 97.5])
            hb_auc_lo, hb_auc_hi = np.percentile(hosp_auc[h_idx].mean(axis=1), [2.5, 97.5])

            # (b) Hospital-level Student-t 95% CI (df = n_h - 1 = 4)
            t_crit = float(stats.t.ppf(0.975, df=n_h - 1))
            se_h = float(hosp_acc.std(ddof=1) / math.sqrt(n_h))
            ht_lo, ht_hi = float(hosp_acc.mean() - t_crit * se_h), float(hosp_acc.mean() + t_crit * se_h)

            # (c) Hierarchical 2-stage bootstrap (stage 1: resample hospitals; stage 2: resample seeds within drawn hospital)
            s_idx = rng.integers(0, n_s, size=(n_boot, n_h, n_s))
            hier_vals = acc_mat[h_idx[:, :, None], s_idx].mean(axis=(1, 2))
            hier_lo, hier_hi = np.percentile(hier_vals, [2.5, 97.5])

            # (d) Seed-draw bootstrap (conditional on fixed 5 hospitals)
            sb_lo, sb_hi = paired_bootstrap_ci(seed_macro_acc, n_boot, rng)
            sb_auc_lo, sb_auc_hi = paired_bootstrap_ci(seed_macro_auc, n_boot, rng)

            # (e) Patient-cluster bootstrap stratified by hospital (resamples patients within each of 5 hospitals)
            pat_macro = np.zeros(n_boot, dtype=np.float64)
            for c in ALL_CENTERS:
                pmat = pat_b[(enc, c, k)]
                n_p = len(pmat)
                p_idx = rng.integers(0, n_p, size=(n_boot, n_p))
                pat_macro += (pmat[p_idx, 0].sum(axis=1) / pmat[p_idx, 1].sum(axis=1)) / n_h
            patb_lo, patb_hi = np.percentile(pat_macro, [2.5, 97.5])

            worst_c = int(np.argmin(hosp_acc))
            best_c = int(np.argmax(hosp_acc))
            proto_b_rows.append({
                "protocol": "Protocol_B_LOCO_5Centre",
                "backbone": enc,
                "backbone_name": MODEL_REGISTRY[enc]["name"],
                "k": int(k),
                "n_train": int(2 * k),
                "n_hospitals": int(n_h),
                "n_seeds": int(n_s),
                "n_total_runs": int(len(sub)),
                "macro_accuracy_mean": round(float(hosp_acc.mean()), 6),
                "sd_between_hospitals": round(float(hosp_acc.std(ddof=1)), 6),
                "mean_within_hospital_seed_sd": round(float(acc_mat.std(axis=1, ddof=1).mean()), 6),
                "acc_ci95_lo_hierarchical_boot": round(float(hier_lo), 6),
                "acc_ci95_hi_hierarchical_boot": round(float(hier_hi), 6),
                "acc_ci95_lo_hospital_boot": round(float(hb_lo), 6),
                "acc_ci95_hi_hospital_boot": round(float(hb_hi), 6),
                "acc_ci95_lo_hospital_t": round(ht_lo, 6),
                "acc_ci95_hi_hospital_t": round(ht_hi, 6),
                "acc_ci95_lo_patient_boot": round(float(patb_lo), 6),
                "acc_ci95_hi_patient_boot": round(float(patb_hi), 6),
                "acc_ci95_lo_seed_boot": round(sb_lo, 6),
                "acc_ci95_hi_seed_boot": round(sb_hi, 6),
                "macro_auroc_mean": round(float(hosp_auc.mean()), 6),
                "auroc_sd_between_hospitals": round(float(hosp_auc.std(ddof=1)), 6),
                "auroc_ci95_lo_hospital_boot": round(float(hb_auc_lo), 6),
                "auroc_ci95_hi_hospital_boot": round(float(hb_auc_hi), 6),
                "auroc_ci95_lo_seed_boot": round(sb_auc_lo, 6),
                "auroc_ci95_hi_seed_boot": round(sb_auc_hi, 6),
                "macro_f1_mean": round(float(sub["f1"].dropna().mean()), 6),
                "worst_hospital_id": worst_c,
                "worst_hospital_accuracy": round(float(hosp_acc[worst_c]), 6),
                "best_hospital_id": best_c,
                "best_hospital_accuracy": round(float(hosp_acc[best_c]), 6),
                "hospital_gap": round(float(hosp_acc[best_c] - hosp_acc[worst_c]), 6),
                "bootstrap_reps": int(n_boot),
                "bootstrap_seed": int(boot_seed),
            })
    proto_b_df = pd.DataFrame(proto_b_rows)
    proto_b_df.to_csv(STATS_DIR / "protocol_b_summary_ci.csv", index=False)

    # 4. Seed variability table (both protocols, clearly labelled)
    sv_rows = []
    for enc in active_encs:
        for k in k_vals:
            sa = ra[(ra["backbone"] == enc) & (ra["k"] == k)]["accuracy"].to_numpy(dtype=np.float64)
            sv_rows.append({
                "protocol": "Protocol_A_Fixed_Split",
                "backbone": enc,
                "backbone_name": MODEL_REGISTRY[enc]["name"],
                "k": int(k),
                "n_seeds": int(len(sa)),
                "mean_acc": round(float(sa.mean()), 6),
                "sd_across_seeds": round(float(sa.std(ddof=1)), 6),
                "min_seed_acc": round(float(sa.min()), 6),
                "max_seed_acc": round(float(sa.max()), 6),
                "seed_range": round(float(sa.max() - sa.min()), 6),
                "iqr_seeds": round(float(np.percentile(sa, 75) - np.percentile(sa, 25)), 6),
            })
            sb = rb[(rb["backbone"] == enc) & (rb["k"] == k)].groupby("seed")["accuracy"].mean().to_numpy(dtype=np.float64)
            w_sd = rb[(rb["backbone"] == enc) & (rb["k"] == k)].groupby("held_out_center")["accuracy"].std(ddof=1).mean()
            sv_rows.append({
                "protocol": "Protocol_B_LOCO_5Centre",
                "backbone": enc,
                "backbone_name": MODEL_REGISTRY[enc]["name"],
                "k": int(k),
                "n_seeds": int(len(sb)),
                "mean_acc": round(float(sb.mean()), 6),
                "sd_across_seeds": round(float(sb.std(ddof=1)), 6),
                "mean_within_hospital_seed_sd": round(float(w_sd), 6),
                "min_seed_acc": round(float(sb.min()), 6),
                "max_seed_acc": round(float(sb.max()), 6),
                "seed_range": round(float(sb.max() - sb.min()), 6),
                "iqr_seeds": round(float(np.percentile(sb, 75) - np.percentile(sb, 25)), 6),
            })
    pd.DataFrame(sv_rows).to_csv(STATS_DIR / "seed_variability.csv", index=False)

    # 5. Paired Wilcoxon Signed-Rank Tests + Holm-Bonferroni within each (protocol, pairing_unit, k, metric) family
    def build_pair_family(protocol_name: str, pairing_unit: str, df_src: pd.DataFrame, group_col: str, metric: str, k: int) -> List[dict]:
        fam_rows = []
        pvals = []
        for enc_a, enc_b in COMPARISON_PAIRS:
            if enc_a not in active_encs or enc_b not in active_encs:
                fam_rows.append({
                    "protocol": protocol_name,
                    "pairing_unit": pairing_unit,
                    "metric": metric,
                    "k": int(k),
                    "encoder_a": enc_a,
                    "encoder_b": enc_b,
                    "status": "unavailable_missing_cache",
                    "n_valid_pairs": 0,
                    "n_nonzero_pairs": 0,
                    "mean_diff_a_minus_b": None,
                    "median_diff_a_minus_b": None,
                    "cohens_dz": None,
                    "rank_biserial_r": None,
                    "wilcoxon_stat": None,
                    "p_raw": None,
                    "p_holm": None,
                    "ci95_lo_paired_boot": None,
                    "ci95_hi_paired_boot": None,
                    "wins_a": None,
                    "ties": None,
                    "wins_b": None,
                    "interpretation": f"Unavailable in Phase 1: {enc_b if enc_b not in active_encs else enc_a} raw embedding cache pending Phase 2 GPU extraction.",
                })
                pvals.append(None)
                continue

            sa = df_src[(df_src["backbone"] == enc_a) & (df_src["k"] == k)].groupby(group_col)[metric].mean()
            sb = df_src[(df_src["backbone"] == enc_b) & (df_src["k"] == k)].groupby(group_col)[metric].mean()
            common = sa.index.intersection(sb.index)
            d = (sa.loc[common] - sb.loc[common]).to_numpy(dtype=np.float64)
            stat_v, p_raw = safe_wilcoxon(d)
            rb_r, dz = rank_biserial_and_dz(d)
            lo, hi = paired_bootstrap_ci(d, n_boot, rng)
            wins_a = int((d > 0).sum())
            ties = int((d == 0).sum())
            wins_b = int((d < 0).sum())
            fam_rows.append({
                "protocol": protocol_name,
                "pairing_unit": pairing_unit,
                "metric": metric,
                "k": int(k),
                "encoder_a": enc_a,
                "encoder_b": enc_b,
                "status": "evaluated",
                "n_valid_pairs": int(len(d)),
                "n_nonzero_pairs": int((d != 0).sum()),
                "mean_diff_a_minus_b": round(float(d.mean()), 6),
                "median_diff_a_minus_b": round(float(np.median(d)), 6),
                "cohens_dz": round(dz, 4) if dz is not None else None,
                "rank_biserial_r": round(rb_r, 4) if rb_r is not None else None,
                "wilcoxon_stat": round(stat_v, 4) if stat_v is not None else None,
                "p_raw": round(p_raw, 6) if p_raw is not None else None,
                "p_holm": None,
                "ci95_lo_paired_boot": round(lo, 6),
                "ci95_hi_paired_boot": round(hi, 6),
                "wins_a": wins_a,
                "ties": ties,
                "wins_b": wins_b,
                "interpretation": "",
            })
            pvals.append(p_raw)

        adj = holm_adjust(pvals)
        for row, pa_v in zip(fam_rows, adj):
            if row["status"] != "evaluated":
                continue
            row["p_holm"] = round(pa_v, 6) if pa_v is not None else None
            direction = f"{row['encoder_a']} > {row['encoder_b']}" if row["mean_diff_a_minus_b"] > 0 else f"{row['encoder_b']} > {row['encoder_a']}" if row["mean_diff_a_minus_b"] < 0 else "tie"
            if pairing_unit == "hospital_mean_n5":
                row["interpretation"] = (
                    f"{direction} (mean Δ={row['mean_diff_a_minus_b']*100:+.2f} pp, {row['wins_a']}/5 hospitals); "
                    f"exact two-sided Wilcoxon on n=5 cannot yield p<0.05 (min=0.0625)."
                )
            else:
                sig = "Holm p<0.05 (conditional on fixed hospital(s))" if pa_v < 0.05 else "not significant after Holm correction"
                row["interpretation"] = f"{direction} (mean Δ={row['mean_diff_a_minus_b']*100:+.2f} pp); {sig}; exploratory w.r.t. hospital population."
        return fam_rows

    wilcox_rows: List[dict] = []
    for k in k_vals:
        for metric in ("accuracy", "auroc"):
            wilcox_rows.extend(build_pair_family("Protocol_B_LOCO_5Centre", "hospital_mean_n5", rb, "held_out_center", metric, k))
            wilcox_rows.extend(build_pair_family("Protocol_B_LOCO_5Centre", "seed_macro_n10_exploratory", rb, "seed", metric, k))
            wilcox_rows.extend(build_pair_family("Protocol_A_Fixed_Split", "seed_c2_n10_exploratory", ra, "seed", metric, k))
    wilcox_df = pd.DataFrame(wilcox_rows)
    wilcox_df.to_csv(STATS_DIR / "wilcoxon_paired_tests.csv", index=False)

    stat_meta = {
        "bootstrap_reps": int(n_boot),
        "bootstrap_seed": int(boot_seed),
        "holm_correction_family": "(protocol, pairing_unit, k, metric) across available predefined comparison pairs",
        "min_exact_wilcoxon_p_n5": 0.0625,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "active_encoders": active_encs,
        "comparison_pairs_requested": [list(p) for p in COMPARISON_PAIRS],
    }
    (STATS_DIR / "statistics_metadata.json").write_text(json.dumps(stat_meta, indent=2), encoding="utf-8")
    print(f"[Stats] Completed {n_boot:,}-rep hierarchical/cluster bootstraps & Holm-corrected Wilcoxon tests -> {STATS_DIR}", flush=True)
    return stat_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="PathShift MD6 Protocol v3 (Phase 1) Runner")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test (K=1,2, seed=42, phikon)")
    parser.add_argument("--audit", action="store_true", help="Run Stage 1 cache & manifest audit")
    parser.add_argument("--adapter", action="store_true", help="Run Stage 2 residual adapter reconstruction")
    parser.add_argument("--few-shot", action="store_true", help="Run Stage 3 10-seed Protocol A & B few-shot experiments")
    parser.add_argument("--stats", action="store_true", help="Run Stage 4 10,000-rep bootstrap CIs & Wilcoxon tests")
    parser.add_argument("--all", action="store_true", help="Run all Stages 1-4")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from saved incremental checkpoints")
    parser.add_argument("--no-resume", action="store_true", help="Ignore prior checkpoints")
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_REPS)
    args = parser.parse_args()

    resume = not args.no_resume
    df = load_manifest()

    if args.smoke:
        print("=== Running Protocol v3 Smoke Test ===", flush=True)
        smk_dir = V3_DIR / "_smoke_test"
        res = run_few_shot_protocol(
            df, "smoke_b", smk_dir, ["phikon"], [0, 1], [1, 2], [42], resume=False, is_protocol_a=False
        )
        print(f"Smoke test PASSED: {res['n_completed_runs']} runs, max_acc_err={res['max_recomputed_acc_error']}", flush=True)
        import shutil
        shutil.rmtree(smk_dir, ignore_errors=True)
        return

    do_all = args.all or not (args.audit or args.adapter or args.few_shot or args.stats)
    if do_all or args.audit:
        run_cache_audit(df)
    if do_all or args.adapter:
        run_adapter_reconstruction(df)
    if do_all or args.few_shot:
        run_few_shot_protocol(
            df, "protocol_a_fixed_split", PROTO_A_DIR, CANDIDATE_ENCODERS, [2], FEW_SHOT_K_VALUES, SEEDS_10,
            resume=resume, is_protocol_a=True,
        )
        run_few_shot_protocol(
            df, "protocol_b_loco_5centre", PROTO_B_DIR, CANDIDATE_ENCODERS, ALL_CENTERS, FEW_SHOT_K_VALUES, SEEDS_10,
            resume=resume, is_protocol_a=False,
        )
    if do_all or args.stats:
        run_statistical_analysis(n_boot=args.n_boot, boot_seed=BOOTSTRAP_SEED)


if __name__ == "__main__":
    main()
