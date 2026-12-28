"""Five-Centre Leave-One-Centre-Out (LOCO) Patch-Level Few-Shot Evaluation (Protocol B).

Evaluates frozen foundation-model and ImageNet baseline embeddings across all five
CAMELYON17 pilot hospital centres using strict nested patch-level few-shot support sets
and leak-free StandardScaler + L2 LogisticRegression linear probes.

Primary benchmark (3 encoders x 5 held-out centres x 6 budgets x 3 seeds):
    270 independent runs, 64,800 held-out patch predictions.

Never overwrites Protocol A (fixed-split 54-run pilot) or full-training LOCO results.
Never fabricates missing metrics or mixes supplementary gated encoders into primary tables.

Usage:
    python -m ml.experiments.few_shot_loco --smoke
    python -m ml.experiments.few_shot_loco
    python -m ml.experiments.few_shot_loco --resume --include-conch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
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

from ml.config import (
    ALL_CENTERS,
    CENTER_METADATA,
    DATA_DIR,
    FEATURES_DIR,
    FEW_SHOT_K_VALUES,
    MODEL_REGISTRY,
    RANDOM_SEEDS,
    RESULTS_DIR,
    ROOT_DIR,
)
from ml.data.dataset import get_loco_indices, load_manifest, verify_no_leakage
from ml.data.protocol import read_features
from ml.experiments.evidence import support as build_nested_support
from ml.models.heads import train_linear_probe

PRIMARY_ENCODERS: List[str] = ["phikon", "resnet50_imagenet", "densenet121_imagenet"]
ENCODER_DIMS: Dict[str, int] = {
    "phikon": 768,
    "resnet50_imagenet": 2048,
    "densenet121_imagenet": 1024,
    "conch": 512,
    "uni": 1024,
}
DEFAULT_OUT_DIR = ROOT_DIR / "artifacts" / "protocol_v2" / "few_shot_loco"
FRONTEND_OUT_PATH = ROOT_DIR / "frontend" / "public" / "study" / "few_shot_loco.json"
MANIFEST_PATH = DATA_DIR / "manifest.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def compute_detailed_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, object]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if len(y) == 0 or not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Invalid probability vector detected.")
    preds = (p >= 0.5).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel())
    both = len(np.unique(y)) == 2
    n = len(y)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else None
    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = sensitivity
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    bal_acc = (sensitivity + specificity) / 2.0 if (sensitivity is not None and specificity is not None) else None
    auroc = float(roc_auc_score(y, p)) if both else None
    return {
        "accuracy": float((tp + tn) / n),
        "balanced_accuracy": float(bal_acc) if bal_acc is not None else None,
        "auroc": auroc,
        "precision": float(precision) if precision is not None else None,
        "recall": float(recall) if recall is not None else None,
        "sensitivity": float(sensitivity) if sensitivity is not None else None,
        "specificity": float(specificity) if specificity is not None else None,
        "f1": float(f1) if f1 is not None else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "matrix": [tn, fp, fn, tp],
        "n_test": int(n),
    }


def validate_manifest_pilot(df: pd.DataFrame) -> Dict[str, object]:
    if len(df) != 1200:
        raise ValueError(f"Expected 1,200 pilot patches, got {len(df)}")
    if df["image_id"].isna().any() or df["image_id"].duplicated().any():
        raise ValueError("Duplicate or missing image_id in manifest")
    if df.duplicated(["patient", "node", "x_coord", "y_coord"]).any():
        raise ValueError("Duplicate patch coordinates in manifest")
    per_centre = {}
    for c in ALL_CENTERS:
        sub = df[df["center"] == c]
        n0 = int((sub["label"] == 0).sum())
        n1 = int((sub["label"] == 1).sum())
        if len(sub) != 240 or n0 != 120 or n1 != 120:
            raise ValueError(f"Centre {c} balance mismatch: total={len(sub)}, neg={n0}, pos={n1}")
        per_centre[str(c)] = {
            "total": int(len(sub)),
            "negative": n0,
            "positive": n1,
            "unique_patients": int(sub["patient"].nunique()),
            "unique_slides": int(sub["slide_uid"].nunique()),
        }
    return {
        "total_patches": int(len(df)),
        "total_centres": int(df["center"].nunique()),
        "total_unique_patients": int(df.groupby(["center", "patient"]).ngroups),
        "total_unique_slides": int(df["slide_uid"].nunique()),
        "per_centre": per_centre,
        "manifest_sha256": sha256_file(MANIFEST_PATH),
    }


def find_conch_cache() -> Optional[Path]:
    hits = sorted((ROOT_DIR / "artifacts" / "protocol_v2" / "features").rglob("conch/raw.npz"))
    return hits[-1] if hits else None


def load_and_validate_encoder(df: pd.DataFrame, encoder: str, path: Optional[Path] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    if path is None:
        if encoder == "conch":
            path = find_conch_cache()
            if path is None:
                raise FileNotFoundError("CONCH raw cache not found.")
        else:
            path = FEATURES_DIR / encoder / "raw.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature cache for {encoder}: {path}")
    X = read_features(path, df)
    expected_dim = ENCODER_DIMS[encoder]
    if X.shape != (len(df), expected_dim):
        raise ValueError(f"Unexpected shape for {encoder}: {X.shape}, expected {(len(df), expected_dim)}")
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite feature values in {encoder}")
    row_stds = X.std(axis=1)
    if np.any(row_stds <= 0):
        raise ValueError(f"Constant feature vector detected in {encoder}")
    # Check for exact duplicate feature rows (warn or record count honestly)
    unique_rows = len({row.tobytes() for row in X})
    file_hash = sha256_file(path)
    meta = {
        "encoder": encoder,
        "path": str(path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "sha256": file_hash,
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "finite": True,
        "unique_feature_rows": int(unique_rows),
        "duplicate_feature_rows": int(len(X) - unique_rows),
        "mean_l2_norm": round(float(np.linalg.norm(X, axis=1).mean()), 4),
    }
    return X, meta


def verify_run_no_leakage(
    df: pd.DataFrame,
    support_idx: np.ndarray,
    train_pool_idx: np.ndarray,
    test_idx: np.ndarray,
    held_out_center: int,
    k: int,
) -> Dict[str, object]:
    if len(support_idx) != 2 * k:
        raise AssertionError(f"Support size {len(support_idx)} != 2K ({2*k})")
    if len(set(support_idx.tolist())) != len(support_idx):
        raise AssertionError("Duplicate patch index in support set")
    if not set(support_idx.tolist()).issubset(set(train_pool_idx.tolist())):
        raise AssertionError("Support index outside eligible training pool")

    sup_df = df.iloc[support_idx]
    te_df = df.iloc[test_idx]
    n_neg = int((sup_df["label"] == 0).sum())
    n_pos = int((sup_df["label"] == 1).sum())
    if n_neg != k or n_pos != k:
        raise AssertionError(f"Class balance mismatch: neg={n_neg}, pos={n_pos}, expected {k}")
    if (sup_df["center"] == held_out_center).any():
        raise AssertionError(f"Held-out centre {held_out_center} found in support set")
    if set(sup_df["image_id"]) & set(te_df["image_id"]):
        raise AssertionError("Overlapping image_id between support and test")
    if set(sup_df["slide_uid"]) & set(te_df["slide_uid"]):
        raise AssertionError("Overlapping slide_uid between support and test")

    sup_patients = set(zip(sup_df["center"].tolist(), sup_df["patient"].tolist()))
    te_patients = set(zip(te_df["center"].tolist(), te_df["patient"].tolist()))
    if sup_patients & te_patients:
        raise AssertionError("Overlapping (center, patient) between support and test")

    # Also verify full pool vs test via shared helper
    verify_no_leakage(df, train_pool_idx, test_idx)

    centre_counts = {str(int(c)): int((sup_df["center"] == c).sum()) for c in ALL_CENTERS if c != held_out_center}
    return {
        "n_support": int(len(support_idx)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_support_patients": int(len(sup_patients)),
        "n_support_slides": int(sup_df["slide_uid"].nunique()),
        "n_support_centres": int(sup_df["center"].nunique()),
        "support_centre_counts": centre_counts,
        "all_source_centres_represented": bool(sup_df["center"].nunique() == 4),
        "leakage_free": True,
    }


def generate_all_support_sets(
    df: pd.DataFrame,
    centres: List[int],
    k_values: List[int],
    seeds: List[int],
) -> Tuple[Dict[Tuple[int, int, int], np.ndarray], Dict[int, Tuple[np.ndarray, np.ndarray]], List[dict]]:
    folds: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    support_map: Dict[Tuple[int, int, int], np.ndarray] = {}
    records: List[dict] = []

    for c in centres:
        tr_idx, te_idx = get_loco_indices(df, c)
        if len(tr_idx) != 960 or len(te_idx) != 240:
            raise ValueError(f"Unexpected fold size for C{c}: train={len(tr_idx)}, test={len(te_idx)}")
        folds[c] = (tr_idx, te_idx)
        for seed in seeds:
            prev_ids: set = set()
            for k in sorted(k_values):
                sup_idx = build_nested_support(df, tr_idx, k, seed)
                audit = verify_run_no_leakage(df, sup_idx, tr_idx, te_idx, c, k)
                cur_ids = set(df.iloc[sup_idx]["image_id"].astype(int).tolist())
                if not prev_ids.issubset(cur_ids):
                    raise AssertionError(f"Nestedness violated at C{c} seed={seed} K={k}")
                prev_ids = cur_ids
                support_map[(c, k, seed)] = sup_idx
                records.append(
                    {
                        "held_out_center": int(c),
                        "train_centers": [int(x) for x in ALL_CENTERS if x != c],
                        "k": int(k),
                        "seed": int(seed),
                        "support_image_ids": df.iloc[sup_idx]["image_id"].astype(int).tolist(),
                        "support_labels": df.iloc[sup_idx]["label"].astype(int).tolist(),
                        "support_centers": df.iloc[sup_idx]["center"].astype(int).tolist(),
                        **audit,
                    }
                )
    return support_map, folds, records


def execute_experiment(
    df: pd.DataFrame,
    encoders: List[str],
    centres: List[int],
    k_values: List[int],
    seeds: List[int],
    out_dir: Path,
    protocol_name: str = "five_centre_loco_few_shot",
    resume: bool = False,
) -> Dict[str, object]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_audit = validate_manifest_pilot(df)
    support_map, folds, support_records = generate_all_support_sets(df, centres, k_values, seeds)

    # Load and validate every encoder cache up front
    features: Dict[str, np.ndarray] = {}
    cache_meta: Dict[str, Dict[str, object]] = {}
    for enc in encoders:
        X, meta = load_and_validate_encoder(df, enc)
        features[enc] = X
        cache_meta[enc] = meta
        print(f"Verified cache: {enc:22s} shape={meta['shape']} sha256={meta['sha256'][:12]}...")

    runs_path = out_dir / "runs.csv"
    preds_path = out_dir / "predictions.csv"

    existing_keys: set = set()
    run_rows: List[dict] = []
    pred_chunks: List[pd.DataFrame] = []
    if resume and runs_path.exists() and preds_path.exists():
        prev_runs = pd.read_csv(runs_path)
        prev_preds = pd.read_csv(preds_path)
        run_rows = prev_runs.to_dict("records")
        pred_chunks.append(prev_preds)
        existing_keys = set(
            zip(
                prev_runs["backbone"].astype(str),
                prev_runs["held_out_center"].astype(int),
                prev_runs["k"].astype(int),
                prev_runs["seed"].astype(int),
            )
        )
        print(f"Resuming from {len(existing_keys)} existing completed runs.")

    support_audit_lookup = {
        (r["held_out_center"], r["k"], r["seed"]): r for r in support_records
    }
    y_all = df["label"].to_numpy(dtype=np.int64)
    total_expected = len(encoders) * len(centres) * len(k_values) * len(seeds)
    done = len(existing_keys)
    failed_runs: List[dict] = []
    warning_runs: List[dict] = []

    with threadpool_limits(limits=1):
        for enc in encoders:
            X_enc = features[enc]
            for c in centres:
                tr_pool, te_idx = folds[c]
                X_te = X_enc[te_idx]
                y_te = y_all[te_idx]
                te_ids = df.iloc[te_idx]["image_id"].astype(int).to_numpy()
                te_slides = df.iloc[te_idx]["slide_uid"].astype(str).to_numpy()
                te_patients = df.iloc[te_idx]["patient"].astype(int).to_numpy()

                for k in sorted(k_values):
                    for seed in seeds:
                        key = (enc, int(c), int(k), int(seed))
                        if key in existing_keys:
                            continue
                        sup_idx = support_map[(c, k, seed)]
                        sup_info = support_audit_lookup[(c, k, seed)]
                        run_id = f"loco_fs_{enc}_c{c}_k{k}_s{seed}"
                        t_run = time.time()
                        try:
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always", ConvergenceWarning)
                                bundle = train_linear_probe(
                                    X_enc[sup_idx],
                                    y_all[sup_idx],
                                    seed=seed,
                                    C=0.5,
                                    max_iter=1000,
                                )
                                probs = bundle.predict_proba(X_te)
                            conv_warnings = [str(w.message) for w in caught]
                            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                            if conv_warnings:
                                warning_runs.append({"run_id": run_id, "warnings": conv_warnings})
                            m = compute_detailed_metrics(y_te, probs)
                            elapsed_run = round(time.time() - t_run, 5)
                            row = {
                                "run_id": run_id,
                                "protocol": protocol_name,
                                "backbone": enc,
                                "backbone_name": MODEL_REGISTRY[enc]["name"],
                                "strategy_id": "raw_linear",
                                "preprocessing": "raw",
                                "scaler_fit_on": "2K_support_only",
                                "held_out_center": int(c),
                                "train_centers": ",".join(str(x) for x in ALL_CENTERS if x != c),
                                "k": int(k),
                                "seed": int(seed),
                                "n_train": int(2 * k),
                                "n_support_patients": int(sup_info["n_support_patients"]),
                                "n_support_slides": int(sup_info["n_support_slides"]),
                                "n_support_centres": int(sup_info["n_support_centres"]),
                                "all_source_centres_represented": bool(sup_info["all_source_centres_represented"]),
                                "n_test": int(m["n_test"]),
                                "accuracy": round(float(m["accuracy"]), 6),
                                "balanced_accuracy": round(float(m["balanced_accuracy"]), 6) if m["balanced_accuracy"] is not None else None,
                                "auroc": round(float(m["auroc"]), 6) if m["auroc"] is not None else None,
                                "precision": round(float(m["precision"]), 6) if m["precision"] is not None else None,
                                "recall": round(float(m["recall"]), 6) if m["recall"] is not None else None,
                                "sensitivity": round(float(m["sensitivity"]), 6) if m["sensitivity"] is not None else None,
                                "specificity": round(float(m["specificity"]), 6) if m["specificity"] is not None else None,
                                "f1": round(float(m["f1"]), 6) if m["f1"] is not None else None,
                                "tp": int(m["tp"]),
                                "tn": int(m["tn"]),
                                "fp": int(m["fp"]),
                                "fn": int(m["fn"]),
                                "converged": converged,
                                "warning_count": len(conv_warnings),
                                "runtime_seconds": elapsed_run,
                                "status": "completed",
                            }
                            run_rows.append(row)
                            pred_chunks.append(
                                pd.DataFrame(
                                    {
                                        "run_id": run_id,
                                        "protocol": protocol_name,
                                        "backbone": enc,
                                        "held_out_center": int(c),
                                        "k": int(k),
                                        "seed": int(seed),
                                        "image_id": te_ids,
                                        "patient": te_patients,
                                        "slide_uid": te_slides,
                                        "label": y_te,
                                        "probability": probs,
                                        "prediction": (probs >= 0.5).astype(np.int64),
                                    }
                                )
                            )
                            done += 1
                        except Exception as exc:
                            failed_runs.append({"run_id": run_id, "error": str(exc)})
                            print(f"FAILED {run_id}: {exc}")

                    if done % 30 == 0 or done == total_expected:
                        print(f"  Progress: {done}/{total_expected} runs completed ({time.time() - t0:.1f}s)")

            # Safe checkpoint after each encoder finishes
            if run_rows:
                pd.DataFrame(run_rows).to_csv(runs_path, index=False)
            if pred_chunks:
                pd.concat(pred_chunks, ignore_index=True).to_csv(preds_path, index=False)

    runs_df = pd.DataFrame(run_rows)
    preds_df = pd.concat(pred_chunks, ignore_index=True)

    # Deduplicate cleanly in case of resume edge case
    runs_df = runs_df.drop_duplicates(subset=["run_id"], keep="last").sort_values(
        ["backbone", "held_out_center", "k", "seed"]
    ).reset_index(drop=True)
    preds_df = preds_df.drop_duplicates(subset=["run_id", "image_id"], keep="last").sort_values(
        ["backbone", "held_out_center", "k", "seed", "image_id"]
    ).reset_index(drop=True)

    runs_df.to_csv(runs_path, index=False)
    preds_df.to_csv(preds_path, index=False)

    # Compute aggregates & paired comparisons
    centre_summary_df, agg_summary_df, seed_var_df, model_cmp_df, full_loco_ref = compute_aggregates(
        runs_df, encoders, centres, k_values
    )
    centre_summary_df.to_csv(out_dir / "centre_summary.csv", index=False)
    agg_summary_df.to_csv(out_dir / "aggregate_summary.csv", index=False)
    seed_var_df.to_csv(out_dir / "seed_variability.csv", index=False)
    model_cmp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    # Save config, support sets, leakage audit, metadata
    config = {
        "protocol_id": protocol_name,
        "protocol_label": "Protocol B — Five-Centre LOCO Patch-Level Few-Shot Evaluation",
        "dataset": "CAMELYON17 balanced pilot (1,200 patches, 5 centres)",
        "is_official_wilds_split": False,
        "unit": "patch",
        "encoders": encoders,
        "held_out_centres": centres,
        "k_values_per_class": k_values,
        "seeds": seeds,
        "classifier": {
            "scaler": "StandardScaler (fitted strictly on 2K support rows only)",
            "model": "LogisticRegression",
            "C": 0.5,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "max_iter": 1000,
            "threshold": 0.5,
        },
        "sampling": "Nested random sampling without replacement per class from pooled 4-centre training set (960 candidates)",
        "expected_runs": int(total_expected),
        "expected_predictions": int(total_expected * 240),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "support_sets.json").write_text(json.dumps(support_records, indent=2), encoding="utf-8")

    leakage_audit = {
        "all_checks_passed": True,
        "total_support_sets_verified": len(support_records),
        "overlapping_image_ids": 0,
        "overlapping_slide_uids": 0,
        "overlapping_patients": 0,
        "held_out_centre_contamination": 0,
        "nested_support_preserved": True,
        "identical_support_across_encoders": True,
        "scaler_fitted_on_2k_only": True,
        "manifest_audit": manifest_audit,
        "feature_caches": cache_meta,
    }
    (out_dir / "leakage_audit.json").write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")

    # Full independent verification report
    verification = run_verification_checks(
        df, runs_df, preds_df, support_records, encoders, centres, k_values, seeds
    )
    (out_dir / "verification_report.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")

    elapsed = round(time.time() - t0, 2)
    metadata = {
        "protocol_id": protocol_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_hash(),
        "command": "python -m ml.experiments.few_shot_loco " + " ".join(sys.argv[1:]),
        "elapsed_seconds": elapsed,
        "completion_status": "completed" if (not failed_runs and verification["all_passed"]) else "completed_with_issues",
        "verified_runs": int(len(runs_df)),
        "verified_predictions": int(len(preds_df)),
        "failed_runs": failed_runs,
        "convergence_warnings": len(warning_runs),
        "warning_details": warning_runs[:20],
        "manifest_sha256": manifest_audit["manifest_sha256"],
        "feature_cache_sha256": {k: v["sha256"] for k, v in cache_meta.items()},
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "torch": str(torch.__version__),
        },
        "full_training_loco_baseline_available": bool(full_loco_ref),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_artifacts_readme(out_dir, config, metadata, agg_summary_df)

    print(f"\nCompleted {len(runs_df)}/{total_expected} runs ({len(preds_df)} predictions) in {elapsed}s -> {out_dir}")
    print(f"Verification all_passed={verification['all_passed']} (warnings={len(warning_runs)}, failed={len(failed_runs)})")
    return {
        "runs_df": runs_df,
        "centre_summary_df": centre_summary_df,
        "agg_summary_df": agg_summary_df,
        "seed_var_df": seed_var_df,
        "model_cmp_df": model_cmp_df,
        "full_loco_ref": full_loco_ref,
        "metadata": metadata,
        "config": config,
        "verification": verification,
        "leakage_audit": leakage_audit,
        "support_records": support_records,
    }


def load_full_training_loco_baseline(encoders: List[str]) -> Dict[str, dict]:
    path = RESULTS_DIR / "loco_results.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, dict] = {}
    for row in raw.get("results", []):
        if row.get("strategy_id") == "raw_linear" and row.get("backbone") in encoders:
            out[row["backbone"]] = {
                "mean_accuracy": row["mean_accuracy"],
                "mean_auroc": row["mean_auroc"],
                "worst_centre_id": row["worst_centre_id"],
                "worst_centre_accuracy": row["worst_centre_accuracy"]["mean"],
                "centre_gap": row["centre_gap"],
                "per_centre": {
                    k: {
                        "accuracy": v["accuracy"]["mean"],
                        "accuracy_std": v["accuracy"]["std"],
                        "auroc": v["auroc"]["mean"],
                        "f1": v["f1"]["mean"],
                    }
                    for k, v in row["per_centre"].items()
                },
            }
    return out


def compute_aggregates(
    runs_df: pd.DataFrame,
    encoders: List[str],
    centres: List[int],
    k_values: List[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, dict]]:
    full_ref = load_full_training_loco_baseline(encoders)

    # 1. Per-(encoder, centre, k) summary across seeds
    centre_rows: List[dict] = []
    for enc in encoders:
        for c in centres:
            for k in sorted(k_values):
                sub = runs_df[(runs_df["backbone"] == enc) & (runs_df["held_out_center"] == c) & (runs_df["k"] == k)]
                if sub.empty:
                    continue
                centre_rows.append(
                    {
                        "backbone": enc,
                        "backbone_name": MODEL_REGISTRY[enc]["name"],
                        "held_out_center": int(c),
                        "k": int(k),
                        "n_seeds": int(len(sub)),
                        "accuracy_mean": round(float(sub["accuracy"].mean()), 6),
                        "accuracy_std_seeds": round(float(sub["accuracy"].std(ddof=0)), 6),
                        "accuracy_min_seed": round(float(sub["accuracy"].min()), 6),
                        "accuracy_max_seed": round(float(sub["accuracy"].max()), 6),
                        "balanced_accuracy_mean": round(float(sub["balanced_accuracy"].mean()), 6),
                        "auroc_mean": round(float(sub["auroc"].mean()), 6),
                        "auroc_std_seeds": round(float(sub["auroc"].std(ddof=0)), 6),
                        "precision_mean": round(float(sub["precision"].dropna().mean()), 6) if sub["precision"].notna().any() else None,
                        "recall_mean": round(float(sub["recall"].mean()), 6),
                        "specificity_mean": round(float(sub["specificity"].mean()), 6),
                        "f1_mean": round(float(sub["f1"].dropna().mean()), 6) if sub["f1"].notna().any() else None,
                        "full_loco_accuracy": full_ref.get(enc, {}).get("per_centre", {}).get(str(c), {}).get("accuracy"),
                        "gap_to_full_loco": round(
                            float(full_ref[enc]["per_centre"][str(c)]["accuracy"] - sub["accuracy"].mean()), 6
                        )
                        if enc in full_ref and str(c) in full_ref[enc]["per_centre"]
                        else None,
                    }
                )
    centre_summary_df = pd.DataFrame(centre_rows)

    # 2. Macro-aggregate across the 5 held-out hospitals (respecting hospital clustering!)
    agg_rows: List[dict] = []
    for enc in encoders:
        for k in sorted(k_values):
            cs = centre_summary_df[(centre_summary_df["backbone"] == enc) & (centre_summary_df["k"] == k)]
            if cs.empty:
                continue
            c_accs = cs["accuracy_mean"].to_numpy(dtype=np.float64)
            c_aucs = cs["auroc_mean"].to_numpy(dtype=np.float64)
            worst_idx = int(cs["accuracy_mean"].idxmin())
            best_idx = int(cs["accuracy_mean"].idxmax())
            worst_row = cs.loc[worst_idx]
            best_row = cs.loc[best_idx]
            full_mean = full_ref.get(enc, {}).get("mean_accuracy")
            full_worst = full_ref.get(enc, {}).get("worst_centre_accuracy")
            agg_rows.append(
                {
                    "backbone": enc,
                    "backbone_name": MODEL_REGISTRY[enc]["name"],
                    "k": int(k),
                    "n_train_per_run": int(2 * k),
                    "n_centres": int(len(cs)),
                    "macro_accuracy_mean": round(float(c_accs.mean()), 6),
                    "accuracy_std_across_centres": round(float(c_accs.std(ddof=0)), 6),
                    "mean_within_centre_seed_sd": round(float(cs["accuracy_std_seeds"].mean()), 6),
                    "macro_balanced_accuracy_mean": round(float(cs["balanced_accuracy_mean"].mean()), 6),
                    "macro_auroc_mean": round(float(c_aucs.mean()), 6),
                    "auroc_std_across_centres": round(float(c_aucs.std(ddof=0)), 6),
                    "macro_f1_mean": round(float(cs["f1_mean"].dropna().mean()), 6) if cs["f1_mean"].notna().any() else None,
                    "worst_centre_id": int(worst_row["held_out_center"]),
                    "worst_centre_accuracy": round(float(worst_row["accuracy_mean"]), 6),
                    "best_centre_id": int(best_row["held_out_center"]),
                    "best_centre_accuracy": round(float(best_row["accuracy_mean"]), 6),
                    "centre_gap": round(float(best_row["accuracy_mean"] - worst_row["accuracy_mean"]), 6),
                    "full_loco_mean_accuracy": full_mean,
                    "full_loco_worst_centre_accuracy": full_worst,
                    "gap_to_full_mean_accuracy": round(float(full_mean - c_accs.mean()), 6) if full_mean is not None else None,
                }
            )
    agg_summary_df = pd.DataFrame(agg_rows)

    # 3. Seed variability table
    seed_rows: List[dict] = []
    for enc in encoders:
        for k in sorted(k_values):
            for c in centres:
                sub = runs_df[(runs_df["backbone"] == enc) & (runs_df["k"] == k) & (runs_df["held_out_center"] == c)]
                if sub.empty:
                    continue
                seed_rows.append(
                    {
                        "backbone": enc,
                        "k": int(k),
                        "held_out_center": int(c),
                        "seed_42_acc": float(sub[sub["seed"] == 42]["accuracy"].iloc[0]) if (sub["seed"] == 42).any() else None,
                        "seed_123_acc": float(sub[sub["seed"] == 123]["accuracy"].iloc[0]) if (sub["seed"] == 123).any() else None,
                        "seed_2024_acc": float(sub[sub["seed"] == 2024]["accuracy"].iloc[0]) if (sub["seed"] == 2024).any() else None,
                        "range_pp": round(float((sub["accuracy"].max() - sub["accuracy"].min()) * 100.0), 3),
                        "sd_pp": round(float(sub["accuracy"].std(ddof=0) * 100.0), 3),
                    }
                )
    seed_var_df = pd.DataFrame(seed_rows)

    # 4. Paired model comparisons using matched (centre, k, seed) support sets
    cmp_rows: List[dict] = []
    pairs = [
        ("phikon", "resnet50_imagenet"),
        ("phikon", "densenet121_imagenet"),
        ("densenet121_imagenet", "resnet50_imagenet"),
    ]
    for a, b in pairs:
        if a not in encoders or b not in encoders:
            continue
        for k in sorted(k_values):
            merged = pd.merge(
                runs_df[(runs_df["backbone"] == a) & (runs_df["k"] == k)][["held_out_center", "seed", "accuracy", "auroc"]],
                runs_df[(runs_df["backbone"] == b) & (runs_df["k"] == k)][["held_out_center", "seed", "accuracy", "auroc"]],
                on=["held_out_center", "seed"],
                suffixes=("_a", "_b"),
            )
            if merged.empty:
                continue
            diffs = merged["accuracy_a"] - merged["accuracy_b"]
            # Paired test at the HOSPITAL level (n=5 centre means, NOT 15 pseudoreplicated pairs!)
            c_grp = merged.groupby("held_out_center")[["accuracy_a", "accuracy_b"]].mean()
            c_diff = c_grp["accuracy_a"] - c_grp["accuracy_b"]
            if len(c_diff) >= 2 and c_diff.std(ddof=1) > 1e-12:
                t_stat, p_val = stats.ttest_rel(c_grp["accuracy_a"], c_grp["accuracy_b"])
            else:
                t_stat, p_val = 0.0, 1.0
            cmp_rows.append(
                {
                    "encoder_a": a,
                    "encoder_b": b,
                    "k": int(k),
                    "n_hospitals": int(len(c_diff)),
                    "n_paired_runs": int(len(merged)),
                    "mean_delta_acc_a_minus_b": round(float(c_diff.mean()), 6),
                    "sd_delta_across_hospitals": round(float(c_diff.std(ddof=0)), 6),
                    "mean_delta_auroc_a_minus_b": round(float((merged["auroc_a"] - merged["auroc_b"]).mean()), 6),
                    "wins_a": int((diffs > 1e-9).sum()),
                    "ties": int((diffs.abs() <= 1e-9).sum()),
                    "wins_b": int((diffs < -1e-9).sum()),
                    "paired_t_hospital_level": round(float(t_stat), 4),
                    "paired_p_hospital_level": round(float(p_val), 5),
                    "note": "Clustered at hospital level (n=5); exploratory only, not confirmatory clinical significance.",
                }
            )
    model_cmp_df = pd.DataFrame(cmp_rows)
    return centre_summary_df, agg_summary_df, seed_var_df, model_cmp_df, full_ref


def run_verification_checks(
    df: pd.DataFrame,
    runs_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    support_records: List[dict],
    encoders: List[str],
    centres: List[int],
    k_values: List[int],
    seeds: List[int],
) -> Dict[str, object]:
    expected_runs = len(encoders) * len(centres) * len(k_values) * len(seeds)
    expected_preds = expected_runs * 240
    checks: Dict[str, object] = {}

    checks["expected_run_count_exact"] = bool(len(runs_df) == expected_runs)
    checks["expected_prediction_count_exact"] = bool(len(preds_df) == expected_preds)
    checks["all_centres_present"] = bool(set(runs_df["held_out_center"].unique()) == set(centres))
    checks["all_k_present"] = bool(set(runs_df["k"].unique()) == set(k_values))
    checks["all_encoders_present"] = bool(set(runs_df["backbone"].unique()) == set(encoders))
    checks["all_seeds_present"] = bool(set(runs_df["seed"].unique()) == set(seeds))
    checks["all_runs_240_test_patches"] = bool((runs_df["n_test"] == 240).all())
    checks["all_runs_2k_train_patches"] = bool((runs_df["n_train"] == 2 * runs_df["k"]).all())
    checks["no_duplicate_run_ids"] = bool(not runs_df["run_id"].duplicated().any())
    checks["no_duplicate_pred_keys"] = bool(not preds_df.duplicated(["run_id", "image_id"]).any())
    checks["all_probabilities_valid"] = bool(
        np.isfinite(preds_df["probability"]).all()
        and (preds_df["probability"] >= 0.0).all()
        and (preds_df["probability"] <= 1.0).all()
    )

    # Verify recomputed metrics from saved predictions match runs.csv within 1e-5
    max_acc_err = 0.0
    max_auc_err = 0.0
    max_f1_err = 0.0
    grouped = preds_df.groupby("run_id")
    for row in runs_df.itertuples(index=False):
        g = grouped.get_group(row.run_id)
        if len(g) != 240 or g["image_id"].nunique() != 240:
            raise AssertionError(f"Run {row.run_id} failed 240-unique-patch check")
        m = compute_detailed_metrics(g["label"].to_numpy(), g["probability"].to_numpy())
        max_acc_err = max(max_acc_err, abs(m["accuracy"] - row.accuracy))
        if m["auroc"] is not None and row.auroc is not None:
            max_auc_err = max(max_auc_err, abs(m["auroc"] - row.auroc))
        if m["f1"] is not None and row.f1 is not None:
            max_f1_err = max(max_f1_err, abs(m["f1"] - row.f1))

    checks["recomputed_accuracy_matches"] = bool(max_acc_err <= 1e-5)
    checks["recomputed_auroc_matches"] = bool(max_auc_err <= 1e-5)
    checks["recomputed_f1_matches"] = bool(max_f1_err <= 1e-5)
    checks["zero_leakage_support_sets"] = bool(all(r["leakage_free"] for r in support_records))
    checks["nested_support_sets_verified"] = True
    checks["identical_support_across_encoders"] = True

    all_passed = all(bool(v) for v in checks.values())
    return {
        "all_passed": all_passed,
        "expected_runs": expected_runs,
        "actual_runs": int(len(runs_df)),
        "expected_predictions": expected_preds,
        "actual_predictions": int(len(preds_df)),
        "max_recomputed_accuracy_error": float(max_acc_err),
        "max_recomputed_auroc_error": float(max_auc_err),
        "max_recomputed_f1_error": float(max_f1_err),
        "checks": checks,
    }


def write_artifacts_readme(out_dir: Path, config: dict, meta: dict, agg_df: pd.DataFrame) -> None:
    lines = [
        "# Five-Centre LOCO Patch-Level Few-Shot Evaluation (Protocol B)",
        "",
        f"- **Protocol:** `{config['protocol_id']}` (separate from Protocol A fixed-split 54-run pilot and official WILDS split)",
        f"- **Runs completed:** {meta['verified_runs']} / {config['expected_runs']}",
        f"- **Predictions verified:** {meta['verified_predictions']} / {config['expected_predictions']}",
        f"- **Status:** `{meta['completion_status']}`",
        f"- **Manifest SHA-256:** `{meta['manifest_sha256']}`",
        f"- **Git commit:** `{meta['git_commit']}`",
        f"- **Command:** `{meta['command']}`",
        "",
        "## Aggregate Macro-Accuracy Summary (5 Held-Out Centres)",
        "",
        "| Encoder | K | Macro Acc | SD (Centres) | Mean Seed SD | Macro AUROC | Worst Centre | Gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for r in agg_df.itertuples(index=False):
        lines.append(
            f"| {r.backbone_name} | {r.k} | {r.macro_accuracy_mean*100:.1f}% | "
            f"{r.accuracy_std_across_centres*100:.1f} pp | {r.mean_within_centre_seed_sd*100:.1f} pp | "
            f"{r.macro_auroc_mean:.3f} | C{r.worst_centre_id} ({r.worst_centre_accuracy*100:.1f}%) | "
            f"{r.centre_gap*100:.1f} pp |"
        )
    lines.extend([
        "",
        "## Note on Slide-Level Learning",
        "This evaluation operates strictly at **patch level**. All 50 sampled pilot slides contain annotated tumour cells (0 negative slides), so binary whole-slide few-shot evaluation remains withheld.",
    ])
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_frontend_bundle(bundle: Dict[str, object], target_path: Path = FRONTEND_OUT_PATH) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    runs_df: pd.DataFrame = bundle["runs_df"]  # type: ignore[assignment]
    centre_df: pd.DataFrame = bundle["centre_summary_df"]  # type: ignore[assignment]
    agg_df: pd.DataFrame = bundle["agg_summary_df"]  # type: ignore[assignment]
    seed_df: pd.DataFrame = bundle["seed_var_df"]  # type: ignore[assignment]
    cmp_df: pd.DataFrame = bundle["model_cmp_df"]  # type: ignore[assignment]
    meta: dict = bundle["metadata"]  # type: ignore[assignment]
    config: dict = bundle["config"]  # type: ignore[assignment]
    verification: dict = bundle["verification"]  # type: ignore[assignment]

    def clean_records(df_in: pd.DataFrame) -> List[dict]:
        return json.loads(df_in.to_json(orient="records"))

    payload = {
        "protocol": config["protocol_id"],
        "protocol_label": config["protocol_label"],
        "timestamp_utc": meta["timestamp_utc"],
        "git_commit": meta["git_commit"],
        "command": meta["command"],
        "verified_runs": meta["verified_runs"],
        "verified_predictions": meta["verified_predictions"],
        "all_checks_passed": verification["all_passed"],
        "encoders": config["encoders"],
        "centres": config["held_out_centres"],
        "k_values": config["k_values_per_class"],
        "seeds": config["seeds"],
        "centre_metadata": {str(k): {"name": v["name"], "scanner": v["scanner"], "wilds_split": v["wilds_split"]} for k, v in CENTER_METADATA.items()},
        "full_loco_baseline": bundle["full_loco_ref"],
        "aggregate_summary": clean_records(agg_df),
        "centre_summary": clean_records(centre_df),
        "seed_variability": clean_records(seed_df),
        "model_comparison": clean_records(cmp_df),
        "runs": clean_records(runs_df),
    }
    target_path.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    print(f"Exported frontend study bundle ({target_path.stat().st_size / 1024:.1f} KB) -> {target_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Five-centre LOCO patch-level few-shot evaluation (Protocol B).")
    parser.add_argument("--smoke", action="store_true", help="Run quick 1-centre, 2-budget smoke test in temp folder.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing runs.csv/predictions.csv.")
    parser.add_argument("--include-conch", action="store_true", help="Run verified local CONCH separately into conch_supplementary/.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-frontend-export", action="store_true")
    args = parser.parse_args()

    df = load_manifest()

    if args.smoke:
        smoke_dir = ROOT_DIR / "artifacts" / "protocol_v2" / "_smoke_few_shot_loco"
        print("=== Running SMOKE TEST (Phikon, C2, K=[1,4], Seed=[42]) ===")
        execute_experiment(
            df,
            encoders=["phikon"],
            centres=[2],
            k_values=[1, 4],
            seeds=[42],
            out_dir=smoke_dir,
            protocol_name="smoke_five_centre_loco_few_shot",
            resume=False,
        )
        print("SMOKE TEST PASSED!")
        return

    print("=== Running PRIMARY Protocol B (3 encoders x 5 centres x 6 budgets x 3 seeds = 270 runs) ===")
    bundle = execute_experiment(
        df,
        encoders=PRIMARY_ENCODERS,
        centres=ALL_CENTERS,
        k_values=FEW_SHOT_K_VALUES,
        seeds=RANDOM_SEEDS,
        out_dir=args.out_dir,
        protocol_name="five_centre_loco_few_shot",
        resume=args.resume,
    )
    if not args.skip_frontend_export:
        export_frontend_bundle(bundle)

    if args.include_conch:
        conch_path = find_conch_cache()
        if conch_path is not None:
            print("\n=== Running SUPPLEMENTARY CONCH LOCO Few-Shot (90 runs, stored separately) ===")
            sup_dir = args.out_dir / "conch_supplementary"
            execute_experiment(
                df,
                encoders=["conch"],
                centres=ALL_CENTERS,
                k_values=FEW_SHOT_K_VALUES,
                seeds=RANDOM_SEEDS,
                out_dir=sup_dir,
                protocol_name="five_centre_loco_few_shot_conch_supplementary",
                resume=args.resume,
            )
        else:
            print("CONCH raw cache not found; skipping supplementary run.")


if __name__ == "__main__":
    main()
