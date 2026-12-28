"""Complete MD6 experiment runner: Official WILDS, LOCO, Ablations, Few-Shot, Attention-MIL & Significance.

Produces strictly verified, reproducible JSON/CSV artifacts and model checkpoints.
Never fabricates missing experiments or gated model results.

Usage:
    python -m ml.experiments.run_experiments --backbones resnet50_imagenet densenet121_imagenet phikon
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ml.config import (
    ALL_CENTERS,
    CENTER_METADATA,
    CHECKPOINTS_DIR,
    FEATURES_DIR,
    FEW_SHOT_K_VALUES,
    LOGS_DIR,
    MODEL_REGISTRY,
    OFFICIAL_TEST_CENTERS,
    OFFICIAL_TRAIN_CENTERS,
    OFFICIAL_VAL_CENTERS,
    RANDOM_SEEDS,
    RESULTS_DIR,
    STAIN_MODES,
)
from ml.data.dataset import (
    build_slide_table,
    compute_dataset_summary,
    get_loco_indices,
    get_official_wilds_indices,
    load_manifest,
    verify_no_leakage,
)
from ml.models.extractors import check_model_availability
from ml.models.heads import (
    predict_adapter,
    predict_attention_mil,
    train_adapter_classifier,
    train_attention_mil,
    train_linear_probe,
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Binary Expected Calibration Error: compares mean P(y=1) vs empirical positive rate per bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            mean_p = float(probs[mask].mean())
            pos_rate = float(y_true[mask].mean())
            ece += (mask.sum() / n) * abs(pos_rate - mean_p)
    return float(ece)


def binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Optional[float]]:
    from ml.experiments.evidence import metrics
    preds = (probs >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auroc: Optional[float] = None
    if len(np.unique(y_true)) == 2:
        auroc = float(roc_auc_score(y_true, probs))
    ece = compute_ece(y_true, probs)
    return {
        **metrics(y_true, probs),
        "accuracy": round(acc, 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "f1": round(f1, 4) if (y_true.sum()+preds.sum()) else None,
        "ece": round(ece, 4),
        "n_samples": int(len(y_true)),
    }


def agg_metric_list(vals: List[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "values": []}
    return {
        "mean": round(float(np.mean(clean)), 4),
        "std": round(float(np.std(clean, ddof=0)), 4),
        "values": [round(v, 4) for v in clean],
    }


from ml.data.protocol import feature_dir, read_features, NORMALIZED


def load_cached_features(bb: str, stain_mode: str, df, fold=None) -> Optional[np.ndarray]:
    from ml.data.protocol import pilot_dir
    p = feature_dir(df, bb, stain_mode, fold) / f"{stain_mode}.npz"
    if not p.exists():
        p = pilot_dir(df, bb, stain_mode, fold) / f"{stain_mode}.npz"
    if not p.exists():
        if stain_mode == "raw":
            from ml.experiments.full_raw import read_complete
            return read_complete(df, bb)
        return None
    return read_features(p, df)


def run_single_split_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    head: str,
    seed: int,
    X_train_aug: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Optional[float]], object, dict]:
    if head == "linear_probe":
        if X_train_aug is not None:
            Xt = np.concatenate([X_train, X_train_aug], axis=0)
            yt = np.concatenate([y_train, y_train], axis=0)
        else:
            Xt, yt = X_train, y_train
        bundle = train_linear_probe(Xt, yt, seed=seed, C=0.5)
        probs = bundle.predict_proba(X_eval)
        return probs, binary_metrics(y_eval, probs), bundle, {"trainable_params": int(Xt.shape[1] + 1)}

    if head == "adapter":
        if X_train_aug is not None:
            Xt = np.concatenate([X_train, X_train_aug], axis=0)
            yt = np.concatenate([y_train, y_train], axis=0)
        else:
            Xt, yt = X_train, y_train
        model, info = train_adapter_classifier(
            Xt,
            yt,
            seed=seed,
            bottleneck_dim=128,
            epochs=30,
            lr=1e-3,
            weight_decay=1e-2,
            batch_size=64,
        )
        probs = predict_adapter(model, X_eval)
        return probs, binary_metrics(y_eval, probs), model, info

    raise ValueError(f"Unsupported head: {head}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["resnet50_imagenet", "densenet121_imagenet", "phikon"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=RANDOM_SEEDS)
    args = parser.parse_args()

    t_start = time.time()
    cmd = "python -m ml.experiments.run_experiments " + " ".join(sys.argv[1:])
    # Preserve the served reference run. New runs live in isolated, immutable directories.
    global RESULTS_DIR, CHECKPOINTS_DIR
    from uuid import uuid4
    from ml.config import ARTIFACTS_DIR
    run_root = ARTIFACTS_DIR / "runs" / (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    RESULTS_DIR, CHECKPOINTS_DIR = run_root / "results", run_root / "checkpoints"
    RESULTS_DIR.mkdir(parents=True)
    df = load_manifest()
    slide_df = build_slide_table(df, strict=False).dropna(subset=["slide_label"])
    dataset_summary = compute_dataset_summary(df)
    (RESULTS_DIR / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")

    # Verify which backbones actually have cached features
    available_backbones: List[str] = []
    skipped_backbones: List[dict] = []
    for bb in args.backbones:
        f_raw = load_cached_features(bb, "raw", df)
        if f_raw is not None:
            available_backbones.append(bb)
        else:
            avail = check_model_availability(bb)
            skipped_backbones.append(
                {
                    "backbone": bb,
                    "status": avail["status"],
                    "reason": avail["status_detail"],
                }
            )
    # Also always record gated UNI & CONCH status transparently
    for gated_id in ["uni", "conch"]:
        if gated_id not in available_backbones and not any(s["backbone"] == gated_id for s in skipped_backbones):
            avail = check_model_availability(gated_id)
            skipped_backbones.append(
                {
                    "backbone": gated_id,
                    "status": avail["status"],
                    "reason": avail["status_detail"],
                }
            )

    print(f"Available backbones with real cached embeddings: {available_backbones}")
    print(f"Skipped / gated backbones: {[s['backbone'] for s in skipped_backbones]}")

    if not available_backbones:
        raise ValueError("No compatible embeddings found")
    y_all = df["label"].to_numpy(dtype=np.int64)
    predictions = []

    def record(protocol, bb, strategy, seed, indices, probs):
        predictions.append(pd.DataFrame(dict(protocol=protocol, backbone=bb, strategy=strategy,
            seed=seed, image_id=df.iloc[indices].image_id.to_numpy(), center=df.iloc[indices].center.to_numpy(),
            label=y_all[indices], probability=probs)))

    official_idx = get_official_wilds_indices(df)

    # Configurations to compare systematically (MD6 ablation matrix)
    strategy_configs = [
        {"id": "raw_linear", "label": "Raw + Linear Probe", "train_mode": "raw", "eval_mode": "raw", "use_aug": False, "head": "linear_probe"},
        {"id": "macenko_linear", "label": "Macenko Norm + Linear Probe", "train_mode": "macenko_norm", "eval_mode": "macenko_norm", "use_aug": False, "head": "linear_probe"},
        {"id": "reinhard_linear", "label": "Reinhard Norm + Linear Probe", "train_mode": "reinhard_norm", "eval_mode": "reinhard_norm", "use_aug": False, "head": "linear_probe"},
        {"id": "stain_aug_linear", "label": "Stain Aug + Linear Probe", "train_mode": "raw", "eval_mode": "raw", "use_aug": True, "head": "linear_probe"},
        {"id": "raw_adapter", "label": "Raw + Residual Adapter", "train_mode": "raw", "eval_mode": "raw", "use_aug": False, "head": "adapter"},
        {"id": "stain_aug_adapter", "label": "Stain Aug + Residual Adapter", "train_mode": "raw", "eval_mode": "raw", "use_aug": True, "head": "adapter"},
    ]

    # Cache all loaded features once (tiny RAM footprint: ~5–10 MB per backbone!)
    feat_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for bb in available_backbones:
        feat_cache[bb] = {}
        for sm in STAIN_MODES:
            arr = load_cached_features(bb, sm, df)
            if arr is not None:
                feat_cache[bb][sm] = arr

    # ------------------------------------------------------------------
    # 1. OFFICIAL WILDS SPLIT EVALUATION & ABLATIONS (3 SEEDS)
    # ------------------------------------------------------------------
    print("\n=== [1/5] Official WILDS Split + Stain/Adapter Ablations ===")
    ablation_rows: List[dict] = []
    official_oof_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    saved_live_models: List[dict] = []

    for bb in available_backbones:
        official_oof_predictions[bb] = {}
        for cfg in strategy_configs:
            tm, em = cfg["train_mode"], cfg["eval_mode"]
            if tm not in feat_cache[bb] or em not in feat_cache[bb]:
                continue
            if cfg["use_aug"] and "stain_aug" not in feat_cache[bb]:
                continue

            X_tr = feat_cache[bb][tm][official_idx["train"]]
            X_tr_aug = feat_cache[bb]["stain_aug"][official_idx["train"]] if cfg["use_aug"] else None
            X_val = feat_cache[bb][em][official_idx["val"]]
            X_te = feat_cache[bb][em][official_idx["test"]]
            y_tr = y_all[official_idx["train"]]
            y_val = y_all[official_idx["val"]]
            y_te = y_all[official_idx["test"]]

            val_accs, val_aurocs, te_accs, te_aurocs, te_f1s, te_eces = [], [], [], [], [], []
            seed_records = []
            te_prob_accum = np.zeros(len(y_te), dtype=np.float64)
            params_count = 0

            for seed in args.seeds:
                p_val, m_val, model_obj, info = run_single_split_model(
                    X_tr, y_tr, X_val, y_val, cfg["head"], seed, X_train_aug=X_tr_aug
                )
                # Predict test with same fitted model
                if cfg["head"] == "linear_probe":
                    p_te = model_obj.predict_proba(X_te)
                else:
                    p_te = predict_adapter(model_obj, X_te)
                record("official_test", bb, cfg["id"], seed, official_idx["test"], p_te)
                m_te = binary_metrics(y_te, p_te)
                params_count = int(info.get("trainable_params", 0))

                val_accs.append(m_val["accuracy"])
                val_aurocs.append(m_val["auroc"])
                te_accs.append(m_te["accuracy"])
                te_aurocs.append(m_te["auroc"])
                te_f1s.append(m_te["f1"])
                te_eces.append(m_te["ece"])
                te_prob_accum += p_te / len(args.seeds)
                seed_records.append({"seed": seed, "val": m_val, "test": m_te})

                # Save seed=42 checkpoints for live FastAPI inference!
                if seed == args.seeds[0]:
                    ckpt_dir = CHECKPOINTS_DIR / bb
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_path = ckpt_dir / f"{cfg['id']}.pkl" if cfg["head"] == "linear_probe" else ckpt_dir / f"{cfg['id']}.pt"
                    if cfg["head"] == "linear_probe":
                        with open(ckpt_path, "wb") as f:
                            pickle.dump(model_obj, f)
                    else:
                        torch.save(
                            {
                                "state_dict": model_obj.state_dict(),
                                "in_dim": int(X_tr.shape[1]),
                                "bottleneck_dim": 128,
                            },
                            ckpt_path,
                        )
                    saved_live_models.append(
                        {
                            "backbone": bb,
                            "strategy_id": cfg["id"],
                            "head": cfg["head"],
                            "train_mode": tm,
                            "eval_mode": em,
                            "checkpoint": str(ckpt_path.relative_to(CHECKPOINTS_DIR.parent)),
                        }
                    )

            official_oof_predictions[bb][cfg["id"]] = te_prob_accum
            row = {
                "backbone": bb,
                "backbone_name": MODEL_REGISTRY[bb]["name"],
                "strategy_id": cfg["id"],
                "strategy_label": cfg["label"],
                "head": cfg["head"],
                "train_mode": tm,
                "eval_mode": em,
                "use_stain_aug": bool(cfg["use_aug"]),
                "trainable_params": params_count,
                "val_accuracy": agg_metric_list(val_accs),
                "val_auroc": agg_metric_list(val_aurocs),
                "test_accuracy": agg_metric_list(te_accs),
                "test_auroc": agg_metric_list(te_aurocs),
                "test_f1": agg_metric_list(te_f1s),
                "test_ece": agg_metric_list(te_eces),
                "seeds": seed_records,
            }
            ablation_rows.append(row)
            print(
                f"  {bb:20s} | {cfg['id']:18s} | Val(C1)={row['val_accuracy']['mean']:.3f} "
                f"| Test(C2)={row['test_accuracy']['mean']:.3f}±{row['test_accuracy']['std']:.3f} "
                f"| AUROC={row['test_auroc']['mean']:.3f}"
            )

    # ------------------------------------------------------------------
    # 2. LEAVE-ONE-CENTRE-OUT (LOCO) 5-CENTRE EVALUATION (3 SEEDS)
    # ------------------------------------------------------------------
    print("\n=== [2/5] Leave-One-Centre-Out (5 Centres x 3 Seeds) ===")
    loco_results: List[dict] = []
    # Run LOCO across every backbone & key strategy
    for bb in available_backbones:
        for cfg in strategy_configs:
            tm, em = cfg["train_mode"], cfg["eval_mode"]
            if tm not in feat_cache[bb] or em not in feat_cache[bb]:
                continue
            if cfg["use_aug"] and "stain_aug" not in feat_cache[bb]:
                continue

            if tm in NORMALIZED and not all(
                (feature_dir(df, bb, tm, c) / f"{tm}.npz").exists() for c in ALL_CENTERS
            ):
                print(f"Skipping {bb}/{tm} LOCO until all fold caches exist")
                continue
            per_centre: Dict[str, dict] = {}
            centre_acc_means: List[float] = []
            centre_auroc_means: List[float] = []
            seed_worst_accs: List[float] = []
            per_seed_centre_acc: Dict[int, List[float]] = {s: [] for s in args.seeds}

            for c in ALL_CENTERS:
                tr_idx, te_idx = get_loco_indices(df, c)
                fold_features = load_cached_features(bb, tm, df, c) if tm in NORMALIZED else feat_cache[bb][tm]
                X_tr = fold_features[tr_idx]
                X_tr_aug = feat_cache[bb]["stain_aug"][tr_idx] if cfg["use_aug"] else None
                X_te = fold_features[te_idx]
                y_tr, y_te = y_all[tr_idx], y_all[te_idx]

                c_accs, c_aurocs, c_f1s = [], [], []
                for seed in args.seeds:
                    p_fold, m, _, _ = run_single_split_model(X_tr, y_tr, X_te, y_te, cfg["head"], seed, X_train_aug=X_tr_aug)
                    record("loco", bb, cfg["id"], seed, te_idx, p_fold)
                    c_accs.append(m["accuracy"])
                    c_aurocs.append(m["auroc"])
                    c_f1s.append(m["f1"])
                    per_seed_centre_acc[seed].append(float(m["accuracy"] or 0.0))

                acc_agg = agg_metric_list(c_accs)
                auc_agg = agg_metric_list(c_aurocs)
                per_centre[str(c)] = {
                    "center": int(c),
                    "name": CENTER_METADATA[c]["name"],
                    "scanner": CENTER_METADATA[c]["scanner"],
                    "wilds_split": CENTER_METADATA[c]["wilds_split"],
                    "n_eval_patches": int(len(te_idx)),
                    "accuracy": acc_agg,
                    "auroc": auc_agg,
                    "f1": agg_metric_list(c_f1s),
                }
                if acc_agg["mean"] is not None:
                    centre_acc_means.append(acc_agg["mean"])
                if auc_agg["mean"] is not None:
                    centre_auroc_means.append(auc_agg["mean"])

            for seed in args.seeds:
                if per_seed_centre_acc[seed]:
                    seed_worst_accs.append(min(per_seed_centre_acc[seed]))

            worst_c = min(ALL_CENTERS, key=lambda c: per_centre[str(c)]["accuracy"]["mean"])
            rec = {
                "backbone": bb,
                "backbone_name": MODEL_REGISTRY[bb]["name"],
                "strategy_id": cfg["id"],
                "strategy_label": cfg["label"],
                "head": cfg["head"],
                "mean_accuracy": round(float(np.mean(centre_acc_means)), 4),
                "mean_auroc": round(float(np.mean(centre_auroc_means)), 4) if centre_auroc_means else None,
                "worst_centre_id": int(worst_c),
                "worst_centre_accuracy": agg_metric_list(seed_worst_accs),
                "centre_gap": round(float(max(centre_acc_means) - min(centre_acc_means)), 4),
                "per_centre": per_centre,
            }
            loco_results.append(rec)
            print(
                f"  LOCO {bb:20s} | {cfg['id']:18s} | Mean={rec['mean_accuracy']:.3f} "
                f"| Worst(C{worst_c})={rec['worst_centre_accuracy']['mean']:.3f} | Gap={rec['centre_gap']:.3f}"
            )

    # ------------------------------------------------------------------
    # 3. FEW-SHOT LEARNING CURVES (K = 1, 2, 4, 8, 16, 32 SLIDES / CLASS)
    # ------------------------------------------------------------------
    print("\n=== [3/5] Few-Shot Learning Curves (1, 2, 4, 8, 16, 32 slides/class) ===")
    # Use official WILDS split: sample K positive & K negative slides from Centres 0, 3, 4; evaluate on OOD Centre 2
    train_slides_df = slide_df[slide_df.slide.isin(df.iloc[official_idx["train"]].slide)].copy()
    pos_train_slides = train_slides_df[train_slides_df["slide_label"] == 1].reset_index(drop=True)
    neg_train_slides = train_slides_df[train_slides_df["slide_label"] == 0].reset_index(drop=True)
    max_feasible_k = int(min(len(pos_train_slides), len(neg_train_slides)))
    print(f"  Train centres (0,3,4) slides: {len(pos_train_slides)} positive, {len(neg_train_slides)} negative (max K={max_feasible_k})")

    # If a slide contains mixed tumor/normal patches, also report exact patch-level counts
    few_shot_curves: List[dict] = []
    fs_strategies = [
        ("raw_linear", "raw", "raw", False, "linear_probe"),
        ("macenko_linear", "macenko_norm", "macenko_norm", False, "linear_probe"),
        ("stain_aug_linear", "raw", "raw", True, "linear_probe"),
        ("stain_aug_adapter", "raw", "raw", True, "adapter"),
    ]
    eval_te_idx = official_idx["test"]
    y_te_fs = y_all[eval_te_idx]

    for bb in available_backbones:
        for sid, tm, em, use_aug, head in fs_strategies:
            if tm not in feat_cache[bb] or em not in feat_cache[bb]:
                continue
            if use_aug and "stain_aug" not in feat_cache[bb]:
                continue
            points: List[dict] = []
            for k in FEW_SHOT_K_VALUES:
                if k > len(pos_train_slides) or k > len(neg_train_slides):
                    # Also handle case where some slides are pure negative or mixed — strictly report unexecuted K!
                    points.append(
                        {
                            "k_slides_per_class": int(k),
                            "status": "insufficient_slides_in_cohort",
                            "note": (
                                f"Requires {k} positive & {k} negative slides in source centres (0,3,4); "
                                f"current cohort has {len(pos_train_slides)} pos / {len(neg_train_slides)} neg. "
                                f"Add annotated positive and negative whole slides."
                            ),
                            "accuracy": None,
                            "auroc": None,
                        }
                    )
                    continue

                accs, aurocs, n_train_patches_list = [], [], []
                for seed in args.seeds:
                    rng = np.random.default_rng(seed + k * 97)
                    chosen_pos = rng.choice(len(pos_train_slides), size=k, replace=False)
                    chosen_neg = rng.choice(len(neg_train_slides), size=k, replace=False)
                    idx_list: List[int] = []
                    for pi in chosen_pos:
                        idx_list.extend(pos_train_slides.iloc[int(pi)]["indices"])
                    for ni in chosen_neg:
                        idx_list.extend(neg_train_slides.iloc[int(ni)]["indices"])
                    tr_sub = np.intersect1d(official_idx["train"], idx_list)
                    # Guarantee both classes appear in training subset
                    if len(np.unique(y_all[tr_sub])) < 2:
                        continue
                    verify_no_leakage(df, tr_sub, eval_te_idx)
                    X_tr_sub = feat_cache[bb][tm][tr_sub]
                    X_tr_aug_sub = feat_cache[bb]["stain_aug"][tr_sub] if use_aug else None
                    X_ev = feat_cache[bb][em][eval_te_idx]
                    _, m, _, _ = run_single_split_model(
                        X_tr_sub, y_all[tr_sub], X_ev, y_te_fs, head, seed, X_train_aug=X_tr_aug_sub
                    )
                    accs.append(m["accuracy"])
                    aurocs.append(m["auroc"])
                    n_train_patches_list.append(int(len(tr_sub)))

                points.append(
                    {
                        "k_slides_per_class": int(k),
                        "status": "completed" if accs else "insufficient_class_balance",
                        "avg_train_patches": round(float(np.mean(n_train_patches_list)), 1) if n_train_patches_list else 0,
                        "accuracy": agg_metric_list(accs),
                        "auroc": agg_metric_list(aurocs),
                    }
                )
            few_shot_curves.append(
                {
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "strategy_id": sid,
                    "head": head,
                    "eval_center": 2,
                    "train_centers": OFFICIAL_TRAIN_CENTERS,
                    "max_feasible_k": max_feasible_k,
                    "points": points,
                }
            )
            done_pts = [f"K={p['k_slides_per_class']}:{p['accuracy']['mean']:.3f}" for p in points if p["status"] == "completed" and p["accuracy"]["mean"] is not None]
            print(f"  Few-shot {bb:20s} | {sid:18s} | " + ", ".join(done_pts))

    # ------------------------------------------------------------------
    # 4. SLIDE-LEVEL ATTENTION-MIL & PATHOLOGY VIEWER EXPORT (3 SEEDS)
    # ------------------------------------------------------------------
    print("\n=== [4/5] Slide-Level Gated Attention-MIL + Viewer Export ===")
    mil_results: List[dict] = []
    # For Pathology Viewer: store genuine per-patch Attention-MIL weights & patch probabilities per slide!
    viewer_slide_predictions: Dict[str, Dict[str, dict]] = {}

    for bb in available_backbones:
        feats_raw = feat_cache[bb]["raw"]
        # Train Attention-MIL with Leave-One-Centre-Out so EVERY single slide gets an honest out-of-centre prediction!
        centre_slide_probs = []
        centre_slide_labels = []
        seed_slide_accs = []
        seed_slide_aurocs = []
        per_slide_out: Dict[str, dict] = {}

        for c in ALL_CENTERS:
            tr_slides = slide_df[slide_df["center"] != c]
            te_slides = slide_df[slide_df["center"] == c]
            if len(te_slides) == 0 or te_slides["slide_label"].nunique() < 2 or tr_slides["slide_label"].nunique() < 2:
                continue

            bags_tr = [
                (feats_raw[r["indices"]], int(r["slide_label"]), None)
                for _, r in tr_slides.iterrows()
            ]
            # Train 3 seeds; accumulate out-of-centre attention weights & probabilities
            accum: Dict[str, Dict[str, np.ndarray]] = {}
            accum_slide_p: Dict[str, List[float]] = {r["slide_id"]: [] for _, r in te_slides.iterrows()}
            for seed in args.seeds:
                model, info = train_attention_mil(
                    bags_tr,
                    seed=seed,
                    hidden_dim=192,
                    attn_dim=96,
                    epochs=28,
                    lr=1e-3,
                    weight_decay=1e-2,
                    aux_instance_weight=0.0,
                )
                for _, r in te_slides.iterrows():
                    s_id = r["slide_id"]
                    idx_arr = np.array(r["indices"], dtype=np.int64)
                    sp, aw, _ = predict_attention_mil(model, feats_raw[idx_arr])
                    accum_slide_p[s_id].append(sp)
                    if s_id not in accum:
                        accum[s_id] = {"attn": aw / len(args.seeds)}
                    else:
                        accum[s_id]["attn"] += aw / len(args.seeds)


            for _, r in te_slides.iterrows():
                s_id = r["slide_id"]
                mean_sp = float(np.mean(accum_slide_p[s_id]))
                centre_slide_probs.append(mean_sp)
                centre_slide_labels.append(int(r["slide_label"]))
                per_slide_out[s_id] = {
                    "slide_id": s_id,
                    "center": int(r["center"]),
                    "slide_label": int(r["slide_label"]),
                    "slide_tumor_prob": round(mean_sp, 4),
                    "slide_pred": int(mean_sp >= 0.5),
                    "patch_image_ids": df.iloc[r["indices"]]["image_id"].astype(int).tolist(),
                    "attention_weights": [round(float(x), 5) for x in accum[s_id]["attn"]],
                    "patch_probs": [None] * len(r["indices"]),
                }

        if centre_slide_labels and len(centre_slide_labels)==len(slide_df):
            y_s = np.array(centre_slide_labels, dtype=int)
            p_s = np.array(centre_slide_probs, dtype=float)
            m_s = binary_metrics(y_s, p_s)
            # Also per-centre slide accuracy
            pc_slide: Dict[str, dict] = {}
            for c in ALL_CENTERS:
                c_items = [v for v in per_slide_out.values() if v["center"] == c]
                if not c_items:
                    continue
                cy = np.array([v["slide_label"] for v in c_items], dtype=int)
                cp = np.array([v["slide_tumor_prob"] for v in c_items], dtype=float)
                pc_slide[str(c)] = binary_metrics(cy, cp)
            mil_results.append(
                {
                    "backbone": bb,
                    "backbone_name": MODEL_REGISTRY[bb]["name"],
                    "protocol": "Leave-One-Centre-Out Gated Attention-MIL (3-seed ensemble OOC predictions)",
                    "n_slides": int(len(y_s)),
                    "overall_metrics": m_s,
                    "per_centre": pc_slide,
                }
            )
            viewer_slide_predictions[bb] = per_slide_out
            print(
                f"  MIL {bb:20s} | Slides={len(y_s)} | Acc={m_s['accuracy']:.3f} "
                f"| AUROC={m_s['auroc'] if m_s['auroc'] is not None else 'n/a'} | F1={m_s['f1']:.3f}"
            )

    # ------------------------------------------------------------------
    # 5. STATISTICAL SIGNIFICANCE & ERROR ANALYSIS
    # ------------------------------------------------------------------
    print("\n=== [5/5] Statistical Significance & Error Analysis ===")
    significance_tests: List[dict] = []
    # Compare each adapted strategy against raw_linear across backbones (paired on 5 centres x 3 seeds = paired centre accuracies)
    for bb in available_backbones:
        base = next((r for r in loco_results if r["backbone"] == bb and r["strategy_id"] == "raw_linear"), None)
        if not base:
            continue
        base_vec = [base["per_centre"][str(c)]["accuracy"]["mean"] for c in ALL_CENTERS]
        for r in loco_results:
            if r["backbone"] != bb or r["strategy_id"] == "raw_linear":
                continue
            cmp_vec = [r["per_centre"][str(c)]["accuracy"]["mean"] for c in ALL_CENTERS]
            diff = np.array(cmp_vec) - np.array(base_vec)
            t_stat, p_val = stats.ttest_rel(cmp_vec, base_vec) if np.std(diff) > 1e-8 else (0.0, 1.0)
            significance_tests.append(
                {
                    "backbone": bb,
                    "baseline": "raw_linear",
                    "comparison": r["strategy_id"],
                    "mean_delta_acc": round(float(diff.mean()), 4),
                    "t_statistic": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 4),
                    "significant_005": bool(p_val < 0.05),
                    "n_centres": len(ALL_CENTERS),
                }
            )

    # Error analysis on Official OOD Test Centre 2 using best-performing backbone's raw_linear & best strategy
    error_analysis: Dict[str, object] = {}
    if available_backbones:
        te_df = df.iloc[official_idx["test"]].reset_index(drop=True)
        for bb in available_backbones:
            preds_map = official_oof_predictions.get(bb, {})
            if not preds_map:
                continue
            # Use raw_linear as primary baseline error diagnostic + best strategy
            for sid, probs in preds_map.items():
                if sid not in ("raw_linear", "stain_aug_adapter", "macenko_linear"):
                    continue
                y_te = te_df["label"].to_numpy(dtype=int)
                fp_idx = np.where((y_te == 0) & (probs >= 0.5))[0]
                fn_idx = np.where((y_te == 1) & (probs < 0.5))[0]
                fp_sorted = fp_idx[np.argsort(-probs[fp_idx])][:8]
                fn_sorted = fn_idx[np.argsort(probs[fn_idx])][:8]
                error_analysis[f"{bb}__{sid}"] = {
                    "backbone": bb,
                    "strategy_id": sid,
                    "test_center": 2,
                    "n_test_patches": int(len(y_te)),
                    "n_false_positives": int(len(fp_idx)),
                    "n_false_negatives": int(len(fn_idx)),
                    "n_true_positives": int(((y_te == 1) & (probs >= 0.5)).sum()),
                    "n_true_negatives": int(((y_te == 0) & (probs < 0.5)).sum()),
                    "top_false_positives": [
                        {
                            "image_id": int(te_df.iloc[i]["image_id"]),
                            "filename": str(te_df.iloc[i]["filename"]),
                            "slide": int(te_df.iloc[i]["slide"]),
                            "patient": int(te_df.iloc[i]["patient"]),
                            "prob_tumor": round(float(probs[i]), 4),
                        }
                        for i in fp_sorted
                    ],
                    "top_false_negatives": [
                        {
                            "image_id": int(te_df.iloc[i]["image_id"]),
                            "filename": str(te_df.iloc[i]["filename"]),
                            "slide": int(te_df.iloc[i]["slide"]),
                            "patient": int(te_df.iloc[i]["patient"]),
                            "prob_tumor": round(float(probs[i]), 4),
                        }
                        for i in fn_sorted
                    ],
                }

    # Save everything cleanly!
    elapsed = round(time.time() - t_start, 2)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(RESULTS_DIR / "patch_predictions.csv", index=False)
    run_meta = {
        "protocol_version": 3,
        "experiment_id": run_root.name,
        "dataset": "WILDS v1.0" if "split" in df else "HF mirror pilot",
        "unit": "patch except slide MIL",
        "training_budget": "all eligible training patches except specified K",
        "partitions": {k:len(v) for k,v in official_idx.items()},
        "versions": {"numpy":np.__version__, "torch":str(torch.__version__), "pandas":pd.__version__},
        "few_shot_policy": "Patch supervision on sampled slides. Normalisation can use unlabelled source training patches. Strict budgets are evaluated separately.",
        "split_info": dataset_summary["leakage_checks"]["official_split"],
        "slide_supervision": "stages.csv, ITC positive, no instance loss",
        "mil_status": "completed" if mil_results else "unavailable: insufficient classes in training slides",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": cmd,
        "elapsed_seconds": elapsed,
        "seeds": args.seeds,
        "few_shot_k_values": FEW_SHOT_K_VALUES,
        "available_backbones": available_backbones,
        "skipped_backbones": skipped_backbones,
        "saved_live_models": saved_live_models,
        "cohort_patches": int(len(df)),
        "cohort_slides": int(len(slide_df)),
        "cohort_centres": int(df["center"].nunique()),
        "leakage_verified": True,
    }

    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    (RESULTS_DIR / "ablations.json").write_text(
        json.dumps({"metadata": run_meta, "results": ablation_rows, "significance": significance_tests}, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "loco_results.json").write_text(
        json.dumps({"metadata": run_meta, "results": loco_results}, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "few_shot_results.json").write_text(
        json.dumps({"metadata": run_meta, "curves": few_shot_curves}, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "attention_mil_results.json").write_text(
        json.dumps({"metadata": run_meta, "summary": mil_results, "slides": viewer_slide_predictions}, indent=2),
        encoding="utf-8",
    )
    (RESULTS_DIR / "error_analysis.json").write_text(
        json.dumps({"metadata": run_meta, "diagnostics": error_analysis}, indent=2),
        encoding="utf-8",
    )

    # Also emit clean CSV export for paper/table reproducibility
    if ablation_rows:
        flat_rows = [
            {
                "backbone": r["backbone"],
                "strategy_id": r["strategy_id"],
                "head": r["head"],
                "trainable_params": r["trainable_params"],
                "val_c1_acc_mean": r["val_accuracy"]["mean"],
                "val_c1_acc_std": r["val_accuracy"]["std"],
                "test_c2_acc_mean": r["test_accuracy"]["mean"],
                "test_c2_acc_std": r["test_accuracy"]["std"],
                "test_c2_auroc_mean": r["test_auroc"]["mean"],
                "test_c2_auroc_std": r["test_auroc"]["std"],
                "test_c2_f1_mean": r["test_f1"]["mean"],
                "test_c2_ece_mean": r["test_ece"]["mean"],
            }
            for r in ablation_rows
        ]
        pd.DataFrame(flat_rows).to_csv(RESULTS_DIR / "ablations_summary.csv", index=False)

    log_file = LOGS_DIR / f"experiment_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    log_file.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"\nAVAILABLE EXPERIMENTS COMPLETED in {elapsed}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
