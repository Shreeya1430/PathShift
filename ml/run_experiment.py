"""Single-experiment YAML CLI runner & reusable job engine for PathShift (MD6).

Usage:
    python -m ml.run_experiment --config configs/baseline_resnet50.yaml

Saves a complete structured JSON record in `artifacts/experiment_runs/<exp_id>.json`
recording configuration, random seed, split, leakage check, confusion matrix, metrics,
runtime, logs, and exact reproducible CLI command.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from ml.config import (
    ARTIFACTS_DIR,
    CENTER_METADATA,
    FEATURES_DIR,
    MODEL_REGISTRY,
    OFFICIAL_TRAIN_CENTERS,
)
from ml.data.dataset import (
    build_slide_table,
    get_loco_indices,
    get_official_wilds_indices,
    load_manifest,
    verify_no_leakage,
)
from ml.models.extractors import check_model_availability
from ml.models.heads import (
    predict_adapter,
    train_adapter_classifier,
    train_linear_probe,
)

RUNS_DIR = ARTIFACTS_DIR / "experiment_runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Binary Expected Calibration Error: compares mean P(y=1) vs empirical positive rate per bin."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 4)


def execute_single_experiment(
    config: Dict[str, object],
    exp_id: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    command_override: Optional[str] = None,
) -> Dict[str, object]:
    """Run one real, leak-verified experiment on cached embeddings and persist its record."""
    logs: List[str] = []

    def log(msg: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        logs.append(line)
        if log_fn:
            log_fn(line)

    exp_id = exp_id or f"ps_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    t0 = time.time()

    backbone = str(config.get("backbone", "phikon"))
    head = str(config.get("head", "linear_probe"))
    stain = str(config.get("stain_strategy", "raw"))
    use_aug = bool(config.get("use_stain_aug", False))
    split_mode = str(config.get("split_mode", "official"))
    target_center = int(config.get("target_center", 2))
    few_shot_k_raw = config.get("few_shot_k", None)
    few_shot_k = int(few_shot_k_raw) if few_shot_k_raw not in (None, "", "full", 0) else None
    seed = int(config.get("seed", 42))
    C = float(config.get("C", 0.5))
    bottleneck_dim = int(config.get("bottleneck_dim", 128))
    epochs = int(config.get("epochs", 30))
    lr = float(config.get("lr", 1e-3))

    cli_cmd = command_override or (
        f"python -m ml.run_experiment --backbone {backbone} --head {head} "
        f"--stain {stain}{' --use-stain-aug' if use_aug else ''} "
        f"--split {split_mode} --target-center {target_center}"
        f"{f' --few-shot-k {few_shot_k}' if few_shot_k else ''} --seed {seed}"
    )

    record: Dict[str, object] = {
        "exp_id": exp_id,
        "name": str(config.get("name", f"{backbone}_{stain}_{head}_c{target_center}")),
        "description": str(config.get("description", "")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "command": cli_cmd,
        "config": {
            "backbone": backbone,
            "backbone_name": MODEL_REGISTRY.get(backbone, {}).get("name", backbone),
            "head": head,
            "stain_strategy": stain,
            "use_stain_aug": use_aug,
            "split_mode": split_mode,
            "target_center": target_center,
            "few_shot_k": few_shot_k,
            "seed": seed,
            "C": C,
            "bottleneck_dim": bottleneck_dim,
            "epochs": epochs,
            "lr": lr,
        },
        "logs": logs,
        "metrics": None,
        "confusion_matrix": None,
        "leakage_check": None,
        "runtime_seconds": None,
        "error": None,
    }

    out_path = RUNS_DIR / f"{exp_id}.json"

    try:
        log(f"Starting experiment {exp_id} ({backbone} / {head} / stain={stain} / aug={use_aug})")

        if backbone not in MODEL_REGISTRY:
            raise ValueError(f"Unknown backbone '{backbone}'. Valid: {sorted(MODEL_REGISTRY.keys())}")

        avail = check_model_availability(backbone)
        from ml.data.protocol import pilot_dir, read_features
        df = load_manifest()
        fold = target_center if split_mode == "loco" else None
        feat_path = pilot_dir(df, backbone, stain, fold) / f"{stain}.npz"
        if not feat_path.exists():
            if avail["status"] == "gated_requires_token":
                raise PermissionError(str(avail["status_detail"]))
            raise FileNotFoundError(
                f"Cached embeddings not found at {feat_path}. "
                f"Run `python -m ml.experiments.extract_features --backbones {backbone} --stain-modes {stain}` first."
            )

        y_all = df["label"].to_numpy(dtype=np.int64)
        feats = read_features(feat_path, df)
        log(f"Loaded {len(df)} real WILDS-Camelyon17 patches & {feats.shape} embeddings from {feat_path.name}")

        feats_aug: Optional[np.ndarray] = None
        if use_aug:
            aug_path = pilot_dir(df, backbone, "stain_aug", fold) / "stain_aug.npz"
            if not aug_path.exists():
                raise FileNotFoundError(f"Stain-augmented features missing: {aug_path}")
            feats_aug = read_features(aug_path, df)
            log("Loaded paired H&E stain-augmented embeddings for training augmentation")

        # Determine split strictly by medical centre
        if split_mode == "official":
            if target_center not in (1, 2):
                raise ValueError("Mirror/official evaluation must use C1 or C2")
            splits = get_official_wilds_indices(df)
            train_idx = splits["train"]
            eval_idx = splits["val"] if target_center == 1 else splits["test"]
            eval_center = 1 if target_center == 1 else 2
            train_centers = OFFICIAL_TRAIN_CENTERS
        elif split_mode == "loco":
            train_idx, eval_idx = get_loco_indices(df, target_center)
            eval_center = target_center
            train_centers = sorted(int(c) for c in df.iloc[train_idx]["center"].unique())
        else:
            raise ValueError(f"Invalid split_mode: {split_mode} (expected 'official' or 'loco')")

        # Optional few-shot slide-level subsampling (deterministic & class-balanced)
        sampling_info: Dict[str, object] = {"mode": "full_split", "n_train_patches": int(len(train_idx))}
        if few_shot_k is not None:
            if few_shot_k not in (1,2,4,8,16,32):
                raise ValueError("Unsupported budget")
            if stain != "raw":
                raise ValueError("Strict budgets use raw inputs to avoid extra reference data")
            slide_df = build_slide_table(df,strict=False).dropna(subset=["slide_label"])
            cand = slide_df[slide_df.slide.isin(df.iloc[train_idx].slide)]
            pos_s = cand[cand["slide_label"] == 1].reset_index(drop=True)
            neg_s = cand[cand["slide_label"] == 0].reset_index(drop=True)
            if few_shot_k > len(pos_s) or few_shot_k > len(neg_s):
                raise ValueError(
                    f"Requested K={few_shot_k} slides/class exceeds cohort training slides "
                    f"({len(pos_s)} pos / {len(neg_s)} neg in centres {train_centers})."
                )
            rng = np.random.default_rng(seed + few_shot_k * 97)
            chosen_pos = rng.choice(len(pos_s), size=few_shot_k, replace=False)
            chosen_neg = rng.choice(len(neg_s), size=few_shot_k, replace=False)
            idx_list: List[int] = []
            chosen_slide_ids: List[str] = []
            for pi in chosen_pos:
                idx_list.extend(pos_s.iloc[int(pi)]["indices"])
                chosen_slide_ids.append(str(pos_s.iloc[int(pi)]["slide_id"]))
            for ni in chosen_neg:
                idx_list.extend(neg_s.iloc[int(ni)]["indices"])
                chosen_slide_ids.append(str(neg_s.iloc[int(ni)]["slide_id"]))
            train_idx = np.intersect1d(train_idx, idx_list)
            sampling_info = {
                "mode": "few_shot_slides",
                "k_slides_per_class": few_shot_k,
                "n_train_patches": int(len(train_idx)),
                "support_slide_ids": sorted(chosen_slide_ids),
            }
            log(f"Few-shot sampling: K={few_shot_k} slides/class -> {len(train_idx)} training patches")

        leak_check = verify_no_leakage(df, train_idx, eval_idx)
        log(f"Leakage barrier verified: 0 shared groups across {leak_check['group_cols']}")

        X_tr, y_tr = feats[train_idx], y_all[train_idx]
        X_ev, y_ev = feats[eval_idx], y_all[eval_idx]
        if feats_aug is not None:
            X_tr = np.concatenate([X_tr, feats_aug[train_idx]], axis=0)
            y_tr = np.concatenate([y_tr, y_tr], axis=0)
            log(f"Augmented training matrix: {X_tr.shape}")

        if len(np.unique(y_tr)) != 2 or len(np.unique(y_ev)) != 2:
            raise ValueError("Both classes required for supervised comparison")
        if head == "linear_probe":
            log(f"Training L2 Linear Probe (C={C}, seed={seed}) ...")
            model_obj = train_linear_probe(X_tr, y_tr, seed=seed, C=C)
            probs = model_obj.predict_proba(X_ev)
            trainable_params = int(X_tr.shape[1] + 1)
        elif head == "adapter":
            log(f"Training Residual Bottleneck Adapter (dim={bottleneck_dim}, epochs={epochs}, lr={lr}, seed={seed}) ...")
            model_obj, info = train_adapter_classifier(
                X_tr, y_tr, seed=seed, bottleneck_dim=bottleneck_dim, epochs=epochs, lr=lr
            )
            probs = predict_adapter(model_obj, X_ev)
            trainable_params = int(info["trainable_params"])
            log(f"Adapter finished: final_loss={info['final_loss']}, trainable_params={trainable_params}")
        else:
            raise ValueError(f"Unsupported head: {head}")

        from ml.experiments.evidence import metrics
        record.update(dataset="WILDS v1.0" if "split" in df else "HF pilot",
                      model_version=feat_path.parent.parent.name, unit="patch",
                      evaluation_ids=df.iloc[eval_idx].image_id.tolist(), probabilities=probs.tolist(),
                      versions={"numpy":np.__version__})
        preds = (probs >= 0.5).astype(int)
        acc = float(accuracy_score(y_ev, preds))
        f1 = float(f1_score(y_ev, preds, zero_division=0))
        auroc = float(roc_auc_score(y_ev, probs)) if len(np.unique(y_ev)) == 2 else None
        ece = _compute_ece(y_ev, probs)
        cm = confusion_matrix(y_ev, preds, labels=[0, 1]).tolist()

        elapsed = round(time.time() - t0, 2)
        record.update(
            {
                "status": "completed",
                "runtime_seconds": elapsed,
                "leakage_check": leak_check,
                "sampling": sampling_info,
                "eval_center": eval_center,
                "eval_center_name": CENTER_METADATA.get(eval_center, {}).get("name", f"Centre {eval_center}"),
                "train_centers": train_centers,
                "trainable_params": trainable_params,
                "metrics": {
                    **metrics(y_ev, probs),
                    "accuracy": round(acc, 4),
                    "auroc": round(auroc, 4) if auroc is not None else None,
                    "f1": round(f1, 4),
                    "ece": ece,
                    "n_eval_patches": int(len(y_ev)),
                    "n_train_patches": int(len(X_tr)),
                },
                "confusion_matrix": {
                    "labels": ["non-tumor", "tumor"],
                    "matrix": cm,
                    "tn": int(cm[0][0]),
                    "fp": int(cm[0][1]),
                    "fn": int(cm[1][0]),
                    "tp": int(cm[1][1]),
                },
                "output_path": str(out_path.relative_to(ARTIFACTS_DIR.parent)),
            }
        )
        log(
            f"COMPLETED in {elapsed}s -> Centre {eval_center} Acc={acc:.4f} | "
            f"AUROC={f'{auroc:.4f}' if auroc is not None else 'n/a'} | F1={f1:.4f} | ECE={ece:.4f}"
        )
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        record.update({"status": "failed", "runtime_seconds": elapsed, "error": f"{type(exc).__name__}: {exc}"})
        log(f"FAILED after {elapsed}s -> {type(exc).__name__}: {exc}")

    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="PathShift MD6 single-experiment CLI runner")
    parser.add_argument("--config", type=Path, default=None, help="YAML config path")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--head", type=str, default=None)
    parser.add_argument("--stain", type=str, default=None)
    parser.add_argument("--use-stain-aug", action="store_true")
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--target-center", type=int, default=None)
    parser.add_argument("--few-shot-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg: Dict[str, object] = {}
    if args.config:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.backbone:
        cfg["backbone"] = args.backbone
    if args.head:
        cfg["head"] = args.head
    if args.stain:
        cfg["stain_strategy"] = args.stain
    if args.use_stain_aug:
        cfg["use_stain_aug"] = True
    if args.split:
        cfg["split_mode"] = args.split
    if args.target_center is not None:
        cfg["target_center"] = args.target_center
    if args.few_shot_k is not None:
        cfg["few_shot_k"] = args.few_shot_k
    if args.seed is not None:
        cfg["seed"] = args.seed

    res = execute_single_experiment(cfg, log_fn=print, command_override=" ".join(sys.argv))
    if res["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
