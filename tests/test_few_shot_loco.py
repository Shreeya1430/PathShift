"""Automated scientific integrity and reproducibility verification for Protocol B (five-centre LOCO few-shot)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.experiments.few_shot_loco import compute_detailed_metrics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "protocol_v2" / "few_shot_loco"
ENCODERS = {"phikon", "resnet50_imagenet", "densenet121_imagenet"}
CENTRES = {0, 1, 2, 3, 4}
K_VALUES = {1, 2, 4, 8, 16, 32}
SEEDS = {42, 123, 2024}


def test_protocol_b_artifacts_exist():
    expected = [
        "config.json",
        "run_metadata.json",
        "runs.csv",
        "predictions.csv",
        "support_sets.json",
        "centre_summary.csv",
        "aggregate_summary.csv",
        "seed_variability.csv",
        "model_comparison.csv",
        "leakage_audit.json",
        "verification_report.json",
        "README.md",
    ]
    for name in expected:
        assert (OUT / name).is_file(), f"Missing artifact: {name}"


def test_protocol_b_counts_and_coverage():
    runs = pd.read_csv(OUT / "runs.csv")
    preds = pd.read_csv(OUT / "predictions.csv")
    assert len(runs) == 270
    assert len(preds) == 64800
    assert set(runs["backbone"].unique()) == ENCODERS
    assert set(runs["held_out_center"].unique()) == CENTRES
    assert set(runs["k"].unique()) == K_VALUES
    assert set(runs["seed"].unique()) == SEEDS
    assert (runs["n_test"] == 240).all()
    assert (runs["n_train"] == 2 * runs["k"]).all()
    assert not runs["run_id"].duplicated().any()
    assert not preds.duplicated(["run_id", "image_id"]).any()
    assert np.isfinite(preds["probability"]).all()
    assert ((preds["probability"] >= 0.0) & (preds["probability"] <= 1.0)).all()


def test_protocol_b_leakage_and_nested_supports():
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    manifest["slide_uid"] = manifest["center"].astype(str) + "_" + manifest["patient"].astype(str) + "_" + manifest["node"].astype(str)
    supports = json.loads((OUT / "support_sets.json").read_text(encoding="utf-8"))
    assert len(supports) == 5 * 6 * 3  # 90 unique (centre, k, seed) support sets

    by_cs: dict = {}
    for s in supports:
        c, k, seed = s["held_out_center"], s["k"], s["seed"]
        ids = s["support_image_ids"]
        assert len(ids) == 2 * k
        assert len(set(ids)) == 2 * k
        sup_df = manifest[manifest["image_id"].isin(ids)]
        te_df = manifest[manifest["center"] == c]
        assert int((sup_df["label"] == 0).sum()) == k
        assert int((sup_df["label"] == 1).sum()) == k
        assert not (sup_df["center"] == c).any()
        assert not (set(sup_df["image_id"]) & set(te_df["image_id"]))
        assert not (set(sup_df["slide_uid"]) & set(te_df["slide_uid"]))
        sup_pat = set(zip(sup_df["center"], sup_df["patient"]))
        te_pat = set(zip(te_df["center"], te_df["patient"]))
        assert not (sup_pat & te_pat)
        by_cs.setdefault((c, seed), {})[k] = set(ids)

    for (c, seed), kmap in by_cs.items():
        ordered = sorted(kmap)
        for small, big in zip(ordered, ordered[1:]):
            assert kmap[small].issubset(kmap[big]), f"Nestedness broken at C{c} seed={seed}: K={small}->{big}"


def test_protocol_b_recomputed_metrics_and_aggregates():
    runs = pd.read_csv(OUT / "runs.csv")
    preds = pd.read_csv(OUT / "predictions.csv")
    centre = pd.read_csv(OUT / "centre_summary.csv")
    agg = pd.read_csv(OUT / "aggregate_summary.csv")

    grouped = preds.groupby("run_id")
    for row in runs.itertuples(index=False):
        g = grouped.get_group(row.run_id)
        assert len(g) == 240 and g["image_id"].nunique() == 240
        m = compute_detailed_metrics(g["label"].to_numpy(), g["probability"].to_numpy())
        assert m["accuracy"] == pytest.approx(row.accuracy, abs=1e-5)
        assert m["auroc"] == pytest.approx(row.auroc, abs=1e-5)
        assert m["f1"] == pytest.approx(row.f1, abs=1e-5)

    for row in agg.itertuples(index=False):
        sub = centre[(centre["backbone"] == row.backbone) & (centre["k"] == row.k)]
        assert len(sub) == 5
        assert sub["accuracy_mean"].mean() == pytest.approx(row.macro_accuracy_mean, abs=1e-5)
        assert sub["accuracy_mean"].min() == pytest.approx(row.worst_centre_accuracy, abs=1e-5)


def test_existing_protocol_a_and_full_loco_intact():
    evidence = json.loads((ROOT / "frontend" / "public" / "study" / "evidence.json").read_text(encoding="utf-8"))
    assert len(evidence["patches"]) == 1200
    assert len(evidence["runs"]) == 216
    assert len(evidence["few"]) == 54
    loco_bundle = json.loads((ROOT / "frontend" / "public" / "study" / "few_shot_loco.json").read_text(encoding="utf-8"))
    assert loco_bundle["protocol"] == "five_centre_loco_few_shot"
    assert loco_bundle["verified_runs"] == 270
    assert loco_bundle["verified_predictions"] == 64800
    assert loco_bundle["all_checks_passed"] is True
    assert (ROOT / "artifacts" / "protocol_v2" / "results" / "loco_results.json").is_file()
