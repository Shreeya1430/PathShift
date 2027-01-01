"""Verification tests for the official-fold stain normalisation ablation,
supplementary 20-seed check, Table 14 / Figure 13, and GPU scaling script."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FS20_DIR = ROOT / "artifacts" / "protocol_v2" / "few_shot_loco_20seed"
STAIN_DIR = ROOT / "artifacts" / "protocol_v3" / "stain_norm_official"
TAB_DIR = ROOT / "reports" / "final_review" / "tables"
FIG_DIR = ROOT / "reports" / "final_review" / "figures"


def test_few_shot_20seed_integrity_and_stats() -> None:
    meta = json.loads((FS20_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["n_seeds"] == 20
    assert meta["all_leakage_checks_passed"] is True
    assert meta["identical_support_sets_across_encoders"] is True
    assert meta["scaler_fitted_on_2k_only"] is True
    assert meta["convergence_warnings"] == 0

    runs = pd.read_csv(FS20_DIR / "runs.csv")
    agg = pd.read_csv(FS20_DIR / "aggregate_summary.csv")
    cmp_df = pd.read_csv(FS20_DIR / "wilcoxon_comparisons.csv")

    assert len(runs) == meta["total_runs"]
    assert runs["accuracy"].between(0.0, 1.0).all()
    assert runs["auroc"].between(0.0, 1.0).all()
    assert len(agg) == len(meta["encoders"]) * len(meta["k_values"])
    assert (agg["accuracy_ci95_lo_seed_boot"] <= agg["macro_accuracy_mean"] + 1e-6).all()
    assert (agg["accuracy_ci95_hi_seed_boot"] >= agg["macro_accuracy_mean"] - 1e-6).all()
    assert cmp_df["wilcoxon_p_seed_acc"].dropna().between(0.0, 1.0).all()
    assert cmp_df["wilcoxon_p_holm_seed_acc"].dropna().between(0.0, 1.0).all()
    assert cmp_df["wilcoxon_p_hospital_acc"].dropna().between(0.0, 1.0).all()


def test_official_stain_norm_ablation_complete() -> None:
    off = pd.read_csv(STAIN_DIR / "official_split_ablation.csv")
    loco = pd.read_csv(STAIN_DIR / "loco_ablation.csv")
    assert (off["protocol"] == "fixed_official_split").all()
    assert (loco["protocol"] == "five_centre_loco").all()
    assert "adapter" in set(off["head"]) and "adapter" in set(loco["head"])
    for bb in ("phikon", "resnet50_imagenet", "densenet121_imagenet"):
        modes = set(off[off["backbone"] == bb]["stain_mode"])
        assert {"raw", "macenko_norm", "reinhard_norm", "stain_aug"}.issubset(modes), f"{bb} missing: {modes}"
        heads = set(off[off["backbone"] == bb]["head"])
        assert {"linear_probe", "adapter"}.issubset(heads), f"{bb} missing heads: {heads}"


def test_table14_and_figure13_exported() -> None:
    t_csv = TAB_DIR / "table14_official_stain_norm_ablation.csv"
    t_tex = TAB_DIR / "table14_official_stain_norm_ablation.tex"
    t_xlsx = TAB_DIR / "table14_official_stain_norm_ablation.xlsx"
    assert t_csv.is_file() and t_tex.is_file() and t_xlsx.is_file()
    df = pd.read_csv(t_csv)
    assert len(df) >= 26
    with zipfile.ZipFile(t_xlsx, "r") as zf:
        root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        assert len(root.findall(".//m:sheetData/m:row", ns)) == len(df) + 1

    for ext in ("png", "pdf", "svg"):
        fp = FIG_DIR / f"fig13_stain_norm_vs_aug_vs_adapter.{ext}"
        assert fp.is_file() and fp.stat().st_size > 2000
    with Image.open(FIG_DIR / "fig13_stain_norm_vs_aug_vs_adapter.png") as im:
        assert im.size[0] >= 1600 and im.size[1] >= 700
        assert np.asarray(im.convert("RGB")).std() > 5.0


def test_scale_wilds_gpu_subset_logic() -> None:
    from ml.experiments.scale_wilds_gpu import select_stratified_subset

    rows = []
    img_id = 0
    for c in range(5):
        for y in (0, 1):
            for i in range(6000):
                rows.append({"image_id": img_id, "center": c, "label": y, "patient": c * 100 + i % 10, "node": 0, "x_coord": i, "y_coord": 0, "filename": f"p_{img_id}.png"})
                img_id += 1
    df = pd.DataFrame(rows)
    sub = select_stratified_subset(df, "50000", seed=42)
    assert len(sub) == 50000
    assert (sub.groupby(["center", "label"]).size() == 5000).all()
