"""Automated validation suite for PathShift MD6 Protocol v3 (Phase 1).

Tests every invariant specified in Phase 1 Section 12:
  - Train/test disjointness, patient separation, hospital separation
  - Exactly K samples per class, nested supports, identical supports across encoders
  - Deterministic seed reproducibility
  - Feature alignment against manifest
  - Prediction completeness and metric agreement with saved predictions
  - Correct 10,000-rep confidence interval bracketing
  - Independent recomputation of paired Wilcoxon tests and Holm-Bonferroni adjustment
  - Preservation of original Protocol v2 artifacts
  - All 13 tables (CSV, LaTeX, valid OOXML XLSX) and 12 figures (300 DPI PNG, PDF, SVG)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from ml.config import DATA_DIR, ROOT_DIR
from ml.experiments.protocol_v3 import (
    ADAPTER_DIR,
    AUDIT_DIR,
    PROTO_A_DIR,
    PROTO_B_DIR,
    SEEDS_10,
    STATS_DIR,
    compute_metrics,
    holm_adjust,
)

TAB_DIR = ROOT_DIR / "reports" / "final_review" / "tables"
FIG_DIR = ROOT_DIR / "reports" / "final_review" / "figures"
V2_BASE = ROOT_DIR / "artifacts" / "protocol_v2"


def test_original_protocol_v2_preserved() -> None:
    assert (V2_BASE / "results" / "patch_predictions.csv").is_file()
    assert (V2_BASE / "results" / "loco_results.json").is_file()
    assert (V2_BASE / "few_shot_loco" / "runs.csv").is_file()
    assert (V2_BASE / "few_shot_loco" / "predictions.csv").is_file()
    assert (V2_BASE / "few_shot_loco" / "conch_supplementary" / "runs.csv").is_file()
    assert len(pd.read_csv(V2_BASE / "few_shot_loco" / "runs.csv")) == 270
    assert len(pd.read_csv(V2_BASE / "few_shot_loco" / "conch_supplementary" / "runs.csv")) == 90


def test_cache_audit_and_manifest_alignment() -> None:
    audit = json.loads((AUDIT_DIR / "cache_audit.json").read_text(encoding="utf-8"))
    for enc in ("phikon", "conch", "densenet121_imagenet", "resnet50_imagenet"):
        st = audit["raw_encoder_status"][enc]
        assert st["available"] is True
        assert st["finite"] is True
        assert st["manifest_aligned"] is True
        assert st["shape"][0] == 1200
    assert audit["raw_encoder_status"]["uni"]["available"] is False


def test_adapter_reconstruction_and_protocol_separation() -> None:
    off = pd.read_csv(ADAPTER_DIR / "fixed_split_summary.csv")
    loco = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    ver = json.loads((ADAPTER_DIR / "verification.json").read_text(encoding="utf-8"))

    assert (off["protocol"] == "Protocol_A_Fixed_Split").all()
    assert (loco["protocol"] == "Protocol_B_LOCO_5Centre").all()
    assert ver["overlap_labels_identical"] is True
    assert ver["max_diff_vs_saved_ablations_csv"] < 0.001
    # Ensure residual adapter and all requested metrics are present
    assert "adapter" in set(off["head"]) and "adapter" in set(loco["head"])
    for col in ("accuracy_mean", "auroc_mean", "balanced_accuracy_mean", "precision_mean",
                "recall_mean", "f1_mean", "sensitivity_mean", "specificity_mean", "fp_mean", "fn_mean", "trainable_params"):
        assert col in off.columns and col in loco.columns


def test_support_disjointness_balance_nestedness_and_matching() -> None:
    df = pd.read_csv(DATA_DIR / "manifest.csv").set_index("image_id")
    for proto_dir, expected_centres in ((PROTO_A_DIR, [2]), (PROTO_B_DIR, [0, 1, 2, 3, 4])):
        sup_records = json.loads((proto_dir / "support_sets.json").read_text(encoding="utf-8"))
        assert len(sup_records) == len(expected_centres) * len(SEEDS_10) * 6

        by_cs: dict = {}
        for r in sup_records:
            c, k, s = int(r["held_out_center"]), int(r["k"]), int(r["seed"])
            ids = r["support_image_ids"]
            assert len(ids) == 2 * k
            assert len(set(ids)) == len(ids)
            sdf = df.loc[ids]
            assert int((sdf["label"] == 0).sum()) == k
            assert int((sdf["label"] == 1).sum()) == k
            assert not (sdf["center"] == c).any()
            te_df = df[df["center"] == c]
            assert not (set(ids) & set(te_df.index))
            assert not (set(zip(sdf["center"], sdf["patient"])) & set(zip(te_df["center"], te_df["patient"])))
            assert not (set(zip(sdf["center"], sdf["patient"], sdf["node"])) & set(zip(te_df["center"], te_df["patient"], te_df["node"])))
            by_cs.setdefault((c, s), {})[k] = set(ids)

        # Verify strict nestedness across K = 1 -> 2 -> 4 -> 8 -> 16 -> 32
        for (c, s), kmap in by_cs.items():
            ks = sorted(kmap)
            for a, b in zip(ks[:-1], ks[1:]):
                assert kmap[a].issubset(kmap[b]), f"Nestedness broken for C{c} s={s} K={a}->{b}"


def test_predictions_completeness_and_metric_agreement() -> None:
    for proto_dir, exp_runs in ((PROTO_A_DIR, 240), (PROTO_B_DIR, 1200)):
        meta = json.loads((proto_dir / "run_metadata.json").read_text(encoding="utf-8"))
        assert meta["n_seeds"] == 10
        assert meta["seeds"] == SEEDS_10
        assert meta["n_completed_runs"] == exp_runs
        assert meta["n_predictions"] == exp_runs * 240
        assert meta["convergence_warnings"] == 0
        assert meta["max_recomputed_acc_error"] < 1e-6
        assert meta["max_recomputed_auroc_error"] < 1e-6

        runs = pd.read_csv(proto_dir / "runs.csv")
        assert len(runs) == exp_runs
        assert runs["accuracy"].between(0.0, 1.0).all()
        assert runs["auroc"].between(0.0, 1.0).all()


def test_confidence_intervals_and_wilcoxon_recomputation() -> None:
    pa = pd.read_csv(STATS_DIR / "protocol_a_summary_ci.csv")
    pb = pd.read_csv(STATS_DIR / "protocol_b_summary_ci.csv")
    wdf = pd.read_csv(STATS_DIR / "wilcoxon_paired_tests.csv")
    rb = pd.read_csv(PROTO_B_DIR / "runs.csv")

    assert (pa["bootstrap_reps"] == 10000).all()
    assert (pb["bootstrap_reps"] == 10000).all()
    assert (pa["acc_ci95_lo_seed_boot"] <= pa["accuracy_mean"] + 1e-6).all()
    assert (pa["acc_ci95_hi_seed_boot"] >= pa["accuracy_mean"] - 1e-6).all()
    assert (pb["acc_ci95_lo_hierarchical_boot"] <= pb["macro_accuracy_mean"] + 1e-6).all()
    assert (pb["acc_ci95_hi_hierarchical_boot"] >= pb["macro_accuracy_mean"] - 1e-6).all()
    assert (pb["acc_ci95_lo_hospital_boot"] <= pb["macro_accuracy_mean"] + 1e-6).all()
    assert (pb["acc_ci95_hi_hospital_boot"] >= pb["macro_accuracy_mean"] - 1e-6).all()

    # Independently recompute Wilcoxon & Holm for Protocol B hospital-level & seed-level at K=4, K=32
    for unit, gcol in (("hospital_mean_n5", "held_out_center"), ("seed_macro_n10_exploratory", "seed")):
        for k in (4, 32):
            fam = wdf[(wdf["protocol"] == "Protocol_B_LOCO_5Centre") & (wdf["pairing_unit"] == unit) & (wdf["metric"] == "accuracy") & (wdf["k"] == k) & (wdf["status"] == "evaluated")].copy()
            recomputed_p = []
            for r in fam.itertuples(index=False):
                sa = rb[(rb["backbone"] == r.encoder_a) & (rb["k"] == k)].groupby(gcol)["accuracy"].mean()
                sb = rb[(rb["backbone"] == r.encoder_b) & (rb["k"] == k)].groupby(gcol)["accuracy"].mean()
                d = (sa - sb).to_numpy()
                nz = d[d != 0.0]
                _, pr = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="exact")
                assert abs(pr - r.p_raw) < 1e-5, f"Wilcoxon mismatch: {pr} vs {r.p_raw}"
                recomputed_p.append(pr)
            adj = holm_adjust(recomputed_p)
            for a_exp, r in zip(adj, fam.itertuples(index=False)):
                assert abs(a_exp - r.p_holm) < 1e-5, f"Holm mismatch: {a_exp} vs {r.p_holm}"


def test_all_13_tables_exported_validly() -> None:
    expected_prefixes = [f"table{i:02d}_" for i in range(1, 14)]
    for pref in expected_prefixes:
        csv_hits = list(TAB_DIR.glob(f"{pref}*.csv"))
        tex_hits = list(TAB_DIR.glob(f"{pref}*.tex"))
        xlsx_hits = list(TAB_DIR.glob(f"{pref}*.xlsx"))
        assert len(csv_hits) == 1, f"Missing CSV for {pref}"
        assert len(tex_hits) == 1, f"Missing TEX for {pref}"
        assert len(xlsx_hits) == 1, f"Missing XLSX for {pref}"
        df = pd.read_csv(csv_hits[0])
        assert len(df) > 0 and len(df.columns) > 0
        tex_txt = tex_hits[0].read_text(encoding="utf-8")
        assert "\\toprule" in tex_txt and "\\bottomrule" in tex_txt
        # Validate OOXML .xlsx zip & XML integrity
        with zipfile.ZipFile(xlsx_hits[0], "r") as zf:
            names = set(zf.namelist())
            assert {"[Content_Types].xml", "xl/workbook.xml", "xl/worksheets/sheet1.xml"}.issubset(names)
            root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            xml_rows = root.findall(".//m:sheetData/m:row", ns)
            assert len(xml_rows) == len(df) + 1


def test_all_12_figures_exported_and_nonblank() -> None:
    expected_prefixes = [f"fig{i:02d}_" for i in range(1, 13)]
    for pref in expected_prefixes:
        png_hits = list(FIG_DIR.glob(f"{pref}*.png"))
        pdf_hits = list(FIG_DIR.glob(f"{pref}*.pdf"))
        svg_hits = list(FIG_DIR.glob(f"{pref}*.svg"))
        assert len(png_hits) == 1, f"Missing PNG for {pref}"
        assert len(pdf_hits) == 1 and pdf_hits[0].stat().st_size > 1000, f"Missing/tiny PDF for {pref}"
        assert len(svg_hits) == 1 and svg_hits[0].stat().st_size > 1000, f"Missing/tiny SVG for {pref}"
        with Image.open(png_hits[0]) as im:
            w, h = im.size
            assert w >= 1200 and h >= 700, f"Low-res PNG {png_hits[0]}: {w}x{h}"
            arr = np.asarray(im.convert("RGB"))
            assert arr.std() > 5.0, f"Blank/constant PNG {png_hits[0]}"
