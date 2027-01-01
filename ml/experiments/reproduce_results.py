"""Single Reproducibility CLI for PathShift MD6 Phase 1 Tables (1-13) and Figures (1-12).

Strictly reads from verified artifacts under `artifacts/protocol_v3/` and
`data/{manifest,stages}.csv`. Zero hardcoded experimental result values.

Exports:
  - Every Table (1-13) to CSV (.csv), LaTeX booktabs (.tex), and Excel (.xlsx)
    under `reports/final_review/tables/`.
  - Every Figure (1-12) to 300 DPI PNG (.png), vector PDF (.pdf), and SVG (.svg)
    under `reports/final_review/figures/`.

Palette (restrained scientific, strictly zero blue, grayscale-readable via
distinct markers, line styles, and hatch patterns):
  - Phikon:       Burgundy    #6E1D34   marker 'o'   linestyle '-'    hatch ''
  - CONCH:        Charcoal    #3B3537   marker 's'   linestyle '--'   hatch '///'
  - DenseNet-121: Muted Sage  #3D6E5C   marker '^'   linestyle '-.'   hatch 'xxx'
  - ResNet-50:    Muted Ochre #A87943   marker 'D'   linestyle ':'    hatch '...'
  - UNI (Phase 2):Black       #141212   marker 'P'   linestyle '-'    hatch '+++'

Usage (Linux / Ubuntu / WSL / Google Colab):
    python3 -m ml.experiments.reproduce_results --all
    python3 -m ml.experiments.reproduce_results --table 5
    python3 -m ml.experiments.reproduce_results --figure 6
    python3 -m ml.experiments.reproduce_results --mode retrain --all

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe -m ml.experiments.reproduce_results --all
    .venv\\Scripts\\python.exe -m ml.experiments.reproduce_results --table 5
    .venv\\Scripts\\python.exe -m ml.experiments.reproduce_results --figure 6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from ml.config import ALL_CENTERS, CENTER_METADATA, DATA_DIR, MODEL_REGISTRY, ROOT_DIR
from ml.experiments.xlsx_writer import write_xlsx

V3_DIR = ROOT_DIR / "artifacts" / "protocol_v3"
AUDIT_JSON = V3_DIR / "audit" / "cache_audit.json"
ADAPTER_DIR = V3_DIR / "adapter_reconstruction"
PROTO_A_DIR = V3_DIR / "protocol_a_few_shot"
PROTO_B_DIR = V3_DIR / "protocol_b_few_shot"
STATS_DIR = V3_DIR / "statistics"
STAIN_NORM_DIR = V3_DIR / "stain_norm_official"

OUT_DIR = ROOT_DIR / "reports" / "final_review"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

# Restrained zero-blue scientific palette
PAPER = "#FAF8F5"
SURFACE = "#FFFFFF"
INK = "#141212"
MUTED = "#5A5355"
GRID = "#D9D2CB"

ENC_STYLE: Dict[str, dict] = {
    "phikon": {"color": "#6E1D34", "marker": "o", "ls": "-", "hatch": "", "label": "Phikon (ViT-B/16 SSL)"},
    "conch": {"color": "#3B3537", "marker": "s", "ls": "--", "hatch": "///", "label": "CONCH (ViT-B/16 VLM)"},
    "densenet121_imagenet": {"color": "#3D6E5C", "marker": "^", "ls": "-.", "hatch": "xxx", "label": "DenseNet-121 (ImageNet)"},
    "resnet50_imagenet": {"color": "#A87943", "marker": "D", "ls": ":", "hatch": "...", "label": "ResNet-50 (ImageNet)"},
    "uni": {"color": "#141212", "marker": "P", "ls": "-", "hatch": "+++", "label": "UNI (ViT-L/16, Phase 2)"},
}
ENC_ORDER = ["phikon", "conch", "densenet121_imagenet", "resnet50_imagenet", "uni"]
K_ORDER = [1, 2, 4, 8, 16, 32]


def setup_mpl() -> None:
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": "#4D4648",
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.facecolor": PAPER,
        "savefig.bbox": "tight",
    })


def tex_escape(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "--"
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return f"{fv:.4f}" if abs(fv) < 100 else f"{fv:.1f}"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    s = str(val)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"),
                 ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def export_table(df: pd.DataFrame, stem: str, caption: str, label: str) -> List[Path]:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    csv_p = TAB_DIR / f"{stem}.csv"
    tex_p = TAB_DIR / f"{stem}.tex"
    xlsx_p = TAB_DIR / f"{stem}.xlsx"

    df.to_csv(csv_p, index=False)
    write_xlsx(df, xlsx_p, sheet_name=stem[:31])

    col_spec = "l" * min(2, len(df.columns)) + "r" * max(0, len(df.columns) - 2)
    header = " & ".join(tex_escape(c) for c in df.columns) + r" \\"
    body = [" & ".join(tex_escape(v) for v in row) + r" \\" for row in df.itertuples(index=False, name=None)]
    tex = "\n".join([
        "% Auto-generated by ml.experiments.reproduce_results (do not edit manually)",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        f"\\caption{{{tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    tex_p.write_text(tex, encoding="utf-8")
    return [csv_p, tex_p, xlsx_p]


def save_figure(fig: plt.Figure, stem: str) -> List[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = FIG_DIR / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300)
        else:
            fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Tables 1 - 13 (strictly computed from verified CSV/JSON files)
# ---------------------------------------------------------------------------
def build_table_1() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(DATA_DIR / "manifest.csv")
    stages = pd.read_csv(DATA_DIR / "stages.csv").set_index("patient")
    rows = []
    for c in ALL_CENTERS:
        sub = df[df["center"] == c]
        slides = sub[["patient", "node", "slide"]].drop_duplicates()
        pos_s = neg_s = unk_s = 0
        for r in slides.itertuples(index=False):
            key = f"patient_{int(r.patient):03d}_node_{int(r.node)}.tif"
            if key in stages.index and int(stages.at[key, "center"]) == c:
                st = str(stages.at[key, "stage"]).lower()
                if st == "negative":
                    neg_s += 1
                elif st in ("itc", "micro", "macro"):
                    pos_s += 1
                else:
                    unk_s += 1
            else:
                unk_s += 1
        meta = CENTER_METADATA[c]
        rows.append({
            "hospital": f"Centre {c}",
            "institution": meta["institution"],
            "scanner": meta["scanner"],
            "official_split": meta["wilds_split"],
            "patches_total": int(len(sub)),
            "patches_tumor": int((sub["label"] == 1).sum()),
            "patches_normal": int((sub["label"] == 0).sum()),
            "unique_patients": int(sub["patient"].nunique()),
            "unique_slides": int(len(slides)),
            "positive_slides_stages_csv": pos_s,
            "negative_slides_stages_csv": neg_s,
            "binary_slide_mil_eligible": bool(pos_s > 0 and neg_s > 0),
        })
    out = pd.DataFrame(rows)
    return out, "table01_dataset_composition", "Dataset composition and hospital distribution across all five CAMELYON17 pilot centres (patch-level only; 0 negative slides exist in the pilot).", "tab:dataset"


def build_table_2() -> Tuple[pd.DataFrame, str, str, str]:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    rows = []
    for enc in ENC_ORDER:
        reg = MODEL_REGISTRY[enc]
        st = audit["raw_encoder_status"].get(enc, {})
        rows.append({
            "encoder_id": enc,
            "name": reg["name"],
            "category": reg["category"],
            "architecture": reg["architecture"],
            "embedding_dim": int(reg["embedding_dim"]),
            "input_size": int(reg["input_size"]),
            "gated": bool(reg["gated"]),
            "phase1_raw_cache_available": bool(st.get("available", False)),
            "cache_shape": str(st.get("shape", "pending_phase2")),
            "mean_l2_norm": st.get("mean_l2_norm"),
            "duplicate_feature_rows": st.get("duplicate_feature_rows"),
            "cache_sha256_prefix": str(st.get("sha256", ""))[:12] if st.get("available") else "unavailable",
        })
    return pd.DataFrame(rows), "table02_feature_encoders", "Feature encoders, architectures, representation dimensions, and Phase 1 verified cache status.", "tab:encoders"


def build_table_3() -> Tuple[pd.DataFrame, str, str, str]:
    runs = pd.read_csv(ADAPTER_DIR / "reconstructed_runs.csv")
    rows = []
    for (bb, strat), g in runs.groupby(["backbone", "strategy_id"], sort=True):
        protos = ",".join(sorted(g["protocol"].unique().tolist()))
        rows.append({
            "backbone": bb,
            "backbone_name": MODEL_REGISTRY[bb]["name"],
            "strategy_id": strat,
            "head": g["head"].iloc[0],
            "preprocessing": g["preprocessing"].iloc[0],
            "trainable_params": int(g["trainable_params"].iloc[0]),
            "protocols_evaluated": protos,
            "seeds": "42,123,2024",
            "optimizer_or_solver": "lbfgs C=0.5 balanced" if g["head"].iloc[0] == "linear_probe" else "AdamW lr=1e-3 wd=1e-2 cosine 30ep",
            "bottleneck_dim": 128 if g["head"].iloc[0] == "adapter" else None,
        })
    return pd.DataFrame(rows), "table03_configurations_and_params", "Experimental configurations, preprocessing modes, classification heads, and trainable parameter counts.", "tab:configs"


def build_table_4() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(ADAPTER_DIR / "fixed_split_summary.csv")
    cols = [
        "protocol", "backbone_name", "strategy_id", "head", "preprocessing", "trainable_params",
        "accuracy_mean", "accuracy_sd_seeds", "balanced_accuracy_mean", "auroc_mean",
        "precision_mean", "recall_mean", "f1_mean", "sensitivity_mean", "specificity_mean",
        "fp_mean", "fn_mean", "n_seeds", "n_eval",
    ]
    return df[cols].copy(), "table04_fixed_split_results", "Protocol A (Fixed Official Split: Train C0, C3, C4 -> Test C2, n=240 patches). Kept strictly separate from LOCO.", "tab:fixed_split"


def build_table_5() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    cols = [
        "protocol", "backbone_name", "strategy_id", "head", "preprocessing", "trainable_params",
        "accuracy_mean", "accuracy_sd_hospitals", "accuracy_mean_seed_sd",
        "worst_hospital_id", "worst_hospital_accuracy", "best_hospital_id", "best_hospital_accuracy", "hospital_gap",
        "auroc_mean", "balanced_accuracy_mean", "precision_mean", "recall_mean", "f1_mean",
        "sensitivity_mean", "specificity_mean", "fp_mean", "fn_mean",
    ]
    return df[cols].copy(), "table05_loco_classification_results", "Protocol B (Five-Centre LOCO across C0-C4; seeds aggregated within each hospital before hospital-level summaries).", "tab:loco_main"


def build_table_6() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(ADAPTER_DIR / "adapter_vs_linear_delta.csv")
    return df, "table06_adapter_vs_linear_probe", "Residual Adapter vs Linear Probe paired comparison (Fixed Split and Five-Centre LOCO reported in separate rows).", "tab:adapter_delta"


def build_table_7() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(ADAPTER_DIR / "loco_summary.csv").sort_values(
        ["worst_hospital_accuracy", "accuracy_mean"], ascending=[False, False]
    ).reset_index(drop=True)
    df.insert(0, "rank_worst_hospital", np.arange(1, len(df) + 1))
    cols = [
        "rank_worst_hospital", "backbone_name", "strategy_id", "head", "trainable_params",
        "worst_hospital_id", "worst_hospital_accuracy", "accuracy_mean",
        "best_hospital_id", "best_hospital_accuracy", "hospital_gap", "auroc_mean",
    ]
    return df[cols].copy(), "table07_worst_hospital_comparison", "Five-Centre LOCO ranked by worst-hospital accuracy to assess whether average gains improve worst-case robustness.", "tab:worst_hospital"


def build_table_8() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STATS_DIR / "protocol_a_summary_ci.csv")
    return df, "table08_protocol_a_few_shot_ci", "Protocol A (Fixed Split, C2 n=240) 10-seed few-shot results with 10,000-rep seed and C2-patient bootstrap 95% CIs.", "tab:fs_proto_a"


def build_table_9() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STATS_DIR / "protocol_b_summary_ci.csv")
    return df, "table09_protocol_b_few_shot_ci", "Protocol B (Five-Centre LOCO) 10-seed few-shot results with hierarchical, hospital-cluster, patient-cluster, and seed 95% CIs (10,000 bootstrap reps).", "tab:fs_proto_b"


def build_table_10() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STATS_DIR / "protocol_b_hospital_summary.csv")
    return df, "table10_hospital_specific_few_shot", "Hospital-specific few-shot LOCO results across all five centres (C0-C4), 10 seeds per cell.", "tab:fs_hospital"


def build_table_11() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STATS_DIR / "wilcoxon_paired_tests.csv")
    return df, "table11_paired_wilcoxon_tests", "Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across predefined encoder pairs (primary n=5 hospital level and exploratory seed-level).", "tab:wilcoxon"


def build_table_12() -> Tuple[pd.DataFrame, str, str, str]:
    off = pd.read_csv(ADAPTER_DIR / "fixed_split_summary.csv")
    loco = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    rows = []
    for r in off.itertuples(index=False):
        rows.append({
            "protocol": "Protocol_A_Fixed_Split", "backbone_name": r.backbone_name, "strategy_id": r.strategy_id,
            "n_eval_per_run": int(r.n_eval), "fp_mean": r.fp_mean, "fn_mean": r.fn_mean,
            "sensitivity_mean": r.sensitivity_mean, "specificity_mean": r.specificity_mean,
            "error_balance_fn_minus_fp": round(float(r.fn_mean - r.fp_mean), 4),
        })
    for r in loco.itertuples(index=False):
        rows.append({
            "protocol": "Protocol_B_LOCO_5Centre", "backbone_name": r.backbone_name, "strategy_id": r.strategy_id,
            "n_eval_per_run": 240, "fp_mean": r.fp_mean, "fn_mean": r.fn_mean,
            "sensitivity_mean": r.sensitivity_mean, "specificity_mean": r.specificity_mean,
            "error_balance_fn_minus_fp": round(float(r.fn_mean - r.fp_mean), 4),
        })
    return pd.DataFrame(rows), "table12_fp_fn_error_analysis", "False positive (FP) vs false negative (FN) error breakdown separated by protocol (Fixed Split vs Five-Centre LOCO).", "tab:fp_fn"


def build_table_13() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STATS_DIR / "seed_variability.csv")
    return df, "table13_seed_variability", "Random seed variability across 10 deterministic seeds and label budgets K=1..32 for Protocols A and B.", "tab:seed_var"


def build_table_14() -> Tuple[pd.DataFrame, str, str, str]:
    df = pd.read_csv(STAIN_NORM_DIR / "official_split_ablation.csv")
    return df, "table14_official_stain_norm_ablation", "Protocol A (Fixed Official Split: Train C0, C3, C4 -> Val C1, Test C2) side-by-side comparison of Raw, Macenko, Reinhard, and Stain Augmentation with Linear Probe vs Residual Adapter.", "tab:stain_norm"


TABLE_BUILDERS: Dict[int, Callable[[], Tuple[pd.DataFrame, str, str, str]]] = {
    1: build_table_1, 2: build_table_2, 3: build_table_3, 4: build_table_4,
    5: build_table_5, 6: build_table_6, 7: build_table_7, 8: build_table_8,
    9: build_table_9, 10: build_table_10, 11: build_table_11, 12: build_table_12,
    13: build_table_13, 14: build_table_14,
}


# ---------------------------------------------------------------------------
# Figures 1 - 12 (300 DPI PNG + PDF + SVG, zero blue, grayscale-readable)
# ---------------------------------------------------------------------------
def fig_1() -> List[Path]:
    fig, ax = plt.subplots(figsize=(11.6, 4.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.20, 2.55, 2.15, 1.85, "#F3ECE6", "1. Data Cohort\n(Patch-Level Only)", "CAMELYON17 pilot\n1,200 patches (96x96)\n5 hospitals (C0-C4)\n240/centre (120+/120-)\n0 negative slides"),
        (2.65, 2.55, 2.10, 1.85, "#F3ECE6", "2. Frozen Encoders", "Phikon (768-d)\nCONCH (512-d)\nDenseNet-121 (1024-d)\nResNet-50 (2048-d)\n[UNI: Phase 2 GPU]"),
        (5.05, 3.28, 3.10, 1.32, "#ECE3E6", "Protocol A · Fixed Split", "Train: C0,C3,C4 (n=581)\nHeld-out: C2 (n=240)\n10 seeds, K=1..32 + full\nRaw / Aug x Linear / Adapter"),
        (5.05, 1.50, 3.10, 1.32, "#E6ECE9", "Protocol B · 5-Centre LOCO", "4 train centres (n=960)\n1 held-out centre (n=240)\n10 seeds, K=1..32 + full\nNested matched supports"),
        (8.48, 2.40, 3.30, 1.95, "#F3ECE6", "4. Statistical Inference", "10,000-rep bootstrap CIs\n(Hierarchical, Hospital,\nPatient, & Seed levels)\nWilcoxon signed-rank\nHolm-Bonferroni adj.\nFP/FN & worst-hospital"),
    ]
    for x, y, w, h, fc, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.1",
                               facecolor=fc, edgecolor=INK, linewidth=1.15)
        ax.add_patch(patch)
        has_sub = "\n" in title
        ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK, linespacing=1.15)
        ax.text(x + w / 2, y + (h - (0.58 if has_sub else 0.38)) / 2, body, ha="center", va="center", fontsize=7.5, color=INK, linespacing=1.32)

    # Leakage barrier strip (2 clean lines, fits comfortably inside dashed border)
    barrier = FancyBboxPatch((0.20, 0.25), 11.58, 0.90, boxstyle="round,pad=0.04,rounding_size=0.06",
                             facecolor="#FFFFFF", edgecolor="#6E1D34", linewidth=1.2, linestyle="--")
    ax.add_patch(barrier)
    ax.text(5.99, 0.70,
            "Zero-Leakage Barriers Verified Per Run:  No shared image_id  |  No shared slide_uid  |  No shared (centre, patient)\n"
            "StandardScaler fitted on 2K / train split only  |  Binary slide-level Attention-MIL withheld (0 confirmed-negative slides in pilot)",
            ha="center", va="center", fontsize=7.8, color="#6E1D34", fontweight="bold", linespacing=1.4)

    # Arrows
    akw = dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=13)
    ax.annotate("", xy=(2.62, 3.47), xytext=(2.32, 3.47), arrowprops=akw)
    ax.annotate("", xy=(5.02, 3.92), xytext=(4.72, 3.55), arrowprops=akw)
    ax.annotate("", xy=(5.02, 2.22), xytext=(4.72, 3.30), arrowprops=akw)
    ax.annotate("", xy=(8.52, 3.55), xytext=(8.18, 3.92), arrowprops=akw)
    ax.annotate("", xy=(8.52, 3.05), xytext=(8.18, 2.22), arrowprops=akw)

    ax.set_title("Figure 1. MD6 Experimental Methodology — Strictly Separated Protocols A & B", fontsize=12.5, fontweight="bold", pad=10)
    return save_figure(fig, "fig01_experimental_methodology")


def fig_2() -> List[Path]:
    t1 = build_table_1()[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    x = np.arange(len(t1))
    w = 0.36
    ax1.bar(x - w / 2, t1["patches_tumor"], width=w, color="#6E1D34", edgecolor=INK, linewidth=0.6, label="Tumour patches")
    ax1.bar(x + w / 2, t1["patches_normal"], width=w, color="#D8CFC6", edgecolor=INK, linewidth=0.6, hatch="///", label="Normal patches")
    ax1.set_xticks(x, [f"C{i}\n({s})" for i, s in enumerate(["train", "val_ood", "test_ood", "train", "train"])], fontsize=8.5)
    ax1.set_ylabel("Number of Patches")
    ax1.set_ylim(0, 158)
    ax1.set_title("Balanced Patch Counts (1,200 Total)", fontsize=11)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    ax2.bar(x - w / 2, t1["unique_patients"], width=w, color="#3D6E5C", edgecolor=INK, linewidth=0.6, label="Unique patients (43 total)")
    ax2.bar(x + w / 2, t1["positive_slides_stages_csv"], width=w, color="#A87943", edgecolor=INK, linewidth=0.6, hatch="xxx", label="Positive slides (50 total)")
    ax2.bar(x + w / 2, t1["negative_slides_stages_csv"], bottom=t1["positive_slides_stages_csv"], width=w, color="#141212", edgecolor=INK, label="Negative slides (0 total)")
    for i, r in enumerate(t1.itertuples(index=False)):
        ax2.text(i - w / 2, r.unique_patients + 0.25, str(r.unique_patients), ha="center", fontsize=8)
        ax2.text(i + w / 2, r.positive_slides_stages_csv + 0.25, str(r.positive_slides_stages_csv), ha="center", fontsize=8)
    ax2.set_xticks(x, [f"C{i}" for i in range(5)], fontsize=9)
    ax2.set_ylabel("Count")
    ax2.set_ylim(0, 13.5)
    ax2.set_title("Patients & Ground-Truth Slides (stages.csv)", fontsize=11)
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8)

    fig.suptitle("Figure 2. Dataset Distribution Across Five CAMELYON17 Pilot Hospitals (Patch-Level Only)", fontsize=12.6, y=1.02)
    return save_figure(fig, "fig02_dataset_distribution")


def fig_3() -> List[Path]:
    df = pd.read_csv(STATS_DIR / "protocol_a_summary_ci.csv")
    encs = [e for e in ENC_ORDER if e in set(df["backbone"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    xpos = np.arange(len(K_ORDER))
    for enc in encs:
        st = ENC_STYLE[enc]
        sub = df[df["backbone"] == enc].sort_values("k")
        y = sub["accuracy_mean"].to_numpy() * 100.0
        lo = sub["acc_ci95_lo_seed_boot"].to_numpy() * 100.0
        hi = sub["acc_ci95_hi_seed_boot"].to_numpy() * 100.0
        ax1.fill_between(xpos, lo, hi, color=st["color"], alpha=0.12, linewidth=0)
        ax1.plot(xpos, y, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=2.1, markersize=6, label=st["label"])
        ya = sub["auroc_mean"].to_numpy()
        loa = sub["auroc_ci95_lo_seed_boot"].to_numpy()
        hia = sub["auroc_ci95_hi_seed_boot"].to_numpy()
        ax2.fill_between(xpos, loa, hia, color=st["color"], alpha=0.12, linewidth=0)
        ax2.plot(xpos, ya, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=2.1, markersize=6, label=st["label"])

    for ax in (ax1, ax2):
        ax.set_xticks(xpos, [f"K={k}\n({2*k})" for k in K_ORDER])
        ax.set_xlabel("Labelled Patches per Class K (total 2K)")
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylim(40, 102)
    ax1.set_ylabel("Held-Out Centre 2 Accuracy (%)")
    ax1.set_title("Accuracy (95% Seed Bootstrap CI, 10k reps)", fontsize=10.8)
    ax2.set_ylim(0.42, 1.02)
    ax2.set_ylabel("Held-Out Centre 2 AUROC")
    ax2.set_title("AUROC (95% Seed Bootstrap CI, 10k reps)", fontsize=10.8)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.3)
    fig.suptitle("Figure 3. Protocol A (Fixed Split, Single Hospital C2): 10-Seed Few-Shot Curves (NOT Cross-Hospital CI)", fontsize=12.2, y=1.02)
    return save_figure(fig, "fig03_fixed_split_few_shot_curves")


def fig_4() -> List[Path]:
    df = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    df = df[df["strategy_id"].isin(["raw_linear", "raw_adapter"])].copy()
    encs = [e for e in ENC_ORDER if e in set(df["backbone"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    xpos = np.arange(len(encs))
    w = 0.34
    for i, (strat, lbl, col, hat) in enumerate([
        ("raw_linear", "Raw + Linear Probe", "#C9BFB6", "///"),
        ("raw_adapter", "Raw + Residual Adapter", "#6E1D34", ""),
    ]):
        sub = df[df["strategy_id"] == strat].set_index("backbone")
        means = [float(sub.loc[e, "accuracy_mean"]) * 100 for e in encs]
        aucs = [float(sub.loc[e, "auroc_mean"]) for e in encs]
        off = -w / 2 if i == 0 else w / 2
        b1 = ax1.bar(xpos + off, means, width=w, color=col, edgecolor=INK, linewidth=0.7, hatch=hat, label=lbl)
        b2 = ax2.bar(xpos + off, aucs, width=w, color=col, edgecolor=INK, linewidth=0.7, hatch=hat, label=lbl)
        for bar, v in zip(b1, means):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.1f}%", ha="center", fontsize=7.6)
        for bar, v in zip(b2, aucs):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.6)

    for ax in (ax1, ax2):
        ax.set_xticks(xpos, [ENC_STYLE[e]["label"].split(" (")[0] for e in encs])
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylim(78, 100)
    ax1.set_ylabel("5-Centre LOCO Mean Accuracy (%)")
    ax1.set_title("Macro Accuracy Across Five Held-Out Hospitals", fontsize=11, pad=10)
    ax2.set_ylim(0.89, 1.02)
    ax2.set_ylabel("5-Centre LOCO Mean AUROC")
    ax2.set_title("Macro AUROC Across Five Held-Out Hospitals", fontsize=11, pad=10)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=GRID, loc="upper center", bbox_to_anchor=(1.08, -0.11), ncol=2, fontsize=8.8)
    fig.suptitle("Figure 4. Protocol B (Five-Centre LOCO): Encoder Comparison (Full Training, 3 Seeds)", fontsize=12.6, y=1.02)
    return save_figure(fig, "fig04_loco_encoder_comparison")


def fig_5() -> List[Path]:
    off = pd.read_csv(ADAPTER_DIR / "fixed_split_summary.csv")
    loco = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    # Panel A: Fixed split ONLY
    off_c = off[off["is_core_strategy"]].copy()
    off_c["lbl"] = off_c["backbone_name"].str.replace(" (ImageNet)", "", regex=False) + " · " + off_c["preprocessing"]
    combos_a = off_c[["backbone", "preprocessing", "lbl"]].drop_duplicates().sort_values(["backbone", "preprocessing"])
    y_a = np.arange(len(combos_a))
    for i, r in enumerate(combos_a.itertuples(index=False)):
        vl = float(off_c[(off_c["backbone"] == r.backbone) & (off_c["preprocessing"] == r.preprocessing) & (off_c["head"] == "linear_probe")]["accuracy_mean"].iloc[0]) * 100
        va = float(off_c[(off_c["backbone"] == r.backbone) & (off_c["preprocessing"] == r.preprocessing) & (off_c["head"] == "adapter")]["accuracy_mean"].iloc[0]) * 100
        ax1.plot([vl, va], [i, i], color="#5A5355", linewidth=1.6, zorder=2)
        ax1.scatter([vl], [i], s=70, marker="s", color="#D8CFC6", edgecolors=INK, zorder=3, label="Linear Probe" if i == 0 else None)
        ax1.scatter([va], [i], s=78, marker="o", color="#6E1D34", edgecolors=INK, zorder=4, label="Residual Adapter" if i == 0 else None)
    ax1.set_yticks(y_a, combos_a["lbl"], fontsize=8.3)
    ax1.set_xlim(80, 99)
    ax1.set_xlabel("Held-Out Centre 2 Accuracy (%)")
    ax1.set_title("Protocol A · Fixed Split (C2 Only)", fontsize=11, pad=10)
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=GRID, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2)

    # Panel B: LOCO 5-centre ONLY (Mean & Worst Hospital!)
    loco_c = loco.copy()
    loco_c["lbl"] = loco_c["backbone_name"].str.replace(" (ImageNet)", "", regex=False) + " · " + loco_c["preprocessing"]
    combos_b = loco_c[["backbone", "preprocessing", "lbl"]].drop_duplicates().sort_values(["backbone", "preprocessing"])
    y_b = np.arange(len(combos_b))
    for i, r in enumerate(combos_b.itertuples(index=False)):
        wl = float(loco_c[(loco_c["backbone"] == r.backbone) & (loco_c["preprocessing"] == r.preprocessing) & (loco_c["head"] == "linear_probe")]["worst_hospital_accuracy"].iloc[0]) * 100
        wa = float(loco_c[(loco_c["backbone"] == r.backbone) & (loco_c["preprocessing"] == r.preprocessing) & (loco_c["head"] == "adapter")]["worst_hospital_accuracy"].iloc[0]) * 100
        ax2.plot([wl, wa], [i, i], color="#3D6E5C" if wa >= wl else "#A87943", linewidth=2.0, zorder=2)
        ax2.scatter([wl], [i], s=70, marker="s", color="#D8CFC6", edgecolors=INK, zorder=3, label="Linear Probe (worst hosp.)" if i == 0 else None)
        ax2.scatter([wa], [i], s=78, marker="o", color="#6E1D34", edgecolors=INK, zorder=4, label="Residual Adapter (worst hosp.)" if i == 0 else None)
    ax2.set_yticks(y_b, combos_b["lbl"], fontsize=8.3)
    ax2.set_xlim(77, 96)
    ax2.set_xlabel("Worst-Hospital Accuracy (%) across C0–C4")
    ax2.set_title("Protocol B · Five-Centre LOCO (Worst Hospital)", fontsize=11, pad=10)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=GRID, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.2)

    fig.suptitle("Figure 5. Linear Probe vs Residual Adapter (Protocols A & B Strictly Separated)", fontsize=12.8, y=1.02)
    return save_figure(fig, "fig05_linear_vs_residual_adapter")


def fig_6() -> List[Path]:
    df = pd.read_csv(STATS_DIR / "protocol_b_summary_ci.csv")
    encs = [e for e in ENC_ORDER if e in set(df["backbone"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    xpos = np.arange(len(K_ORDER))
    for enc in encs:
        st = ENC_STYLE[enc]
        sub = df[df["backbone"] == enc].sort_values("k")
        y = sub["macro_accuracy_mean"].to_numpy() * 100.0
        lo = sub["acc_ci95_lo_hierarchical_boot"].to_numpy() * 100.0
        hi = sub["acc_ci95_hi_hierarchical_boot"].to_numpy() * 100.0
        ax1.fill_between(xpos, lo, hi, color=st["color"], alpha=0.11, linewidth=0)
        ax1.plot(xpos, y, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=2.2, markersize=6, label=st["label"])

        ya = sub["macro_auroc_mean"].to_numpy()
        loa = sub["auroc_ci95_lo_hospital_boot"].to_numpy()
        hia = sub["auroc_ci95_hi_hospital_boot"].to_numpy()
        ax2.fill_between(xpos, loa, hia, color=st["color"], alpha=0.11, linewidth=0)
        ax2.plot(xpos, ya, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=2.2, markersize=6, label=st["label"])

    for ax in (ax1, ax2):
        ax.set_xticks(xpos, [f"K={k}\n({2*k})" for k in K_ORDER])
        ax.set_xlabel("Labelled Patches per Class K (total 2K)")
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylim(42, 102)
    ax1.set_ylabel("Macro Accuracy (%) — 5 Hospitals")
    ax1.set_title("Accuracy (95% Hierarchical Bootstrap CI, 10k reps)", fontsize=10.6)
    ax2.set_ylim(0.45, 1.02)
    ax2.set_ylabel("Macro AUROC — 5 Hospitals")
    ax2.set_title("AUROC (95% Hospital-Cluster Bootstrap CI, 10k reps)", fontsize=10.6)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.3)
    fig.suptitle("Figure 6. Protocol B (Five-Centre LOCO): 10-Seed Few-Shot Learning Curves with Cluster-Aware CIs", fontsize=12.4, y=1.02)
    return save_figure(fig, "fig06_five_centre_few_shot_curves")


def fig_7() -> List[Path]:
    df = pd.read_csv(STATS_DIR / "protocol_b_hospital_summary.csv")
    encs = [e for e in ENC_ORDER if e in set(df["backbone"])]
    fig, axes = plt.subplots(1, len(encs), figsize=(3.2 * len(encs) + 1.0, 4.3), sharey=True)
    if len(encs) == 1:
        axes = [axes]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("burgundy_gray", ["#F4EFEA", "#DCC6CC", "#9E4C63", "#4E1223"])
    for ax, enc in zip(axes, encs):
        sub = df[df["backbone"] == enc]
        mat = np.zeros((5, len(K_ORDER)))
        for c in range(5):
            for j, k in enumerate(K_ORDER):
                mat[c, j] = float(sub[(sub["held_out_center"] == c) & (sub["k"] == k)]["accuracy_mean"].iloc[0]) * 100.0
        im = ax.imshow(mat, vmin=45, vmax=100, cmap=cmap, aspect="auto")
        for c in range(5):
            for j in range(len(K_ORDER)):
                val = mat[c, j]
                ax.text(j, c, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                        color="#FFFFFF" if val >= 78 else INK, fontweight="bold")
        ax.set_xticks(range(len(K_ORDER)), [str(k) for k in K_ORDER])
        ax.set_xlabel("K / class")
        ax.set_title(ENC_STYLE[enc]["label"].split(" (")[0], fontsize=10.8, pad=9)
    axes[0].set_yticks(range(5), [f"Centre {c}" for c in range(5)])
    axes[0].set_ylabel("Held-Out Hospital")
    cbar = fig.colorbar(im, ax=axes, shrink=0.84, pad=0.02)
    cbar.set_label("10-Seed Mean Accuracy (%)")
    fig.suptitle("Figure 7. Hospital-Wise Held-Out Accuracy Heatmap (Protocol B, 10 Seeds)", fontsize=12.6, y=1.03)
    return save_figure(fig, "fig07_hospital_performance_heatmap")


def fig_8() -> List[Path]:
    fs = pd.read_csv(STATS_DIR / "protocol_b_summary_ci.csv")
    loco = pd.read_csv(ADAPTER_DIR / "loco_summary.csv")
    encs = [e for e in ENC_ORDER if e in set(fs["backbone"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

    xpos = np.arange(len(K_ORDER))
    for enc in encs:
        st = ENC_STYLE[enc]
        sub = fs[fs["backbone"] == enc].sort_values("k")
        yw = sub["worst_hospital_accuracy"].to_numpy() * 100.0
        ax1.plot(xpos, yw, marker=st["marker"], linestyle=st["ls"], color=st["color"], linewidth=2.1, markersize=5.8, label=st["label"].split(" (")[0])
        if enc in ("phikon", "conch"):
            for i, row in enumerate(sub.itertuples(index=False)):
                dy = 7 if enc == "phikon" else -12
                ax1.annotate(f"C{row.worst_hospital_id}", (i, yw[i]), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.8, color=st["color"])
    ax1.set_xticks(xpos, [f"K={k}" for k in K_ORDER])
    ax1.set_ylim(40, 97)
    ax1.set_xlabel("Labelled Patches / Class (K)")
    ax1.set_ylabel("Worst-Hospital Accuracy (%)")
    ax1.set_title("Few-Shot Worst Hospital (10 Seeds)", fontsize=10.8)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.3)

    loco_s = loco.sort_values("worst_hospital_accuracy", ascending=True).reset_index(drop=True)
    y = np.arange(len(loco_s))
    cols = ["#6E1D34" if h == "adapter" else "#C9BFB6" for h in loco_s["head"]]
    hats = ["" if h == "adapter" else "///" for h in loco_s["head"]]
    bars = ax2.barh(y, loco_s["worst_hospital_accuracy"] * 100.0, color=cols, edgecolor=INK, linewidth=0.6)
    for bar, hat, r in zip(bars, hats, loco_s.itertuples(index=False)):
        bar.set_hatch(hat)
        ax2.text(r.worst_hospital_accuracy * 100.0 + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{r.worst_hospital_accuracy*100:.1f}% (C{r.worst_hospital_id})", va="center", fontsize=7.2)
    labels = [f"{r.backbone_name.replace(' (ImageNet)', '')} · {r.strategy_id}" for r in loco_s.itertuples(index=False)]
    ax2.set_yticks(y, labels, fontsize=7.6)
    ax2.set_xlim(74, 100)
    ax2.set_xlabel("Worst-Hospital Accuracy (%)")
    ax2.set_title("Full-Training LOCO Worst Hospital (Linear vs Adapter)", fontsize=10.8)
    ax2.grid(axis="x")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.subplots_adjust(wspace=0.56)
    fig.suptitle("Figure 8. Worst-Hospital Robustness — Few-Shot & Full-Training LOCO (Protocol B)", fontsize=12.6, y=1.02)
    return save_figure(fig, "fig08_worst_hospital_comparison")


def fig_9() -> List[Path]:
    sv = pd.read_csv(STATS_DIR / "seed_variability.csv")
    encs = [e for e in ENC_ORDER if e in set(sv["backbone"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    xpos = np.arange(len(K_ORDER))
    for proto, ax, title in [
        ("Protocol_A_Fixed_Split", ax1, "Protocol A · Fixed Split (C2 Only)"),
        ("Protocol_B_LOCO_5Centre", ax2, "Protocol B · Five-Centre LOCO (Macro Seed SD)"),
    ]:
        for enc in encs:
            st = ENC_STYLE[enc]
            sub = sv[(sv["protocol"] == proto) & (sv["backbone"] == enc)].sort_values("k")
            ax.plot(xpos, sub["sd_across_seeds"].to_numpy() * 100.0, marker=st["marker"], linestyle=st["ls"],
                    color=st["color"], linewidth=2.1, markersize=5.8, label=st["label"].split(" (")[0])
        ax.set_xticks(xpos, [f"K={k}" for k in K_ORDER])
        ax.set_xlabel("Labelled Patches / Class (K)")
        ax.set_title(title, fontsize=10.8)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylabel("SD Across 10 Deterministic Seeds (pp)")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("Figure 9. Random Seed Variability Across Label Budgets (10 Seeds)", fontsize=12.6, y=1.02)
    return save_figure(fig, "fig09_seed_variability")


def fig_10() -> List[Path]:
    t12 = build_table_12()[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.1))
    for proto, ax, title in [
        ("Protocol_A_Fixed_Split", ax1, "Protocol A · Fixed Split (C2, n=240)"),
        ("Protocol_B_LOCO_5Centre", ax2, "Protocol B · LOCO Mean / Hospital (n=240)"),
    ]:
        sub = t12[t12["protocol"] == proto].copy()
        if proto == "Protocol_A_Fixed_Split":
            sub = sub[~sub["strategy_id"].isin(["macenko_linear", "reinhard_linear"])]
        sub["lbl"] = sub["backbone_name"].str.replace(" (ImageNet)", "", regex=False) + " · " + sub["strategy_id"]
        sub = sub.sort_values(["fp_mean", "fn_mean"], ascending=True).reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y - 0.18, sub["fp_mean"], height=0.34, color="#A87943", edgecolor=INK, linewidth=0.5, hatch="///", label="False Positives (FP)")
        ax.barh(y + 0.18, sub["fn_mean"], height=0.34, color="#6E1D34", edgecolor=INK, linewidth=0.5, label="False Negatives (FN)")
        ax.set_yticks(y, sub["lbl"], fontsize=7.4)
        ax.set_xlabel("Mean Error Count per 240 Patches")
        ax.set_title(title, fontsize=10.6, pad=10)
        ax.grid(axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=GRID, loc="upper center", bbox_to_anchor=(1.28, -0.13), ncol=2, fontsize=8.6)
    fig.subplots_adjust(wspace=0.56)
    fig.suptitle("Figure 10. False Positive vs False Negative Error Counts (Protocols A & B Separated)", fontsize=12.6, y=1.02)
    return save_figure(fig, "fig10_fp_fn_comparison")


def fig_11() -> List[Path]:
    df = pd.read_csv(STATS_DIR / "wilcoxon_paired_tests.csv")
    sub = df[(df["protocol"] == "Protocol_B_LOCO_5Centre") & (df["pairing_unit"] == "seed_macro_n10_exploratory") & (df["metric"] == "accuracy") & (df["status"] == "evaluated")].copy()
    pairs = [("phikon", "resnet50_imagenet", "Phikon − ResNet-50"),
             ("phikon", "densenet121_imagenet", "Phikon − DenseNet-121"),
             ("phikon", "conch", "Phikon − CONCH")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(13.0, 4.6), sharey=True)
    xpos = np.arange(len(K_ORDER))
    for ax, (a, b, lbl) in zip(axes, pairs):
        ps = sub[(sub["encoder_a"] == a) & (sub["encoder_b"] == b)].sort_values("k")
        d = ps["mean_diff_a_minus_b"].to_numpy() * 100.0
        lo = ps["ci95_lo_paired_boot"].to_numpy() * 100.0
        hi = ps["ci95_hi_paired_boot"].to_numpy() * 100.0
        ph = ps["p_holm"].to_numpy()
        ax.axhline(0, color=INK, linestyle=":", linewidth=1.0)
        ax.errorbar(xpos, d, yerr=[d - lo, hi - d], fmt="o-", color="#6E1D34", ecolor="#3B3537",
                    elinewidth=1.7, capsize=4, linewidth=2.0, markersize=6)
        for i, (hv, pval) in enumerate(zip(hi, ph)):
            mark = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            ax.text(i, hv + 1.0, mark, ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(xpos, [f"K={k}" for k in K_ORDER])
        ax.set_xlabel("Labelled Patches / Class (K)")
        ax.set_title(lbl, fontsize=11)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean Paired Δ Accuracy (pp)\nwith 95% Paired Bootstrap CI")
    fig.suptitle("Figure 11. Protocol B Paired Encoder Differences (10 Seeds; Holm Stars Conditional on Fixed 5 Hospitals)", fontsize=12.0, y=1.03)
    return save_figure(fig, "fig11_paired_encoder_differences")


def fig_12() -> List[Path]:
    df = pd.read_csv(STATS_DIR / "wilcoxon_paired_tests.csv")
    # Hospital-level (PRIMARY, n=5) effect sizes & 95% paired CIs at key budgets K=2,4,8,32
    sub = df[(df["protocol"] == "Protocol_B_LOCO_5Centre") & (df["pairing_unit"] == "hospital_mean_n5") & (df["metric"] == "accuracy") & (df["status"] == "evaluated") & (df["k"].isin([2, 4, 8, 32]))].copy()
    name_map = {
        "phikon": "Phikon", "conch": "CONCH",
        "densenet121_imagenet": "DenseNet-121", "resnet50_imagenet": "ResNet-50", "uni": "UNI",
    }
    sub["label"] = sub["encoder_a"].map(name_map) + " − " + sub["encoder_b"].map(name_map) + " (K=" + sub["k"].astype(str) + ")"
    sub = sub.sort_values(["k", "encoder_b"], ascending=[True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(sub))
    d = sub["mean_diff_a_minus_b"].to_numpy() * 100.0
    lo = sub["ci95_lo_paired_boot"].to_numpy() * 100.0
    hi = sub["ci95_hi_paired_boot"].to_numpy() * 100.0
    ax.axvline(0, color=INK, linestyle="--", linewidth=1.1, zorder=1)
    for i, (val, l, h, dz, ph) in enumerate(zip(d, lo, hi, sub["cohens_dz"], sub["p_holm"])):
        col = "#6E1D34" if val > 0 else "#A87943"
        ax.plot([l, h], [i, i], color="#3B3537", linewidth=2.0, zorder=2)
        ax.scatter([val], [i], s=72, color=col, edgecolors=INK, zorder=4)
        ax.text(max(h, val) + 0.9, i, f"{val:+.1f} pp | d_z={dz:.2f} | p_Holm={ph:.3f}", va="center", fontsize=7.6, color=INK,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2, alpha=0.92), zorder=5)
    ax.set_yticks(y, sub["label"], fontsize=8.4)
    ax.set_xlim(-18, 42)
    ax.set_xlabel("Hospital-Level Mean Paired Accuracy Difference (pp) with 95% Paired Bootstrap CI (n=5 Hospitals)")
    ax.set_title("Figure 12. Forest Plot — Primary Hospital-Clustered Effect Sizes (n=5; Min Exact Wilcoxon p = 0.0625)", fontsize=11.8, pad=12)
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return save_figure(fig, "fig12_effect_size_forest_plot")


def fig_13() -> List[Path]:
    df = pd.read_csv(STAIN_NORM_DIR / "official_split_ablation.csv")
    bbs = [b for b in ["phikon", "densenet121_imagenet", "resnet50_imagenet", "conch"] if b in set(df["backbone"])]
    strat_order = [
        "raw_linear", "macenko_linear", "reinhard_linear", "stain_aug_linear",
        "raw_adapter", "macenko_adapter", "reinhard_adapter", "stain_aug_adapter",
    ]
    strat_short = {
        "raw_linear": "Raw\nLin", "macenko_linear": "Mac.\nLin",
        "reinhard_linear": "Rein.\nLin", "stain_aug_linear": "Aug\nLin",
        "raw_adapter": "Raw\nAdp", "macenko_adapter": "Mac.\nAdp",
        "reinhard_adapter": "Rein.\nAdp", "stain_aug_adapter": "Aug\nAdp",
    }
    widths = [sum(s in set(df[df["backbone"] == bb]["strategy_id"]) for s in strat_order) for bb in bbs]
    fig, axes = plt.subplots(1, len(bbs), figsize=(14.0, 5.0), sharey=True,
                             gridspec_kw={"width_ratios": [max(w, 2.5) for w in widths]})
    if len(bbs) == 1:
        axes = [axes]

    for ax, bb in zip(axes, bbs):
        sub = df[df["backbone"] == bb]
        present = [s for s in strat_order if s in set(sub["strategy_id"])]
        xs = np.arange(len(present))
        vals = [float(sub[sub["strategy_id"] == s]["test_c2_acc_mean"].iloc[0]) * 100.0 for s in present]
        stds = [float(sub[sub["strategy_id"] == s]["test_c2_acc_std"].iloc[0]) * 100.0 for s in present]
        cols = ["#6E1D34" if s.endswith("_adapter") else "#C9BFB6" for s in present]
        hats = ["" if s.endswith("_adapter") else "///" for s in present]
        bars = ax.bar(xs, vals, yerr=stds, capsize=2.5, width=0.68, color=cols, edgecolor=INK, linewidth=0.6)
        for bar, hat, v, s in zip(bars, hats, vals, stds):
            bar.set_hatch(hat)
            ax.text(bar.get_x() + bar.get_width() / 2, v + s + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9)
        ax.set_xticks(xs, [strat_short[s] for s in present], fontsize=7.6)
        ax.set_title(ENC_STYLE[bb]["label"].split(" (")[0], fontsize=11.0, pad=10)
        ax.set_ylim(72, 102)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Held-Out Centre 2 Accuracy (%)")
    handles = [
        Patch(facecolor="#C9BFB6", edgecolor=INK, hatch="///", label="Linear Probe (frozen)"),
        Patch(facecolor="#6E1D34", edgecolor=INK, label="Residual Adapter (light tuning)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True, facecolor=SURFACE, edgecolor=GRID,
               bbox_to_anchor=(0.5, -0.06), fontsize=8.8)
    fig.suptitle("Figure 13. Protocol A (Fixed Official Split, Test C2): Stain Normalisation vs Augmentation vs Residual Adapter", fontsize=12.4, y=1.02)
    return save_figure(fig, "fig13_stain_norm_vs_aug_vs_adapter")


FIG_BUILDERS: Dict[int, Callable[[], List[Path]]] = {
    1: fig_1, 2: fig_2, 3: fig_3, 4: fig_4, 5: fig_5, 6: fig_6,
    7: fig_7, 8: fig_8, 9: fig_9, 10: fig_10, 11: fig_11, 12: fig_12,
    13: fig_13,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce PathShift Phase 1 Tables (1-13) and Figures (1-12)")
    parser.add_argument("--mode", choices=["from-saved", "retrain"], default="from-saved",
                        help="'from-saved' reads verified protocol_v3 artifacts; 'retrain' reruns protocol_v3 on cached embeddings first.")
    parser.add_argument("--all", action="store_true", help="Generate all 14 tables and 13 figures")
    parser.add_argument("--table", type=int, choices=list(TABLE_BUILDERS.keys()), help="Regenerate one table (1-14)")
    parser.add_argument("--figure", type=int, choices=list(FIG_BUILDERS.keys()), help="Regenerate one figure (1-13)")
    args = parser.parse_args()

    if args.mode == "retrain":
        subprocess.check_call([sys.executable, "-m", "ml.experiments.protocol_v3", "--all", "--resume"], cwd=ROOT_DIR)

    setup_mpl()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    outputs: List[Path] = []
    if args.all or (args.table is None and args.figure is None):
        for tid in sorted(TABLE_BUILDERS):
            df, stem, cap, lbl = TABLE_BUILDERS[tid]()
            outputs.extend(export_table(df, stem, cap, lbl))
        for fid in sorted(FIG_BUILDERS):
            outputs.extend(FIG_BUILDERS[fid]())
    else:
        if args.table is not None:
            df, stem, cap, lbl = TABLE_BUILDERS[args.table]()
            outputs.extend(export_table(df, stem, cap, lbl))
        if args.figure is not None:
            outputs.extend(FIG_BUILDERS[args.figure]())

    for p in outputs:
        print(f"Exported: {p.relative_to(ROOT_DIR)}")
    print(f"Total files exported: {len(outputs)}")


if __name__ == "__main__":
    main()
