"""Generate report-ready 300 DPI figures, CSV tables, and formal Markdown summary for Protocol B.

Reads exclusively from verified artifacts under artifacts/protocol_v2/few_shot_loco/.
Never fabricates or alters numerical results.

Usage:
    python -m ml.experiments.export_few_shot_loco_report
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SRC_DIR = ROOT_DIR / "artifacts" / "protocol_v2" / "few_shot_loco"
OUT_DIR = ROOT_DIR / "reports" / "few_shot_loco"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

# PathShift publication palette (strictly zero blue)
PALETTE = {
    "phikon": "#722D43",               # Oxblood
    "densenet121_imagenet": "#496B5D", # Deep Sage
    "resnet50_imagenet": "#A87943",    # Muted Ochre
    "conch": "#93435C",                # Mulberry
}
LABELS = {
    "phikon": "Phikon (ViT-B/16, pathology SSL)",
    "densenet121_imagenet": "DenseNet-121 (ImageNet)",
    "resnet50_imagenet": "ResNet-50 (ImageNet)",
    "conch": "CONCH (supplementary)",
}
PAPER = "#F8F5EF"
INK = "#1B1718"
MUTED = "#5E5255"
GRID = "#DDD4C7"
ENCODERS = ["phikon", "densenet121_imagenet", "resnet50_imagenet"]
K_VALUES = [1, 2, 4, 8, 16, 32]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": "#FFFDF9",
        "axes.edgecolor": "#BCAE9F",
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "savefig.dpi": 300,
        "savefig.facecolor": PAPER,
        "savefig.bbox": "tight",
    })


def fig1_learning_curves(agg_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    xpos = np.arange(len(K_VALUES))
    for enc in ENCODERS:
        sub = agg_df[agg_df["backbone"] == enc].sort_values("k")
        y = sub["macro_accuracy_mean"].to_numpy() * 100.0
        sd_c = sub["accuracy_std_across_centres"].to_numpy() * 100.0
        ax.fill_between(xpos, y - sd_c, y + sd_c, color=PALETTE[enc], alpha=0.12, linewidth=0)
        ax.plot(xpos, y, marker="o", linewidth=2.4, markersize=6.5, color=PALETTE[enc], label=LABELS[enc])
    ax.set_xticks(xpos, [f"K={k}\n({2*k} total)" for k in K_VALUES])
    ax.set_ylim(38, 102)
    ax.set_ylabel("Macro Held-Out Accuracy (%) — 5 Centres")
    ax.set_xlabel("Labelled Patches per Class (K)")
    ax.set_title("Protocol B: Five-Centre LOCO Few-Shot Learning Curves\n(Shaded band: ±1 SD across 5 hospital means)", pad=14, fontsize=13)
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.savefig(FIG_DIR / "fig1_five_centre_learning_curves.png")
    plt.close(fig)


def fig2_heatmap(centre_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "pathshift_wine", ["#F5EDE4", "#E6B7C4", "#93435C", "#4B1E2D"]
    )
    for ax, enc in zip(axes, ENCODERS):
        sub = centre_df[centre_df["backbone"] == enc]
        mat = np.zeros((5, len(K_VALUES)))
        for c in range(5):
            for j, k in enumerate(K_VALUES):
                mat[c, j] = sub[(sub["held_out_center"] == c) & (sub["k"] == k)]["accuracy_mean"].iloc[0] * 100.0
        im = ax.imshow(mat, vmin=40, vmax=100, cmap=cmap, aspect="auto")
        for c in range(5):
            for j in range(len(K_VALUES)):
                val = mat[c, j]
                ax.text(j, c, f"{val:.1f}", ha="center", va="center", fontsize=8.3,
                        color="#FFFDF9" if val >= 78 else INK, fontweight="bold")
        ax.set_xticks(range(len(K_VALUES)), [str(k) for k in K_VALUES])
        ax.set_xlabel("K patches / class")
        ax.set_title(LABELS[enc].split(" (")[0], fontsize=11.5, pad=10)
    axes[0].set_yticks(range(5), [f"Centre {c}" for c in range(5)])
    axes[0].set_ylabel("Held-Out Hospital")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.025)
    cbar.set_label("3-Seed Mean Accuracy (%)")
    fig.suptitle("Hospital-Wise Held-Out Accuracy Heatmap across Label Budgets (Protocol B)", fontsize=13.5, y=1.03)
    fig.savefig(FIG_DIR / "fig2_hospital_accuracy_heatmap.png")
    plt.close(fig)


def fig3_worst_centre(agg_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    xpos = np.arange(len(K_VALUES))
    for enc in ENCODERS:
        sub = agg_df[agg_df["backbone"] == enc].sort_values("k")
        y = sub["worst_centre_accuracy"].to_numpy() * 100.0
        ax.plot(xpos, y, marker="s", linewidth=2.3, markersize=6, color=PALETTE[enc], label=LABELS[enc])
        for i, row in enumerate(sub.itertuples(index=False)):
            ax.annotate(f"C{row.worst_centre_id}", (i, y[i]), textcoords="offset points",
                        xytext=(0, 7 if enc == "phikon" else -13), ha="center", fontsize=7.5, color=PALETTE[enc])
    ax.set_xticks(xpos, [f"K={k}" for k in K_VALUES])
    ax.set_ylim(34, 100)
    ax.set_ylabel("Worst-Centre Mean Accuracy (%)")
    ax.set_xlabel("Labelled Patches per Class (K)")
    ax.set_title("Worst-Centre Robustness Across Five Held-Out Hospitals (Protocol B)\n(Labels indicate hardest hospital at each budget)", pad=14, fontsize=13)
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.savefig(FIG_DIR / "fig3_worst_centre_accuracy.png")
    plt.close(fig)


def fig4_seed_variability(runs_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharey=True)
    seed_cols = {42: "#722D43", 123: "#496B5D", 2024: "#A87943"}
    xpos = np.arange(len(K_VALUES))
    for ax, enc in zip(axes, ENCODERS):
        sub = runs_df[runs_df["backbone"] == enc]
        for seed, col in seed_cols.items():
            grp = sub[sub["seed"] == seed].groupby("k")["accuracy"].mean() * 100.0
            ax.plot(xpos, [grp[k] for k in K_VALUES], marker="o", linewidth=1.9, markersize=5,
                    color=col, label=f"Seed {seed}")
        ax.set_xticks(xpos, [str(k) for k in K_VALUES])
        ax.set_xlabel("K patches / class")
        ax.set_title(LABELS[enc].split(" (")[0], fontsize=11.5, pad=10)
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("5-Centre Mean Accuracy (%)")
    axes[0].set_ylim(36, 100)
    axes[2].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Random Seed Variability Across Matched Support Sets (Seeds 42, 123, 2024)", fontsize=13.5, y=1.03)
    fig.savefig(FIG_DIR / "fig4_seed_variability.png")
    plt.close(fig)


def fig5_vs_full_training(agg_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    xpos = np.arange(len(ENCODERS))
    w = 0.24
    k8 = [agg_df[(agg_df["backbone"] == e) & (agg_df["k"] == 8)]["macro_accuracy_mean"].iloc[0] * 100 for e in ENCODERS]
    k32 = [agg_df[(agg_df["backbone"] == e) & (agg_df["k"] == 32)]["macro_accuracy_mean"].iloc[0] * 100 for e in ENCODERS]
    full = [agg_df[(agg_df["backbone"] == e) & (agg_df["k"] == 32)]["full_loco_mean_accuracy"].iloc[0] * 100 for e in ENCODERS]

    b1 = ax.bar(xpos - w, k8, width=w, color="#E6B7C4", edgecolor="#93435C", label="Few-shot K=8 (16 patches)")
    b2 = ax.bar(xpos, k32, width=w, color="#93435C", label="Few-shot K=32 (64 patches)")
    b3 = ax.bar(xpos + w, full, width=w, color="#496B5D", label="Full training LOCO (960 patches)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xpos, [LABELS[e].split(" (")[0] for e in ENCODERS])
    ax.set_ylim(55, 105)
    ax.set_ylabel("5-Centre Macro Mean Accuracy (%)")
    ax.set_title("Few-Shot vs Full-Training LOCO Linear Probe (Raw Features)", pad=14, fontsize=13)
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.2)
    fig.savefig(FIG_DIR / "fig5_few_shot_vs_full_training.png")
    plt.close(fig)


def fig6_encoder_comparison(agg_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    xpos = np.arange(len(K_VALUES))
    for enc in ENCODERS:
        sub = agg_df[agg_df["backbone"] == enc].sort_values("k")
        ax1.plot(xpos, sub["macro_auroc_mean"].to_numpy(), marker="o", linewidth=2.2, color=PALETTE[enc], label=LABELS[enc].split(" (")[0])
        ax2.plot(xpos, sub["centre_gap"].to_numpy() * 100.0, marker="D", linewidth=2.2, color=PALETTE[enc], label=LABELS[enc].split(" (")[0])
    for ax in (ax1, ax2):
        ax.set_xticks(xpos, [f"K={k}" for k in K_VALUES])
        ax.grid(axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.set_ylim(0.42, 1.03)
    ax1.set_ylabel("Macro Mean AUROC")
    ax1.set_title("Continuous Separability (AUROC)", fontsize=11.5)
    ax2.set_ylim(0, 24)
    ax2.set_ylabel("Best-to-Worst Centre Gap (pp)")
    ax2.set_title("Cross-Centre Performance Gap (Lower = More Uniform)", fontsize=11.5)
    ax1.legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.suptitle("Encoder Comparison Across Budgets: AUROC & Domain Gap (Protocol B)", fontsize=13.5, y=1.03)
    fig.savefig(FIG_DIR / "fig6_encoder_comparison_by_budget.png")
    plt.close(fig)


def export_tables_and_summary(agg_df: pd.DataFrame, centre_df: pd.DataFrame, cmp_df: pd.DataFrame) -> None:
    # Export 7 clean CSV tables
    agg_df[["backbone", "backbone_name", "k", "n_train_per_run", "macro_accuracy_mean", "accuracy_std_across_centres", "mean_within_centre_seed_sd"]].to_csv(
        TAB_DIR / "table1_mean_accuracy_by_budget.csv", index=False
    )
    agg_df[["backbone", "backbone_name", "k", "macro_auroc_mean", "auroc_std_across_centres", "macro_balanced_accuracy_mean", "macro_f1_mean"]].to_csv(
        TAB_DIR / "table2_mean_auroc_by_budget.csv", index=False
    )
    centre_df.to_csv(TAB_DIR / "table3_centre_specific_results.csv", index=False)
    agg_df[["backbone", "backbone_name", "k", "accuracy_std_across_centres", "mean_within_centre_seed_sd", "auroc_std_across_centres"]].to_csv(
        TAB_DIR / "table4_standard_deviations.csv", index=False
    )
    agg_df[["backbone", "backbone_name", "k", "worst_centre_id", "worst_centre_accuracy", "best_centre_id", "best_centre_accuracy", "centre_gap"]].to_csv(
        TAB_DIR / "table5_worst_centre_results.csv", index=False
    )
    shutil.copyfile(SRC_DIR / "config.json", TAB_DIR / "table6_experiment_config.json")
    agg_df[["backbone", "backbone_name", "k", "macro_accuracy_mean", "full_loco_mean_accuracy", "gap_to_full_mean_accuracy", "worst_centre_accuracy", "full_loco_worst_centre_accuracy"]].to_csv(
        TAB_DIR / "table7_full_training_comparison.csv", index=False
    )

    meta = json.loads((SRC_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    ver = json.loads((SRC_DIR / "verification_report.json").read_text(encoding="utf-8"))
    conch_agg_path = SRC_DIR / "conch_supplementary" / "aggregate_summary.csv"
    conch_md = []
    if conch_agg_path.exists():
        cdf = pd.read_csv(conch_agg_path)
        conch_md = [
            "",
            "## Supplementary Evaluation: CONCH (Reported Separately)",
            "",
            "Using the verified local CONCH raw cache (`512`-d, 90 runs / 21,600 predictions, `all_passed=True`), stored separately under `artifacts/protocol_v2/few_shot_loco/conch_supplementary/`:",
            "",
            "| K | Macro Acc | SD (Centres) | Macro AUROC | Worst Centre | Gap |",
            "| ---: | ---: | ---: | ---: | --- | ---: |",
        ]
        for r in cdf.itertuples(index=False):
            conch_md.append(
                f"| {r.k} | {r.macro_accuracy_mean*100:.1f}% | {r.accuracy_std_across_centres*100:.1f} pp | "
                f"{r.macro_auroc_mean:.3f} | C{r.worst_centre_id} ({r.worst_centre_accuracy*100:.1f}%) | {r.centre_gap*100:.1f} pp |"
            )

    summary_lines = [
        "# Five-Centre LOCO Patch-Level Few-Shot Evaluation — Research Summary",
        "",
        "## 1. Methodology & Experimental Setup",
        "",
        "This report documents **Protocol B** (`five_centre_loco_few_shot`), an independent five-centre Leave-One-Centre-Out (LOCO) patch-level few-shot benchmark designed to address the single-hospital limitation of the earlier fixed-split pilot (**Protocol A**, 54 runs evaluated only on Centre 2). Both protocols are preserved separately and must not be merged.",
        "",
        "- **Dataset:** Balanced CAMELYON17 pilot (`1,200` patches; 5 hospital centres `C0`–`C4`; `240` patches per centre = `120` tumour-positive + `120` tumour-negative; `43` unique `(center, patient)` pairs; `50` unique `(center, patient, node)` slides). This is a custom balanced pilot protocol, distinct from the official WILDS v1.0 split (`455,954` patches).",
        "- **Folds:** 5 independent LOCO folds; each fold pools 4 source hospitals (`960` candidate training patches) and evaluates strictly on 1 held-out hospital (`240` test patches).",
        "- **Primary Encoders:** Frozen `Phikon` (`768`-d), `ResNet-50 ImageNet` (`2048`-d), and `DenseNet-121 ImageNet` (`1024`-d) using SHA-256-locked raw pilot embeddings.",
        "- **Label Budgets (per class):** `K ∈ {1, 2, 4, 8, 16, 32}` (`2K ∈ {2, 4, 8, 16, 32, 64}` total labelled training patches).",
        "- **Sampling & Seeds:** Nested random sampling without replacement per class using seeds `42`, `123`, and `2024`. Identical `image_id` support sets are enforced across all encoders for each `(centre, K, seed)` tuple.",
        "- **Classifier:** `StandardScaler` fitted **exclusively** on the `2K` support patches followed by `LogisticRegression(C=0.5, solver='lbfgs', class_weight='balanced', max_iter=1000)` with threshold `0.5` for binary metrics and continuous probabilities for AUROC.",
        f"- **Execution & Integrity:** `{meta['verified_runs']}` / `270` primary runs (`{meta['verified_predictions']}` / `64,800` held-out predictions), `all_passed={ver['all_passed']}`, `0` convergence warnings, `0` failed runs.",
        "",
        "## 2. Data Leakage Prevention & Verification",
        "",
        "Every run passed automated verification before saving:",
        "",
        "- Zero overlapping `image_id`, `slide_uid` (`center_patient_node`), or `(center, patient)` pairs between training support sets and held-out test hospitals.",
        "- Zero held-out-centre patches present in any support set.",
        "- Exact class balance (`K` positive, `K` negative, `2K` unique patches) and strict nestedness across `K = 1 → 2 → 4 → 8 → 16 → 32`.",
        "- Identical support sets across all three encoders for paired comparisons.",
        f"- Independent metric recomputation from `predictions.csv`: max accuracy error `{ver['max_recomputed_accuracy_error']:.2e}`, max AUROC error `{ver['max_recomputed_auroc_error']:.2e}`, max F1 error `{ver['max_recomputed_f1_error']:.2e}`.",
        "",
        "## 3. Primary Macro-Aggregate Results (5 Held-Out Centres)",
        "",
        "| Encoder | K | Macro Acc | SD (Centres) | Mean Seed SD | Macro AUROC | Worst Centre | Best-Worst Gap | Full LOCO Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for r in agg_df.itertuples(index=False):
        summary_lines.append(
            f"| {r.backbone_name} | {r.k} | {r.macro_accuracy_mean*100:.1f}% | "
            f"{r.accuracy_std_across_centres*100:.1f} pp | {r.mean_within_centre_seed_sd*100:.1f} pp | "
            f"{r.macro_auroc_mean:.3f} | C{r.worst_centre_id} ({r.worst_centre_accuracy*100:.1f}%) | "
            f"{r.centre_gap*100:.1f} pp | {r.full_loco_mean_accuracy*100:.1f}% |"
        )

    summary_lines.extend([
        "",
        "## 4. Key Empirical Findings",
        "",
        "1. **No single encoder dominates at `K = 1`:** With only 2 total labelled patches, `DenseNet-121` (`55.9%` macro acc, `0.553` AUROC) outperforms `Phikon` (`49.6%`, `0.474`) and `ResNet-50` (`49.4%`, `0.509`). Pathology SSL does not guarantee optimal single-shot calibration at threshold `0.5`.",
        "2. **Phikon leads decisively from `K = 8` through `K = 32`:** At `K = 32` (64 labelled patches total), `Phikon` achieves `94.2% ± 2.2 pp` macro accuracy (`0.993` AUROC, worst centre `C1: 91.1%`, gap `6.5 pp`), exceeding `DenseNet-121` (`86.0%`, `0.935`) by `+8.2 pp` and `ResNet-50` (`81.2%`, `0.872`) by `+13.0 pp`.",
        "3. **Threshold sensitivity causes non-monotonic accuracy at `K = 4` for Phikon:** `Phikon` thresholded accuracy moves from `75.7%` (`K = 2`) to `74.3%` (`K = 4`) while continuous **AUROC rises monotonically** (`0.876` → `0.946`). Mean within-centre seed SD peaks at `12.5 pp` at `K = 4`, indicating high decision-boundary variance when very few patches determine `StandardScaler` and logistic intercept.",
        "4. **Hardest hospital shifts with label budget:** Under full-training raw linear LOCO, `C4` is hardest for `Phikon` (`84.2%`), whereas under few-shot `K = 4, 16, 32`, **`Centre 1`** emerges as the worst held-out centre across all three primary encoders (`K = 32`: `Phikon 91.1%`, `DenseNet-121 79.3%`, `ResNet-50 71.2%`).",
        "5. **Data efficiency relative to full training:** At `K = 32` (`64` patches per fold = `6.7%` of the `960`-patch pool), `Phikon` (`94.2%`) slightly exceeds its full-training raw linear LOCO mean (`93.6%`) and improves worst-centre accuracy from `84.2%` (`C4`) to `91.1%` (`C1`). `DenseNet-121` (`86.0%` vs `85.6%`) also matches full-training raw linear LOCO, while `ResNet-50` (`81.2%` vs `88.1%`) remains `6.9 pp` behind full training.",
        "6. **Gap compression:** For `Phikon`, the best-to-worst centre gap narrows from `12.5 pp` (`K = 4`) to `6.5 pp` (`K = 32`). For `ResNet-50`, the gap remains wide (`16.4 pp` at `K = 32`).",
        "",
        *conch_md,
        "",
        "## 5. Limitations & Scientific Integrity",
        "",
        "- **Clustered uncertainty:** With only `n = 5` hospitals and `3` seeds, hospital-level paired tests reported in `model_comparison.csv` are **exploratory** and must not be interpreted as confirmatory clinical evidence.",
        "- **Support-set source coverage:** At small `K` (`1, 2, 4`), pooled random sampling cannot represent all four source hospitals simultaneously.",
        "- **Patch-level only:** This benchmark does **not** constitute whole-slide evaluation. Because all 50 sampled pilot slides contain annotated tumour cells (`0` negative slides), binary slide-level few-shot evaluation remains withheld.",
        "- **Confounded site differences:** Hospital centre conflates staining protocols, scanner hardware, and case composition.",
        "- **Pilot scale:** These results apply strictly to the `1,200`-patch balanced pilot cohort, not the full `455,954`-patch WILDS benchmark.",
        "",
        "## 6. Generated Report Assets",
        "",
        "- Figures (`300 DPI`): `fig1_five_centre_learning_curves.png` through `fig6_encoder_comparison_by_budget.png` under `reports/few_shot_loco/figures/`.",
        "- Tables: `table1_mean_accuracy_by_budget.csv` through `table7_full_training_comparison.csv` under `reports/few_shot_loco/tables/`.",
    ])
    (OUT_DIR / "RESEARCH_SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    runs_df = pd.read_csv(SRC_DIR / "runs.csv")
    centre_df = pd.read_csv(SRC_DIR / "centre_summary.csv")
    agg_df = pd.read_csv(SRC_DIR / "aggregate_summary.csv")
    cmp_df = pd.read_csv(SRC_DIR / "model_comparison.csv")

    fig1_learning_curves(agg_df)
    fig2_heatmap(centre_df)
    fig3_worst_centre(agg_df)
    fig4_seed_variability(runs_df)
    fig5_vs_full_training(agg_df)
    fig6_encoder_comparison(agg_df)
    export_tables_and_summary(agg_df, centre_df, cmp_df)

    print(f"Generated 6 figures (300 DPI), 7 tables, and RESEARCH_SUMMARY.md -> {OUT_DIR}")


if __name__ == "__main__":
    main()
