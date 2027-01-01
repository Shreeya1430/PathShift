# Pathology Foundation Models Under Stain and Scanner Shift with Limited Labels (MD6)

**Repository:** `https://github.com/Shreeya1430/PathShift`  
**Dataset:** CAMELYON17 / WILDS-Camelyon17 v1.0 (CC0 1.0 Universal) — **1,200-patch balanced pilot** across **five hospitals (`C0`–`C4`)**  
**Study Unit:** **Patch-level tumour classification only**  
**Protocol Version:** Protocol v3 (preserving all verified Protocol v2 artifacts untouched under `artifacts/protocol_v2/`)

> **Scope Statement:** This study evaluates **patch-level** binary tumour vs normal classification only. Ground-truth slide labels derived from `data/stages.csv` reveal that **all 50 sampled pilot slides are tumour-positive (`0` confirmed-negative slides)**. Valid binary whole-slide Attention-MIL evaluation therefore requires balanced confirmed-negative and positive whole-slide cohorts (e.g., from CAMELYON16/17) and is **withheld** in this study. The earlier historical slide-level score relied on sampled patch labels and is **withdrawn**.

---

## Summary of Corrections & Reviewer Checklist

| # | Reviewer Requirement | Status | Where Verified |
|---:|---|---|---|
| 1 | Residual adapter results in main tables (`Phikon` adapter best worst-hospital) | **Completed** | Tables 4–7, 12; Figures 4, 5, 8, 10 (`artifacts/protocol_v3/adapter_reconstruction/`) |
| 2 | Macenko & Reinhard stain normalisation compared side-by-side with augmentation & adapter | **Completed (Official Fold)**; 5-fold LOCO stain norm ready for Phase 2 GPU | Table 14; Figure 13 (`artifacts/protocol_v3/stain_norm_official/`) |
| 3 | Add `UNI` to encoder comparison | **Ready / Blocked on GPU** (`.gated/UNI` verified locally; auto-integrated once extracted on T4 GPU) | Table 2, Table 11 (`unavailable_missing_cache`), [`phase2_inventory.md`](phase2_inventory.md) |
| 4 | Few-shot (`K=1..8`, plus `16,32`) with ≥10 seeds, 95% CIs, paired Wilcoxon tests | **Completed** (10-seed canonical Protocol v3 + 20-seed supplementary check, 10k-rep cluster bootstraps, Holm-Bonferroni) | Tables 8–11, 13; Figures 3, 6, 7, 9, 11, 12 |
| 5 | Scale beyond 1,200-patch pilot (≥50,000 patches or full WILDS) | **Pipeline Verified / Deferred to Phase 2 Colab T4 GPU** (CPU speed `0.93 patches/s`) | `ml/experiments/scale_wilds_gpu.py`, `ml/notebooks/colab_uni_conch_full_run.ipynb` |
| 6a | CONCH outperforms Phikon up to **`K = 4`** (not "three or fewer") | **Corrected & re-verified on 10 & 20 seeds** | Section 4.1, Table 9, Table 11, `RESEARCH_SUMMARY.md` |
| 6b | LOCO covers **five hospitals (`C0`–`C4`)**, not three | **Corrected everywhere** | Tables 1, 5, 7, 9, 10; Figures 1, 2, 7, 8 |
| 6c | Figures 3, 6, and 7 present & verified | **All 13 figures exported (300 DPI PNG, PDF, SVG)** | Section 2–5 (`reports/final_review/figures/`) |
| 6d | Fixed-split & LOCO results strictly separated | **Strictly separated across every table, figure & section** | Protocol A (Section 3) vs Protocol B (Section 4) |
| 7 | Confirmed-negative slides required for MIL or state patch-level only | **Explicitly stated patch-level only** | Scope banner, Table 1, Figures 1–2, Limitations |
| 8 | Linux/Colab commands in README + one command per table & figure | **Completed** | `README.md`, `python3 -m ml.experiments.reproduce_results` |
| 9 | Research-focused repo (no frontend churn replacing experiments) | **Zero changes to `frontend/`** | Git diff |
| 10 | Submit final commit hash with final report | **Provided upon commit/push** | Commit hash reported alongside submission |

---

## 1. Methodology, Cohort & Zero-Leakage Design

![Figure 1. MD6 Experimental Methodology](figures/fig01_experimental_methodology.png)

- **Dataset (`table01_dataset_composition`):** Balanced **1,200-patch** CAMELYON17 pilot (`96×96` RGB patches): `240` patches per hospital (`120` tumour + `120` normal) across **all five medical centres (`C0`–`C4`)**, `43` unique `(center, patient)` pairs, and `50` unique `(center, patient, node)` slides (`0` confirmed-negative slides in `data/stages.csv`).
- **Frozen Encoders (`table02_feature_encoders`):** `Phikon` (`768`-d, iBOT ViT-B/16), `CONCH` (`512`-d, CoCa ViT-B/16 VLM), `DenseNet-121` (`1024`-d, `IMAGENET1K_V1`), and `ResNet-50` (`2048`-d, `IMAGENET1K_V2`). **`UNI`** (`1024`-d, DINOv2 ViT-L/16) weights are SHA-256 verified locally in `.gated/UNI`, awaiting Phase 2 T4 GPU extraction.
- **Strictly Separated Protocols:**
  - **Protocol A (Fixed Official Split):** Train `C0, C3, C4` (`581` patches; `139` ID val excluded from test), OOD Val `C1` (`240`), Held-out Test `C2` (`240`, `9` patients).
  - **Protocol B (Five-Centre LOCO):** Five independent folds; each pools `4` source hospitals (`960` candidate patches) and evaluates on `1` completely excluded hospital (`240` patches).
- **Zero-Leakage Barriers (verified per run by automated assertions):** Zero overlapping `image_id`, `slide_uid`, or `(center, patient)` between train/support and held-out sets; `StandardScaler` fitted **exclusively** on selected training rows (`2K` in few-shot); Macenko/Reinhard stain references fitted strictly on training-fold patches only (`official_54da595f82e9f746`, `48` patches); predictions joined to labels by `image_id`.
- **Classification Heads (`table03_configurations_and_params`):** Frozen `LinearProbe` (`StandardScaler` + L2 `LogisticRegression(C=0.5, solver='lbfgs', class_weight='balanced', max_iter=1000)`) and lightweight `ResidualAdapterClassifier` (`bottleneck_dim=128`, `dropout=0.25`, `AdamW lr=1e-3`, cosine `30` epochs).

![Figure 2. Dataset Distribution Across Five Hospitals](figures/fig02_dataset_distribution.png)

---

## 2. Protocol A — Fixed Official Split Results (`C0, C3, C4 → C2`, Kept Separate from LOCO)

### 2.1 Full-Training Stain Normalisation, Augmentation & Residual Adapter Side-by-Side (`table04`, `table14`)

All 8 strategies (`raw`, `macenko_norm`, `reinhard_norm`, `stain_aug` × `linear_probe`, `residual_adapter`) were evaluated using leak-free official-fold stain references across `Phikon`, `DenseNet-121`, and `ResNet-50` (`CONCH`: `raw` linear & adapter).

| Strategy | Phikon (Val C1 / Test C2 / AUROC) | DenseNet-121 (Val C1 / Test C2 / AUROC) | ResNet-50 (Val C1 / Test C2 / AUROC) | CONCH (Val C1 / Test C2 / AUROC) |
|---|---|---|---|---|
| `raw_linear` | **98.75%** / **95.00%** / 0.9912 | 87.08% / 84.58% / 0.9219 | **85.83%** / 83.33% / 0.9070 | 92.50% / **92.92%** / 0.9849 |
| `macenko_linear` | 95.00% / 85.83% / 0.9689 | 80.83% / 83.33% / 0.9237 | 72.92% / 78.33% / 0.8953 | — (Phase 2 GPU) |
| `reinhard_linear` | 97.08% / 90.83% / 0.9858 | 80.83% / 83.33% / 0.9273 | 77.50% / 85.83% / 0.9301 | — (Phase 2 GPU) |
| `stain_aug_linear` | 97.50% / 89.58% / 0.9772 | 84.58% / 84.17% / 0.9164 | 81.67% / 87.50% / 0.9408 | — (Phase 2 GPU) |
| `raw_adapter` | 97.64% / 94.72% / 0.9924 | **87.78%** / **88.34%** / **0.9340** | 82.36% / 86.39% / 0.9483 | **96.11%** / 90.56% / **0.9871** |
| `macenko_adapter` | 95.83% / 86.80% / 0.9736 | 76.81% / 83.61% / 0.9249 | 71.11% / 80.28% / 0.9045 | — (Phase 2 GPU) |
| `reinhard_adapter` | **97.78%** / 91.11% / **0.9946** | 81.25% / 86.25% / 0.9271 | 74.17% / 87.50% / 0.9386 | — (Phase 2 GPU) |
| `stain_aug_adapter` | **97.78%** / 92.36% / 0.9878 | 85.14% / 86.25% / 0.9259 | 79.86% / **88.06%** / **0.9559** | — (Phase 2 GPU) |

![Figure 13. Official-Fold Stain Normalisation vs Augmentation vs Residual Adapter](figures/fig13_stain_norm_vs_aug_vs_adapter.png)

**Interpretation (Fixed Split):**
- **Macenko optical-density normalisation hurt every encoder on Test `C2`** (`Phikon: −9.17 pp`, `ResNet-50: −5.00 pp`, `DenseNet-121: −1.25 pp` linear), indicating SVD deconvolution can distort subtle colour-texture cues on `96×96` patches.
- **Reinhard LAB normalisation** was gentler: it slightly reduced `Phikon` C2 accuracy (`−4.17 pp` linear) yet achieved the **highest Phikon C2 AUROC (`0.9946`)** with the adapter, and improved `ResNet-50` C2 accuracy (`+2.50 pp` linear, `+4.17 pp` adapter).
- **Stain augmentation + Residual Adapter** yielded the strongest ImageNet CNN result (`ResNet-50: 88.06%`, AUROC `0.9559`), while **Phikon** performed strongest in accuracy directly on raw features (`95.00%` linear, `94.72%` adapter).

### 2.2 Protocol A Few-Shot Results (`table08`, 10 Seeds, `C2` Only — Not Cross-Hospital CI)

`240/240` runs (`57,600` patch predictions, `0` convergence warnings). Seeds: `[42, 123, 2024, 7, 21, 101, 256, 512, 1024, 4096]`.

![Figure 3. Protocol A Fixed-Split Few-Shot Learning Curves](figures/fig03_fixed_split_few_shot_curves.png)

---

## 3. Protocol B — Five-Centre LOCO Results (`C0`–`C4`, Kept Separate from Fixed Split)

### 3.1 Full-Training LOCO & Residual Adapter Tuning (`table05`, `table06`, `table07`, `table12`)

Reconstructed directly from `61,920` saved prediction rows with **random seeds aggregated inside each hospital first** before computing mean, worst-hospital, best-hospital, and gap (yielding `92.78%` for `Phikon raw_adapter` worst hospital `C4`, vs `92.64%` under the older per-seed-minimum summary).

| Rank | Backbone | Strategy | Params | Mean Acc | Worst Hospital | Gap | AUROC | FP / FN (per 240) |
|---:|---|---|---:|---:|---|---:|---:|---:|
| **1** | **Phikon** | **`raw_adapter`** | 201,346 | **94.92%** | **C4: 92.78%** | **4.86 pp** | 0.9935 | 2.0 / 10.2 |
| 2 | Phikon | `stain_aug_adapter` | 201,346 | 94.64% | C4: 91.11% | 7.22 pp | 0.9918 | 0.9 / 11.9 |
| 3 | CONCH | `raw_adapter` | 134,274 | 92.69% | C2: 89.17% | 5.83 pp | 0.9819 | 5.9 / 11.6 |
| 4 | Phikon | `stain_aug_linear` | 769 | 93.25% | C4: 87.92% | 10.42 pp | 0.9902 | 1.0 / 15.2 |
| 5 | CONCH | `raw_linear` | 513 | 91.50% | C4: 85.42% | 9.58 pp | 0.9759 | 6.0 / 14.4 |
| 6 | Phikon | `raw_linear` | 769 | 93.58% | C4: 84.17% | 13.75 pp | **0.9940** | 1.8 / 13.6 |
| 7 | ResNet-50 | `stain_aug_linear` | 2,049 | 89.08% | C1: 84.17% | 9.17 pp | 0.9467 | 8.0 / 18.2 |
| 8 | ResNet-50 | `raw_linear` | 2,049 | 88.08% | C1: 82.92% | 10.83 pp | 0.9410 | 10.6 / 18.0 |
| 9 | DenseNet-121 | `stain_aug_linear` | 1,025 | 87.17% | C1: 82.92% | 8.33 pp | 0.9348 | 9.2 / 21.6 |
| 10 | ResNet-50 | `raw_adapter` | 536,706 | 88.42% | C1: 82.78% | 11.25 pp | 0.9475 | 9.8 / 18.0 |
| 11 | DenseNet-121 | `raw_adapter` | 268,418 | 87.44% | C1: 82.78% | 7.78 pp | 0.9407 | 9.9 / 20.3 |
| 12 | ResNet-50 | `stain_aug_adapter` | 536,706 | 88.89% | C1: 81.53% | 13.47 pp | 0.9481 | 7.4 / 19.3 |
| 13 | DenseNet-121 | `stain_aug_adapter` | 268,418 | 87.97% | C1: 81.11% | 12.78 pp | 0.9392 | 6.8 / 22.1 |
| 14 | DenseNet-121 | `raw_linear` | 1,025 | 85.58% | C2: 79.58% | 10.42 pp | 0.9353 | 15.4 / 19.2 |

**Does higher average accuracy improve worst-hospital accuracy?** Not automatically. For **`Phikon`**, `raw_adapter` improved **both** mean accuracy (`+1.33 pp`) and worst-hospital accuracy (`+8.61 pp`, gap cut from `13.75` to `4.86 pp`). For **`CONCH`**, `raw_adapter` improved mean (`+1.19 pp`) and worst hospital (`+3.75 pp`). However, for **`DenseNet-121`**, `stain_aug_adapter` increased mean accuracy (`+0.81 pp`) while **reducing** worst-hospital accuracy (`−1.81 pp`, gap widened `+4.44 pp`), and for **`ResNet-50`**, `stain_aug_adapter` reduced worst-hospital accuracy by `−2.64 pp` vs `stain_aug_linear`.

![Figure 4. Protocol B Five-Centre LOCO Encoder Comparison](figures/fig04_loco_encoder_comparison.png)

![Figure 5. Linear Probe vs Residual Adapter — Protocols A & B Separated](figures/fig05_linear_vs_residual_adapter.png)

![Figure 10. False Positive vs False Negative Comparison](figures/fig10_fp_fn_comparison.png)

---

## 4. Protocol B — Expanded 10-Seed Few-Shot LOCO & Statistical Inference

`1,200/1,200` runs (`288,000` patch predictions, `0` convergence warnings, `max_acc_err < 1e-6`).  
Bootstrap confidence intervals use **`10,000` replications (`seed = 20261230`)** at four distinct levels: **hierarchical two-stage**, **hospital-cluster**, **patient-cluster**, and **seed-draw** (`table09`, `table10`, `table13`).

### 4.1 CONCH vs Phikon Crossover (`K = 1` through `K = 32`)

- **Original 3-seed Protocol B:** **CONCH outperformed Phikon in thresholded accuracy at `K = 1, 2, and 4`** (up to **`K = 4`**, correcting the earlier phrasing "three or fewer").
- **Expanded 10-seed Protocol B (canonical):** **CONCH leads Phikon at `K = 1` (`54.87%` vs `50.94%`, `+3.92 pp`), `K = 2` (`77.58%` vs `72.66%`, `+4.92 pp`), and `K = 4` (`85.69%` vs `77.08%`, `+8.61 pp`, 5/5 hospitals, exploratory seed Holm `p = 0.0059`).** At `K = 8`, accuracy is nearly tied (`Phikon 88.46%` vs `CONCH 88.37%`, `+0.09 pp`, `p_Holm = 1.000`). **Phikon leads decisively at `K = 16` (`92.67%` vs `91.20%`, exploratory `p_Holm = 0.0098`) and `K = 32` (`94.32%` vs `91.48%`, `+2.84 pp`, exploratory `p_Holm = 0.0059`).**
- **Threshold-free AUROC:** Phikon already surpasses CONCH starting at **`K = 4` (`0.945` vs `0.935`)** and widens the gap to **`K = 32` (`0.991` vs `0.969`)**, confirming the `K = 4` accuracy dip reflects decision-threshold variance (`seed SD = 13.54 pp` for Phikon vs `6.36 pp` for CONCH).
- **Supplementary 20-seed verification** (`artifacts/protocol_v2/few_shot_loco_20seed/`, `2,400` runs / `576,000` predictions) reproduces the exact same crossover pattern.

![Figure 6. Protocol B Five-Centre Few-Shot Learning Curves with 95% CIs](figures/fig06_five_centre_few_shot_curves.png)

![Figure 7. Hospital-Wise Held-Out Accuracy Heatmap Across Five Centres](figures/fig07_hospital_performance_heatmap.png)

![Figure 8. Worst-Hospital Robustness — Few-Shot & Full-Training LOCO](figures/fig08_worst_hospital_comparison.png)

![Figure 9. Random Seed Variability Across Label Budgets](figures/fig09_seed_variability.png)

### 4.2 Paired Wilcoxon Signed-Rank Tests & Effect Sizes (`table11`)

With **`n = 5` hospitals**, exact two-sided Wilcoxon signed-rank has a mathematical minimum achievable **`p = 2/32 = 0.0625`** even when all 5 hospitals favour the same encoder. Both **primary hospital-level tests (`n = 5`)** and **exploratory seed-macro tests (`n = 10`, conditional on the fixed 5 hospitals)** are reported with **Holm-Bonferroni** adjustment, matched-pairs rank-biserial correlation (`r`), paired Cohen's `d_z`, and 10,000-rep paired bootstrap 95% CIs. `Phikon vs UNI` and `CONCH vs UNI` are explicitly recorded as `unavailable_missing_cache` pending Phase 2.

![Figure 11. Protocol B Paired Encoder Differences](figures/fig11_paired_encoder_differences.png)

![Figure 12. Forest Plot — Primary Hospital-Clustered Effect Sizes](figures/fig12_effect_size_forest_plot.png)

---

## 5. Limitations & Phase 2 Roadmap

1. **Pilot scale (`1,200` patches):** Scaling to **≥50,000 stratified patches** or the **full `455,954`-patch WILDS-Camelyon17 v1.0** benchmark is implemented in `ml/experiments/scale_wilds_gpu.py` and `ml/notebooks/colab_uni_conch_full_run.ipynb` for Google Colab T4/L4/A100 GPU (see [`phase2_inventory.md`](phase2_inventory.md)).
2. **Missing `UNI` embeddings & 5-fold LOCO stain norm:** Both require GPU runtime to extract efficiently; local i3 CPU speed is `0.93 patches/s` for 3 backbones.
3. **Five-hospital cluster size (`n = 5`):** Exact two-sided hospital-level Wilcoxon tests cannot achieve `p < 0.05`.
4. **Patch-level only:** Binary whole-slide Attention-MIL requires balanced confirmed-negative and positive WSIs (withheld in this study).
5. **Confounded site differences:** Hospital centre conflates staining protocols, scanner hardware, and case composition.

---

## 6. Reproducibility & Verification

- **Single command for all 14 tables (CSV/TEX/XLSX) + 13 figures (PNG/PDF/SVG):** `python3 -m ml.experiments.reproduce_results --all`
- **Individual asset:** `python3 -m ml.experiments.reproduce_results --table N` / `--figure M`
- **Detailed Phase 1 execution & verification log:** [`phase1_summary.md`](phase1_summary.md)
- **Phase 2 Colab inventory:** [`phase2_inventory.md`](phase2_inventory.md)
- **Automated tests:** `python3 -m pytest tests/ -v`
