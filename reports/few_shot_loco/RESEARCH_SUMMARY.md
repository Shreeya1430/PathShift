# Five-Centre LOCO Patch-Level Few-Shot Evaluation — Research Summary

> **Note (Final Review Revision — Protocol v3):** This document preserves the original **3-seed** Protocol B release (`270` primary runs + `90` CONCH supplementary runs). For the expanded **10-seed** Protocol v3 evaluation (`1,440` runs, `345,600` patch predictions; plus `20-seed` supplement), `10,000`-rep cluster-aware 95% confidence intervals, paired Wilcoxon signed-rank tests (Holm-Bonferroni corrected), Macenko/Reinhard stain normalisation, Residual Adapter comparisons, Tables 1–14, and Figures 1–13, see [`reports/final_review/FINAL_REPORT.md`](../final_review/FINAL_REPORT.md). In the original 3-seed run, **CONCH outperformed Phikon at `K = 1, 2, and 4`** (not "three or fewer"); in the 10-seed run, CONCH leads at `K = 1, 2, and 4` (exploratory seed Holm `p = 0.0059` at `K = 4`), while Phikon leads in AUROC from `K = 4` onward and in accuracy at `K = 16` and `K = 32`.

## 1. Methodology & Experimental Setup

This report documents **Protocol B** (`five_centre_loco_few_shot`), an independent five-centre Leave-One-Centre-Out (LOCO) patch-level few-shot benchmark designed to address the single-hospital limitation of the earlier fixed-split pilot (**Protocol A**, 54 runs evaluated only on Centre 2). Both protocols are preserved separately and must not be merged.

- **Dataset:** Balanced CAMELYON17 pilot (`1,200` patches; 5 hospital centres `C0`–`C4`; `240` patches per centre = `120` tumour-positive + `120` tumour-negative; `43` unique `(center, patient)` pairs; `50` unique `(center, patient, node)` slides). This is a custom balanced pilot protocol, distinct from the official WILDS v1.0 split (`455,954` patches).
- **Folds:** 5 independent LOCO folds; each fold pools 4 source hospitals (`960` candidate training patches) and evaluates strictly on 1 held-out hospital (`240` test patches).
- **Primary Encoders:** Frozen `Phikon` (`768`-d), `ResNet-50 ImageNet` (`2048`-d), and `DenseNet-121 ImageNet` (`1024`-d) using SHA-256-locked raw pilot embeddings.
- **Label Budgets (per class):** `K ∈ {1, 2, 4, 8, 16, 32}` (`2K ∈ {2, 4, 8, 16, 32, 64}` total labelled training patches).
- **Sampling & Seeds:** Nested random sampling without replacement per class using seeds `42`, `123`, and `2024`. Identical `image_id` support sets are enforced across all encoders for each `(centre, K, seed)` tuple.
- **Classifier:** `StandardScaler` fitted **exclusively** on the `2K` support patches followed by `LogisticRegression(C=0.5, solver='lbfgs', class_weight='balanced', max_iter=1000)` with threshold `0.5` for binary metrics and continuous probabilities for AUROC.
- **Execution & Integrity:** `270` / `270` primary runs (`64800` / `64,800` held-out predictions), `all_passed=True`, `0` convergence warnings, `0` failed runs.

## 2. Data Leakage Prevention & Verification

Every run passed automated verification before saving:

- Zero overlapping `image_id`, `slide_uid` (`center_patient_node`), or `(center, patient)` pairs between training support sets and held-out test hospitals.
- Zero held-out-centre patches present in any support set.
- Exact class balance (`K` positive, `K` negative, `2K` unique patches) and strict nestedness across `K = 1 → 2 → 4 → 8 → 16 → 32`.
- Identical support sets across all three encoders for paired comparisons.
- Independent metric recomputation from `predictions.csv`: max accuracy error `3.33e-07`, max AUROC error `5.00e-07`, max F1 error `4.98e-07`.

## 3. Primary Macro-Aggregate Results (5 Held-Out Centres)

| Encoder | K | Macro Acc | SD (Centres) | Mean Seed SD | Macro AUROC | Worst Centre | Best-Worst Gap | Full LOCO Acc |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Phikon | 1 | 49.6% | 4.8 pp | 7.3 pp | 0.474 | C4 (44.6%) | 11.7 pp | 93.6% |
| Phikon | 2 | 75.7% | 4.0 pp | 9.7 pp | 0.876 | C4 (68.6%) | 11.8 pp | 93.6% |
| Phikon | 4 | 74.3% | 4.4 pp | 12.5 pp | 0.946 | C1 (68.2%) | 12.5 pp | 93.6% |
| Phikon | 8 | 90.4% | 3.0 pp | 3.5 pp | 0.975 | C2 (86.5%) | 7.8 pp | 93.6% |
| Phikon | 16 | 92.6% | 3.7 pp | 1.3 pp | 0.990 | C1 (85.8%) | 10.6 pp | 93.6% |
| Phikon | 32 | 94.2% | 2.2 pp | 2.2 pp | 0.993 | C1 (91.1%) | 6.5 pp | 93.6% |
| ResNet-50 (ImageNet) | 1 | 49.4% | 5.2 pp | 7.4 pp | 0.509 | C3 (41.5%) | 14.7 pp | 88.1% |
| ResNet-50 (ImageNet) | 2 | 52.2% | 4.2 pp | 9.3 pp | 0.510 | C3 (44.4%) | 12.5 pp | 88.1% |
| ResNet-50 (ImageNet) | 4 | 61.1% | 4.7 pp | 4.7 pp | 0.619 | C1 (54.4%) | 13.6 pp | 88.1% |
| ResNet-50 (ImageNet) | 8 | 69.0% | 5.4 pp | 4.5 pp | 0.708 | C1 (62.1%) | 16.4 pp | 88.1% |
| ResNet-50 (ImageNet) | 16 | 75.2% | 5.1 pp | 2.7 pp | 0.794 | C1 (66.2%) | 15.6 pp | 88.1% |
| ResNet-50 (ImageNet) | 32 | 81.2% | 5.7 pp | 3.2 pp | 0.872 | C1 (71.2%) | 16.4 pp | 88.1% |
| DenseNet-121 (ImageNet) | 1 | 55.9% | 3.9 pp | 8.9 pp | 0.553 | C4 (51.5%) | 9.7 pp | 85.6% |
| DenseNet-121 (ImageNet) | 2 | 61.1% | 5.5 pp | 8.3 pp | 0.620 | C4 (55.0%) | 13.5 pp | 85.6% |
| DenseNet-121 (ImageNet) | 4 | 75.7% | 5.9 pp | 4.9 pp | 0.858 | C1 (67.4%) | 14.2 pp | 85.6% |
| DenseNet-121 (ImageNet) | 8 | 82.1% | 7.4 pp | 3.3 pp | 0.913 | C1 (70.8%) | 19.9 pp | 85.6% |
| DenseNet-121 (ImageNet) | 16 | 84.5% | 6.6 pp | 2.0 pp | 0.931 | C1 (74.6%) | 16.8 pp | 85.6% |
| DenseNet-121 (ImageNet) | 32 | 86.0% | 5.1 pp | 2.6 pp | 0.935 | C1 (79.3%) | 11.7 pp | 85.6% |

## 4. Key Empirical Findings

1. **No single encoder dominates at `K = 1`:** With only 2 total labelled patches, `DenseNet-121` (`55.9%` macro acc, `0.553` AUROC) outperforms `Phikon` (`49.6%`, `0.474`) and `ResNet-50` (`49.4%`, `0.509`). Pathology SSL does not guarantee optimal single-shot calibration at threshold `0.5`.
2. **Phikon leads decisively from `K = 8` through `K = 32`:** At `K = 32` (64 labelled patches total), `Phikon` achieves `94.2% ± 2.2 pp` macro accuracy (`0.993` AUROC, worst centre `C1: 91.1%`, gap `6.5 pp`), exceeding `DenseNet-121` (`86.0%`, `0.935`) by `+8.2 pp` and `ResNet-50` (`81.2%`, `0.872`) by `+13.0 pp`.
3. **Threshold sensitivity causes non-monotonic accuracy at `K = 4` for Phikon:** `Phikon` thresholded accuracy moves from `75.7%` (`K = 2`) to `74.3%` (`K = 4`) while continuous **AUROC rises monotonically** (`0.876` → `0.946`). Mean within-centre seed SD peaks at `12.5 pp` at `K = 4`, indicating high decision-boundary variance when very few patches determine `StandardScaler` and logistic intercept.
4. **Hardest hospital shifts with label budget:** Under full-training raw linear LOCO, `C4` is hardest for `Phikon` (`84.2%`), whereas under few-shot `K = 4, 16, 32`, **`Centre 1`** emerges as the worst held-out centre across all three primary encoders (`K = 32`: `Phikon 91.1%`, `DenseNet-121 79.3%`, `ResNet-50 71.2%`).
5. **Data efficiency relative to full training:** At `K = 32` (`64` patches per fold = `6.7%` of the `960`-patch pool), `Phikon` (`94.2%`) slightly exceeds its full-training raw linear LOCO mean (`93.6%`) and improves worst-centre accuracy from `84.2%` (`C4`) to `91.1%` (`C1`). `DenseNet-121` (`86.0%` vs `85.6%`) also matches full-training raw linear LOCO, while `ResNet-50` (`81.2%` vs `88.1%`) remains `6.9 pp` behind full training.
6. **Gap compression:** For `Phikon`, the best-to-worst centre gap narrows from `12.5 pp` (`K = 4`) to `6.5 pp` (`K = 32`). For `ResNet-50`, the gap remains wide (`16.4 pp` at `K = 32`).


## Supplementary Evaluation: CONCH (Reported Separately)

Using the verified local CONCH raw cache (`512`-d, 90 runs / 21,600 predictions, `all_passed=True`), stored separately under `artifacts/protocol_v2/few_shot_loco/conch_supplementary/`:

| K | Macro Acc | SD (Centres) | Macro AUROC | Worst Centre | Gap |
| ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 59.5% | 2.3 pp | 0.697 | C3 (56.7%) | 6.0 pp |
| 2 | 79.3% | 6.8 pp | 0.906 | C1 (72.1%) | 19.4 pp |
| 4 | 83.9% | 4.7 pp | 0.921 | C1 (79.0%) | 13.6 pp |
| 8 | 87.8% | 4.7 pp | 0.946 | C2 (81.7%) | 11.8 pp |
| 16 | 91.0% | 3.6 pp | 0.968 | C2 (85.1%) | 10.7 pp |
| 32 | 91.9% | 2.5 pp | 0.969 | C2 (88.1%) | 7.6 pp |

## 5. Limitations & Scientific Integrity

- **Clustered uncertainty:** With only `n = 5` hospitals and `3` seeds, hospital-level paired tests reported in `model_comparison.csv` are **exploratory** and must not be interpreted as confirmatory clinical evidence.
- **Support-set source coverage:** At small `K` (`1, 2, 4`), pooled random sampling cannot represent all four source hospitals simultaneously.
- **Patch-level only:** This benchmark does **not** constitute whole-slide evaluation. Because all 50 sampled pilot slides contain annotated tumour cells (`0` negative slides), binary slide-level few-shot evaluation remains withheld.
- **Confounded site differences:** Hospital centre conflates staining protocols, scanner hardware, and case composition.
- **Pilot scale:** These results apply strictly to the `1,200`-patch balanced pilot cohort, not the full `455,954`-patch WILDS benchmark.

## 6. Generated Report Assets

- Figures (`300 DPI`): `fig1_five_centre_learning_curves.png` through `fig6_encoder_comparison_by_budget.png` under `reports/few_shot_loco/figures/`.
- Tables: `table1_mean_accuracy_by_budget.csv` through `table7_full_training_comparison.csv` under `reports/few_shot_loco/tables/`.
