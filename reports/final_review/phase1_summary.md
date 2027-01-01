# PathShift (MD6) — Phase 1 Research Revision Summary

**Project:** Pathology Foundation Models Under Stain and Scanner Shift with Limited Labels (MD6)  
**Study Unit:** **Patch-level tumour classification only** (five hospitals `C0`–`C4`; `0` confirmed-negative slides exist in the 50-slide pilot, so binary whole-slide Attention-MIL evaluation is withheld; the earlier historical slide-level score is withdrawn).  
**Base Commit Audited:** `866c932`  
**Phase 1 Output Directory:** `artifacts/protocol_v3/` and `reports/final_review/`  
**Hardware Used:** Local Windows laptop — Intel Core i3-1115G4 (2C/4T), 8 GB RAM, Intel UHD Graphics (CPU-only, `threadpool_limits(1)`).

---

## 1. Files Created / Modified

**New Phase 1 code & tests:**
- `ml/experiments/protocol_v3.py` — Cache audit, prediction-level residual adapter reconstruction, resumable 10-seed Protocols A & B few-shot runner, 10,000-rep hierarchical/cluster/patient/seed bootstraps, and Holm-Bonferroni–corrected Wilcoxon signed-rank tests.
- `ml/experiments/reproduce_results.py` — Single reproducibility CLI (`--all`, `--table 1..13`, `--figure 1..12`, `--mode from-saved|retrain`).
- `ml/experiments/xlsx_writer.py` — Pure-stdlib OOXML `.xlsx` exporter (zero extra dependency).
- `tests/test_protocol_v3.py` — Automated verification suite for splits, patient/hospital separation, nestedness, metric agreement, CIs, Wilcoxon/Holm recomputation, preservation of v2, 13 tables (CSV/TEX/XLSX), and 12 figures (PNG/PDF/SVG).

**Documentation & deliverables:**
- `README.md` — Retained Windows commands; added Linux / Ubuntu / WSL / Google Colab commands; documented `--table 1..13` and `--figure 1..12`; separated Modes A / B / C; corrected historical claims.
- `reports/few_shot_loco/RESEARCH_SUMMARY.md` — Added revision cross-reference noting CONCH led Phikon at `K = 1, 2, 4` in the original 3-seed run and pointing to Protocol v3.
- `reports/final_review/phase1_summary.md` (this file).
- `reports/final_review/phase2_inventory.md` — Audited inventory and Google Colab execution plan for Phase 2.
- `PathShift_Phase1_Research.zip` — Compact shareable review bundle (summaries, stats, tables, figures, verification logs only; zero weights or datasets).

**Also completed in parallel from the initial revision request (ready for Phase 2 integration; kept separate from Protocol v3 main comparisons):**
- Official-fold leak-free `macenko_norm` and `reinhard_norm` pilot feature caches extracted under `artifacts/protocol_v2/features/` for `resnet50_imagenet` and `phikon` (complementing existing `densenet121_imagenet`).
- `ml/experiments/scale_wilds_gpu.py`, `ml/experiments/unified_ablation.py`, `ml/experiments/few_shot_loco_v2.py` (20-seed supplementary run), `ml/notebooks/colab_uni_conch_full_run.ipynb`, `tests/test_final_review.py`.

**Frontend:** **NOT modified.** Zero UI, design, or animation changes were made.

---

## 2. Existing Experiments Preserved

All original verified artifacts under `artifacts/protocol_v2/` remain **completely untouched** and verified by `tests/test_protocol_v3.py` and `tests/test_few_shot_loco.py`:
- `artifacts/protocol_v2/results/patch_predictions.csv` (`51,840` predictions)
- `artifacts/protocol_v2/runs/20261228_052429_0892c606/results/patch_predictions.csv` (`61,920` predictions incl. `CONCH`)
- `artifacts/protocol_v2/few_shot_loco/runs.csv` (`270` runs, `64,800` predictions, seeds `42, 123, 2024`)
- `artifacts/protocol_v2/few_shot_loco/conch_supplementary/runs.csv` (`90` runs, `21,600` predictions)
- `artifacts/protocol_v2/results/loco_results.json` and `ablations_summary.csv`

Cross-check between `runs/20261228_052429_0892c606/results/patch_predictions.csv` and baseline `results/patch_predictions.csv`: **100% label identity** (`overlap_labels_identical = true`), and reconstructed `official_test` accuracies match `ablations_summary.csv` within `< 0.001`.

---

## 3. Feature Caches Discovered & Manifest Alignment

Verified in `artifacts/protocol_v3/audit/cache_audit.json` against `data/manifest.csv` (`1,200` patches, `5` centres, `43` `(center, patient)` pairs, `50` slides):

| Encoder | Status | Cache Path | Shape | Finite | Zero-Var Rows | Duplicate Rows | SHA-256 Prefix |
|---|---|---|---|---|---:|---:|---|
| **Phikon** | Available | `artifacts/features/phikon/raw.npz` | `[1200, 768]` | Yes | 0 | 0 | `670c5fb80918` |
| **CONCH** | Available | `artifacts/protocol_v2/features/fd9dcbe6.../conch/raw.npz` | `[1200, 512]` | Yes | 0 | 0 | `cacb48742cac` |
| **DenseNet-121** | Available | `artifacts/features/densenet121_imagenet/raw.npz` | `[1200, 1024]` | Yes | 0 | 0 | `e23a05ee2935` |
| **ResNet-50** | Available | `artifacts/features/resnet50_imagenet/raw.npz` | `[1200, 2048]` | Yes | 0 | 0 | `920b5edbdb95` |
| **UNI** | **Blocked (Phase 2)** | Weights in `.gated/UNI` (993.51 MB); no pilot `.npz` yet | expected `[1200, 1024]` | — | — | — | — |

---

## 4. New Experimental Configurations (Protocol v3)

- **Deterministic 10-seed set** (retaining original 3 seeds): `[42, 123, 2024, 7, 21, 101, 256, 512, 1024, 4096]`
- **Label budgets (per class):** `K ∈ {1, 2, 4, 8, 16, 32}` (`2K ∈ {2, 4, 8, 16, 32, 64}` total)
- **Protocol A (Fixed Split):** `581` eligible train patches (`C0, C3, C4`), held-out test `C2` (`240` patches, `9` patients).
- **Protocol B (Five-Centre LOCO):** Each fold pools `4` source hospitals (`960` candidate patches) and evaluates on `1` excluded hospital (`240` patches).
- **Classifier:** `StandardScaler` fitted **exclusively** on the `2K` support rows → `LogisticRegression(C=0.5, solver='lbfgs', class_weight='balanced', max_iter=1000)`.
- **Leakage controls:** Nested without-replacement sampling per class, identical `image_id` support sets across all encoders, zero overlapping `image_id`, `slide_uid`, or `(center, patient)`.

---

## 5. Run Accounting (Completed / Failed / Blocked)

| Benchmark | Completed Runs | Failed | Convergence Warnings | Patch Predictions | Status |
|---|---:|---:|---:|---:|---|
| Smoke Test (`phikon`, `C0/C1`, `K=1,2`, `s=42`) | 4 / 4 | 0 | 0 | 960 | **PASSED** (`max_acc_err = 0.0`) |
| Protocol A (10 seeds × 4 encoders × 6 `K`) | **240 / 240** | 0 | 0 | **57,600** | **COMPLETED** (`max_acc_err < 1e-6`) |
| Protocol B (10 seeds × 4 encoders × 5 centres × 6 `K`) | **1,200 / 1,200** | 0 | 0 | **288,000** | **COMPLETED** (`max_acc_err < 1e-6`) |
| Residual Adapter Reconstruction (from saved `v2` CSV) | 61,920 rows | 0 | — | 61,920 | **VERIFIED** |
| UNI comparisons (`Phikon vs UNI`, `CONCH vs UNI`) | 0 | 0 | — | 0 | **BLOCKED (Phase 2 GPU)** |

---

## 6. Residual Adapter Findings (Protocols A & B Strictly Separated)

All seeds were aggregated **within each hospital first** before computing hospital-level mean, worst-hospital, best-hospital, and gap (correcting a subtle difference vs the old per-seed-minimum aggregation: `Phikon raw_adapter` worst hospital `C4` is **92.78%** vs `92.64%` previously).

### Protocol A — Fixed Official Split (`Train: C0,C3,C4 → Test: C2`, `n=240`)

| Backbone | Strategy | Params | Mean Acc | AUROC | F1 | FP / FN |
|---|---|---:|---:|---:|---:|---:|
| Phikon | `raw_linear` | 769 | **95.00%** | 0.9913 | 0.9483 | 2.0 / 10.0 |
| Phikon | `raw_adapter` | 201,346 | 94.72% | **0.9924** | 0.9446 | 0.7 / 12.0 |
| CONCH | `raw_linear` | 513 | 92.92% | 0.9849 | 0.9258 | 3.0 / 14.0 |
| Phikon | `stain_aug_adapter` | 201,346 | 92.36% | 0.9878 | 0.9177 | 0.7 / 17.7 |
| CONCH | `raw_adapter` | 134,274 | 90.56% | 0.9871 | 0.8988 | 3.3 / 19.3 |
| Phikon | `stain_aug_linear` | 769 | 89.58% | 0.9772 | 0.8869 | 3.0 / 22.0 |
| DenseNet-121 | `raw_adapter` | 268,418 | 88.33% | 0.9340 | 0.8853 | 16.0 / 12.0 |
| ResNet-50 | `stain_aug_adapter` | 536,706 | 88.06% | 0.9559 | 0.8757 | 9.7 / 19.0 |
| ResNet-50 | `stain_aug_linear` | 2,049 | 87.50% | 0.9408 | 0.8750 | 15.0 / 15.0 |
| ResNet-50 | `raw_adapter` | 536,706 | 86.39% | 0.9483 | 0.8648 | 17.0 / 15.7 |
| DenseNet-121 | `stain_aug_adapter` | 268,418 | 86.25% | 0.9259 | 0.8546 | 10.0 / 23.0 |
| DenseNet-121 | `raw_linear` | 1,025 | 84.58% | 0.9219 | 0.8526 | 24.0 / 13.0 |
| DenseNet-121 | `stain_aug_linear` | 1,025 | 84.17% | 0.9164 | 0.8348 | 14.0 / 24.0 |
| ResNet-50 | `raw_linear` | 2,049 | 83.33% | 0.9072 | 0.8387 | 24.0 / 16.0 |

### Protocol B — Five-Centre LOCO (`C0`–`C4`, ranked by Worst-Hospital Accuracy)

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

**Independent verification of the reviewer's claim:** **Confirmed.** Under five-centre LOCO, `Phikon + raw_adapter` achieves the **highest worst-hospital accuracy (`92.78%` on `C4`, `+8.61 pp` over `Phikon raw_linear`)** and compresses the best-to-worst hospital gap from `13.75 pp` to **`4.86 pp`** (`-8.89 pp`), while raising mean accuracy by `+1.33 pp` (`93.58% → 94.92%`). **Crucially, improving average accuracy does NOT automatically improve worst-hospital accuracy** for CNN baselines: adding `stain_aug_adapter` raised `DenseNet-121` mean accuracy (`+0.81 pp`) while **lowering** its worst-hospital accuracy (`-1.81 pp`, gap widened `+4.44 pp`), and `ResNet-50` `stain_aug_adapter` lowered worst-hospital accuracy by `-2.64 pp` vs `stain_aug_linear` (gap widened `+4.31 pp`).

---

## 7. Expanded 10-Seed Few-Shot Results & 95% Confidence Intervals

Bootstrap seed = `20261230`, **`10,000` replications**.

### Protocol B — Five-Centre LOCO (Primary Benchmark)

| Encoder | K | Macro Acc | SD (Hosp) | Seed SD | 95% Hier. Boot CI | 95% Hosp. Boot CI | 95% Patient Boot CI | Macro AUROC | Worst Hosp. |
|---|---:|---:|---:|---:|---|---|---|---|---|
| **CONCH** | 1 | 54.87% | 2.18 pp | 10.51 pp | [51.53%, 58.16%] | [53.22%, 56.58%] | [52.83%, 57.80%] | 0.610 | C3 (52.79%) |
| **CONCH** | 2 | **77.58%** | 4.58 pp | 9.27 pp | [73.21%, 81.96%] | [74.21%, 81.20%] | [75.04%, 79.75%] | **0.888** | C1 (71.88%) |
| **CONCH** | 4 | **85.69%** | 3.64 pp | 6.36 pp | [82.34%, 88.93%] | [82.98%, 88.36%] | [83.40%, 87.99%] | 0.935 | C2 (81.83%) |
| **CONCH** | 8 | 88.37% | 4.26 pp | 4.68 pp | [84.58%, 91.69%] | [84.74%, 91.52%] | [86.21%, 90.59%] | 0.950 | C2 (82.38%) |
| **CONCH** | 16 | 91.20% | 2.39 pp | 2.81 pp | [89.24%, 93.23%] | [89.42%, 93.12%] | [89.30%, 93.24%] | 0.969 | C1 (88.83%) |
| **CONCH** | 32 | 91.48% | 2.37 pp | 2.47 pp | [89.52%, 93.44%] | [89.65%, 93.30%] | [89.57%, 93.33%] | 0.969 | C1 (88.63%) |
| **Phikon** | 1 | 50.94% | 3.88 pp | 10.18 pp | [47.12%, 54.93%] | [48.01%, 53.98%] | [48.99%, 52.71%] | 0.529 | C2 (47.42%) |
| **Phikon** | 2 | 72.66% | 3.11 pp | 13.37 pp | [68.32%, 76.94%] | [70.22%, 75.10%] | [70.68%, 75.32%] | 0.868 | C0 (69.21%) |
| **Phikon** | 4 | 77.08% | 5.17 pp | 13.54 pp | [71.41%, 82.18%] | [72.63%, 80.44%] | [74.78%, 80.21%] | **0.945** | C2 (68.42%) |
| **Phikon** | 8 | **88.46%** | 4.48 pp | 6.90 pp | [84.18%, 92.15%] | [84.59%, 91.66%] | [86.33%, 90.73%] | **0.974** | C2 (82.21%) |
| **Phikon** | 16 | **92.67%** | 3.28 pp | 2.78 pp | [89.93%, 95.23%] | [90.12%, 95.22%] | [90.69%, 94.90%] | **0.987** | C1 (88.58%) |
| **Phikon** | 32 | **94.32%** | 2.38 pp | 2.11 pp | [92.28%, 96.24%] | [92.51%, 96.13%] | [92.63%, 96.36%] | **0.991** | C1 (91.88%) |
| **DenseNet-121** | 1 | **56.31%** | 1.69 pp | 9.30 pp | [53.50%, 59.08%] | [54.93%, 57.68%] | [51.32%, 58.98%] | 0.579 | C2 (53.88%) |
| **DenseNet-121** | 32 | 85.81% | 5.37 pp | 2.79 pp | [81.39%, 89.85%] | [81.56%, 89.85%] | [83.05%, 88.68%] | 0.937 | C1 (79.04%) |
| **ResNet-50** | 1 | 50.51% | 1.78 pp | 9.01 pp | [47.53%, 53.23%] | [49.26%, 52.00%] | [48.67%, 52.75%] | 0.499 | C2 (48.63%) |
| **ResNet-50** | 32 | 81.83% | 5.73 pp | 3.78 pp | [76.73%, 85.62%] | [76.73%, 85.38%] | [78.60%, 84.68%] | 0.873 | C1 (72.08%) |

*(Full rows for all `K = 1..32` across both Protocol A and Protocol B are exported in `table08_protocol_a_few_shot_ci.csv` and `table09_protocol_b_few_shot_ci.csv`.)*

### Key Revision vs Original 3-Seed Findings

- **Original 3-seed Protocol B:** CONCH outperformed Phikon at `K = 1, 2, and 4` (not "three or fewer").
- **Expanded 10-seed Protocol B:** **CONCH leads Phikon at `K = 1` (`+3.92 pp`, `p_Holm = 0.387` ns), `K = 2` (`+4.92 pp`, `p_Holm = 0.084` ns), and `K = 4` (`+8.61 pp`, 5/5 hospitals, exploratory seed-level `p_Holm = 0.0059`).** At `K = 8`, accuracy is virtually tied (`Phikon − CONCH = +0.09 pp`, `p_Holm = 1.000`). **Phikon takes the lead at `K = 16` (`+1.47 pp`, exploratory `p_Holm = 0.0098`) and `K = 32` (`+2.84 pp`, exploratory `p_Holm = 0.0059`).**
- **Threshold-free AUROC:** Phikon already surpasses CONCH at **`K = 4` (`0.945` vs `0.935`)** and maintains a widening lead through `K = 32` (`0.991` vs `0.969`), showing Phikon's lower thresholded accuracy at `K = 4` stems from **calibration/threshold variance** (`seed SD = 13.54 pp` at `K = 4` vs `CONCH 6.36 pp`).
- **Exact same pattern holds in our supplementary 20-seed check** (`artifacts/protocol_v2/few_shot_loco_20seed/`).

---

## 8. Paired Wilcoxon Significance Tests (Protocol B, Accuracy)

Exact two-sided `scipy.stats.wilcoxon` with Holm-Bonferroni correction within each `(protocol, pairing_unit, k, metric)` family. **Important:** With only `n = 5` hospitals, exact two-sided Wilcoxon has minimum achievable `p = 2/32 = 0.0625` — **no hospital-level test can reach `p < 0.05` regardless of consistency.** Seed-level (`n = 10`) tests are conditional on the fixed 5 hospitals and labelled exploratory.

| K | Comparison (A − B) | Mean Δ (pp) | 95% Boot CI (Hosp) | `d_z` (Hosp) | `r` (Hosp) | Hosp `p_raw` / `p_Holm` (wins) | Seed `p_raw` / `p_Holm` (wins) |
|---:|---|---:|---|---:|---:|---|---|
| 2 | Phikon − ResNet-50 | **+19.24** | [+15.84, +22.43] | +4.48 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 2 | Phikon − DenseNet-121 | **+8.87** | [+5.08, +12.12] | +1.98 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0098 / **0.0195** (8/10) |
| 2 | Phikon − CONCH | −4.92 | [−10.74, +0.89] | −0.65 | −0.60 | 0.3125 / 0.3125 (2/5) | 0.0840 / 0.0840 (2/10) |
| 4 | Phikon − ResNet-50 | **+15.75** | [+11.81, +19.18] | +3.31 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 4 | Phikon − DenseNet-121 | +3.08 | [+1.19, +6.02] | +0.93 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.3750 / 0.3750 (6/10) |
| 4 | Phikon − CONCH | **−8.61** | [−11.68, −5.73] | −2.18 | −1.00 | 0.0625 / 0.1875 (0/5) | 0.0020 / **0.0059** (0/10) |
| 8 | Phikon − ResNet-50 | **+18.95** | [+17.11, +21.09] | +7.35 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 8 | Phikon − DenseNet-121 | **+7.97** | [+5.65, +10.28] | +2.63 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 8 | Phikon − CONCH | +0.09 | [−1.73, +1.85] | +0.04 | +0.20 | 0.8125 / 0.8125 (3/5) | 1.0000 / 1.0000 (6/10) |
| 16 | Phikon − ResNet-50 | **+16.11** | [+15.09, +17.65] | +9.46 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 16 | Phikon − DenseNet-121 | **+7.89** | [+6.12, +9.72] | +3.30 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 16 | Phikon − CONCH | **+1.47** | [−0.50, +3.43] | +0.58 | +0.47 | 0.4375 / 0.4375 (3/5) | 0.0098 / **0.0098** (9/10) |
| 32 | Phikon − ResNet-50 | **+12.49** | [+9.95, +16.23] | +2.95 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 32 | Phikon − DenseNet-121 | **+8.51** | [+5.72, +11.30] | +2.40 | +1.00 | 0.0625 / 0.1875 (5/5) | 0.0020 / **0.0059** (10/10) |
| 32 | Phikon − CONCH | **+2.84** | [+1.30, +4.17] | +1.52 | +1.00 | 0.1250 / 0.1875 (4/5, 1 tie) | 0.0020 / **0.0059** (10/10) |

*(Unavailable Phase 2 rows `phikon vs uni` and `conch vs uni` are explicitly recorded as `unavailable_missing_cache` in Table 11.)*

---

## 9. Generated Publication Tables (13 × 3 = 39 Files) & Figures (12 × 3 = 36 Files)

**Tables** (`reports/final_review/tables/table{01..13}_*.{csv,tex,xlsx}`):
1. `table01_dataset_composition` — 2. `table02_feature_encoders` — 3. `table03_configurations_and_params` — 4. `table04_fixed_split_results` — 5. `table05_loco_classification_results` — 6. `table06_adapter_vs_linear_probe` — 7. `table07_worst_hospital_comparison` — 8. `table08_protocol_a_few_shot_ci` — 9. `table09_protocol_b_few_shot_ci` — 10. `table10_hospital_specific_few_shot` — 11. `table11_paired_wilcoxon_tests` — 12. `table12_fp_fn_error_analysis` — 13. `table13_seed_variability`.

**Figures** (`reports/final_review/figures/fig{01..12}_*.{png,pdf,svg}` — 300 DPI PNG, vector PDF, SVG; zero blue; grayscale-readable):
1. `fig01_experimental_methodology` — 2. `fig02_dataset_distribution` — 3. `fig03_fixed_split_few_shot_curves` — 4. `fig04_loco_encoder_comparison` — 5. `fig05_linear_vs_residual_adapter` — 6. `fig06_five_centre_few_shot_curves` — 7. `fig07_hospital_performance_heatmap` — 8. `fig08_worst_hospital_comparison` — 9. `fig09_seed_variability` — 10. `fig10_fp_fn_comparison` — 11. `fig11_paired_encoder_differences` — 12. `fig12_effect_size_forest_plot`.

*(All 75 files generated exclusively by `ml.experiments.reproduce_results --all`; visual inspection caught and fixed minor label/legend spacing in Figures 1, 4, 5, 8, 10, and 12.)*

---

## 10. Automated Validation Results

Verified via `pytest`: **28 passed in 43.87s** covering `tests/test_protocol_v3.py`, `tests/test_protocol.py`, `tests/test_few_shot_loco.py`, `tests/test_evidence.py`, `tests/test_full_raw.py`, and `tests/test_ml.py` (train/test disjointness, patient/hospital separation, exact `K`/class balance, nested supports, identical support sets, prediction completeness, metric agreement `< 1e-6`, 10,000-rep CI bracketing, independent Wilcoxon & Holm recomputation, Protocol v2 preservation, 13 valid tables in CSV/TEX/XLSX, and 12 non-blank 300 DPI figures in PNG/PDF/SVG).

---

## 11. Remaining Limitations

- **Pilot scale:** `1,200` balanced patches (`240`/centre); not yet full `455,954`-patch WILDS or ≥50,000-patch subset (Phase 2).
- **Clustered `n = 5` hospitals:** Limits exact two-sided Wilcoxon minimum `p` to `0.0625`; hospital-level CIs remain wide.
- **Patch-level only:** `0` confirmed-negative slides exist in the pilot; whole-slide Attention-MIL requires balanced negative/positive WSIs (e.g. CAMELYON16/17).
- **Missing UNI in Phase 1:** Weights downloaded locally but GPU extraction deferred to Phase 2.
- **Confounded site shift:** Hospital centre conflates staining, scanner hardware, and case mix.
- **Calibration threshold:** `0.5` threshold drives `Phikon`'s non-monotonic accuracy dip at `K = 4` despite monotonic AUROC (`0.868 → 0.945`).

---

## 12. Tasks Requiring Google Colab (Phase 2)

See [`phase2_inventory.md`](phase2_inventory.md) for sizes, disk budgets, and step-by-step instructions:
1. Extract **`UNI`** pilot embeddings (`raw`, `stain_aug`, `macenko_norm`, `reinhard_norm`) and **`CONCH`** stain modes on T4 GPU.
2. Extract **5-fold leak-free Macenko & Reinhard** caches across all 5 hospitals for full side-by-side LOCO stain comparison.
3. Scale to **≥50,000 stratified WILDS patches** (or full **455,954**) using `ml/experiments/scale_wilds_gpu.py`.
4. (Optional Phase 3) Complete balanced positive + confirmed-negative WSI cohort before evaluating binary Attention-MIL.

---

## 13. Official-Fold Side-by-Side Stain Normalisation Addendum (Completed Locally)

After extracting leak-free official-fold (`C0, C3, C4` 48-patch reference) `macenko_norm` and `reinhard_norm` pilot caches for `Phikon` and `ResNet-50` (alongside existing `DenseNet-121`), `ml.experiments.unified_ablation --out-dir artifacts/protocol_v3/stain_norm_official` evaluated **all 8 strategies** (`raw`, `macenko_norm`, `reinhard_norm`, `stain_aug` × `linear_probe` and `residual_adapter`) on the **Fixed Official Split (`Train: C0,C3,C4 → Val: C1, Test: C2`)**. Five-fold per-centre LOCO Macenko/Reinhard caches remain deferred to Phase 2 GPU extraction (5 separate leak-free fold references).

| Strategy | Phikon (Val C1 / Test C2 / AUROC) | DenseNet-121 (Val C1 / Test C2 / AUROC) | ResNet-50 (Val C1 / Test C2 / AUROC) |
|---|---|---|---|
| `raw_linear` | **98.75%** / **95.00%** / 0.9912 | 87.08% / 84.58% / 0.9219 | **85.83%** / 83.33% / 0.9070 |
| `macenko_linear` | 95.00% / 85.83% / 0.9689 | 80.83% / 83.33% / 0.9237 | 72.92% / 78.33% / 0.8953 |
| `reinhard_linear` | 97.08% / 90.83% / 0.9858 | 80.83% / 83.33% / 0.9273 | 77.50% / 85.83% / 0.9301 |
| `stain_aug_linear` | 97.50% / 89.58% / 0.9772 | 84.58% / 84.17% / 0.9164 | 81.67% / 87.50% / 0.9408 |
| `raw_adapter` | 97.64% / 94.72% / 0.9924 | **87.78%** / **88.34%** / **0.9340** | 82.36% / 86.39% / 0.9483 |
| `macenko_adapter` | 95.83% / 86.80% / 0.9736 | 76.81% / 83.61% / 0.9249 | 71.11% / 80.28% / 0.9045 |
| `reinhard_adapter` | **97.78%** / 91.11% / **0.9946** | 81.25% / 86.25% / 0.9271 | 74.17% / 87.50% / 0.9386 |
| `stain_aug_adapter` | **97.78%** / 92.36% / 0.9878 | 85.14% / 86.25% / 0.9259 | 79.86% / **88.06%** / **0.9559** |

- **Key finding:** On 96×96 patches under the fixed official split, **Macenko deconvolution degraded C2 accuracy for all three encoders** (`Phikon: −9.17 pp`, `ResNet-50: −5.00 pp`, `DenseNet-121: −1.25 pp`). **Reinhard LAB** was milder (`Phikon reinhard_adapter` achieved the highest C2 AUROC `0.9946`, while improving `ResNet-50` C2 accuracy by `+2.50 pp` linear / `+4.17 pp` adapter). **Stain augmentation + Residual Adapter** delivered the strongest ImageNet CNN gains (`ResNet-50: 88.06%`, AUROC `0.9559`), while **Phikon performed best in accuracy directly on raw features** (and best in worst-hospital LOCO robustness with `raw_adapter`).

---

## 14. Exact Commands Executed (Phase 1)

```powershell
# 1. Smoke test
.venv\Scripts\python.exe -u -m ml.experiments.protocol_v3 --smoke

# 2. Full Protocol v3 (audit, adapter reconstruction, 10-seed A & B, 10,000-rep bootstrap & Wilcoxon)
.venv\Scripts\python.exe -u -m ml.experiments.protocol_v3 --all --resume

# 3. Refresh cache audit & export all 13 tables (CSV/TEX/XLSX) + 12 figures (PNG/PDF/SVG)
.venv\Scripts\python.exe -u -m ml.experiments.protocol_v3 --audit
.venv\Scripts\python.exe -u -m ml.experiments.reproduce_results --all

# 4. Regenerate visually polished figures individually
foreach ($f in 1,4,5,8,10,12) { .venv\Scripts\python.exe -m ml.experiments.reproduce_results --figure $f }

# 5. Automated validation
.venv\Scripts\python.exe -m pytest tests/test_protocol_v3.py tests/test_protocol.py tests/test_few_shot_loco.py tests/test_evidence.py tests/test_full_raw.py tests/test_ml.py -v

# 6. Official-fold side-by-side Macenko/Reinhard/Raw/StainAug x Linear/Adapter ablation
.venv\Scripts\python.exe -u -m ml.experiments.unified_ablation --out-dir artifacts/protocol_v3/stain_norm_official
```
