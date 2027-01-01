# PathShift — Pathology Foundation Models Under Stain and Scanner Shift (MD6)

**Dataset:** CAMELYON17 / WILDS-Camelyon17 v1.0 (CC0 1.0 Universal)  
**Study Unit:** **Patch-level tumour classification only** (binary tumour vs normal patch classification across **five hospitals `C0`–`C4`**). Because all 50 sampled pilot slides contain annotated tumour cells (`0` confirmed-negative slides in `data/stages.csv`), valid binary whole-slide Attention-MIL evaluation is **withheld** in this study. The earlier historical slide-level score relied on sampled patch labels and is **withdrawn**.

---

## Phase 1 Revision Summary (Protocol v3 — Research Focus)

All original verified `artifacts/protocol_v2/` outputs (including the 3-seed Protocol B benchmark) are preserved untouched. New Phase 1 artifacts live under **`artifacts/protocol_v3/`** and **`reports/final_review/`**:

- **Residual Adapter vs Linear Probe reconstruction** directly from saved prediction probabilities (`61,920` rows cross-checked against `51,840` baseline rows), aggregating seeds within each hospital **before** hospital-level summaries, strictly separating Fixed Split (`Protocol A`) and Five-Centre LOCO (`Protocol B`).
- **Expanded 10-seed few-shot benchmarks** (deterministic seeds: `42, 123, 2024, 7, 21, 101, 256, 512, 1024, 4096`) across `K ∈ {1, 2, 4, 8, 16, 32}` for **both Protocol A** (`240` runs, `57,600` predictions) and **Protocol B** (`1,200` runs, `288,000` predictions) on matched nested support sets across `Phikon`, `CONCH`, `DenseNet-121`, and `ResNet-50`.
- **10,000-replication cluster-aware bootstrap 95% CIs** (`seed=20261230`): hierarchical two-stage, hospital-cluster, patient-cluster, and seed-draw intervals reported separately.
- **Paired Wilcoxon signed-rank tests** with **Holm-Bonferroni** adjustment across predefined encoder pairs (primary `n=5` hospital-clustered tests noting exact two-sided minimum `p = 0.0625`, plus exploratory seed-level tests conditional on fixed hospitals).
- **14 publication tables** (`.csv`, `.tex`, `.xlsx`) and **13 publication figures** (300 DPI `.png`, `.pdf`, `.svg`, restrained zero-blue grayscale-readable palette).
- **Unified final report:** [reports/final_review/FINAL_REPORT.md](reports/final_review/FINAL_REPORT.md) (embeds Figures 1–13, separates Protocols A & B, addresses all reviewer feedback).
- **Phase 2 inventory** ([reports/final_review/phase2_inventory.md](reports/final_review/phase2_inventory.md)) & **Phase 1 summary** ([reports/final_review/phase1_summary.md](reports/final_review/phase1_summary.md)).

### Corrections to Earlier Documentation

- In the original **3-seed** Protocol B LOCO experiment, **CONCH outperformed Phikon at `K = 1, 2, and 4`** (not "three or fewer"). Under the expanded **10-seed** run, CONCH leads at `K = 1, 2, and 4` (with `K = 4` showing `-8.61 pp`, 5/5 hospitals favoring CONCH, exploratory Holm `p = 0.0059`), while **Phikon overtakes CONCH in AUROC at `K = 4` (`0.945` vs `0.935`) and in accuracy at `K = 16` (`+1.47 pp`) and `K = 32` (`+2.84 pp`, exploratory Holm `p = 0.0059`)**.
- **LOCO evaluation covers all five hospitals (`C0`–`C4`)**, not three.
- **Fixed-split (`Protocol A`) and LOCO (`Protocol B`) results are strictly separated** in every table, figure, and ranking.
- **Figures 3, 6, and 7** are exported deterministically in PNG (300 DPI), PDF, and SVG.

---

## Reproducibility Modes (Clearly Distinguished)

| Mode | What It Does | Hardware Required |
|---|---|---|
| **A. Reproduce Tables & Figures from Saved Predictions** | Reads verified `artifacts/protocol_v3/` CSV/JSON outputs and regenerates Tables 1–13 and Figures 1–12 identically. | CPU only (< 15 s) |
| **B. Retrain Classifiers Using Cached Embeddings** | Re-runs Protocol v3 (`audit`, residual adapter reconstruction, 10-seed Protocols A & B, 10,000-rep bootstrap CIs, Wilcoxon tests) on cached `.npz` feature matrices. | CPU only (~3–4 min) |
| **C. Re-Extract Features from Original Images** | Runs frozen foundation-model / CNN encoders over `data/patches/` (or `data/wilds_full/` in Phase 2). | GPU recommended (T4/L4/A100 for UNI, CONCH, 50k+ WILDS) |

*Restricted / gated model access (`MahmoodLab/UNI`, `MahmoodLab/CONCH`):* Request institutional-email access on Hugging Face and store `HF_TOKEN` securely in your environment or Colab Secrets. Never commit tokens, gated weights, `.venv/`, or datasets.

---

## Environment Setup & Execution Commands

### Linux / Ubuntu / WSL (bash)

```bash
git clone https://github.com/Shreeya1430/PathShift.git
cd PathShift
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
unset MD6_WILDS_DIR

# Mode A: Regenerate all 13 tables & 12 figures from saved predictions
python3 -m ml.experiments.reproduce_results --all

# Mode B: Retrain Protocol v3 classifiers on cached embeddings + regenerate assets
python3 -m ml.experiments.protocol_v3 --smoke
python3 -m ml.experiments.protocol_v3 --all --resume
python3 -m ml.experiments.reproduce_results --mode retrain --all

# Mode C: Feature extraction from original patches (GPU recommended)
python3 -u -m ml.experiments.extract_features --official-only --backbones phikon densenet121_imagenet resnet50_imagenet --stain-modes raw macenko_norm reinhard_norm stain_aug --device cuda
# Gated UNI / CONCH (requires approved HF_TOKEN):
# pip install git+https://github.com/mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62
# python3 -u -m ml.experiments.extract_features --official-only --backbones uni conch --stain-modes raw macenko_norm reinhard_norm stain_aug --batch-size 64 --device cuda

# Automated verification suite
python3 -m pytest tests/ -v
```

### Google Colab (T4 / L4 / A100 GPU)

Open [ml/notebooks/colab_uni_conch_full_run.ipynb](ml/notebooks/colab_uni_conch_full_run.ipynb) or run:

```bash
!git clone https://github.com/Shreeya1430/PathShift.git
%cd PathShift
!pip install -q -r requirements.txt
!pip install -q git+https://github.com/mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62
# Store HF_TOKEN in Colab Secrets before running gated extraction / Phase 2 50k+ scaling:
!python3 -u -m ml.experiments.scale_wilds_gpu \
    --wilds-dir data/wilds_full --subset-size 50000 \
    --backbones uni conch phikon densenet121_imagenet resnet50_imagenet \
    --stain-modes raw macenko_norm reinhard_norm stain_aug \
    --device cuda --batch-size 128 --out-dir /content/drive/MyDrive/PathShift_Phase2/wilds_50k
```

### Windows (PowerShell)

```powershell
git clone https://github.com/Shreeya1430/PathShift.git
cd PathShift
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Remove-Item Env:MD6_WILDS_DIR -ErrorAction SilentlyContinue

# Mode A: Regenerate all 13 tables & 12 figures from saved predictions
.venv\Scripts\python.exe -m ml.experiments.reproduce_results --all

# Mode B: Retrain Protocol v3 on cached embeddings (lightweight CPU)
.venv\Scripts\python.exe -m ml.experiments.protocol_v3 --smoke
.venv\Scripts\python.exe -m ml.experiments.protocol_v3 --all --resume

# Mode C (pilot CPU extraction example; use GPU/Colab for UNI & 50k+ WILDS)
.venv\Scripts\python.exe -u -m ml.experiments.extract_features --official-only --backbones resnet50_imagenet --stain-modes macenko_norm reinhard_norm --batch-size 16 --device cpu

# Automated verification suite
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Single Command Per Table (1–13) and Figure (1–12)

Substitute `python3` (Linux/Ubuntu/WSL/Colab) or `.venv\Scripts\python.exe` (Windows PowerShell).  
All tables export `.csv`, `.tex`, and `.xlsx` under `reports/final_review/tables/`.  
All figures export `.png` (300 DPI), `.pdf`, and `.svg` under `reports/final_review/figures/`.

| Asset | Description | Command |
|---|---|---|
| **All** | All 14 tables + 13 figures (81 files) | `python3 -m ml.experiments.reproduce_results --all` |
| **Table 1** | Dataset composition & hospital distribution | `python3 -m ml.experiments.reproduce_results --table 1` |
| **Table 2** | Feature encoders & representation dimensions | `python3 -m ml.experiments.reproduce_results --table 2` |
| **Table 3** | Experimental configurations & trainable parameters | `python3 -m ml.experiments.reproduce_results --table 3` |
| **Table 4** | Fixed-split classification results (Protocol A) | `python3 -m ml.experiments.reproduce_results --table 4` |
| **Table 5** | Five-centre LOCO classification results (Protocol B) | `python3 -m ml.experiments.reproduce_results --table 5` |
| **Table 6** | Residual adapter vs linear probe performance | `python3 -m ml.experiments.reproduce_results --table 6` |
| **Table 7** | Worst-hospital performance comparison | `python3 -m ml.experiments.reproduce_results --table 7` |
| **Table 8** | Protocol A few-shot results (10 seeds + 95% CIs) | `python3 -m ml.experiments.reproduce_results --table 8` |
| **Table 9** | Protocol B few-shot results (10 seeds + cluster CIs) | `python3 -m ml.experiments.reproduce_results --table 9` |
| **Table 10** | Hospital-specific few-shot results (`C0`–`C4`) | `python3 -m ml.experiments.reproduce_results --table 10` |
| **Table 11** | Paired Wilcoxon tests + Holm-Bonferroni correction | `python3 -m ml.experiments.reproduce_results --table 11` |
| **Table 12** | False positive & false negative analysis | `python3 -m ml.experiments.reproduce_results --table 12` |
| **Table 13** | Random seed variability across label budgets | `python3 -m ml.experiments.reproduce_results --table 13` |
| **Table 14** | Official-fold Macenko/Reinhard/Aug × Linear/Adapter | `python3 -m ml.experiments.reproduce_results --table 14` |
| **Figure 1** | Experimental methodology diagram | `python3 -m ml.experiments.reproduce_results --figure 1` |
| **Figure 2** | Dataset distribution across five hospitals | `python3 -m ml.experiments.reproduce_results --figure 2` |
| **Figure 3** | Fixed-split few-shot curves + 95% CIs (Protocol A) | `python3 -m ml.experiments.reproduce_results --figure 3` |
| **Figure 4** | LOCO encoder comparison (Protocol B) | `python3 -m ml.experiments.reproduce_results --figure 4` |
| **Figure 5** | Linear probe vs residual adapter comparison | `python3 -m ml.experiments.reproduce_results --figure 5` |
| **Figure 6** | Five-centre few-shot curves + CIs (Protocol B) | `python3 -m ml.experiments.reproduce_results --figure 6` |
| **Figure 7** | Hospital-wise performance heatmap | `python3 -m ml.experiments.reproduce_results --figure 7` |
| **Figure 8** | Worst-hospital accuracy comparison | `python3 -m ml.experiments.reproduce_results --figure 8` |
| **Figure 9** | Seed variability across label budgets | `python3 -m ml.experiments.reproduce_results --figure 9` |
| **Figure 10** | False positive & false negative comparison | `python3 -m ml.experiments.reproduce_results --figure 10` |
| **Figure 11** | Paired encoder performance differences | `python3 -m ml.experiments.reproduce_results --figure 11` |
| **Figure 12** | Effect size & confidence interval forest plot | `python3 -m ml.experiments.reproduce_results --figure 12` |
| **Figure 13** | Stain norm vs augmentation vs residual adapter (C2) | `python3 -m ml.experiments.reproduce_results --figure 13` |

---

## Feature Cache Placement

- Open-access pilot caches (`phikon`, `densenet121_imagenet`, `resnet50_imagenet`): `artifacts/features/<backbone>/<mode>.npz`
- Hashed Protocol v2 caches (incl. `conch/raw.npz` and official-fold Macenko/Reinhard caches): `artifacts/protocol_v2/features/<sha256>/<backbone>/<mode>.npz`
- Private gated weights (never committed): `.gated/UNI/`, `.gated/CONCH/`

---

## Repository Layout

- `ml/data/` — manifest loader, official & LOCO splits, fold-specific stain reference hashing, leakage assertions, slide availability audits
- `ml/models/` — frozen extractors (`uni`, `conch`, `phikon`, `densenet121_imagenet`, `resnet50_imagenet`), linear probe, `ResidualAdapterClassifier`, `GatedAttentionMIL` (withheld for pilot: 0 negative slides)
- `ml/stain/` — Macenko OD normalisation, Reinhard LAB normalisation, H&E stain augmentation, CIE Delta-E analysis
- `ml/experiments/` — `protocol_v3.py`, `reproduce_results.py`, `xlsx_writer.py`, `few_shot_loco.py` (original 3-seed Protocol B), `extract_features.py`, `scale_wilds_gpu.py` (Phase 2 GPU scaling)
- `ml/notebooks/colab_uni_conch_full_run.ipynb` — Google Colab Phase 2 GPU notebook
- `artifacts/protocol_v2/` — preserved original verified artifacts (untouched)
- `artifacts/protocol_v3/` — Phase 1 audit, adapter reconstruction, 10-seed Protocols A & B, 10,000-rep bootstrap CIs, Wilcoxon tests
- `reports/final_review/` — `phase1_summary.md`, `phase2_inventory.md`, `tables/` (Table 1–13 × CSV/TEX/XLSX), `figures/` (Figure 1–12 × PNG/PDF/SVG)
- `tests/` — `test_protocol_v3.py`, `test_few_shot_loco.py`, `test_protocol.py`, `test_evidence.py`, `test_full_raw.py`, `test_ml.py`, `test_api.py`
- `backend/`, `frontend/` — companion prototype web app (not modified in Phase 1)

## Dataset License & Citation

- **CAMELYON17:** Radboud University Medical Center — **CC0 1.0 Universal**.
- **WILDS:** Koh et al., *ICML* 2021. **UNI:** Chen et al., *Nature Medicine* 2024. **CONCH:** Lu et al., *Nature Medicine* 2024. **Phikon:** Filiot et al., Owkin 2023. **ABMIL:** Ilse et al., *ICML* 2018.

*Academic research prototype only — not validated for clinical diagnosis.*
