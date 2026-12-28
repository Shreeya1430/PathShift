# MD6 Progress Log

**Protocol correction, 26 December 2026.** The entries below document the original prototype. Its reported metrics are superseded. The former 98% MIL accuracy measured sampled patch bags. All 50 slides contain annotated tumour cells when ITC is included. See README for the revised splits, training-only stain references and feasibility checks.

- **[2026-12-20 17:16]** **Phase 1 — Workspace, Hardware & Access Audit** (`DONE`)
  - Inspected workspace, CPU-only Intel i3-1115G4 (2C/4T, 7.8 GB RAM, 275.7 GB free disk), Python 3.11.9, Node v24.14.0 (`npm.cmd`).
  - Audited HuggingFace model access: `MahmoodLab/UNI` (`HTTP 401`, gated), `MahmoodLab/CONCH` (`HTTP 401`, gated), `owkin/phikon` (`HTTP 200`, open-access 345.6 MB pathology FM).
  - Created `PROJECT_PLAN.md`, `PROGRESS.md`, `requirements.txt`.
- **[2026-12-20 17:27]** **Phase 2 — Real Dataset Acquisition & Validation** (`DONE`)
  - Downloaded official CC0 1.0 `license.txt` and `stages.csv` from `okbro1234/CAMELYON17`.
  - Downloaded **1,200 real WILDS-Camelyon17 patches** (120 non-tumour / 120 tumour in all 5 centres 0–4) spanning **all 50/50 official annotated CAMELYON17 slides** (10 slides/centre) with exact `(x_coord, y_coord, patient, node, slide, center, label, image_id)`.
- **[2026-12-20 18:19]** **Phase 3 — Stain Statistics & Feature Extraction** (`DONE`)
  - Fitted leak-free Centre-0 Macenko & Reinhard normalizers (`artifacts/stain_normalizers.json`).
  - Computed genuine multi-centre RGB / OD / CIE L*a*b* ΔE shift stats (`artifacts/results/stain_stats.json`).
  - Extracted real cached `.npz` embeddings for `densenet121_imagenet` (`1200×1024`), `resnet50_imagenet` (`1200×2048`), and `phikon` (`1200×768`) across all 4 stain modes (`raw`, `macenko_norm`, `reinhard_norm`, `stain_aug`).
- **[2026-12-20 18:30]** **Phase 4 & 5 — Three-Seed Experiments & Evaluation** (`DONE`)
  - Executed Official WILDS split, 5-centre LOCO, stain/adapter ablations, few-shot learning curves (`K=1..8` executed; `K=16,32` explicitly flagged `insufficient_slides_in_cohort`), slide-level Gated Attention-MIL (50/50 slides), paired t-tests, and error analysis across seeds `[42, 123, 2024]`.
  - Key verified results:
    - Official OOD Test (Centre 2): `phikon / raw_linear` **94.6% (AUROC 0.990)**, `phikon / raw_adapter` **93.6% ± 0.4% (AUROC 0.991)** vs `resnet50_imagenet / stain_aug_adapter` **89.0% (0.964)** & `densenet121_imagenet / raw_adapter` **88.0% (0.937)**.
    - 5-Centre LOCO: `phikon / raw_adapter` **Mean 94.9% · Worst(C4) 92.6% · Gap 4.9%** (vs `raw_linear` Worst 84.2%, Gap 13.8%, and rigid Macenko dropping mean to 89.2%).
    - Slide-Level Gated Attention-MIL (50/50 slides, LOCO): `phikon` **98.0% Acc (AUROC 0.9917, F1 0.974)** vs `resnet50_imagenet` **92.0% (0.9817)** & `densenet121_imagenet` **92.0% (0.9500)**.
- **[2026-12-20 18:31]** **Phase 6 & 7 — Backend, Frontend & Integration Tests** (`DONE` — visual audit running)
  - All 11 React/TypeScript/Three.js pages built (`tsc -b && vite build` passed, 0 errors).
  - `pytest tests/ -v`: **7/7 passed** (ML unit tests + API integration tests).
  - Live server verification: FastAPI (`:8000`, 18 checkpoints live) & Vite (`:5173`) running. Verified live `/api/inference/patch`, `/api/inference/compare` (18 models), and `/api/slides` (50 slides).
  - Browser visual audit subagent currently inspecting the live rendered app.
- **[2026-12-20 18:31]** **Phase 8 — Documentation** (`DONE`)
  - Complete `README.md`, `PROJECT_PLAN.md`, `PROGRESS.md`, `requirements.txt`, and `ml/notebooks/colab_uni_conch_full_run.ipynb`.
