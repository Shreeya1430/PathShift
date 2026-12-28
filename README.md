# PathShift — Pathology Foundation Models Under Stain and Scanner Shift (MD6)

**Dataset:** CAMELYON17 / WILDS-Camelyon17 v1.0 (CC0 1.0 Universal)  
**Research Objective:** Evaluate and improve pathology foundation models for few-shot tumour detection across five medical centres, systematically comparing **stain normalisation** (Macenko, Reinhard), **H&E stain augmentation**, and **lightweight residual adapter tuning** on top of frozen representations — separating **patch-level** (Linear Probe, Adapter) and **slide-level** (Gated Attention-MIL) protocols.

---

## MD6 Protocol v2

The local benchmark is a balanced **1,200-patch pilot** (`120` normal / `120` tumour per centre). The earlier historical `98%` MIL score relied on sampled patch labels (`0` negative slides exist in the pilot: `17` macro, `17` micro, `16` ITC) and is **withdrawn**. Treat outputs outside `artifacts/protocol_v2/` as historical only.

| Partition | Pilot patches | Use |
|---|---:|---|
| Train | 581 | Fit models and official stain references |
| ID validation | 139 | Reserved, may share training slides |
| OOD validation | 240 | Centre 1 |
| OOD test | 240 | Centre 2 |

- **Official 455,954-patch WILDS corpus:** Set `$env:MD6_WILDS_DIR` to the extracted directory containing `metadata.csv` and `patches/` before running `ml.data.prepare_wilds`, `ml.experiments.full_raw`, or `ml.experiments.run_experiments`. Outputs write to `artifacts/protocol_v2/wilds/`.
- **Leak-free per-fold references:** LOCO rotates the held-out centre. Each fold stores its own stain reference JSON and hashes normalised embeddings by fold and reference fingerprint.
- **Slide labels:** Derived strictly from `data/stages.csv` (macro, micro, ITC = positive; negative = negative). Genuine balanced positive + negative whole-slide cohorts are required before reporting binary slide-level MIL evaluation.

---

## Verified Local Models (`UNI`, `CONCH`, `Phikon`, ImageNet Baselines)

| Model | Role | Dim | Local Status |
|---|---|---:|---|
| **UNI** (`MahmoodLab/UNI`) | Primary pathology FM (DINOv2 ViT-L/16) | 1024 | Downloaded privately in `.gated/UNI`, SHA-256 & sample extraction verified |
| **CONCH** (`MahmoodLab/CONCH`) | Secondary VLM (CoCa ViT-B/16) | 512 | Official lib installed in `.gated/packages`, SHA-256 & sample extraction verified |
| **Phikon** (`owkin/phikon`) | Open-access pathology FM (iBOT ViT-B/16) | 768 | Pilot `protocol_v2` experiments executed locally |
| **ResNet-50** (`IMAGENET1K_V2`) | ImageNet comparison baseline | 2048 | Pilot `protocol_v2` experiments executed locally |
| **DenseNet-121** (`IMAGENET1K_V1`) | WILDS architecture baseline | 1024 | Pilot `protocol_v2` experiments executed locally |

Private gated weights remain strictly local under `.gated/` (excluded from Git via `.gitignore`). Never commit weights, datasets, or tokens.

---

## Reproducing Commands

### 1. Run Automated Verification Suite (`19` tests)
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

### 2. Extract Verified Local `CONCH` & `UNI` Pilot Embeddings (Offline, Resumable)
```powershell
Remove-Item Env:MD6_WILDS_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe -u -m ml.experiments.extract_gated_pilot --backbones conch uni --stain-modes raw --batch-size 16 --threads 2
```

### 3. Run `MD6 protocol v2` Pilot Experiments (3 Seeds: `42, 123, 2024`)
```powershell
.venv\Scripts\python.exe -u -m ml.experiments.run_experiments --backbones conch uni phikon resnet50_imagenet densenet121_imagenet --seeds 42 123 2024
.venv\Scripts\python.exe -u -m ml.experiments.slide_loco --backbones phikon resnet50_imagenet densenet121_imagenet
```

### 4. Check Whole-Slide Download Progress
```powershell
.venv\Scripts\python.exe -m ml.data.slide_progress
```

### 5. Full 455,954-Patch GPU Run (Google Colab / GPU Cluster)
Open [ml/notebooks/colab_uni_conch_full_run.ipynb](ml/notebooks/colab_uni_conch_full_run.ipynb) on a T4 / L4 / A100 runtime with your Hugging Face `HF_TOKEN` stored in Colab Secrets. It installs the pinned official `CONCH` commit (`141cc09c7d4ff33d8eda562bd75169b457f71a62`), audits `WILDS-Camelyon17`, runs resumable `float16` GPU extraction across **all 5 backbones**, and executes Official + 5-centre LOCO evaluations with Google Drive backup.

### 6. Start Local Backend & Frontend
```powershell
# Terminal 1 — FastAPI backend
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite frontend
cd frontend
npm.cmd install
npm.cmd run dev
```
Open `http://127.0.0.1:5173` (API docs at `http://127.0.0.1:8000/docs`).

---

## Application Routes (14 Routes)

| Route | Module | Purpose |
|---|---|---|
| `/` | Home / Specimen Dive | Continuous Three.js + GSAP narrative backed by exported `protocol_v2` study data |
| `/dataset` | Dataset Explorer | 5-centre pilot archive, filters, contact sheet & spatial metadata |
| `/preprocessing` | Stain Laboratory | Raw, Macenko, Reinhard & H&E augmentation comparison |
| `/lab` | Model Laboratory | Live PyTorch inference on pilot patches or uploaded images |
| `/studio` | Experiment Studio | Configure and launch tracked local experiment runs |
| `/viewer` | Slide Viewer | Locate sampled patches and model scores on slide coordinates |
| `/results` | Results Observatory | Saved metrics, confusion matrices, ROC curves & error inspection |
| `/cross-centre` | Cross-Centre Analysis | Leave-one-centre-out comparisons across all 5 hospitals |
| `/few-shot` | Learning With Less | Patch-budget curves and honest slide availability |
| `/experiments` | Experiments | Strategy × backbone ablation tables and comparisons |
| `/methodology` | Methodology | Protocol v2 data flow, leakage barriers & stain fitting |
| `/research` | Research Brief | Problem statement, anchor literature, gap & limits |
| `/insights` | Findings | Pilot interpretation, limitations & open evidence |
| `/docs` | Reproducibility | Commands, provenance, licenses & API health |

---

## Repository Layout

- `ml/` — `config.py`, `data/` (`dataset.py`, `protocol.py`, `prepare_wilds.py`, `availability.py`, `slide_progress.py`, `wsi.py`), `models/` (`extractors.py`, `heads.py`, `gated_store.py`, `gated_test.py`), `stain/`, `experiments/` (`extract_features.py`, `extract_gated_pilot.py`, `full_raw.py`, `run_experiments.py`, `slide_loco.py`, `inference.py`, `evidence.py`, `project3d.py`, `neighbours.py`, `pack_tiles.py`), `notebooks/colab_uni_conch_full_run.ipynb`
- `backend/main.py` — FastAPI REST API serving datasets, stain transforms, viewer data, metrics, and live inference
- `frontend/` — React + TypeScript + Vite + Three.js + GSAP application (14 routes + static `public/study/` exports)
- `tests/` — `test_api.py`, `test_evidence.py`, `test_full_raw.py`, `test_ml.py`, `test_protocol.py` (`19` tests)
- `artifacts/protocol_v2/` — Active verified checkpoints, fold normalizers, audits, and JSON/CSV outputs

See [PROJECT_STATUS.md](PROJECT_STATUS.md) and [RESEARCH_SETUP.md](RESEARCH_SETUP.md) for detailed audit history and setup notes.

---

## Dataset License & Citation

- **CAMELYON17:** Radboud University Medical Center — **CC0 1.0 Universal**.
- **WILDS:** Koh et al., *WILDS: A Benchmark of in-the-Wild Distribution Shifts*, ICML 2021.
- **UNI:** Chen et al., *Nature Medicine* 2024.
- **CONCH:** Lu et al., *Nature Medicine* 2024.
- **Phikon:** Filiot et al., Owkin 2023.
- **ABMIL:** Ilse et al., ICML 2018.

*Academic research prototype only — not validated for clinical diagnosis.*
