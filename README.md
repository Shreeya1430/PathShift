# MD6 — Pathology Foundation Models Under Stain and Scanner Shift, With Few Labels

**Course:** 22AIE213 — Machine Learning Capstone Project (Team 53, Shreeya Khanal)  
**Dataset:** CAMELYON17 / WILDS-Camelyon17 v1.0 (CC0 1.0 Universal)  
**Research Objective:** Evaluate and improve pathology foundation models for few-shot tumour detection across five medical centres, systematically comparing **stain normalisation** (Macenko, Reinhard), **H&E stain augmentation**, and **lightweight residual adapter tuning** on top of frozen representations — at both **patch level** (Linear Probe, Adapter) and **slide level** (Gated Attention-MIL).

---

## MD6 protocol v2

The local run is a balanced pilot of 1,200 patches. The earlier 98% MIL score used sampled patch labels and is withdrawn. Treat all outputs outside `artifacts/protocol_v2/` as historical except the shared raw and augmented embeddings, which are checked against the manifest before use.

| Partition | Pilot patches | Use |
|---|---:|---|
| Train | 581 | Fit models and official stain references |
| ID validation | 139 | Reserved, may share training slides |
| OOD validation | 240 | Centre 1 |
| OOD test | 240 | Centre 2 |

The pilot uses mirror split labels. The [WILDS loader](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py) preserves source split codes and assigns centres 1 and 2 to OOD validation and test. To run on the extracted benchmark, set `$env:MD6_WILDS_DIR` to the directory containing `metadata.csv` and `patches/` before extraction, experiments and backend startup. Keep CAMELYON17 annotations in `data/stages.csv`. Benchmark outputs go under `artifacts/protocol_v2/wilds/`. Remove the environment variable to return to the pilot. Restart the backend after changing data or checkpoints. Full extraction needs substantially more memory and disk than the pilot.

LOCO is an independent analysis that rotates the held-out centre. Keep final benchmark model selection independent of test and LOCO results. Each reference file records the training image IDs and centres for one fold. Normalised embeddings are keyed by fold and reference fingerprint. Re-extract with `--force` when changing image contents or encoder weights.

Slide labels use patient and node from `stages.csv`, with centre checked. The endpoint is presence of any annotated tumour cells. Micro, macro and ITC are positive. Negative is the only negative class. The pilot has 17 macro, 17 micro, 16 ITC and zero negative slides. Additional genuine negative and positive slides with tissue sampling independent of patch labels are required for balanced whole-slide experiments. More patches from these same slides cannot solve this.

### Reproduce the pilot from existing raw and augmented caches

```powershell
.venv/Scripts/python.exe -m ml.experiments.extract_features --stain-modes raw stain_aug
.venv/Scripts/python.exe -m ml.experiments.extract_features --references-only
.venv/Scripts/python.exe -m ml.experiments.run_experiments --backbones phikon resnet50_imagenet densenet121_imagenet --seeds 42 123 2024
.venv/Scripts/python.exe -m ml.experiments.slide_loco --backbones phikon resnet50_imagenet densenet121_imagenet
```

The main runner uses available features. Step 3 below adds normalised features for all six splits. The main few-shot curves are patch-supervised probes restricted to sampled slides. For the primary slide-only analysis use `slide_loco`, which trains raw-feature gated MIL without patch loss. It samples nested budgets per class across five held-out centres and three seeds. Each JSON record contains feasibility or support IDs, metrics and predictions. The viewer uses mean LOCO raw linear patch probabilities. Attention weights describe slide aggregation only.

Release files include `results/patch_predictions.csv`, `results/slide_manifest.csv`, `results/slide_loco_*.json` and `results/run_metadata.json`. The two published baseline reproductions, gated models and whole-slide comparison remain outstanding.

## Key Features & Research Integrity

- **Split integrity.** Duplicate patch identities and coordinates are rejected. Patient, slide and centre overlap are checked independently for held-out centres.
- **Explicit gated-model honesty.** `MahmoodLab/UNI` and `MahmoodLab/CONCH` require institutional-email approval on Hugging Face and an `HF_TOKEN` environment variable. Their exact official loaders are implemented in `ml/models/extractors.py` and clearly surfaced as `gated_requires_token` until credentials are provided — **never silently substituted**.
- **Open-access pathology foundation model executed locally.** `owkin/phikon` (ViT-B/16 iBOT, 40M+ pan-cancer histology patches) is executed alongside ImageNet-1K `ResNet-50` and `DenseNet-121` (WILDS benchmark architecture) and clearly labeled as **Phikon (supplementary open-access FM)**, distinct from UNI and CONCH.
- **Published WILDS baselines clearly separated.** Koh et al. (ICML 2021) DenseNet-121 ERM numbers (full 302k patches) are displayed separately as literature references, never mixed with local frozen-feature probe tables.

---

## Architecture Overview

```
c:\Pathology_Foundation_Model\
├── ml/
│   ├── config.py                    # Official WILDS split, seeds, model registry, centre metadata
│   ├── data/
│   │   ├── download_cohort.py       # Real 5-centre WILDS-Camelyon17 cohort downloader (datasets-server)
│   │   ├── download_full_wilds.py   # Full 10.66 GB (455,954-patch) official archive downloader
│   │   ├── dataset.py               # Manifest validation, slide bags, strict leakage assertions
│   │   └── wsi.py                   # Optional OpenSlide WSI tiler (graceful fallback without binary)
│   ├── stain/
│   │   ├── transforms.py            # Macenko SVD OD, Reinhard LAB, H&E stain augmentation
│   │   └── analysis.py              # Genuine multi-centre RGB/LAB/OD & CIE76 ΔE shift metrics
│   ├── models/
│   │   ├── extractors.py            # UNI (gated), CONCH (gated), Phikon, ResNet-50, DenseNet-121
│   │   └── heads.py                 # Linear Probe, Residual Bottleneck Adapter, Gated Attention-MIL
│   ├── experiments/
│   │   ├── extract_features.py      # Leak-free cached .npz feature extraction pipeline
│   │   ├── run_experiments.py       # Official WILDS, 5-centre LOCO, ablations, few-shot, MIL, t-tests
│   │   └── inference.py             # Live lazy-loaded PyTorch inference engine
│   └── notebooks/
│       └── colab_uni_conch_full_run.ipynb  # Full 455k-patch GPU pipeline for UNI & CONCH
├── backend/
│   └── main.py                      # FastAPI REST API (data, images, Viewer, metrics, live inference)
├── frontend/                        # React + TypeScript + Vite + Three.js + Framer Motion (11 pages)
├── tests/
│   ├── test_ml.py                   # Unit tests: stain transforms, leakage checks, heads
│   └── test_api.py                  # FastAPI integration tests
├── data/                            # Real WILDS-Camelyon17 PNG patches, manifest.csv, stages.csv, license.txt
└── artifacts/                       # Cached embeddings, checkpoints, stain normalizers, JSON/CSV results
```

---

## Quickstart (Reproducing Local Results)

### 1. Python Environment (`.venv`)
On Windows, use a short virtual-environment path (e.g. `.venv`) to avoid MAX_PATH issues with Microsoft Store Python:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install timm transformers huggingface-hub safetensors numpy scipy pandas scikit-learn pillow pyyaml fastapi uvicorn pydantic python-multipart python-dotenv pytest httpx requests
```

### 2. Download Real WILDS-Camelyon17 Cohort
```powershell
.\.venv\Scripts\python.exe -m ml.data.download_cohort --per-center-per-class 120
```
*(Downloads 1,200 real 96×96 patches — 120 non-tumour / 120 tumour in all 5 centres across all 50 official annotated slides — plus CC0 `license.txt` and `stages.csv`.)*

### 3. Extract Cached Embeddings & Multi-Centre Stain Statistics
```powershell
.\.venv\Scripts\python.exe -u -m ml.experiments.extract_features `
  --backbones densenet121_imagenet resnet50_imagenet phikon `
  --stain-modes raw macenko_norm reinhard_norm stain_aug `
  --batch-size 16 --device cpu
```

### 4. Run All Experiments (3 Random Seeds: `42, 123, 2024`)
```powershell
.\.venv\Scripts\python.exe -u -m ml.experiments.run_experiments `
  --backbones densenet121_imagenet resnet50_imagenet phikon
```

### 5. Run Verification Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 6. Start Backend API & Frontend Application
```powershell
# Terminal 1 — FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React / Vite frontend
cd frontend
npm.cmd install
npm.cmd run dev
```
Open `http://127.0.0.1:5173`.

---

## Unlocking Gated Models (`UNI` & `CONCH`) & Full 455,954-Patch Corpus

1. Request access using an **institutional academic email** at:
   - [huggingface.co/MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI)
   - [huggingface.co/MahmoodLab/CONCH](https://huggingface.co/MahmoodLab/CONCH)
2. Export your Hugging Face User Access Token:
   ```powershell
   $env:HF_TOKEN="hf_..."
   ```
3. Download the full 10.66 GB archive (or run `ml/notebooks/colab_uni_conch_full_run.ipynb` on Google Colab T4/A100):
   ```powershell
   python -m ml.data.download_full_wilds --output-dir data/wilds_full --extract
   python -m ml.experiments.extract_features --backbones uni conch phikon resnet50_imagenet densenet121_imagenet --device cuda
   python -m ml.experiments.run_experiments --backbones uni conch phikon resnet50_imagenet densenet121_imagenet
   ```

---

## Application Pages (11 Modules)

| Route | Module | Backing Data |
|---|---|---|
| `/` | Home / Narrative Introduction | Three.js GLSL H&E optical-shift hero + live API stats strip |
| `/research` | Research Problem & Gap | Literature matrix (UNI, CONCH, CAMELYON17, WILDS, Phikon, ABMIL, etc.) |
| `/methodology` | Interactive Architecture | 6-stage mathematical & leakage-barrier explorer |
| `/dataset` | Dataset & Stain Explorer | Live patch gallery (raw/Macenko/Reinhard/augmented), CIE L*a*b* ΔE drift |
| `/lab` | Model Laboratory | Live PyTorch inference on C2 OOD patches or uploaded PNG/JPG + multi-model compare |
| `/viewer` | Pathology Attention Viewer | Zoom/pan real `(x_coord, y_coord)` slide mosaics + genuine Attention-MIL `aₖ` heatmaps |
| `/cross-centre` | Cross-Centre LOCO Analysis | 5-centre Accuracy/AUROC matrix, worst-centre floor, scanner gap |
| `/few-shot` | Few-Shot Laboratory | 1–32 slides/class curves with 3-seed bands & honest cohort-ceiling annotations |
| `/experiments` | Experiment Comparison | Backbone × stain/adapter ablation bar charts & tables |
| `/results` | Results & Error Analysis | Attention-MIL table, paired t-tests, WILDS reference, FP/FN image gallery |
| `/docs` | Documentation | Reproducibility CLI, runtime health, CC0 licensing, integrity guarantees |

---

## Dataset License & Citation

- **CAMELYON17:** Computational Pathology Group, Radboud University Medical Center — **CC0 1.0 Universal**.
- **WILDS:** Koh et al., *WILDS: A Benchmark of in-the-Wild Distribution Shifts*, ICML 2021.
- **UNI:** Chen et al., *Towards a general-purpose foundation model for computational pathology*, Nature Medicine 2024.
- **CONCH:** Lu et al., *A visual-language foundation model for computational pathology*, Nature Medicine 2024.
- **Phikon:** Filiot et al., *Scaling self-supervised learning for histopathology with Masked Image Modeling*, Owkin 2023.
- **ABMIL:** Ilse et al., *Attention-based Deep Multiple Instance Learning*, ICML 2018.
