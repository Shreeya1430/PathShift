# MD6 — Computational Pathology Research Platform
**Problem Statement:** MD6 — Pathology foundation models under stain and scanner shift, with few labels  
**Course:** 22AIE213 — Machine Learning Capstone Project (Team 53, Shreeya Khanal)  
**Target Venues:** Medical Image Analysis (stretch), Computers in Biology and Medicine, Journal of Pathology Informatics

---

## 1. Environment & Resource Reality Check (Verified 2026-12-20)

| Resource | Specification | Impact / Design Decision |
|---|---|---|
| OS | Windows (PowerShell 5.1) | Use `npm.cmd`, path-safe Python scripts |
| CPU | Intel Core i3-1115G4 @ 3.00 GHz (2C / 4T) | Optimize batch sizes, cache all embeddings to disk |
| GPU | None (Intel UHD Graphics only) | Use PyTorch CPU wheel; provide Colab/GPU notebook for full 455k-patch + UNI/CONCH runs |
| RAM | 7.8 GB total (~0.8 GB free at inspection) | Stream data in small shards, float16/float32 cached embeddings, single-worker DataLoader |
| Disk | 275.7 GB free on `C:` | Ample for real WILDS cohort + model weights + cached features |
| Python | 3.11.9 (`fastapi`, `uvicorn`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `pillow` installed) | Install lightweight `torch` (CPU), `torchvision`, `transformers`, `timm`, `huggingface_hub`, `pyarrow` |
| Node.js | v24.14.0 (`npm.cmd` 11.9.0) | Build Vite + React + TypeScript frontend |
| Network | ~0.73 MB/s from HuggingFace | Full 10.66 GB tarball takes ~3.9 h; stream real stratified WILDS-Camelyon17 cohort via HuggingFace datasets API/parquet shards across all 5 centres in minutes, plus ship full-dataset downloader |

## 2. Foundation Model Access Audit (Verified)

| Model | Source | Dim | Access Status | Role |
|---|---|---|---|---|
| **UNI** | `MahmoodLab/UNI` (Nature Medicine 2024) | 1024 | **GATED (`HTTP 401`)** — requires institutional email approval + `HF_TOKEN` | Primary target FM (exact loader implemented; NOT substituted) |
| **CONCH** | `MahmoodLab/CONCH` (Nature Medicine 2024) | 512 | **GATED (`HTTP 401`)** — requires institutional email approval + `HF_TOKEN` | Secondary target VLM (exact loader implemented; NOT substituted) |
| **Phikon** | `owkin/phikon` (ViT-B/16, iBOT, 40M+ pan-cancer histology patches) | 768 | **OPEN (`HTTP 200`, 345.6 MB)** | Supplementary open-access pathology FM (explicitly labeled as Phikon, never UNI/CONCH) |
| **ResNet-50** | `torchvision` ImageNet-1K pretrained | 2048 | **OPEN** | Required ImageNet comparison baseline |
| **DenseNet-121** | `torchvision` ImageNet-1K pretrained | 1024 | **OPEN** | Official WILDS Camelyon17 baseline architecture (Koh et al., 2021) |

## 3. Dataset Protocol

- **Primary source (real data):** `wltjr1007/Camelyon17-WILDS` (WILDS Camelyon17 v1.0 schema: `image` 96x96 PNG, `label` {0: non-tumor, 1: tumor}, `center` {0..4}, `patient`, `node`, `slide`, `x_coord`, `y_coord`, `image_id`) + official `stages.csv` & CC0 1.0 license from `okbro1234/CAMELYON17`.
- **Official WILDS split mapping (verified from dataset card):**
  - **Train (Source Centres):** `0`, `3`, `4` (302,436 patches in full corpus)
  - **Validation (OOD):** `1` (68,464 patches in full corpus)
  - **Test (OOD):** `2` (85,054 patches in full corpus)
- **Strict leakage prevention:** Patient/slide-level assertions verify zero overlap of `(patient, node, slide)` between train/val/test in both official and LOCO splits.
- **Spatial patches for Pathology Viewer:** Contiguous real patches sharing the same `slide` with verified `(x_coord, y_coord)` coordinates so heatmaps and Attention-MIL weights map directly onto true slide geometry.
- **OpenSlide WSI support:** Implemented in `ml/data/wsi.py` with documented Windows binary installation and graceful degradation when `openslide` binary is absent.

## 4. Machine Learning Experimental Matrix

Seeds: `[42, 123, 2024]` (3 seeds throughout).

1. **Backbones (runnable locally):** `resnet50_imagenet`, `densenet121_imagenet`, `phikon` (plus gated `uni`, `conch` ready for `HF_TOKEN`).
2. **Stain & Adaptation Strategies:**
   - `raw` — unadapted baseline patches
   - `macenko_norm` — SVD optical-density H&E deconvolution normalisation to reference Centre 0 target
   - `reinhard_norm` — LAB colour-space statistical normalisation to reference Centre 0 target
   - `stain_aug` — Ruifrok-Johnston/Macenko H&E stain-matrix + concentration augmentation
   - `adapter` — Residual Bottleneck Adapter (`LN -> Linear(d, r) -> GELU -> Dropout -> Linear(r, d)` with learnable residual scale) on frozen features
   - `stain_aug_adapter` — combined stain augmentation + residual adapter
3. **Heads / Aggregation:**
   - **Patch-level Linear Probe** (L2-regularised logistic regression / PyTorch linear classifier)
   - **Patch-level Residual Adapter Head** (PyTorch, AdamW, cosine LR, weight decay)
   - **Slide-level Attention-MIL** (Ilse et al., 2018 gated attention pooling over slide patch bags, yielding exact patch attention weights `a_k` + slide-level tumour probability)
4. **Evaluation Protocols:**
   - **Official WILDS Split** (Train: 0, 3, 4; Val: 1; Test: 2)
   - **Leave-One-Centre-Out (LOCO)** across all 5 centres (`0, 1, 2, 3, 4`)
   - **Few-Shot Learning Curves:** `K ∈ {1, 2, 4, 8, 16, 32}` labelled slides per class (explicitly flagging any `K` exceeding available slides per class in the downloaded cohort — never fabricating points!)
   - **Statistical Significance & Error Analysis:** Paired t-tests / bootstrap CIs across seeds/centres, per-centre accuracy & AUROC, worst-centre accuracy, ECE calibration, top false positives & false negatives.

## 5. System Architecture

```
c:\Pathology_Foundation_Model\
├── ml/
│   ├── config.py
│   ├── data/
│   │   ├── download_cohort.py      # Smart streaming downloader for real WILDS-Camelyon17 patches
│   │   ├── download_full_wilds.py  # Full 10.66 GB tarball downloader
│   │   ├── dataset.py              # Validated PyTorch/NumPy dataset + leakage checks
│   │   └── wsi.py                  # OpenSlide WSI patch extractor (optional binary)
│   ├── stain/
│   │   ├── transforms.py           # Macenko, Reinhard, H&E Stain Augmentation
│   │   └── analysis.py             # Real multi-centre RGB/LAB/OD drift analysis
│   ├── models/
│   │   ├── extractors.py           # ResNet-50, DenseNet-121, Phikon, UNI (gated), CONCH (gated)
│   │   └── heads.py                # Linear Probe, Gated Attention-MIL, Residual Adapter
│   ├── experiments/
│   │   ├── extract_features.py     # Cached embedding extraction pipeline
│   │   ├── run_experiments.py      # Official, LOCO, Ablation, Few-Shot, Attention-MIL, Significance
│   │   └── inference.py            # Live single/multi-model patch inference helper
│   └── notebooks/
│       └── colab_uni_conch_full_run.ipynb
├── backend/
│   └── main.py                     # FastAPI REST service serving real data, images, metrics & inference
├── frontend/                       # React + TypeScript + Vite + Three.js + Framer Motion
│   └── src/
│       ├── components/             # Shell, CustomCursor, GrainOverlay, HeroScene3D, Charts, UI
│       ├── pages/                  # All 11 required research & interactive pages
│       └── lib/                    # Typed API client, design tokens, helpers
├── data/                           # Real downloaded WILDS-Camelyon17 cohort, stages.csv, license.txt
├── artifacts/                      # Cached features, checkpoints, real JSON/CSV results, logs
├── tests/                          # Backend API & ML unit/integrity tests
├── PROJECT_PLAN.md
├── PROGRESS.md
├── requirements.txt
└── README.md
```

## 6. Research Integrity Commitments

- Zero fabricated dataset statistics, metrics, predictions, or synthetic heatmaps presented as real.
- Published WILDS DenseNet-121 ERM numbers (Koh et al., 2021) are cited explicitly in a separate reference column (`literature_reference`), never mixed with our measured runs.
- Gated models (`UNI`, `CONCH`) are clearly marked `gated_requires_token` until `HF_TOKEN` is provided.
- Exact cohort size vs full 455,954-patch corpus is explicitly labeled everywhere in API responses and UI.
