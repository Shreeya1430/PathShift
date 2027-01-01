# Phase 2 Resource Inventory & Google Colab Execution Plan

**Project:** PathShift (MD6 — Pathology Foundation Models Under Stain and Scanner Shift with Limited Labels)  
**Target Hardware for Phase 2:** Google Colab **NVIDIA Tesla T4 (~15 GB VRAM)** (L4/A100 also supported)  
**Purpose:** Audit all locally available weights, raw patches, metadata, stain normalisation implementations, and cached embeddings before scaling to **≥50,000 patches** (or full **455,954-patch WILDS-Camelyon17 v1.0**), **UNI extraction**, and **Macenko/Reinhard stain normalisation ablations**.

---

## 1. Locally Available Assets (Audited Directly from Disk)

| Asset | Local Path | Status | Exact Size | Notes |
|---|---|---|---:|---|
| **UNI weights (gated)** | `.gated/UNI/` (150 zlib-compressed chunks) | Downloaded & SHA-256 verified | **993.51 MB** (raw `pytorch_model.bin`: 1,213,527,781 B ≈ **1.13 GiB**) | Expected SHA-256: `56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40`. **Never commit or redistribute.** In Colab, download directly from `MahmoodLab/UNI` via `HF_TOKEN`. |
| **CONCH weights (gated)** | `.gated/CONCH/` (97 zlib-compressed chunks) | Downloaded & SHA-256 verified | **656.51 MB** (raw `pytorch_model.bin`: 802,235,437 B ≈ **0.75 GiB**) | Expected SHA-256: `40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c`. Official code package cached in `.gated/packages/` (**15.86 MB**, 344 files). |
| **Phikon weights (open)** | `%USERPROFILE%\.cache\huggingface\hub\models--owkin--phikon` | Downloaded (Hugging Face cache) | **329.6 MB** | Pinned revision `057cc0295895c2df3dd7681a89680da6015cbefe` (`owkin/phikon`, ViT-B/16 iBOT). |
| **DenseNet-121 weights** | `%USERPROFILE%\.cache\torch\hub\checkpoints\densenet121-a639ec97.pth` | Downloaded (torchvision cache) | **30.8 MB** | `IMAGENET1K_V1` (WILDS reference architecture). |
| **ResNet-50 weights** | `%USERPROFILE%\.cache\torch\hub\checkpoints\resnet50-11ad3fa6.pth` | Downloaded (torchvision cache) | **97.8 MB** | `IMAGENET1K_V2` baseline. |
| **Pilot tissue patches** | `data/patches/` (1,200 PNGs, 96×96) | Present & verified | **26.43 MB** (1,200 files) | Balanced: 240/centre (120 tumour, 120 normal) across 5 centres (`C0`–`C4`), 43 patient-centre pairs, 50 slides. |
| **Pilot manifest & stages** | `data/manifest.csv`, `data/stages.csv` | Present & verified | **0.07 MB** / **0.02 MB** | `stages.csv` covers all 100 CAMELYON17 patients / 500 slides (318 negative, 87 macro, 59 micro, 36 ITC). |
| **Full WILDS archive** | `data/wilds_full/camelyon17_v1.0.tar.gz` | Present locally (prior download) | **10,165.11 MB** (**9.93 GiB**) | Official CC0 1.0 archive; NOT downloaded during Phase 1. |
| **Full WILDS metadata** | `data/wilds_full/metadata.csv` | Present locally | **14.36 MB** | 455,954 patch metadata rows (`train: 302,436`, `id_val: 33,560`, `val: 34,904`, `test: 85,054`). |
| **Partial WSI TIFF cohort** | `data/camelyon17/images/` (13 files) | Partial download only | **29,842.37 MB** (**29.14 GiB**) | Not sufficient for balanced binary slide-level MIL in Phase 1 (12 complete + 1 `.part` out of 80 planned). |
| **Macenko normaliser code** | `ml/stain/transforms.py` (`MacenkoNormalizer`) | Implemented & unit-tested | `< 0.02 MB` | Leak-free per-fold reference fitting in `ml/data/protocol.py` (`reference_rows`, `fold_key`). |
| **Reinhard normaliser code** | `ml/stain/transforms.py` (`ReinhardNormalizer`) | Implemented & unit-tested | `< 0.02 MB` | Leak-free per-fold LAB reference fitting. |
| **H&E stain augmentation** | `ml/stain/transforms.py` (`apply_stain_mode`) | Implemented & verified | `< 0.02 MB` | Deterministic seed 42 perturbation used in `stain_aug`. |
| **Pilot feature caches (`raw`, `stain_aug`)** | `artifacts/features/` (25 files) | Present & verified | **45.14 MB** | `phikon`, `densenet121_imagenet`, `resnet50_imagenet`: `raw`, `stain_aug`, plus legacy non-fold-hashed `macenko_norm`/`reinhard_norm`. |
| **Protocol v2 hashed feature caches** | `artifacts/protocol_v2/features/` | Present & verified | **21.33 MB** (12 files incl. new official-fold runs) | `conch/raw.npz` (2.18 MB), `densenet121_imagenet/{macenko_norm,reinhard_norm}.npz`, `resnet50_imagenet/{macenko_norm,reinhard_norm}.npz`, `phikon/macenko_norm.npz` (+ `phikon/reinhard_norm.npz` extracting). |
| **Partial full-WILDS raw features** | `artifacts/protocol_v2/wilds/features/raw_fp16_v1/` | Incomplete CPU run (8,392 / 455,954 rows) | **61.47 MB** (5 files) | `phikon`, `resnet50_imagenet`, `densenet121_imagenet` float16; paused at 0.93 patches/s on i3 CPU. **Do not resume on CPU.** |

---

## 2. Missing Assets & Blockers for Phase 2

| Missing Asset | Reason / Status | Phase 2 Resolution |
|---|---|---|
| **`UNI` 1,200-patch pilot embeddings** (`uni/raw.npz`, `stain_aug`, `macenko_norm`, `reinhard_norm`) | Gated weights are stored locally in `.gated/UNI`, but ViT-L/16 inference on 2-core i3 CPU is ~2.5–3 h per stain mode. | Extract on Colab T4 GPU in ~1–3 minutes per stain mode using `ml.experiments.extract_features --official-only --backbones uni --device cuda`. |
| **`CONCH` Macenko, Reinhard, & Stain Aug pilot embeddings** | Only `conch/raw.npz` extracted locally (51.8 min on CPU). | Extract on Colab T4 GPU (~1–2 min per mode). |
| **Fold-specific 5-centre LOCO Macenko & Reinhard caches** | Official-fold (`C0,C3,C4`) Macenko/Reinhard caches exist (or are finishing), but leak-free LOCO needs **5 separate stain-reference folds** (`held_out ∈ {0,1,2,3,4}`). | Run per-fold extraction on Colab T4 GPU (`ml.experiments.extract_features --backbones ... --stain-modes macenko_norm reinhard_norm --device cuda`). |
| **≥50,000-patch / full 455,954-patch WILDS embeddings (all 5 encoders)** | Local i3 CPU rate is `0.93 patches/s` (~15 h for 50k × 3 encoders, >130 h for full 455k). | Run `ml/experiments/scale_wilds_gpu.py` on Colab T4/L4/A100 GPU. |
| **Balanced negative + positive WSI cohort (CAMELYON16/17)** | Pilot has 0 negative slides across 50 tumour-positive slides. | Optional Phase 3 if whole-slide Attention-MIL is added; otherwise study remains strictly patch-level only. |

---

## 3. Expected Feature Dimensions & Storage Requirements

### Per-Encoder Feature Dimensions & Precision

| Encoder | Architecture | Dim (`D`) | Bytes / patch (`fp16`) | Bytes / patch (`fp32`) |
|---|---|---:|---:|---:|
| **UNI** | DINOv2 ViT-L/16 | 1024 | 2,048 | 4,096 |
| **CONCH** | CoCa ViT-B/16 | 512 | 1,024 | 2,048 |
| **Phikon** | iBOT ViT-B/16 | 768 | 1,536 | 3,072 |
| **DenseNet-121** | CNN (`IMAGENET1K_V1`) | 1024 | 2,048 | 4,096 |
| **ResNet-50** | CNN (`IMAGENET1K_V2`) | 2048 | 4,096 | 8,192 |
| **All 5 combined** | — | **5,376** | **10,752 B (10.5 KiB)** | **21,504 B (21.0 KiB)** |

### Storage Budget Estimates

| Scale | Raw Embeddings (`fp16`, 5 encoders) | 4 Stain Modes (`fp16`, 5 encoders) | Dataset Footprint | Recommended Disk Free |
|---|---:|---:|---:|---:|
| **1,200-patch pilot** | 12.3 MiB | 49.2 MiB | 26.4 MiB | 2 GB |
| **50,000-patch stratified subset** | **512.7 MiB (0.50 GiB)** | **2.00 GiB** | ~1.1 GiB extracted (or 10 GiB tar.gz) | **25–30 GiB** (Colab SSD + Drive backup) |
| **Full 455,954-patch WILDS v1.0** | **4.57 GiB** | **18.28 GiB** | 10.17 GiB tar.gz + ~10 GiB extracted | **55–65 GiB** (use Google Drive / Colab Pro+ / cloud VM) |

*Note on Colab Google Drive limits:* Standard free Drive (15 GB) fits **50,000 patches × 4 stain modes × 5 encoders (`2.00 GiB`)** comfortably plus checkpoints/CSVs, **without** storing the 10 GB archive on Drive. For the **full 455,954-patch** corpus × 4 stain modes (`18.3 GiB`), store `raw` features only (`4.57 GiB`) or upgrade storage / use a temporary cloud VM disk.

---

## 4. Estimated T4 GPU Extraction Requirements (Order-of-Magnitude Planning)

Using `batch_size=128` on an **NVIDIA Tesla T4 (15 GB VRAM)** with `torch.inference_mode()` (mixed/fp16 autocast recommended for ViTs):

| Scale (Single Stain Mode) | ResNet-50 / DenseNet-121 | Phikon / CONCH (ViT-B/16) | UNI (ViT-L/16) | All 5 Combined |
|---|---:|---:|---:|---:|
| **1,200-patch pilot** | ~10–20 s | ~20–40 s | ~40–90 s | ~2–3 min |
| **50,000-patch subset** | ~3–6 min | ~8–15 min | ~20–35 min | **~45–75 min** |
| **Full 455,954 patches** | ~25–50 min | ~70–130 min | ~3–5 h (T4) / ~1 h (A100) | **~6–10 h (T4)** / ~2–3 h (A100) |

*Always stream directly into resumable `.f16` memmap chunks on Drive so a Colab disconnect loses at most one batch.*

---

## 5. Recommended Upload Strategy & Security Rules

1. **Do NOT upload `.gated/UNI` or `.gated/CONCH` chunks from your laptop.** On Colab, store your Hugging Face read token in **Colab Secrets (`HF_TOKEN`)** and download directly from `MahmoodLab/UNI` and `MahmoodLab/CONCH` over Google's datacentre bandwidth (seconds vs hours).
2. **Do NOT upload `data/wilds_full/camelyon17_v1.0.tar.gz` (10 GB) over home Wi-Fi.** Download directly inside Colab via `python3 -m ml.data.download_full_wilds --output-dir data/wilds_full --extract`.
3. **Sync only code via Git (`git clone` / `git pull`)** — never commit weights, datasets, tokens, `.venv/`, or large `.f16` matrices.
4. **Download back ONLY compact result bundles** (`results_bundle.tar.gz`: CSVs, JSONs, audit hashes — typically `< 50 MB`) to commit into `artifacts/protocol_v3_wilds_50k/` or `artifacts/protocol_v4_wilds_full/`.

---

## 6. Recommended Google Colab Phase 2 Workflow

1. Enable **T4 / L4 / A100 GPU** runtime and mount Google Drive (`PathShift_Phase2/`).
2. Add `HF_TOKEN` in Colab Secrets (institutional approval required for `MahmoodLab/UNI` and `MahmoodLab/CONCH`).
3. Open [`ml/notebooks/colab_uni_conch_full_run.ipynb`](../../ml/notebooks/colab_uni_conch_full_run.ipynb).
4. **Step A (Pilot Parity, ~10 min):** Extract `uni` (`raw`, `stain_aug`, `macenko_norm`, `reinhard_norm`) and `conch` (`stain_aug`, `macenko_norm`, `reinhard_norm`) on the 1,200-patch pilot; run `ml.experiments.protocol_v3` and `ml.experiments.unified_ablation` so **all 5 encoders × 4 stain modes × 2 heads** are complete at pilot scale.
5. **Step B (50,000-Patch Stratified Scale-Up, ~1–1.5 h on T4):** Run `python3 -u -m ml.experiments.scale_wilds_gpu --wilds-dir data/wilds_full --subset-size 50000 --device cuda --batch-size 128 --out-dir /content/drive/MyDrive/PathShift_Phase2/wilds_50k`.
6. **Step C (Full 455,954-Patch Corpus, optional if runtime/storage allows):** Change `--subset-size full` (recommend L4/A100 for UNI ViT-L/16).
7. **Step D (Reproduce Phase 2 Figures/Tables locally):** Download compact `results_bundle.tar.gz`, verify SHA-256 checksums, regenerate Tables 1–13 and Figures 1–12, run `pytest`, update report, commit, and record final commit hash.
