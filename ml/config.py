"""Central configuration and protocol definitions for MD6 Computational Pathology Research Platform."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PATCHES_DIR = DATA_DIR / "patches"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "protocol_v2"
FEATURES_DIR = ROOT_DIR / "artifacts" / "features"
WILDS_ROOT = os.environ.get("MD6_WILDS_DIR")
if WILDS_ROOT:
    PATCHES_DIR = Path(WILDS_ROOT).resolve() / "patches"
    if not PATCHES_DIR.is_dir() or not (PATCHES_DIR.parent / "metadata.csv").is_file():
        raise FileNotFoundError("MD6_WILDS_DIR must contain metadata.csv and patches/")
    ARTIFACTS_DIR = ARTIFACTS_DIR / "wilds"
    FEATURES_DIR = ARTIFACTS_DIR / "shared_features"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"
LOGS_DIR = ARTIFACTS_DIR / "logs"

for _d in (DATA_DIR, PATCHES_DIR, ARTIFACTS_DIR, FEATURES_DIR, CHECKPOINTS_DIR, RESULTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Verified official WILDS Camelyon17 v1.0 split scheme (wltjr1007/Camelyon17-WILDS / wilds.stanford.edu)
OFFICIAL_TRAIN_CENTERS: List[int] = [0, 3, 4]
OFFICIAL_VAL_CENTERS: List[int] = [1]
OFFICIAL_TEST_CENTERS: List[int] = [2]
ALL_CENTERS: List[int] = [0, 1, 2, 3, 4]

# Published CAMELYON17 medical centre metadata (Radboud UMC challenge specification)
CENTER_METADATA: Dict[int, Dict[str, str]] = {
    0: {
        "name": "Centre 0",
        "institution": "Radboud University Medical Center (RUMC)",
        "scanner": "3DHistech Pannoramic Flash II 250",
        "wilds_split": "train",
        "short_label": "C0 · Source",
    },
    1: {
        "name": "Centre 1",
        "institution": "Canisius Wilhelmina Hospital (CWZ)",
        "scanner": "3DHistech Pannoramic Flash II 250",
        "wilds_split": "val_ood",
        "short_label": "C1 · Val (OOD)",
    },
    2: {
        "name": "Centre 2",
        "institution": "University Medical Center Utrecht (UMCU)",
        "scanner": "Hamamatsu NanoZoomer-XR C12000-01",
        "wilds_split": "test_ood",
        "short_label": "C2 · Test (OOD)",
    },
    3: {
        "name": "Centre 3",
        "institution": "Rijnstate Hospital (RH)",
        "scanner": "Philips Ultra Fast Scanner",
        "wilds_split": "train",
        "short_label": "C3 · Source",
    },
    4: {
        "name": "Centre 4",
        "institution": "LabPON (Laboratory of Pathology East Netherlands)",
        "scanner": "Philips Ultra Fast Scanner",
        "wilds_split": "train",
        "short_label": "C4 · Source",
    },
}

# Full official WILDS Camelyon17 v1.0 corpus stats (verified from dataset card)
FULL_WILDS_CORPUS_STATS = {
    "dataset_name": "WILDS Camelyon17 v1.0",
    "source_url": "https://wilds.stanford.edu/datasets/#camelyon17",
    "hf_mirror": "wltjr1007/Camelyon17-WILDS",
    "license": "CC0 1.0 Universal",
    "patch_size": 96,
    "label_region_size": 32,
    "total_patches": 455954,
    "total_labeled_slides": 50,
    "total_centres": 5,
    "splits": {
        "train": {"centers": [0, 3, 4], "num_patches": 302436},
        "id_val": {"centers": [0,3,4], "num_patches": 33560},
        "validation": {"centers": [1], "num_patches": 34904},
        "test": {"centers": [2], "num_patches": 85054},
    },
    "published_baselines": [
        {
            "source": "Koh et al., WILDS (ICML 2021)",
            "model": "DenseNet-121 (from scratch)",
            "method": "ERM (full 302k train patches)",
            "id_train_acc": 0.932,
            "id_train_std": 0.052,
            "ood_val_acc": None,
            "ood_val_std": None,
            "ood_test_acc": 0.703,
            "ood_test_std": 0.064,
            "note": "Literature reference only — evaluated on full WILDS corpus, not comparable directly to few-shot frozen-feature probes.",
        },
        {
            "source": "Koh et al., WILDS (ICML 2021) — Table 4",
            "model": "DenseNet-121 (from scratch)",
            "method": "CORAL (hospital groups)",
            "id_train_acc": None,
            "id_train_std": None,
            "ood_val_acc": None,
            "ood_val_std": None,
            "ood_test_acc": 0.595,
            "ood_test_std": 0.077,
            "note": "Literature reference only — official WILDS v1.0 benchmark baseline.",
        },
    ],
}

# Reproducibility constants required by MD6 specification
RANDOM_SEEDS: List[int] = [42, 123, 2024]
FEW_SHOT_K_VALUES: List[int] = [1, 2, 4, 8, 16, 32]
STAIN_MODES: List[str] = ["raw", "macenko_norm", "reinhard_norm", "stain_aug"]

# Backbone Registry
MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "uni": {
        "id": "uni",
        "name": "UNI",
        "full_name": "UNI (MahmoodLab, Nature Medicine 2024)",
        "category": "pathology_foundation",
        "architecture": "ViT-Large/16 (DINOv2 SSL, 100M+ patches)",
        "hf_repo": "MahmoodLab/UNI",
        "embedding_dim": 1024,
        "input_size": 224,
        "license": "CC-BY-NC-ND 4.0 (Non-commercial research)",
        "gated": True,
        "role": "Primary target pathology foundation model (MD6 spec)",
        "setup_command": "hf auth login  # after institutional-email approval at https://huggingface.co/MahmoodLab/UNI",
    },
    "conch": {
        "id": "conch",
        "name": "CONCH",
        "full_name": "CONCH (MahmoodLab, Nature Medicine 2024)",
        "category": "pathology_vlm",
        "architecture": "ViT-Base/16 + Text Tower (CoCa, 1.17M image-caption pairs)",
        "hf_repo": "MahmoodLab/CONCH",
        "embedding_dim": 512,
        "input_size": 224,
        "license": "CC-BY-NC-ND 4.0 (Non-commercial research)",
        "gated": True,
        "role": "Secondary vision-language foundation model (MD6 spec)",
        "setup_command": "hf auth login  # after institutional-email approval at https://huggingface.co/MahmoodLab/CONCH",
    },
    "phikon": {
        "id": "phikon",
        "name": "Phikon",
        "full_name": "Phikon (Owkin, open-access pathology FM)",
        "category": "pathology_foundation",
        "architecture": "ViT-Base/16 (iBOT SSL, 40M+ pan-cancer histology patches)",
        "hf_repo": "owkin/phikon",
        "embedding_dim": 768,
        "input_size": 224,
        "license": "Owkin Non-Commercial Research License (open download)",
        "gated": False,
        "role": "Supplementary open-access pathology FM executed locally (distinct from UNI/CONCH)",
        "setup_command": "python -m ml.experiments.extract_features --backbone phikon",
    },
    "resnet50_imagenet": {
        "id": "resnet50_imagenet",
        "name": "ResNet-50 (ImageNet)",
        "full_name": "ResNet-50 (ImageNet-1K Pretrained Baseline)",
        "category": "natural_image_baseline",
        "architecture": "ResNet-50 (torchvision IMAGENET1K_V2)",
        "hf_repo": "torchvision/resnet50",
        "embedding_dim": 2048,
        "input_size": 224,
        "license": "BSD-3-Clause",
        "gated": False,
        "role": "Required ImageNet comparison baseline (MD6 spec)",
        "setup_command": "python -m ml.experiments.extract_features --backbone resnet50_imagenet",
    },
    "densenet121_imagenet": {
        "id": "densenet121_imagenet",
        "name": "DenseNet-121 (ImageNet)",
        "full_name": "DenseNet-121 (ImageNet-1K Pretrained — WILDS Reference Architecture)",
        "category": "natural_image_baseline",
        "architecture": "DenseNet-121 (torchvision IMAGENET1K_V1)",
        "hf_repo": "torchvision/densenet121",
        "embedding_dim": 1024,
        "input_size": 224,
        "license": "BSD-3-Clause",
        "gated": False,
        "role": "WILDS benchmark architecture comparison baseline",
        "setup_command": "python -m ml.experiments.extract_features --backbone densenet121_imagenet",
    },
}
