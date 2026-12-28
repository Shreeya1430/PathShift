"""Unified pathology & ImageNet feature extractor registry.

IMPORTANT (Research Integrity):
- `uni` (`MahmoodLab/UNI`) and `conch` (`MahmoodLab/CONCH`) are gated HuggingFace models
  requiring institutional-email approval + HF_TOKEN. They NEVER silently fall back to
  a different architecture.
- `phikon` (`owkin/phikon`) is an open-access pathology foundation model (ViT-B/16, iBOT),
  explicitly labeled as Phikon.
- `resnet50_imagenet` and `densenet121_imagenet` are torchvision ImageNet-1K baselines.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from ml.config import MODEL_REGISTRY


def get_hf_token() -> Optional[str]:
    from huggingface_hub import get_token
    return get_token() or os.environ.get("HUGGINGFACE_HUB_TOKEN") or None


def check_model_availability(backbone_id: str) -> Dict[str, object]:
    """Return honest availability status for a backbone without mutating global state."""
    if backbone_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown backbone: {backbone_id}")
    meta = dict(MODEL_REGISTRY[backbone_id])
    if meta.get("gated"):
        has_token = get_hf_token() is not None
        meta["token_present"] = has_token
        meta["status"] = "ready_if_approved" if has_token else "gated_requires_token"
        meta["status_detail"] = (
            "HF_TOKEN detected; attempt authenticated download."
            if has_token
            else f"Gated model ({meta['hf_repo']}). Requires institutional-email approval on HuggingFace and HF_TOKEN env var."
        )
    else:
        meta["token_present"] = True
        meta["status"] = "open_access"
        meta["status_detail"] = f"Openly downloadable ({meta['hf_repo']})."
    return meta


class BaseFeatureExtractor(ABC):
    backbone_id: str
    embedding_dim: int

    @abstractmethod
    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Return float32 array of shape [N, D]."""


class TorchvisionExtractor(BaseFeatureExtractor):
    """ImageNet-pretrained CNN feature extractor (ResNet-50 or DenseNet-121)."""

    def __init__(self, backbone_id: str, device: str = "cpu") -> None:
        self.backbone_id = backbone_id
        self.device = torch.device(device)
        if backbone_id == "resnet50_imagenet":
            w = models.ResNet50_Weights.IMAGENET1K_V2
            net = models.resnet50(weights=w)
            net.fc = nn.Identity()
            self.embedding_dim = 2048
            self.transform = w.transforms()
        elif backbone_id == "densenet121_imagenet":
            w = models.DenseNet121_Weights.IMAGENET1K_V1
            net = models.densenet121(weights=w)
            net.classifier = nn.Identity()
            self.embedding_dim = 1024
            self.transform = w.transforms()
        else:
            raise ValueError(f"Unsupported torchvision backbone: {backbone_id}")
        self.model = net.to(self.device).eval()

    @torch.no_grad()
    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)
        feats = self.model(tensors)
        return feats.cpu().numpy().astype(np.float32)


class PhikonExtractor(BaseFeatureExtractor):
    """Owkin Phikon (open-access ViT-B/16 pathology foundation model, 768-d CLS token)."""

    def __init__(self, device: str = "cpu") -> None:
        from transformers import AutoImageProcessor, ViTModel

        self.backbone_id = "phikon"
        self.embedding_dim = 768
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained("owkin/phikon", revision="057cc0295895c2df3dd7681a89680da6015cbefe")
        self.model = ViTModel.from_pretrained("owkin/phikon", revision="057cc0295895c2df3dd7681a89680da6015cbefe", add_pooling_layer=False).to(self.device).eval()

    @torch.no_grad()
    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        rgb_imgs = [img.convert("RGB") for img in images]
        inputs = self.processor(rgb_imgs, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # Official Phikon feature extraction uses the CLS token (index 0)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        return cls_emb.cpu().numpy().astype(np.float32)


class UNIExtractor(BaseFeatureExtractor):
    """Official MahmoodLab/UNI loader (requires approved institutional HF_TOKEN)."""

    def __init__(self, device: str = "cpu") -> None:
        token = get_hf_token()
        if not token:
            raise PermissionError(
                "MahmoodLab/UNI is a gated HuggingFace model. "
                "Request access with an institutional email at https://huggingface.co/MahmoodLab/UNI "
                "and set HF_TOKEN in your environment before running UNI extraction."
            )
        import timm
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        self.backbone_id = "uni"
        self.embedding_dim = 1024
        self.device = torch.device(device)
        self.model = timm.create_model(
            "hf-hub:MahmoodLab/UNI",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        ).to(self.device).eval()
        self.transform = create_transform(**resolve_data_config(self.model.pretrained_cfg, model=self.model))

    @torch.no_grad()
    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)
        feats = self.model(tensors)
        return feats.cpu().numpy().astype(np.float32)


class CONCHExtractor(BaseFeatureExtractor):
    """Official MahmoodLab/CONCH vision-encoder loader (requires approved institutional HF_TOKEN)."""

    def __init__(self, device: str = "cpu") -> None:
        token = get_hf_token()
        if not token:
            raise PermissionError(
                "MahmoodLab/CONCH is a gated HuggingFace model. "
                "Request access with an institutional email at https://huggingface.co/MahmoodLab/CONCH "
                "and set HF_TOKEN in your environment before running CONCH extraction."
            )
        try:
            from conch.open_clip_custom import create_model_from_pretrained  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "CONCH library not installed. Install with: "
                "pip install git+https://github.com/MahmoodLab/CONCH.git"
            ) from exc

        self.backbone_id = "conch"
        self.embedding_dim = 512
        self.device = torch.device(device)
        self.model, self.transform = create_model_from_pretrained(
            "conch_ViT-B-16", "hf_hub:MahmoodLab/CONCH", hf_auth_token=token
        )
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def extract_batch(self, images: List[Image.Image]) -> np.ndarray:
        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(self.device)
        feats = self.model.encode_image(tensors, proj_contrast=False, normalize=False)
        return feats.cpu().numpy().astype(np.float32)


def load_extractor(backbone_id: str, device: str = "cpu") -> BaseFeatureExtractor:
    if backbone_id in ("resnet50_imagenet", "densenet121_imagenet"):
        return TorchvisionExtractor(backbone_id, device=device)
    if backbone_id == "phikon":
        return PhikonExtractor(device=device)
    if backbone_id == "uni":
        return UNIExtractor(device=device)
    if backbone_id == "conch":
        return CONCHExtractor(device=device)
    raise ValueError(f"Unknown backbone_id: {backbone_id}")
