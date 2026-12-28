"""Live inference service for the FastAPI Model Laboratory.

Loads real trained Linear Probe / Residual Adapter checkpoints and real PyTorch
feature extractors lazily (keeping RAM footprint lean on CPU-only machines).
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from ml.config import ARTIFACTS_DIR, CHECKPOINTS_DIR, MODEL_REGISTRY
from ml.models.extractors import BaseFeatureExtractor, check_model_availability, load_extractor
from ml.models.heads import ResidualAdapterClassifier, predict_adapter
from ml.stain.transforms import MacenkoNormalizer, ReinhardNormalizer, apply_stain_mode


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class LiveInferenceEngine:
    """Thread-safe lazy cache holding at most 1 active backbone + trained heads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_backbone_id: Optional[str] = None
        self._active_extractor: Optional[BaseFeatureExtractor] = None
        self._heads_cache: Dict[str, object] = {}
        self._macenko: Optional[MacenkoNormalizer] = None
        self._reinhard: Optional[ReinhardNormalizer] = None

    def _ensure_normalizers(self) -> tuple[MacenkoNormalizer, ReinhardNormalizer]:
        if self._macenko is None or self._reinhard is None:
            p = ARTIFACTS_DIR / "stain_normalizers.json"
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                self._macenko = MacenkoNormalizer.from_dict(raw["macenko"])
                self._reinhard = ReinhardNormalizer.from_dict(raw["reinhard"])
            else:
                self._macenko = MacenkoNormalizer()
                self._reinhard = ReinhardNormalizer()
        return self._macenko, self._reinhard

    def list_trained_checkpoints(self) -> List[dict]:
        out: List[dict] = []
        if not CHECKPOINTS_DIR.exists():
            return out
        for bb_dir in sorted(CHECKPOINTS_DIR.iterdir()):
            if not bb_dir.is_dir():
                continue
            bb = bb_dir.name
            for ckpt in sorted(bb_dir.iterdir()):
                if ckpt.suffix in (".pkl", ".pt"):
                    out.append(
                        {
                            "backbone": bb,
                            "strategy_id": ckpt.stem,
                            "head": "linear_probe" if ckpt.suffix == ".pkl" else "adapter",
                            "file": ckpt.name,
                        }
                    )
        return out

    def _get_extractor(self, backbone_id: str) -> BaseFeatureExtractor:
        avail = check_model_availability(backbone_id)
        if avail["status"] == "gated_requires_token":
            raise PermissionError(str(avail["status_detail"]))
        if self._active_backbone_id != backbone_id or self._active_extractor is None:
            # Keep RAM bounded: unload previous backbone before loading a new one
            self._active_extractor = None
            self._active_backbone_id = None
            self._active_extractor = load_extractor(backbone_id, device="cpu")
            self._active_backbone_id = backbone_id
        return self._active_extractor

    def _get_head(self, backbone_id: str, strategy_id: str):
        key = f"{backbone_id}/{strategy_id}"
        if key in self._heads_cache:
            return self._heads_cache[key]

        pkl_path = CHECKPOINTS_DIR / backbone_id / f"{strategy_id}.pkl"
        pt_path = CHECKPOINTS_DIR / backbone_id / f"{strategy_id}.pt"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                bundle = pickle.load(f)
            obj = ("linear_probe", bundle)
        elif pt_path.exists():
            state = torch.load(pt_path, map_location="cpu", weights_only=False)
            model = ResidualAdapterClassifier(
                in_dim=int(state["in_dim"]),
                bottleneck_dim=int(state.get("bottleneck_dim", 128)),
            )
            model.register_buffer("feat_mean", state["state_dict"]["feat_mean"])
            model.register_buffer("feat_std", state["state_dict"]["feat_std"])
            model.load_state_dict(state["state_dict"])
            model.eval()
            obj = ("adapter", model)
        else:
            raise FileNotFoundError(
                f"No trained checkpoint found for {backbone_id}/{strategy_id}. "
                "Run `python -m ml.experiments.run_experiments` first."
            )
        self._heads_cache[key] = obj
        return obj

    def predict_image(
        self,
        img: Image.Image,
        backbone_id: str = "phikon",
        strategy_id: str = "raw_linear",
        stain_mode: str = "raw",
    ) -> dict:
        with self._lock:
            t0 = time.time()
            mac, rei = self._ensure_normalizers()
            processed_img = apply_stain_mode(img, stain_mode, macenko=mac, reinhard=rei, rng=np.random.default_rng(42))
            extractor = self._get_extractor(backbone_id)
            feat = extractor.extract_batch([processed_img])
            head_type, head_obj = self._get_head(backbone_id, strategy_id)
            if head_type == "linear_probe":
                prob = float(head_obj.predict_proba(feat)[0])
            else:
                prob = float(predict_adapter(head_obj, feat)[0])
            elapsed_ms = round((time.time() - t0) * 1000.0, 1)
            return {
                "backbone": backbone_id,
                "backbone_name": MODEL_REGISTRY[backbone_id]["name"],
                "strategy_id": strategy_id,
                "head_type": head_type,
                "stain_mode": stain_mode,
                "tumor_probability": round(prob, 4),
                "normal_probability": round(1.0 - prob, 4),
                "prediction": "tumor" if prob >= 0.5 else "non-tumor",
                "confidence": round(max(prob, 1.0 - prob), 4),
                "embedding_dim": int(feat.shape[1]),
                "embedding_l2_norm": round(float(np.linalg.norm(feat[0])), 4),
                "latency_ms": elapsed_ms,
                "original_preview": _pil_to_data_url(img.resize((192, 192), Image.Resampling.NEAREST)),
                "processed_preview": _pil_to_data_url(processed_img.resize((192, 192), Image.Resampling.NEAREST)),
            }

    def predict_cached_feature(
        self,
        feat: np.ndarray,
        backbone_id: str,
        strategy_id: str,
    ) -> dict:
        with self._lock:
            head_type, head_obj = self._get_head(backbone_id, strategy_id)
            f2 = feat.reshape(1, -1).astype(np.float32)
            if head_type == "linear_probe":
                prob = float(head_obj.predict_proba(f2)[0])
            else:
                prob = float(predict_adapter(head_obj, f2)[0])
            return {
                "backbone": backbone_id,
                "backbone_name": MODEL_REGISTRY[backbone_id]["name"],
                "strategy_id": strategy_id,
                "head_type": head_type,
                "tumor_probability": round(prob, 4),
                "normal_probability": round(1.0 - prob, 4),
                "prediction": "tumor" if prob >= 0.5 else "non-tumor",
                "embedding_dim": int(f2.shape[1]),
                "embedding_l2_norm": round(float(np.linalg.norm(f2[0])), 4),
            }
