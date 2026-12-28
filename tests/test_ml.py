"""Unit and integrity tests for MD6 ML components (stain transforms, leakage checks, heads)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ml.data.dataset import verify_no_leakage
from ml.models.heads import (
    GatedAttentionMIL,
    ResidualAdapterClassifier,
    train_adapter_classifier,
    train_attention_mil,
    train_linear_probe,
)
from ml.stain.transforms import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    apply_stain_mode,
    he_stain_augment,
)


def _synthetic_he_patch(seed: int = 0) -> np.ndarray:
    """Create a purely unit-test image tensor (NOT used for any reported ML metrics)."""
    rng = np.random.default_rng(seed)
    base = np.full((96, 96, 3), [225, 190, 215], dtype=np.float32)
    yy, xx = np.mgrid[0:96, 0:96]
    nuclei = ((xx - 30) ** 2 + (yy - 30) ** 2 < 140) | ((xx - 66) ** 2 + (yy - 60) ** 2 < 160)
    base[nuclei] = [85, 55, 130]
    noise = rng.normal(0, 6.0, size=base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_macenko_and_reinhard_preserve_shape_and_dtype() -> None:
    ref = _synthetic_he_patch(1)
    src = np.clip(ref.astype(np.float32) * np.array([0.85, 0.92, 1.08]), 0, 255).astype(np.uint8)

    mac = MacenkoNormalizer().fit([ref])
    out_m = mac.transform(src)
    assert out_m.shape == src.shape and out_m.dtype == np.uint8

    rei = ReinhardNormalizer().fit([ref])
    out_r = rei.transform(src)
    assert out_r.shape == src.shape and out_r.dtype == np.uint8

    out_a = he_stain_augment(src, rng=np.random.default_rng(42))
    assert out_a.shape == src.shape and out_a.dtype == np.uint8

    pil = Image.fromarray(src)
    for mode in ["raw", "macenko_norm", "reinhard_norm", "stain_aug"]:
        res = apply_stain_mode(pil, mode, macenko=mac, reinhard=rei, rng=np.random.default_rng(0))
        assert res.size == (96, 96)


def test_leakage_assertion_catches_overlap() -> None:
    df = pd.DataFrame(
        {
            "center": [0, 0, 1, 1],
            "patient": [10, 10, 20, 21],
            "slide": [1, 1, 2, 3],
        }
    )
    res = verify_no_leakage(df, np.array([0, 1]), np.array([2, 3]))
    assert res["verified"] is True and res["overlap_count"] == 0

    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        verify_no_leakage(df, np.array([0, 2]), np.array([1, 3]))


def test_linear_probe_adapter_and_attention_mil_shapes() -> None:
    rng = np.random.default_rng(7)
    X0 = rng.normal(-1.0, 0.8, size=(30, 32)).astype(np.float32)
    X1 = rng.normal(+1.0, 0.8, size=(30, 32)).astype(np.float32)
    X = np.concatenate([X0, X1], axis=0)
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)

    lp = train_linear_probe(X, y, seed=42)
    p = lp.predict_proba(X)
    assert p.shape == (60,) and np.all((p >= 0.0) & (p <= 1.0))
    from ml.run_experiment import _compute_ece
    assert _compute_ece(y, p) < 0.15

    ad, info = train_adapter_classifier(X, y, seed=42, bottleneck_dim=16, epochs=5, batch_size=16)
    assert info["trainable_params"] > 0
    assert isinstance(ad, ResidualAdapterClassifier)

    bags = [
        (rng.normal(-0.8, 0.5, size=(8, 32)).astype(np.float32), 0, np.zeros(8, dtype=np.int64)),
        (rng.normal(+0.8, 0.5, size=(10, 32)).astype(np.float32), 1, np.ones(10, dtype=np.int64)),
    ]
    mil, mil_info = train_attention_mil(bags, seed=42, hidden_dim=24, attn_dim=12, epochs=4)
    assert isinstance(mil, GatedAttentionMIL)
    assert mil_info["trainable_params"] > 0
    with torch.no_grad():
        s_logit, aw, inst_l = mil(torch.from_numpy(bags[1][0]))
    assert s_logit.ndim == 0
    assert aw.shape == (10,) and abs(float(aw.sum()) - 1.0) < 1e-4
    assert inst_l.shape == (10,)
