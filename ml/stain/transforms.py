"""Authentic H&E computational pathology stain normalisation and augmentation.

Implements:
1. Macenko optical-density SVD stain deconvolution & normalisation (Macenko et al., ISBI 2009).
2. Reinhard LAB colour-space statistical normalisation (Reinhard et al., IEEE CG&A 2001).
3. H&E Stain Augmentation via optical-density concentration & colour-matrix jitter (Tellez et al., TMI 2019).

All operations run cleanly on NumPy/SciPy without requiring fragile native dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image


# Standard canonical H&E stain matrix in optical density space (Ruifrok & Johnston, 2001)
DEFAULT_HE_REF = np.array(
    [
        [0.5626, 0.2159],
        [0.7201, 0.8012],
        [0.4062, 0.5581],
    ],
    dtype=np.float32,
)
DEFAULT_MAX_C_REF = np.array([1.9705, 1.0308], dtype=np.float32)


def _rgb_to_od(img: np.ndarray, io: float = 240.0) -> np.ndarray:
    img_f = np.clip(img.astype(np.float32), 1.0, 255.0)
    return -np.log(img_f / io)


def _od_to_rgb(od: np.ndarray, io: float = 240.0) -> np.ndarray:
    rgb = io * np.exp(-np.clip(od, -0.2, 6.0))
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _rgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact sRGB -> CIE XYZ (D65) -> CIE L*a*b* conversion (vectorized NumPy)."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # sRGB to XYZ matrix (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = rgb_lin @ m.T
    # Normalize by D65 white point
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz = xyz / white

    eps = 0.008856
    kappa = 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 1e-8)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Exact CIE L*a*b* -> CIE XYZ (D65) -> sRGB conversion (vectorized NumPy)."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    eps = 0.008856
    kappa = 903.3
    xr = np.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa)

    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz = np.stack([xr, yr, zr], axis=-1) * white

    m_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    rgb_lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    mask = rgb_lin > 0.0031308
    rgb = np.where(mask, 1.055 * (np.maximum(rgb_lin, 1e-8) ** (1.0 / 2.4)) - 0.055, 12.92 * rgb_lin)
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def estimate_macenko_stain_matrix(
    img_rgb: np.ndarray,
    io: float = 240.0,
    alpha: float = 1.0,
    beta: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Estimate H&E stain vectors (3x2) and 99th-percentile concentrations via Macenko SVD.

    Returns (HE_matrix, maxC, converged). Falls back cleanly to canonical H&E vectors
    on near-white background patches with insufficient foreground tissue pixels.
    """
    od = _rgb_to_od(img_rgb, io=io).reshape(-1, 3)
    od_hat = od[np.all(od > beta, axis=1)]
    if od_hat.shape[0] < 32:
        return DEFAULT_HE_REF.copy(), DEFAULT_MAX_C_REF.copy(), False

    # Covariance SVD
    cov = np.cov(od_hat.T)
    if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
        return DEFAULT_HE_REF.copy(), DEFAULT_MAX_C_REF.copy(), False
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Top 2 principal eigenvectors
    basis = eigvecs[:, 1:3]
    that = od_hat @ basis
    phi = np.arctan2(that[:, 1], that[:, 0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100.0 - alpha)

    v_min = basis @ np.array([np.cos(min_phi), np.sin(min_phi)], dtype=np.float32)
    v_max = basis @ np.array([np.cos(max_phi), np.sin(max_phi)], dtype=np.float32)

    # Ensure Hematoxylin is first column (higher red-channel OD relative to Eosin)
    if v_min[0] > v_max[0]:
        he = np.stack([v_min, v_max], axis=1)
    else:
        he = np.stack([v_max, v_min], axis=1)

    # Make vectors positive unit-norm
    for c in range(2):
        if np.sum(he[:, c]) < 0:
            he[:, c] = -he[:, c]
        norm = np.linalg.norm(he[:, c]) + 1e-8
        he[:, c] = np.maximum(he[:, c], 0.0) / norm
        n2 = np.linalg.norm(he[:, c])
        if n2 < 1e-6:
            return DEFAULT_HE_REF.copy(), DEFAULT_MAX_C_REF.copy(), False
        he[:, c] /= n2

    try:
        conc, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        max_c = np.percentile(conc, 99, axis=1).astype(np.float32)
        if np.any(max_c < 0.05) or not np.all(np.isfinite(max_c)):
            return DEFAULT_HE_REF.copy(), DEFAULT_MAX_C_REF.copy(), False
    except np.linalg.LinAlgError:
        return DEFAULT_HE_REF.copy(), DEFAULT_MAX_C_REF.copy(), False

    return he.astype(np.float32), max_c, True


@dataclass
class MacenkoNormalizer:
    """Target-fitted Macenko H&E stain normalizer."""

    he_ref: np.ndarray = None  # type: ignore[assignment]
    max_c_ref: np.ndarray = None  # type: ignore[assignment]
    io: float = 240.0

    def __post_init__(self) -> None:
        if self.he_ref is None:
            self.he_ref = DEFAULT_HE_REF.copy()
        if self.max_c_ref is None:
            self.max_c_ref = DEFAULT_MAX_C_REF.copy()

    def fit(self, target_images: list[np.ndarray]) -> "MacenkoNormalizer":
        hes, max_cs = [], []
        for img in target_images:
            he, mc, ok = estimate_macenko_stain_matrix(img, io=self.io)
            if ok:
                hes.append(he)
                max_cs.append(mc)
        if hes:
            he_mean = np.mean(np.stack(hes, axis=0), axis=0)
            he_mean /= np.linalg.norm(he_mean, axis=0, keepdims=True) + 1e-8
            self.he_ref = he_mean.astype(np.float32)
            self.max_c_ref = np.median(np.stack(max_cs, axis=0), axis=0).astype(np.float32)
        return self

    def transform(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w, _ = img_rgb.shape
        od = _rgb_to_od(img_rgb, io=self.io).reshape(-1, 3)
        he_src, max_c_src, ok = estimate_macenko_stain_matrix(img_rgb, io=self.io)
        if not ok:
            return img_rgb.copy()
        conc, _, _, _ = np.linalg.lstsq(he_src, od.T, rcond=None)
        conc = conc * (self.max_c_ref / np.maximum(max_c_src, 0.1))[:, None]
        conc = np.clip(conc, 0.0, 6.0)
        od_norm = (self.he_ref @ conc).T.reshape(h, w, 3)
        return _od_to_rgb(od_norm, io=self.io)

    def to_dict(self) -> dict:
        return {
            "he_ref": self.he_ref.tolist(),
            "max_c_ref": self.max_c_ref.tolist(),
            "io": self.io,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MacenkoNormalizer":
        return cls(
            he_ref=np.array(d["he_ref"], dtype=np.float32),
            max_c_ref=np.array(d["max_c_ref"], dtype=np.float32),
            io=float(d.get("io", 240.0)),
        )


@dataclass
class ReinhardNormalizer:
    """Target-fitted Reinhard LAB statistical colour normalizer."""

    target_mean: np.ndarray = None  # type: ignore[assignment]
    target_std: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.target_mean is None:
            self.target_mean = np.array([68.0, 18.0, -10.0], dtype=np.float32)
        if self.target_std is None:
            self.target_std = np.array([18.0, 12.0, 9.0], dtype=np.float32)

    def fit(self, target_images: list[np.ndarray]) -> "ReinhardNormalizer":
        means, stds = [], []
        for img in target_images:
            lab = _rgb_to_lab(img)
            means.append(lab.mean(axis=(0, 1)))
            stds.append(lab.std(axis=(0, 1)))
        if means:
            self.target_mean = np.mean(np.stack(means, axis=0), axis=0).astype(np.float32)
            self.target_std = np.maximum(np.mean(np.stack(stds, axis=0), axis=0), 1.0).astype(np.float32)
        return self

    def transform(self, img_rgb: np.ndarray) -> np.ndarray:
        lab = _rgb_to_lab(img_rgb)
        src_mean = lab.mean(axis=(0, 1), keepdims=True)
        src_std = np.maximum(lab.std(axis=(0, 1), keepdims=True), 2.0)
        lab_norm = (lab - src_mean) / src_std * self.target_std.reshape(1, 1, 3) + self.target_mean.reshape(1, 1, 3)
        lab_norm[..., 0] = np.clip(lab_norm[..., 0], 0.0, 100.0)
        lab_norm[..., 1] = np.clip(lab_norm[..., 1], -128.0, 127.0)
        lab_norm[..., 2] = np.clip(lab_norm[..., 2], -128.0, 127.0)
        return _lab_to_rgb(lab_norm)

    def to_dict(self) -> dict:
        return {
            "target_mean": self.target_mean.tolist(),
            "target_std": self.target_std.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ReinhardNormalizer":
        return cls(
            target_mean=np.array(d["target_mean"], dtype=np.float32),
            target_std=np.array(d["target_std"], dtype=np.float32),
        )


def he_stain_augment(
    img_rgb: np.ndarray,
    rng: Optional[np.random.Generator] = None,
    sigma_scale: float = 0.28,
    sigma_bias: float = 0.12,
    matrix_jitter: float = 0.06,
    io: float = 240.0,
) -> np.ndarray:
    """Apply authentic H&E optical-density stain concentration & colour-matrix augmentation."""
    if rng is None:
        rng = np.random.default_rng()

    h, w, _ = img_rgb.shape
    od = _rgb_to_od(img_rgb, io=io).reshape(-1, 3)
    he_src, _, ok = estimate_macenko_stain_matrix(img_rgb, io=io)
    if not ok:
        he_src = DEFAULT_HE_REF.copy()

    conc, _, _, _ = np.linalg.lstsq(he_src, od.T, rcond=None)
    # Perturb Hematoxylin & Eosin concentrations independently
    alpha = rng.uniform(1.0 - sigma_scale, 1.0 + sigma_scale, size=(2, 1)).astype(np.float32)
    beta = rng.uniform(-sigma_bias, sigma_bias, size=(2, 1)).astype(np.float32)
    conc_aug = np.clip(conc * alpha + beta, 0.0, 6.0)

    # Subtle stain-vector chromatic perturbation (mimics scanner spectral response shift)
    jitter = rng.uniform(-matrix_jitter, matrix_jitter, size=he_src.shape).astype(np.float32)
    he_aug = np.maximum(he_src + jitter, 0.01)
    he_aug /= np.linalg.norm(he_aug, axis=0, keepdims=True) + 1e-8

    od_aug = (he_aug @ conc_aug).T.reshape(h, w, 3)
    rgb_aug = _od_to_rgb(od_aug, io=io)
    # Mild global brightness/gamma shift simulating lamp/exposure variation
    gamma = float(rng.uniform(0.88, 1.14))
    rgb_out = np.clip(255.0 * ((rgb_aug.astype(np.float32) / 255.0) ** gamma), 0.0, 255.0)
    return rgb_out.astype(np.uint8)


def apply_stain_mode(
    img: Image.Image,
    mode: str,
    macenko: Optional[MacenkoNormalizer] = None,
    reinhard: Optional[ReinhardNormalizer] = None,
    rng: Optional[np.random.Generator] = None,
) -> Image.Image:
    """Apply a named stain preprocessing strategy to a PIL RGB image."""
    mode = mode.lower()
    if mode == "raw":
        return img.convert("RGB")
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if mode in ("macenko", "macenko_norm"):
        norm = macenko or MacenkoNormalizer()
        return Image.fromarray(norm.transform(arr))
    if mode in ("reinhard", "reinhard_norm"):
        norm = reinhard or ReinhardNormalizer()
        return Image.fromarray(norm.transform(arr))
    if mode in ("augmented", "stain_aug"):
        return Image.fromarray(he_stain_augment(arr, rng=rng))
    raise ValueError(f"Unknown stain mode: {mode}")
