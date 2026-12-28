"""Real multi-centre stain and scanner colour-shift quantification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

from ml.config import CENTER_METADATA
from ml.stain.transforms import _rgb_to_lab, _rgb_to_od


def compute_multicentre_stain_stats(
    manifest_df: pd.DataFrame,
    patches_dir: Path,
    max_per_centre: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute genuine RGB, optical density, and CIE L*a*b* distribution shift across centres."""
    rng = np.random.default_rng(seed)
    centres_out: List[Dict[str, object]] = []
    rgb_means: Dict[int, np.ndarray] = {}
    lab_means: Dict[int, np.ndarray] = {}
    lab_stds: Dict[int, np.ndarray] = {}

    for c in sorted(manifest_df["center"].unique()):
        sub = manifest_df[manifest_df["center"] == c]
        if len(sub) > max_per_centre:
            idx = rng.choice(len(sub), size=max_per_centre, replace=False)
            sub = sub.iloc[idx]

        r_vals, g_vals, b_vals = [], [], []
        l_vals, a_vals, bb_vals = [], [], []
        od_vals = []
        rgb_hists = np.zeros((3, 16), dtype=np.float64)

        for _, row in sub.iterrows():
            p = patches_dir / str(row["filename"])
            if not p.exists():
                continue
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            flat = arr.reshape(-1, 3).astype(np.float32)
            r_vals.append(flat[:, 0].mean())
            g_vals.append(flat[:, 1].mean())
            b_vals.append(flat[:, 2].mean())

            lab = _rgb_to_lab(arr).reshape(-1, 3)
            l_vals.append(lab[:, 0].mean())
            a_vals.append(lab[:, 1].mean())
            bb_vals.append(lab[:, 2].mean())

            od = _rgb_to_od(arr).reshape(-1, 3)
            od_vals.append(od.mean(axis=0))

            for ch in range(3):
                hist, _ = np.histogram(flat[:, ch], bins=16, range=(0, 256))
                rgb_hists[ch] += hist

        if not r_vals:
            continue

        rgb_mean = np.array([np.mean(r_vals), np.mean(g_vals), np.mean(b_vals)], dtype=np.float64)
        rgb_std = np.array([np.std(r_vals), np.std(g_vals), np.std(b_vals)], dtype=np.float64)
        lab_mean = np.array([np.mean(l_vals), np.mean(a_vals), np.mean(bb_vals)], dtype=np.float64)
        lab_std = np.array([np.std(l_vals), np.std(a_vals), np.std(bb_vals)], dtype=np.float64)
        od_mean = np.mean(np.stack(od_vals, axis=0), axis=0)

        rgb_means[int(c)] = rgb_mean
        lab_means[int(c)] = lab_mean
        lab_stds[int(c)] = lab_std

        # Normalize histograms to density
        rgb_hists = rgb_hists / np.maximum(rgb_hists.sum(axis=1, keepdims=True), 1.0)
        meta = CENTER_METADATA.get(int(c), {})
        centres_out.append(
            {
                "center": int(c),
                "name": meta.get("name", f"Centre {c}"),
                "scanner": meta.get("scanner", "Unknown"),
                "wilds_split": meta.get("wilds_split", "unknown"),
                "n_sampled": len(r_vals),
                "rgb_mean": [round(float(x), 2) for x in rgb_mean],
                "rgb_std": [round(float(x), 2) for x in rgb_std],
                "lab_mean": [round(float(x), 2) for x in lab_mean],
                "lab_std": [round(float(x), 2) for x in lab_std],
                "od_mean": [round(float(x), 4) for x in od_mean],
                "hex_swatch": "#{:02x}{:02x}{:02x}".format(
                    int(np.clip(rgb_mean[0], 0, 255)),
                    int(np.clip(rgb_mean[1], 0, 255)),
                    int(np.clip(rgb_mean[2], 0, 255)),
                ),
                "histograms": {
                    "r": [round(float(x), 4) for x in rgb_hists[0]],
                    "g": [round(float(x), 4) for x in rgb_hists[1]],
                    "b": [round(float(x), 4) for x in rgb_hists[2]],
                },
            }
        )

    # Pairwise Delta-E (CIE76 Euclidean distance in L*a*b*) matrix across centres
    center_ids = sorted(lab_means.keys())
    delta_e_matrix: Dict[str, Dict[str, float]] = {}
    for c1 in center_ids:
        delta_e_matrix[str(c1)] = {}
        for c2 in center_ids:
            de = float(np.linalg.norm(lab_means[c1] - lab_means[c2]))
            delta_e_matrix[str(c1)][str(c2)] = round(de, 2)

    # Distance from Centre 0 (reference source centre)
    for row in centres_out:
        c = int(row["center"])
        row["delta_e_from_c0"] = delta_e_matrix.get(str(c), {}).get("0", 0.0)

    return {
        "method": "Direct pixel statistics across downloaded WILDS-Camelyon17 patches (CIE76 Delta-E in L*a*b*)",
        "reference_center": 0,
        "max_per_centre": max_per_centre,
        "centres": centres_out,
        "delta_e_matrix": delta_e_matrix,
    }
