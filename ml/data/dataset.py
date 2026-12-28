"""Validated WILDS-Camelyon17 patch & slide-bag dataset loader with strict leakage assertions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from ml.config import (
    ALL_CENTERS,
    CENTER_METADATA,
    DATA_DIR,
    OFFICIAL_TEST_CENTERS,
    OFFICIAL_TRAIN_CENTERS,
    OFFICIAL_VAL_CENTERS,
    PATCHES_DIR,
    WILDS_ROOT,
)

MANIFEST_PATH = PATCHES_DIR.parent / "metadata.csv" if WILDS_ROOT else DATA_DIR / "manifest.csv"
STAGES_PATH = DATA_DIR / "stages.csv"


def load_manifest(path: Path = MANIFEST_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {path}. "
            "Run `python -m ml.data.download_cohort` to download the real WILDS-Camelyon17 cohort."
        )
    if path.name == "metadata.csv":
        df = pd.read_csv(path, index_col=0).rename(columns={"tumor": "label"})
        df.index.name = "image_id"
        df = df.reset_index()
        stem = "patient_" + df.patient.astype(str).str.zfill(3) + "_node_" + df.node.astype(str)
        df["filename"] = (stem + "/patch_" + stem + "_x_" + df.x_coord.astype(str)
                          + "_y_" + df.y_coord.astype(str) + ".png")
    else:
        df = pd.read_csv(path)
    required_cols = {"image_id", "filename", "label", "center", "patient", "node", "slide", "x_coord", "y_coord"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    if df[["patient","node","slide","center"]].drop_duplicates().duplicated(["patient","node"]).any():
        raise ValueError("Inconsistent slide identity")
    df["slide_uid"] = df["center"].astype(str) + "_" + df["patient"].astype(str) + "_" + df["node"].astype(str)
    if path.name == 'metadata.csv' and len(df) == 455954:
        counts = {k: len(v) for k,v in get_official_wilds_indices(df).items()}
        if counts != {'train':302436,'id_val':33560,'val':34904,'test':85054}:
            raise ValueError('Unexpected WILDS v1.0 counts')
    return df


def verify_no_leakage(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    group_cols: Tuple[str, ...] = ("center", "patient", "slide"),
) -> Dict[str, object]:
    """Assert zero patient/slide/centre overlap between train and evaluation partitions."""
    for col in group_cols:
        if set(df.iloc[train_idx][col]) & set(df.iloc[eval_idx][col]):
            raise AssertionError(f"DATA LEAKAGE DETECTED: shared {col}")
    train_groups = set(map(tuple, df.iloc[train_idx][list(group_cols)].to_numpy()))
    eval_groups = set(map(tuple, df.iloc[eval_idx][list(group_cols)].to_numpy()))
    overlap = train_groups.intersection(eval_groups)
    if overlap:
        raise AssertionError(
            f"DATA LEAKAGE DETECTED across {group_cols}: {len(overlap)} shared groups (e.g. {list(overlap)[:3]})"
        )
    return {
        "verified": True,
        "group_cols": list(group_cols),
        "n_train_groups": len(train_groups),
        "n_eval_groups": len(eval_groups),
        "overlap_count": 0,
    }


def get_official_wilds_indices(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Use WILDS split codes or the mirrored pilot's combined validation field."""
    if df[["center","patient","node","slide","filename","x_coord","y_coord"]].isna().any().any():
        raise ValueError("Incomplete patch metadata")
    if df.image_id.isna().any() or df.image_id.duplicated().any() or df.filename.duplicated().any():
        raise ValueError("Duplicate or missing patch identity")
    if df.duplicated(["patient", "node", "x_coord", "y_coord"]).any():
        raise ValueError("Duplicate patch coordinates")
    if not df.center.isin(ALL_CENTERS).all():
        raise ValueError("Unknown centre")
    if "split" in df:
        names = df.split.map({0: "train", 1: "id_val", 2: "test", 3: "val"})
        names.loc[df.center == 1] = "val"
        names.loc[df.center == 2] = "test"
    elif "hf_split" in df:
        names = df.hf_split.map({"train": "train", "validation": "id_val", "test": "test"})
        names.loc[(df.center == 1) & (df.hf_split == "validation")] = "val"
    else:
        raise ValueError("Missing WILDS split metadata")
    if (names.isna().any() or not (names.eq("val") == df.center.eq(1)).all()
            or not (names.eq("test") == df.center.eq(2)).all()):
        raise ValueError("Invalid WILDS split assignment")
    parts = {k: np.flatnonzero(names == k) for k in ("train", "id_val", "val", "test")}
    # ID validation intentionally shares source slides, never patch identities.
    source = np.r_[parts["train"], parts["id_val"]]
    verify_no_leakage(df, source, parts["val"])
    verify_no_leakage(df, source, parts["test"])
    verify_no_leakage(df, parts["val"], parts["test"])
    return parts


def get_loco_indices(df: pd.DataFrame, held_out_center: int) -> Tuple[np.ndarray, np.ndarray]:
    """Leave-One-Centre-Out split indices with leakage verification."""
    train_idx = np.where((df["center"] != held_out_center).to_numpy())[0]
    test_idx = np.where((df["center"] == held_out_center).to_numpy())[0]
    if not len(train_idx) or not len(test_idx):
        raise ValueError("Empty LOCO partition")
    if "image_id" in df:
        verify_no_leakage(df, train_idx, test_idx, ("image_id",))
    verify_no_leakage(df, train_idx, test_idx)
    return train_idx, test_idx


def build_slide_table(df: pd.DataFrame, stages_path: Path = STAGES_PATH, *, strict=True) -> pd.DataFrame:
    """Any annotated tumour cells count as positive, including ITC."""
    stages = pd.read_csv(stages_path).set_index("patient")
    if not stages.index.is_unique:
        raise ValueError("Duplicate stage records")
    df = df.reset_index(drop=True)
    rows = []
    for (center, slide, patient, node), grp in df.groupby(["center", "slide", "patient", "node"], sort=True):
        key = f"patient_{int(patient):03d}_node_{int(node)}.tif"
        stage = "unknown"
        if key in stages.index and stages.at[key, "center"] == center:
            stage = str(stages.at[key, "stage"]).lower()
        if stage not in ("negative", "itc", "micro", "macro"):
            if strict:
                raise ValueError(f"Unknown, missing or mismatched stage for {key}")
            stage = "unknown"
        n_total = len(grp)
        n_pos = int(grp["label"].sum())
        rows.append(
            {
                "slide_id": f"c{int(center)}_s{int(slide):02d}_p{int(patient):03d}_n{int(node)}",
                "center": int(center),
                "slide": int(slide),
                "patient": int(patient),
                "node": int(node),
                "wilds_split": CENTER_METADATA.get(int(center), {}).get("wilds_split", "unknown"),
                "n_patches": int(n_total),
                "n_tumor_patches": n_pos,
                "n_normal_patches": int(n_total - n_pos),
                "tumor_fraction": round(float(n_pos / max(n_total, 1)), 4),
                "stage": stage,
                "slide_label": None if stage=="unknown" else int(stage != "negative"),
                "indices": grp.index.to_numpy().tolist(),
            }
        )
    return pd.DataFrame(rows)


def compute_dataset_summary(df: pd.DataFrame, patches_dir: Path = PATCHES_DIR) -> Dict[str, object]:
    """Compute genuine dataset statistics strictly from the downloaded manifest."""
    slide_df = build_slide_table(df, strict=False)
    parts = get_official_wilds_indices(df)
    train = slide_df[slide_df.slide.isin(df.iloc[parts["train"]].slide)]
    per_centre = []
    for c in ALL_CENTERS:
        cdf = df[df["center"] == c]
        csdf = slide_df[slide_df["center"] == c]
        meta = CENTER_METADATA.get(c, {})
        per_centre.append(
            {
                "center": int(c),
                "name": meta.get("name", f"Centre {c}"),
                "institution": meta.get("institution", "Unknown"),
                "scanner": meta.get("scanner", "Unknown"),
                "wilds_split": meta.get("wilds_split", "unknown"),
                "n_patches": int(len(cdf)),
                "n_tumor": int(cdf["label"].sum()),
                "n_normal": int((cdf["label"] == 0).sum()),
                "tumor_ratio": round(float(cdf["label"].mean()), 4) if len(cdf) else 0.0,
                "n_slides": int(len(csdf)),
                "n_patients": int(cdf["patient"].nunique()) if len(cdf) else 0,
                "n_positive_slides": int(csdf["slide_label"].sum()) if len(csdf) else 0,
                "n_negative_slides": int((csdf["slide_label"] == 0).sum()) if len(csdf) else 0,
            }
        )

    # Check how many patch files actually exist on disk
    existing_count = sum(1 for fn in df["filename"] if (patches_dir / str(fn)).exists())

    # Official stages.csv summary (full CAMELYON17 100-patient / 500-slide challenge metadata)
    stages_summary: Optional[Dict[str, object]] = None
    if STAGES_PATH.exists():
        sdf = pd.read_csv(STAGES_PATH)
        patient_rows = sdf[sdf["patient"].str.endswith(".zip")]
        slide_rows = sdf[sdf["patient"].str.endswith(".tif")]
        stages_summary = {
            "total_patients": int(len(patient_rows)),
            "total_slides": int(len(slide_rows)),
            "patient_stages": {str(k): int(v) for k, v in patient_rows["stage"].value_counts().items()},
            "slide_labels": {str(k): int(v) for k, v in slide_rows["stage"].value_counts().items()},
            "slides_per_centre": {str(int(k)): int(v) for k, v in slide_rows["center"].value_counts().sort_index().items()},
        }

    # Check maximum K supported per class across training centres
    max_pos_slides = int(slide_df["slide_label"].sum())
    max_neg_slides = int((slide_df["slide_label"] == 0).sum())

    return {
        "cohort_name": "WILDS-Camelyon17 metadata" if "split" in df else "HF pilot · balanced patches",
        "is_full_corpus": "split" in df and len(df) == existing_count == 455954,
        "total_patches": int(len(df)),
        "verified_on_disk": int(existing_count),
        "total_tumor_patches": int(df["label"].sum()),
        "total_normal_patches": int((df["label"] == 0).sum()),
        "overall_tumor_ratio": round(float(df["label"].mean()), 4),
        "total_slides": int(len(slide_df)),
        "total_positive_slides": max_pos_slides,
        "total_negative_slides": max_neg_slides,
        "unknown_slides": int(slide_df.slide_label.isna().sum()),
        "total_patients": int(df.groupby(["center", "patient"]).ngroups),
        "total_centres": int(df["center"].nunique()),
        "per_centre": per_centre,
        "max_few_shot_k_available": int(min(train.slide_label.sum(), (train.slide_label == 0).sum())),
        "official_stages_metadata": stages_summary,
        "leakage_checks": {
            "official_split": {
                "train_centers": OFFICIAL_TRAIN_CENTERS,
                "val_centers": OFFICIAL_VAL_CENTERS,
                "test_centers": OFFICIAL_TEST_CENTERS,
                "counts": {name: len(idx) for name, idx in parts.items()},
                "source": "metadata.csv" if "split" in df else "HF pilot",
                "status": "patch_disjoint_ood_patient_disjoint",
            }
        },
    }


def load_patch_image(filename: str, patches_dir: Path = PATCHES_DIR) -> Image.Image:
    return Image.open(patches_dir / filename).convert("RGB")
