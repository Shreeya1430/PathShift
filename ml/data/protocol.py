"""Fold-specific stain references and checked feature caches."""
import hashlib
from pathlib import Path
from importlib.metadata import version
import json
import numpy as np

from ml.config import ARTIFACTS_DIR, FEATURES_DIR
from ml.data.dataset import get_loco_indices, get_official_wilds_indices

NORMALIZED = ("macenko_norm", "reinhard_norm")


def reference_rows(df, held_out=None):
    train = (get_official_wilds_indices(df)["train"] if held_out is None
             else get_loco_indices(df, held_out)[0])
    if not len(train):
        raise ValueError("No training patches for stain fitting")
    return df.iloc[np.random.default_rng(42).choice(train, min(48, len(train)), replace=False)]


def fold_key(df, held_out=None):
    refs = reference_rows(df, held_out)
    digest = hashlib.sha256(refs[["image_id", "filename"]].to_csv(index=False).encode()).hexdigest()
    return ("official" if held_out is None else f"loco_{held_out}") + "_" + digest[:16]


def cache_identity(df, backbone, mode, held_out=None):
    """Pin new matrices to data, encoder recipe, dependencies, references and transform."""
    root = Path(__file__).parents[1]
    revisions = {"phikon":"057cc0295895c2df3dd7681a89680da6015cbefe",
                 "resnet50_imagenet":"IMAGENET1K_V2","densenet121_imagenet":"IMAGENET1K_V1"}
    identity = dict(encoder=backbone, revision=revisions.get(backbone, "gated-local"),
                    dataset=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(),
                    fold=fold_key(df, held_out) if mode in NORMALIZED else "independent",
                    config="RGB-aug42-v3", mode=mode,
                    versions={p:version(p) for p in ("torch","torchvision","transformers","numpy","pillow")},
                    code=[hashlib.sha256((root/p).read_bytes()).hexdigest()
                          for p in ("stain/transforms.py","models/extractors.py","experiments/extract_features.py")])
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def feature_dir(df, backbone, mode, held_out=None):
    if mode in NORMALIZED:
        return ARTIFACTS_DIR / "features" / cache_identity(df, backbone, mode, held_out) / backbone
    if mode not in ("raw", "stain_aug"):
        raise ValueError(f"Unknown stain mode {mode}")
    return ARTIFACTS_DIR / "features" / cache_identity(df, backbone, mode) / backbone


def pilot_dir(df, backbone, mode, held_out=None):
    """Only permit the immutable v2 pilot matrices for existing pilot runs."""
    from ml.data.dataset import MANIFEST_PATH
    lock = json.loads((Path(__file__).parents[2]/"configs/pilot_embeddings.json").read_text())
    key = f"{backbone}/{mode}.npz"
    if key in lock and len(df)==1200 and hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()==lock["manifest"]:
        return FEATURES_DIR / backbone
    return feature_dir(df, backbone, mode, held_out)


def read_features(path, df):
    if path.parent.parent == FEATURES_DIR:
        lock = json.loads((Path(__file__).parents[2]/"configs/pilot_embeddings.json").read_text())
        if pilot_dir(df, path.parent.name, path.stem)!=path.parent or hashlib.sha256(path.read_bytes()).hexdigest()!=lock.get(f"{path.parent.name}/{path.name}"):
            raise ValueError("Unrecognised legacy embedding matrix")

    with np.load(path) as cache:
        for col in ("image_id", "label", "center", "slide", "patient", "node"):
            if not np.array_equal(cache[col], df[col].to_numpy()):
                raise ValueError(f"Cache mismatch in {col} for {path}. Re-extract with --force.")
        if path.is_relative_to(ARTIFACTS_DIR / "features") and "identity" not in cache:
            raise ValueError("Missing feature provenance")
        if "identity" in cache and str(cache["identity"]) != path.parent.parent.name:
            raise ValueError("Embedding cache identity mismatch")
        features = cache["features"]
        if len(features) != len(df):
            raise ValueError("Feature row count mismatch")
        return features.astype(np.float32, copy=False)
