"""Evaluate the two newly fitted stain recipes without modifying the v2 release."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from ml.config import RANDOM_SEEDS
from ml.data.dataset import load_manifest, get_official_wilds_indices
from ml.data.protocol import feature_dir, read_features, fold_key, NORMALIZED
from ml.models.heads import train_linear_probe
from ml.experiments.evidence import metrics


def main():
    df = load_manifest()
    if "hf_split" not in df:
        raise ValueError("This supplemental analysis is restricted to the pilot.")
    split = get_official_wilds_indices(df)
    tr, te = split["train"],split["test"]
    bb = "densenet121_imagenet"
    rows = []
    for mode in NORMALIZED:
        path = feature_dir(df,bb,mode)/f"{mode}.npz"
        x = read_features(path,df)
        for seed in RANDOM_SEEDS:
            head = train_linear_probe(x[tr],df.label.values[tr],seed=seed)
            p = head.predict_proba(x[te])
            rows.append(dict(id=f"{path.parent.parent.name}-{seed}", model=bb, model_version="IMAGENET1K_V1",
                             dataset="WILDS v1.0 mirror pilot",unit="patch",seed=seed,protocol="Mirror",
                             center=2,train=len(tr),n=len(te),budget="all",strategy="linear C=0.5",
                             preprocessing=mode,reference=fold_key(df),status="completed",
                             features=hashlib.sha256(path.read_bytes()).hexdigest(),
                             versions=[sklearn.__version__,np.__version__,pd.__version__],
                             test=df.image_id.values[te].tolist(),probability=p.tolist(),
                             **metrics(df.label.values[te],p)))
    out = Path("frontend/public/study/stain.json")
    out.write_text(json.dumps(rows,allow_nan=False))
    for row in json.loads(out.read_text()):
        result = metrics(df.set_index("image_id").loc[row["test"]].label,row["probability"])
        assert all(result[k]==row[k] for k in result)
        print(row["preprocessing"],row["seed"],row["accuracy"],row["auroc"])


if __name__=="__main__":
    with threadpool_limits(1):
        main()
