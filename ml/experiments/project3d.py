"""3D projections for exploration. Fit on training data only, then transform all rows."""
import json
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from ml.data.dataset import load_manifest,get_official_wilds_indices
from ml.data.protocol import read_features
from ml.config import FEATURES_DIR, RESULTS_DIR
import pandas as pd

def main():
    directory = Path("frontend/public/study")
    study = json.loads((directory/"evidence.json").read_text())
    df = load_manifest()
    if [p["image_id"] for p in study["patches"]]!=df.image_id.tolist():
        raise ValueError("Different cohort")
    train = get_official_wilds_indices(df)["train"]
    scores = pd.read_csv(RESULTS_DIR/"patch_predictions.csv")
    out = {}
    for model in study["hashes"]:
        X = read_features(FEATURES_DIR/model/"raw.npz",df)
        pca = PCA(n_components=3,svd_solver="full")
        pca.fit(X[train])
        y = scores[(scores.protocol=="loco") & (scores.backbone==model) &
                   (scores.strategy=="raw_linear")].groupby("image_id").probability.mean().loc[df.image_id]
        coords = pca.transform(X)
        assert np.isfinite(coords).all() and y.notna().all()
        out[model] = dict(ids=df.image_id.tolist(), points=coords.round(5).tolist(),
                          variance=pca.explained_variance_ratio_.tolist(), predictions=y.round(6).tolist())
        print(model,coords.shape,pca.explained_variance_ratio_.sum())
    (directory/"projection.json").write_text(json.dumps(out,allow_nan=False))

if __name__=="__main__":
    with threadpool_limits(1):
        main()
