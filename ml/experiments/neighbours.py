"""Export full-feature cosine neighbours for exploration only."""
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ml.config import FEATURES_DIR
from ml.data.dataset import load_manifest
from ml.data.protocol import read_features

def main():
    root=Path("frontend/public/study")
    study=json.loads((root/"evidence.json").read_text())
    df=load_manifest()
    ids=df.image_id.tolist()
    assert ids==[p["image_id"] for p in study["patches"]]
    out={"ids":ids}
    for m in study["hashes"]:
        x=read_features(FEATURES_DIR/m/"raw.npz",df).astype(np.float64)
        n=np.linalg.norm(x,axis=1)
        assert np.isfinite(x).all() and n.min()>0
        x/=n[:,None]
        distances=np.clip(1-x@x.T,0,2)
        np.fill_diagonal(distances,np.inf)
        order=np.argsort(distances,axis=1,kind="stable")[:,:5]
        out[m]=[[[int(j),round(distances[i,j],6)] for j in row] for i,row in enumerate(order)]
    for r in study["runs"]:
        bad=set(r["errors"])
        cells=[0]*4
        for p in study["patches"]:
            if p["center"]==r["center"]:
                y=p["label"]
                cells[2*y+(y^int(p["image_id"] in bad))]+=1
        assert cells==r["matrix"]
    print(len(study["runs"]), "verified matrices")
    (root/"neighbours.json").write_text(json.dumps(out,allow_nan=False))

if __name__=="__main__":
    with threadpool_limits(1):
        main()
