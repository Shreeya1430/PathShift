"""Recompute the saved pilot metrics, run nested patch budgets and export a static study."""
import json
import hashlib
import platform
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from ml.config import RESULTS_DIR, FEATURES_DIR, PATCHES_DIR, RANDOM_SEEDS, FEW_SHOT_K_VALUES
from ml.data.dataset import load_manifest, build_slide_table, get_official_wilds_indices, get_loco_indices
from ml.data.protocol import read_features
from ml.models.heads import train_linear_probe

OUT = Path("frontend/public/study")
AUDIT = Path("artifacts/audit")
MODELS = ["phikon", "resnet50_imagenet", "densenet121_imagenet"]


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if not len(y) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid prediction vector")
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= .5, labels=[0, 1]).ravel())
    both = len(np.unique(y)) == 2
    return dict(accuracy=(tp + tn)/len(y), balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if both else None,
                auroc=float(roc_auc_score(y, p)) if both else None,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None, matrix=[tn, fp, fn, tp])


def support(df, train, k, seed):
    rng = np.random.default_rng(seed)
    pools = [train[df.label.to_numpy()[train] == c] for c in (0, 1)]
    if min(map(len, pools)) < k:
        raise ValueError("Not enough distinct patches per class")
    return np.concatenate([rng.permutation(pool)[:k] for pool in pools])


def audit(df):
    slides = build_slide_table(df, strict=False)
    slides["historical_bag"] = (slides.n_tumor_patches > 0).astype(int)
    slides["eligible"] = slides.slide_label.notna()
    slides["discrepancy"] = slides.eligible & (slides.historical_bag != slides.slide_label)
    slides.drop(columns="indices").to_csv(AUDIT/"slide_labels.csv", index=False)
    print("Missed micro/macro", len(slides[slides.discrepancy & slides.stage.isin(["micro","macro"])]))
    print("Distinct positive/negative", slides.slide_label.value_counts().to_dict())
    inventory = Path("data/camelyon17/cohort.csv")
    if inventory.exists():
        stage = pd.read_csv("data/stages.csv")
        ws = pd.read_csv(inventory).merge(stage, on=["patient","center"], how="left", suffixes=("_planned",""))
        ws["discrepancy"] = ws.stage_planned != ws.stage
        ws["slide_label"] = ws.stage.map({"negative":0,"macro":1,"micro":1,"itc":1})
        ws["complete"] = [(inventory.parent/"images"/name).exists() for name in ws.patient]
        ws.to_csv(AUDIT/"whole_slide_labels.csv",index=False)


def verify(df, pred, protocol, parts):
    key = ["protocol", "backbone", "strategy", "seed", "image_id"]
    if pred.duplicated(key).any():
        raise ValueError("Duplicate prediction")
    source = df.set_index("image_id").loc[pred.image_id]
    if not np.array_equal(source[["label","center"]].values, pred[["label","center"]].values):
        raise ValueError("Label/centre mismatch")
    pred["patient"] = source.patient.to_numpy()
    runs = []
    summary = json.loads((RESULTS_DIR/"ablations.json").read_text())
    loco = json.loads((RESULTS_DIR/"loco_results.json").read_text())
    tables = {"official_test":summary, "loco":loco}
    meta = summary["metadata"]
    if meta["protocol_version"] != 2 or meta["cohort_patches"] != len(df):
        raise ValueError("Wrong result provenance")
    folds = {c:get_loco_indices(df,c) for c in range(5)}
    for (mode, bb, strategy, seed, c), rows in pred.groupby(key[:-1]+["center"]):
        train, test = folds[c] if mode=="loco" else (parts["train"],parts["test"])
        if set(rows.image_id) != set(df.iloc[test].image_id):
            raise ValueError("Incomplete evaluation set")
        ref = next(x for x in tables[mode]["results"] if x["backbone"]==bb and x["strategy_id"]==strategy)
        m = metrics(rows.label, rows.probability)
        ix = meta["seeds"].index(seed)
        for name in ("accuracy","auroc","f1"):
            expected = (ref["per_centre"][str(c)][name]["values"][ix] if mode=="loco"
                        else ref["seeds"][ix]["test"][name])
            if abs(m[name]-expected) > .000051:
                raise ValueError((mode,bb,strategy,seed,c,name,expected,m[name]))
        # Resample patients, retaining all their patches together.
        correct = (rows.probability >= .5) == rows.label
        grouped = correct.groupby(rows.patient).agg(["sum","size"]).to_numpy()
        draws = np.random.default_rng(42).integers(len(grouped),size=(1000,len(grouped)))
        totals = grouped[draws].sum(axis=1)
        fpr,tpr,_ = roc_curve(rows.label,rows.probability)
        runs.append(dict(id=f"{meta['timestamp_utc']}-{mode}-{bb}-{strategy}-{seed}-{c}",
            dataset=protocol, model=bb, model_version="legacy cache revision unknown", strategy=strategy,
            protocol="LOCO" if mode=="loco" else "Mirror", center=int(c), seed=int(seed),
            train=len(train), n=len(rows), unit="patch", budget="all", status="recomputed",
            preprocessing="paired training augmentation" if strategy.startswith("stain") else "raw",
            patients=len(grouped), ci=np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist(),
            roc=np.round(np.c_[fpr,tpr],5).tolist(), errors=rows.loc[~correct,"image_id"].tolist(), **m))
    expected = sum(len(tables[k]["results"])*(5 if k=="loco" else 1) for k in tables)*len(meta["seeds"])
    if len(runs)!=expected:
        raise ValueError("Missing complete seed or fold")
    return runs, meta


def main():
    df = load_manifest()
    if "hf_split" not in df or len(df)!=1200:
        raise ValueError("Use the 1,200-patch pilot for this export")
    OUT.mkdir(exist_ok=True, parents=True)
    AUDIT.mkdir(exist_ok=True, parents=True)
    audit(df)
    parts = get_official_wilds_indices(df)
    for name, idx in parts.items():
        df.loc[idx,"partition"] = name
    protocol = "HF pilot / "+hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:12]
    pred = pd.read_csv(RESULTS_DIR/"patch_predictions.csv")
    runs, meta = verify(df,pred,protocol,parts)
    print("Verified",len(pred),"predictions across",len(runs),"fold/seed runs")
    versions = dict(python=platform.python_version(), sklearn=sklearn.__version__,
                    pandas=pd.__version__,numpy=np.__version__)
    few, points, hashes = [], [], {}
    for bb in MODELS:
        path = FEATURES_DIR/bb/"raw.npz"
        hashes[bb] = hashlib.sha256(path.read_bytes()).hexdigest()
        X = read_features(path,df)
        test = parts["test"]
        if bb=="phikon":
            projection = PCA(2, random_state=42).fit(X[parts["train"]])
            points = np.round(projection.transform(X),4).tolist()
        for seed in RANDOM_SEEDS:
            for k in FEW_SHOT_K_VALUES:
                ids = support(df,parts["train"],k,seed)
                model = train_linear_probe(X[ids],df.label.values[ids],seed=seed)
                p = model.predict_proba(X[test])
                few.append(dict(id=f"{protocol}-{bb}-k{k}-{seed}",model=bb,seed=seed,k=k,
                    unit="patch",train=2*k,n=len(test),protocol="Mirror",center=2,dataset=protocol,
                    strategy="raw_linear",preprocessing="raw",model_version=hashes[bb],status="completed",
                    support=df.iloc[ids].image_id.tolist(), probabilities=p.tolist(), **metrics(df.label.values[test],p)))
    out = dict(versions=versions, command=meta["command"], date=meta["timestamp_utc"], hashes=hashes,
               protocol=protocol, runs=runs, few=few, pca=points, test=df.iloc[test].image_id.tolist(),
               patches=df.drop(columns=["filename","slide_uid"]).to_dict("records"),
               centres=json.loads((RESULTS_DIR/"stain_stats.json").read_text())["centres"])
    (OUT/"evidence.json").write_text(json.dumps(out,allow_nan=False),encoding="utf-8")
    pd.DataFrame(runs+few).drop(columns=["roc","errors","probabilities"]).to_csv(OUT/"metrics.csv",index=False)
    samples = OUT.parent/"samples"
    samples.mkdir(exist_ok=True)
    for r in df.itertuples():
        shutil.copyfile(PATCHES_DIR/r.filename,samples/f"{r.image_id}.png")
    print("Patch budgets completed:",len(few))


if __name__=="__main__":
    with threadpool_limits(1):
        main()
