"""Run from project root after verify_splits and whenever the WSI inventory changes."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from ml.config import ALL_CENTERS, FEW_SHOT_K_VALUES
from ml.data.verify_splits import assignments
from ml.data.dataset import load_manifest

def main():
    data = Path("data")
    whole = data/"camelyon17"
    raw = pd.read_csv(data/"manifest.csv")
    pilot = load_manifest(data/"manifest.csv")
    full = load_manifest(data/"wilds_full/audit/metadata.csv")
    pilot["partition"] = assignments(pilot)
    stages = pd.read_csv(data/"stages.csv").set_index("patient",verify_integrity=True)
    other = pd.read_csv(whole/"stages.csv").set_index("patient",verify_integrity=True)
    pd.testing.assert_frame_equal(stages.sort_index(), other.sort_index())
    stages = stages[stages.index.str.endswith(".tif")].copy()
    stages["target"] = stages.stage.map({"negative":0,"itc":1,"micro":1,"macro":1})
    def describe(source):
        ids = source[["patient","node","center","slide"]].drop_duplicates().copy()
        ids["file"] = [f"patient_{int(p):03}_node_{int(n)}.tif" for p,n in zip(ids.patient,ids.node)]
        assert ids.file.is_unique and ids.slide.is_unique
        ids = ids.join(stages.rename(columns={"center":"site"}),on="file")
        ids.loc[ids.center!=ids.site,"target"] = None
        return ids
    all_ids = describe(full)
    ids = describe(pilot)
    assert set(ids.file)<=set(all_ids.file)
    def counts(x):
        return dict(positive=int(x.target.eq(1).sum()),negative=int(x.target.eq(0).sum()),
                    excluded=int(x.target.isna().sum()),total=len(x))
    def fold(name,train,test):
        a,b=describe(train),describe(test)
        assert not set(a.patient)&set(b.patient)
        return dict(name=name,train=counts(a),test=counts(b),patients=a.patient.nunique(),
                    stages=a.stage.value_counts().to_dict(),slides=a.slide.astype(int).tolist())
    folds=[fold("WILDS · C2 test",pilot[pilot.partition=="train"],pilot[pilot.partition=="test"])]
    folds += [fold(f"LOCO · C{c} test",pilot[pilot.center!=c],pilot[pilot.center==c]) for c in ALL_CENTERS]
    cohort=pd.read_csv(whole/"cohort.csv").set_index("patient",verify_integrity=True)
    assert cohort.stage.equals(stages.loc[cohort.index,"stage"])
    complete=[]
    for name,row in cohort.iterrows():
        path=whole/"images"/name
        if path.is_file() and path.stat().st_size==row.bytes:
            with path.open("rb") as f:
                if hashlib.file_digest(f,"md5").hexdigest()==row.md5:
                    complete.append(name)
    result=dict(folds=folds,budgets=FEW_SHOT_K_VALUES,pilot=counts(ids),original=counts(all_ids),
                patients=ids.patient.nunique(),originalPatients=all_ids.patient.nunique(),
                missingPatches=len(raw)-len(pilot),rows=len(pilot),archiveRows=len(full),
                mapping=ids.stage.value_counts().to_dict(),catalog=counts(stages),
                cohort=counts(stages.loc[cohort.index]),verified=counts(stages.loc[complete]),
                noTumourSample=int((pilot.groupby("slide").label.sum()==0).sum()))
    ids.to_csv("artifacts/audit/availability.csv",index=False)
    Path("frontend/public/study/availability.json").write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!="folds"})
    for f in folds:
        print(f["name"],f["train"],f["patients"],f["test"])

if __name__=="__main__":
    main()
