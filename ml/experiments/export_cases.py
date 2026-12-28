"""Save only ID-matched held-out probabilities for the interactive observatory."""
import csv
import json
from collections import defaultdict
from pathlib import Path

def main():
    root = Path("frontend/public/study")
    study = json.loads((root/"evidence.json").read_text())
    labels = {p["image_id"]: (p["center"], p["label"]) for p in study["patches"]}
    groups = defaultdict(dict)
    with Path("artifacts/protocol_v2/results/patch_predictions.csv").open() as f:
        for row in csv.DictReader(f):
            key = ({"official_test":"Mirror","loco":"LOCO"}[row["protocol"]],row["backbone"],row["strategy"],int(row["seed"]),int(row["center"]))
            i,p = int(row["image_id"]),float(row["probability"])
            if not (i not in groups[key] and 0 <= p <= 1 and labels[i]==(key[-1],int(row["label"]))):
                raise ValueError(row)
            groups[key][i]=p
    out={}
    for r in study["runs"]:
        group=groups.pop(tuple(r[k] for k in ("protocol","model","strategy","seed","center")))
        assert len(group)==r["n"]
        assert {i for i,p in group.items() if (p>=.5)!=labels[i][1]}==set(r["errors"])
        out[r["id"]]=group
    assert not groups and len(out)==len(study["runs"])
    (root/"cases.json").write_text(json.dumps(out,separators=(",",":")))
    print(len(out),sum(map(len,out.values())),"verified")
if __name__=="__main__":
    main()
