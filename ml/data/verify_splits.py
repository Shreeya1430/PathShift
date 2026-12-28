"""Audit the pilot by coordinates. Does not require the PNG archive to finish."""
import json
import hashlib
from pathlib import Path
import pandas as pd
from ml.data.dataset import load_manifest, get_official_wilds_indices


def assignments(df):
    result = pd.Series(index=df.index, dtype="object")
    for split, idx in get_official_wilds_indices(df).items():
        result.iloc[idx] = split
    return result


def main():
    source = Path("data/wilds_full/audit/metadata.csv")
    pilot = load_manifest(Path("data/manifest.csv"))
    official = load_manifest(source)
    official["official"] = assignments(official)
    pilot["pilot"] = assignments(pilot)
    keys = ["patient","node","x_coord","y_coord","slide","center","label"]
    audit = pilot.merge(official[keys+["official","image_id"]], on=keys, how="left",
                        validate="one_to_one",suffixes=("", "_archive"))
    audit["matched"] = audit.official == audit.pilot
    out = Path("artifacts/audit")
    out.mkdir(parents=True,exist_ok=True)
    audit.to_csv(out/"split_comparison.csv",index=False)
    report = dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  full=official.official.value_counts().to_dict(), matched=int(audit.matched.sum()),
                  pilot=audit.official.value_counts().to_dict(),
                  former_train_id_val=int(audit.official.eq("id_val").sum()))
    for col in ["slide","patient"]:
        report["shared_id_"+col] = len(set(audit.loc[audit.official=="train",col]) &
                                       set(audit.loc[audit.official=="id_val",col]))
    print(report)
    (out/"split_report.json").write_text(json.dumps(report,indent=2))
    if not audit.matched.all() or len(official)!=455954:
        raise ValueError("Official records disagree with pilot or archive size")


if __name__=="__main__":
    main()
