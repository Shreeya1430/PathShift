"""Prepare the official full patch index, independently from the HF pilot."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ml.data.acquire import SHA, WILDS, ROOT
from ml.data.dataset import load_manifest, get_official_wilds_indices, get_loco_indices


def prepare():
    out = Path("artifacts/protocol_v2/wilds/audit")
    out.mkdir(parents=True, exist_ok=True)
    if (WILDS / "extracted.ok").read_text().strip() != SHA:
        raise ValueError("Expected the verified v1.0 archive")
    source = WILDS / "metadata.csv"
    if source.read_bytes() != (WILDS / "audit/metadata.csv").read_bytes():
        raise ValueError("Archive metadata differs from pilot audit source")
    df = load_manifest(source)
    if len(df) != 455954 or not df.label.isin([0, 1]).all():
        raise ValueError("Unexpected patch inventory")
    splits = get_official_wilds_indices(df)
    if not np.array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(df))):
        raise ValueError("Non-exhaustive or overlapping patch partitions")
    for name, indices in splits.items():
        df.loc[indices, "official_split"] = name
    report = dict(metadata_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  counts={k:len(v) for k,v in splits.items()}, slides=df.slide_uid.nunique(),
                  patients=df.patient.nunique(), loco={}, id_val_shared_with_train={})
    for col in ("patient", "slide_uid", "image_id"):
        report["id_val_shared_with_train"][col] = len(set(df.iloc[splits["train"]][col]) &
                                                     set(df.iloc[splits["id_val"]][col]))
    for center in range(5):
        train, test = get_loco_indices(df, center)
        report["loco"][center] = dict(train=len(train), held_out=len(test))
    print("Split checks passed", report, flush=True)
    cohort = pd.read_csv(ROOT / "cohort.csv")
    patients = set(cohort.patient.str.extract(r"patient_(\d+)",expand=False).astype(int))
    df["in_planned_wsi_patients"] = df.patient.isin(patients)
    report["shared_patients_with_planned_wsi"] = len(set(df.patient) & patients)
    patches = WILDS / "patches"
    expected = set(df.filename)
    for folder in patches.iterdir():
        if folder.is_dir():
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.endswith(".png"):
                        if not entry.is_file() or not entry.stat().st_size:
                            raise ValueError(entry.path)
                        expected.remove(folder.name+"/"+entry.name)
    if expected:
        raise ValueError(f"Missing {len(expected)} PNGs")
    report["nonempty_files"] = len(df)
    sample = df.groupby(["slide_uid","label","official_split"]).sample(n=1,random_state=42)
    report["sample_modes"] = {}
    for name in sample.filename:
        with Image.open(patches/name) as image:
            image.load()
            report["sample_modes"][image.mode] = report["sample_modes"].get(image.mode,0)+1
            if image.mode == "RGBA" and image.getextrema()[3] != (255,255):
                raise ValueError(f"Non-opaque alpha: {name}")
            if image.size != (96,96) or image.mode not in ("RGB","RGBA") or image.convert("RGB").mode != "RGB":
                raise ValueError(name)
    report["decoded_sample"] = len(sample)
    df.groupby(["official_split","center","label"]).size().to_csv(out/"class_counts.csv",header=["count"])
    tmp = out/"index.csv.tmp"
    df.to_csv(tmp,index=False)
    tmp.replace(out/"index.csv")
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    prepare()
