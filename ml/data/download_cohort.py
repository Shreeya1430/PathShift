"""Download a real, verified, multi-centre WILDS-Camelyon17 cohort via HuggingFace datasets-server.

Fetches:
1. Official CC0 1.0 license (`license.txt`) and CAMELYON17 patient/slide staging (`stages.csv`)
   from `okbro1234/CAMELYON17`.
2. Real 96x96 H&E histopathology patches with verified metadata (`image_id`, `center`, `patient`,
   `node`, `slide`, `label`, `x_coord`, `y_coord`) from `wltjr1007/Camelyon17-WILDS`, spanning
   ALL 5 medical centres (0, 1, 2, 3, 4) with balanced tumor / non-tumor classes and multiple
   distinct slides per centre.

Note: For the complete 455,954-patch (10.66 GB) corpus, use `ml/data/download_full_wilds.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from ml.config import DATA_DIR, PATCHES_DIR

DS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "wltjr1007/Camelyon17-WILDS"
STAGES_URL = "https://huggingface.co/datasets/okbro1234/CAMELYON17/raw/main/stages.csv"
LICENSE_URL = "https://huggingface.co/datasets/okbro1234/CAMELYON17/raw/main/license.txt"


def _fetch_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MD6-Research-Platform/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _download_bytes(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 200:
        return True
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MD6-Research-Platform/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                data = r.read()
            dest.write_bytes(data)
            return True
        except Exception:
            if attempt == retries - 1:
                return False
            time.sleep(0.8 * (attempt + 1))
    return False


def download_metadata_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in [("stages.csv", STAGES_URL), ("license.txt", LICENSE_URL)]:
        dest = DATA_DIR / name
        if not dest.exists():
            print(f"Downloading {name} ...")
            _download_bytes(url, dest)


def fetch_split_rows(split: str, total: int, n_windows: int, length: int = 100) -> List[dict]:
    """Fetch evenly spaced 100-row contiguous windows across a dataset split."""
    rows: List[dict] = []
    if n_windows <= 1:
        offsets = [0]
    else:
        step = max(1, (total - length) // (n_windows - 1))
        offsets = [min(i * step, max(0, total - length)) for i in range(n_windows)]
    # Deduplicate offsets while preserving order
    offsets = list(dict.fromkeys(offsets))

    for off in offsets:
        url = f"{DS_API}?dataset={DATASET}&config=default&split={split}&offset={off}&length={length}"
        try:
            payload = _fetch_json(url)
            for item in payload.get("rows", []):
                r = item["row"]
                img_obj = r.get("image") or {}
                src = img_obj.get("src")
                if not src:
                    continue
                rows.append(
                    {
                        "image_id": int(r["image_id"]),
                        "center": int(r["center"]),
                        "patient": int(r["patient"]),
                        "node": int(r["node"]),
                        "slide": int(r["slide"]),
                        "label": int(r["label"]),
                        "x_coord": int(r["x_coord"]),
                        "y_coord": int(r["y_coord"]),
                        "hf_split": split,
                        "src": src,
                    }
                )
        except Exception as exc:
            print(f"  [warn] failed window {split}@{off}: {exc}")
        time.sleep(0.15)
    return rows


def select_balanced_cohort(
    all_rows: List[dict],
    per_center_per_class: int = 120,
    seed: int = 42,
) -> List[dict]:
    """Deduplicate by image_id and select balanced tumor/normal patches per centre,
    preferring broad slide coverage while keeping contiguous clusters per slide."""
    seen: Set[int] = set()
    uniq: List[dict] = []
    for r in all_rows:
        iid = r["image_id"]
        if iid not in seen:
            seen.add(iid)
            uniq.append(r)

    df = pd.DataFrame(uniq)
    print(f"Fetched {len(df)} unique candidate patches across centres: {sorted(df['center'].unique().tolist())}")
    selected_parts = []
    for c in sorted(df["center"].unique()):
        for lbl in [0, 1]:
            sub = df[(df["center"] == c) & (df["label"] == lbl)]
            if len(sub) <= per_center_per_class:
                selected_parts.append(sub)
            else:
                # Round-robin across distinct slides inside this (center, label) stratum
                # so every slide gets contiguous patches AND broad slide diversity!
                slide_groups = [g.sort_values(["y_coord", "x_coord"]) for _, g in sub.groupby("slide")]
                chosen_idx: List[int] = []
                # Take up to quota per slide evenly
                cursor = {i: 0 for i in range(len(slide_groups))}
                while len(chosen_idx) < per_center_per_class:
                    progressed = False
                    for gi, grp in enumerate(slide_groups):
                        if cursor[gi] < len(grp) and len(chosen_idx) < per_center_per_class:
                            chosen_idx.append(int(grp.index[cursor[gi]]))
                            cursor[gi] += 1
                            progressed = True
                    if not progressed:
                        break
                selected_parts.append(df.loc[chosen_idx])

    out_df = pd.concat(selected_parts, ignore_index=True)
    # Sort neatly for reproducible manifest
    out_df = out_df.sort_values(["center", "slide", "patient", "node", "y_coord", "x_coord"]).reset_index(drop=True)
    return out_df.to_dict(orient="records")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-center-per-class", type=int, default=120, help="Target patches per (centre, class)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    download_metadata_files()
    PATCHES_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching candidate patch windows from HuggingFace datasets-server...")
    # Spread windows across train (302k: Centres 0, 3, 4), validation (68k: Centres 0, 1, 3), test (85k: Centre 2)
    candidates: List[dict] = []
    # Note: datasets-server caps contiguous length=100; sample enough windows to hit ALL 5 centres & both classes richly
    candidates.extend(fetch_split_rows("train", 302436, n_windows=32, length=100))
    candidates.extend(fetch_split_rows("validation", 68464, n_windows=18, length=100))
    candidates.extend(fetch_split_rows("test", 85054, n_windows=12, length=100))

    # Print candidate coverage summary
    cdf = pd.DataFrame(candidates).drop_duplicates(subset=["image_id"])
    print("\nCandidate coverage (centre x label):")
    print(pd.crosstab(cdf["center"], cdf["label"]))
    print("\nCandidate unique slides per centre:")
    print(cdf.groupby("center")["slide"].nunique())

    selected = select_balanced_cohort(candidates, per_center_per_class=args.per_center_per_class)
    print(f"\nDownloading {len(selected)} real 96x96 PNG patches to {PATCHES_DIR} ...")

    def _job(row: dict) -> Tuple[dict, bool]:
        fname = f"c{row['center']}_s{row['slide']:02d}_id{row['image_id']}.png"
        ok = _download_bytes(row["src"], PATCHES_DIR / fname)
        rec = dict(row)
        rec["filename"] = fname
        rec.pop("src", None)
        return rec, ok

    kept: List[dict] = []
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (rec, ok) in enumerate(pool.map(_job, selected), start=1):
            if ok:
                kept.append(rec)
            else:
                failed += 1
            if i % 200 == 0 or i == len(selected):
                print(f"  progress: {i}/{len(selected)} (ok={len(kept)}, failed={failed})")

    manifest_df = pd.DataFrame(kept)
    manifest_path = DATA_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    print(f"\nSaved manifest: {manifest_path} ({len(manifest_df)} patches, {failed} failed)")
    print("\nFinal cohort (centre x label):")
    print(pd.crosstab(manifest_df["center"], manifest_df["label"]))
    print("\nSlides per centre:")
    print(manifest_df.groupby("center")["slide"].nunique())


if __name__ == "__main__":
    main()
