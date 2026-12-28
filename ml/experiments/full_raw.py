"""Resumable, frozen full-WILDS extraction. Run from the project root."""
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ml.config import ARTIFACTS_DIR, PATCHES_DIR, WILDS_ROOT
from ml.data.protocol import cache_identity

DIMS = {"phikon": 768, "resnet50_imagenet": 2048, "densenet121_imagenet": 1024}
GIB = 1024**3
OUT = ARTIFACTS_DIR / "features" / "raw_fp16_v1"
STATE = OUT / "progress.json"
BATCH = 8


def guard(cohort, remaining_rows):
    remaining = 0
    for row in cohort:
        path = Path("data/camelyon17/images") / row["patient"]
        if not path.exists():
            path = path.with_suffix(".tif.part")
        size = int(row["bytes"])
        done = path.stat().st_size if path.exists() else 0
        if done > size:
            raise ValueError("Unexpected slide size")
        remaining += size - done
    space = shutil.disk_usage(OUT).free - remaining - remaining_rows * sum(DIMS.values()) * 2
    if space < 52 * GIB:
        raise OSError(f"Paused for slide and disk reserve. Projected free {space/GIB:.2f} GiB")
    return space


def pack(x, rows, dim):
    if x.shape != (rows, dim) or not np.isfinite(x).all():
        raise ValueError("Invalid encoder output")
    y = x.astype("<f2")
    rel = np.linalg.norm(x-y.astype(np.float32), axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
    if not np.isfinite(rel).all() or rel.max() > .001:
        raise ValueError("Excessive float16 storage error")
    return y.tobytes(), float(rel.max())


def matrix(name):
    return OUT / (name + ".f16")


def read_complete(df, name):
    if not WILDS_ROOT or name not in DIMS or not STATE.exists():
        return None
    state = json.loads(STATE.read_text())
    if state["rows"] != len(df) or state["status"] != "completed":
        return None
    if state["identity"][name] != cache_identity(df, name, "raw"):
        raise ValueError("Full-WILDS cache identity mismatch")
    with matrix(name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != state["sha256"][name]:
            raise ValueError("Full-WILDS cache checksum mismatch")
    return np.memmap(matrix(name), dtype="<f2", mode="r", shape=(len(df), DIMS[name])).astype(np.float32)


def run():
    import torch
    from ml.data.dataset import load_manifest, get_loco_indices
    from ml.models.extractors import load_extractor
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    source = PATCHES_DIR.parent / "metadata.csv"
    audit = json.loads((ARTIFACTS_DIR / "audit/report.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != audit["metadata_sha256"]:
        raise ValueError("Full WILDS metadata changed")
    df = load_manifest()
    n = len(df)
    if n != 455954 or audit["nonempty_files"] != n:
        raise ValueError("Expected full WILDS v1.0")
    for center in range(5):
        get_loco_indices(df, center)
    print("Passed official and five LOCO partition checks.", flush=True)
    with open("data/camelyon17/cohort.csv") as f:
        cohort = list(csv.DictReader(f))
    if len(cohort) != 80 or len({row["patient"] for row in cohort}) != 80:
        raise ValueError("Invalid slide plan")
    ids = {bb:cache_identity(df, bb, "raw") for bb in DIMS}
    state = dict(rows=0, total=n, identity=ids, dimensions=DIMS, dtype="<f2",
                 command="python -m ml.experiments.full_raw", device="cpu", batch=BATCH,
                 max_relative_l2_error={bb:0.0 for bb in DIMS}, status="running")
    if STATE.exists():
        state = json.loads(STATE.read_text())
        if state["identity"] != ids or state["dimensions"] != DIMS or state["total"] != n:
            raise ValueError("Refusing to mix different extraction runs")
    start = state["rows"]
    hashes = {bb:hashlib.sha256() for bb in DIMS}
    for bb, dim in DIMS.items():
        path = matrix(bb)
        if start or path.exists():
            with path.open("r+b") as f:
                left = start*dim*2
                while left:
                    chunk = f.read(min(left, 2**20))
                    if not chunk:
                        raise ValueError("Truncated checkpoint")
                    hashes[bb].update(chunk)
                    left -= len(chunk)
                if start and hashes[bb].hexdigest() != state["sha256"][bb]:
                    raise ValueError("Corrupt checkpoint")
                f.truncate()  # Discard only the uncommitted tail after an interruption.
    if start == n:
        print("Already complete")
        return
    print(f"Projected free after slides and features: {guard(cohort,n-start)/GIB:.2f} GiB")
    models = {}
    for bb in DIMS:
        models[bb] = load_extractor(bb, device="cpu")
        models[bb].model.eval().requires_grad_(False)
        print("Frozen", bb, flush=True)
    t0 = time.monotonic()
    names = df.filename.to_list()
    with torch.inference_mode():
        for i in range(start, n, BATCH):
            end = min(i+BATCH,n)
            images = []
            for filename in names[i:end]:
                with Image.open(PATCHES_DIR / filename) as img:
                    if img.size != (96,96):
                        raise ValueError(filename)
                    images.append(img.convert("RGB"))
            blocks = {}
            for bb, model in models.items():
                blocks[bb], err = pack(model.extract_batch(images), len(images), DIMS[bb])
                state["max_relative_l2_error"][bb] = max(state["max_relative_l2_error"][bb],err)
            guard(cohort,n-i)
            for bb, block in blocks.items():
                with matrix(bb).open("ab") as f:
                    f.write(block)
                    f.flush()
                    os.fsync(f.fileno())
                hashes[bb].update(block)
            state.update(rows=end,sha256={b:h.hexdigest() for b,h in hashes.items()},
                         updated=time.time(), status="completed" if end==n else "running",
                         rows_per_second=round((end-start)/(time.monotonic()-t0),3))
            tmp = STATE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state,indent=2))
            tmp.replace(STATE)
            if end == start+BATCH or end%512==0 or end==n:
                print(end, "/", n, state["rows_per_second"], "patches/s", flush=True)


if __name__ == "__main__":
    if not WILDS_ROOT or PATCHES_DIR.parent != Path("data/wilds_full").resolve():
        raise SystemExit("Set MD6_WILDS_DIR to data/wilds_full first")
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with (OUT/"writer.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()
