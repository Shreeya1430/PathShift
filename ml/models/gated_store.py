"""Private lossless, resumable checkpoint storage for the full WILDS run."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / ".gated"
SIZE = 8 * 1024**2
WEIGHTS = {
    "UNI": (1213527781, "56ef09b44a25dc5c7eedc55551b3d47bcd17659a7a33837cf9abc9ec4e2ffb40"),
    "CONCH": (802235437, "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c"),
}


def projected():
    base = ROOT / "data/camelyon17"
    with (base / "cohort.csv").open() as f:
        cohort = list(csv.DictReader(f))
    if len(cohort) != 80:
        raise ValueError("Unexpected cohort")
    remaining = 0
    for row in cohort:
        slide = base / "images" / row["patient"]
        if not slide.exists():
            slide = slide.with_suffix(".tif.part")
        remaining += int(row["bytes"]) - (slide.stat().st_size if slide.exists() else 0)
    job = ROOT / "artifacts/protocol_v2/wilds/features/raw_fp16_v1/progress.json"
    progress = json.loads(job.read_text())
    remaining += (progress["total"]-progress["rows"])*sum(progress["dimensions"].values())*2
    return shutil.disk_usage(ROOT).free - remaining


def decode(path):
    planes = zlib.decompress(path.read_bytes())
    result = bytearray(len(planes))
    offset = 0
    for i in range(4):
        n = (len(result)+3-i)//4
        result[i::4] = planes[offset:offset+n]
        offset += n
    return result


def verify(name, dest=None):
    size, sha = WEIGHTS[name]
    digest = hashlib.sha256()
    for start in range(0, size, SIZE):
        data = decode(STORE / name / str(start))
        if len(data) != min(SIZE, size-start):
            raise ValueError("Bad block length")
        digest.update(data)
        if dest is not None:
            dest.write(data)
    if digest.hexdigest() != sha:
        raise ValueError("Checkpoint mismatch")
    print(name, "verified", sha, flush=True)


def download(name):
    from huggingface_hub import get_token
    import requests
    token = get_token()
    if not token:
        raise RuntimeError("Local login required")
    folder = STORE / name
    folder.mkdir(parents=True,exist_ok=True)
    size = WEIGHTS[name][0]
    url = f"https://huggingface.co/MahmoodLab/{name}/resolve/main/pytorch_model.bin"
    with requests.Session() as session:
        for start in range(0,size,SIZE):
            path = folder / str(start)
            if path.exists():
                continue
            end = min(start+SIZE,size)-1
            for attempt in range(8):
                try:
                    headers = {"Authorization":"Bearer "+token, "Accept-Encoding":"identity",
                               "Range":f"bytes={start}-{end}"}
                    with session.get(url, headers=headers, stream=True, timeout=(20,100)) as r:
                        if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                            print(name,"response",r.status_code,flush=True)
                            raise ValueError("Unexpected range")
                        data = r.content
                        if len(data)!=end+1-start:
                            raise ValueError("Incomplete block")
                    break
                except (requests.RequestException,ValueError) as e:
                    print(name,start,type(e).__name__,flush=True)
                    if attempt==7:
                        raise RuntimeError("Resume later") from None
                    time.sleep(min(30,2**attempt))
            packed = zlib.compress(b"".join(data[i::4] for i in range(4)), 3)
            if projected()-len(packed) < 52*1024**3+48*1024**2:
                raise OSError("Paused to protect unfinished jobs")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(packed)
            tmp.replace(path)
            print(name,end+1,"/",size,"stored",len(packed),flush=True)
    verify(name)


if __name__ == "__main__":
    import sys
    import msvcrt
    STORE.mkdir(exist_ok=True)
    with (STORE / "download.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for model in sys.argv[1:] or WEIGHTS:
            download(model)
