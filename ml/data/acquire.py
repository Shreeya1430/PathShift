"""Resumable, checksum-verified public CAMELYON downloads. Run from repository root."""
import csv
import hashlib
import random
import shutil
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path("data/camelyon17")
WILDS = Path("data/wilds_full")
S3 = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON17/"
HF = "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/main/camelyon17_v1.0.tar.gz?download=true"
SHA = "9895fa1f425cf4bc3454ca48dc18bd0a861c893d22df2b80cbd0d0e6d9cfe0b0"
GIB = 1024**3


def plan():
    sizes = {obj.findtext("{*}Key").split("/")[-1]: int(obj.findtext("{*}Size"))
             for obj in ET.parse(ROOT / "objects.xml").findall("{*}Contents")}
    checks = {name: digest for digest, name in
              (line.split(" *") for line in (ROOT / "checksums.md5").read_text().splitlines())}
    stages = ROOT / "stages.csv"
    if hashlib.md5(stages.read_bytes()).hexdigest() != checks["stages.csv"]:
        raise ValueError("Invalid stages file")
    with stages.open() as f:
        rows = [r for r in csv.DictReader(f) if r["patient"].endswith(".tif")]
    if len(rows) != 500 or len(sizes) != 500:
        raise ValueError("Incomplete inventory")
    for r in rows:
        r["bytes"] = sizes[r["patient"]]
        r["md5"] = checks["images/" + r["patient"]]
    # Select unique patients, trying random cohorts before favouring smaller files.
    rng = random.Random(42)
    best = None
    for attempt in range(500):
        used, chosen = set(), []
        for i in range(8):
            for c in range(5):
                for pos in (True, False):
                    options = [r for r in rows if int(r["center"]) == c and
                               (r["stage"] != "negative") == pos and r["patient"][:11] not in used]
                    if not options:
                        break
                    options.sort(key=lambda r: r["bytes"])
                    r = rng.choice(options[:max(1, len(options) // (1 + attempt // 100))])
                    chosen.append(r)
                    used.add(r["patient"][:11])
        if len(chosen) != 80:
            continue
        total = sum(r["bytes"] for r in chosen)
        if best is None or total < best[0]:
            best = total, chosen
        if total < shutil.disk_usage(ROOT).free - 81 * GIB:
            break
    if not best:
        raise ValueError("No balanced cohort")
    total, chosen = best
    with (ROOT / "cohort.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=chosen[0])
        writer.writeheader()
        writer.writerows(chosen)
    print(len(chosen), total, "bytes", "selection attempt", attempt + 1)


def fetch(session, url, dest, size, digest, algorithm, reserve):
    part = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists():
        pos = part.stat().st_size if part.exists() else 0
        while size is None or pos < size:
            floor = 51 * GIB if (WILDS / "extracted.ok").exists() else reserve
            if shutil.disk_usage(dest.parent).free < floor + 64 * 1024**2:
                raise OSError("Free-space reserve reached")
            end = min(pos + 16 * 1024**2, size or 2**40) - 1
            for retry in range(9):
                try:
                    with session.get(url, headers={"Range": f"bytes={pos}-{end}", "Accept-Encoding": "identity"},
                                     stream=True, timeout=(20, 90)) as response:
                        response.raise_for_status()
                        span, length = response.headers.get("Content-Range", "/0").split("/")
                        end = min(end, int(length) - 1)
                        if response.status_code != 206 or span != f"bytes {pos}-{end}" or (size and int(length) != size):
                            raise ValueError(f"Unexpected range {span}/{length}")
                        size = int(length)
                        block = response.content
                        if len(block) != end - pos + 1:
                            raise ValueError("Incomplete block")
                    break
                except (requests.RequestException, ValueError) as exc:
                    print(dest.name, type(exc).__name__, getattr(getattr(exc, "response", None), "status_code", None))
                    if retry == 8:
                        raise RuntimeError("Transfer interrupted. Rerun to resume.") from None
                    time.sleep(min(60, 2**retry))
            with part.open("ab") as f:
                f.write(block)
            pos += len(block)
            print(dest.name, pos, "/", size)
    path = dest if dest.exists() else part
    with path.open("rb") as f:
        if hashlib.file_digest(f, algorithm).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")
    if path == part:
        part.rename(dest)
    print("verified", dest)


def main(mode):
    if mode == "plan":
        return plan()
    session = requests.Session()
    if mode == "wilds":
        dest = WILDS / "camelyon17_v1.0.tar.gz"
        if dest.exists():
            with dest.open("rb") as f:
                complete = hashlib.file_digest(f, "sha256").hexdigest() == SHA
            if not complete:
                dest.rename(dest.with_suffix(".gz.part"))
        fetch(session, HF, dest, None, SHA, "sha256", 70 * GIB)
        def extracted():
            for meta in WILDS.rglob("metadata.csv"):
                patches = meta.parent / "patches"
                if patches.is_dir() and sum(1 for _ in patches.rglob("*.png")) == 455954:
                    return meta.parent
        location = extracted()
        if not location:
            if shutil.disk_usage(WILDS).free < 70 * GIB:
                raise OSError("Insufficient unpacking space")
            with tarfile.open(dest, "r:gz") as archive:
                archive.extractall(WILDS, filter="data")
            location = extracted()
        if not location:
            raise ValueError("Check extracted metadata and patch count")
        (WILDS / "extracted.ok").write_text(SHA)
        print("Extracted", location)
    elif mode == "slides":
        images = ROOT / "images"
        images.mkdir(exist_ok=True)
        with (ROOT / "cohort.csv").open() as f:
            for row in csv.DictReader(f):
                name = row["patient"]
                if Path(name).name != name or not name.endswith(".tif"):
                    raise ValueError("Invalid filename")
                fetch(session, S3 + "images/" + name, images / name, int(row["bytes"]),
                      row["md5"], "md5", 81 * GIB)
    else:
        raise ValueError("Expected plan, slides or wilds")


if __name__ == "__main__":
    if sys.argv[1] == "wilds" and len(sys.argv) == 3:
        import _winapi
        # Windows SYNCHRONIZE permission only. No process modification.
        handle = _winapi.OpenProcess(0x00100000, False, int(sys.argv[2]))
        try:
            print("Waiting for original WILDS transfer and extraction.")
            _winapi.WaitForSingleObject(handle, _winapi.INFINITE)
        finally:
            _winapi.CloseHandle(handle)
    main(sys.argv[1])
