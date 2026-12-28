"""Download the full official WILDS Camelyon17 v1.0 dataset (10.66 GB, 455,954 patches).

Usage:
    python -m ml.data.download_full_wilds --output-dir data/wilds_full

For GPU workstations or Google Colab, this pulls the complete official archive
from the verified HuggingFace mirror (`pangwei/wilds-camelyon17`).
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

import requests

URL = "https://huggingface.co/datasets/pangwei/wilds-camelyon17/resolve/main/camelyon17_v1.0.tar.gz"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:
            print("File already fully downloaded.")
            return
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + existing
        mode = "ab" if existing > 0 and r.status_code == 206 else "wb"
        written = existing if mode == "ab" else 0
        with open(dest, mode) as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
                    if total > 0 and written % (50 * 1024 * 1024) < chunk_size:
                        pct = 100.0 * written / total
                        print(f"  {written / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/wilds_full"))
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    archive = args.output_dir / "camelyon17_v1.0.tar.gz"
    print(f"Downloading official WILDS Camelyon17 v1.0 to {archive} ...")
    download_file(URL, archive)
    h = hashlib.sha256()
    with open(archive, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    print(f"SHA256: {h.hexdigest()}")
    if args.extract:
        print("Extracting archive...")
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(args.output_dir)
        print("Extraction complete.")


if __name__ == "__main__":
    main()
