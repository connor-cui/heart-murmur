"""Download CirCor v1.0.3, verify every file against PhysioNet's official SHA256SUMS, extract untouched.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m hm.data.download
Idempotent: skips the download if the zip exists and the extraction if files already verify.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile

import requests
from tqdm import tqdm

from hm.utils import CIRCOR_DIR, RAW

ZIP_URL = "https://physionet.org/static/published-projects/circor-heart-sound/the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip"
SUMS_URL = "https://physionet.org/files/circor-heart-sound/1.0.3/SHA256SUMS.txt"
ZIP_PATH = RAW / "circor-1.0.3.zip"
SUMS_PATH = RAW / "SHA256SUMS.txt"
EXTRACT_TO = RAW / "extracted"


def fetch(url, dest):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def verify() -> int:
    bad = 0
    for line in SUMS_PATH.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        p = CIRCOR_DIR / name.lstrip("*")
        if name == "SHA256SUMS.txt":
            continue
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad += 1
            print("MISMATCH/MISSING:", name)
    return bad


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not SUMS_PATH.exists():
        fetch(SUMS_URL, SUMS_PATH)
    if not ZIP_PATH.exists():
        fetch(ZIP_URL, ZIP_PATH)
    if not CIRCOR_DIR.exists():
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(EXTRACT_TO)
    bad = verify()
    n = sum(1 for ln in SUMS_PATH.read_text().splitlines() if ln.split(maxsplit=1)[1] != "SHA256SUMS.txt")
    print(f"verified {n - bad}/{n} files against official SHA256SUMS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
