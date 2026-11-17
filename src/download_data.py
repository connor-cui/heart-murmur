"""Download and unzip the CirCor DigiScope dataset (v1.0.3, about 470 MB) into data/raw/."""
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

URL = ("https://physionet.org/static/published-projects/circor-heart-sound/"
       "the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ZIP_PATH = RAW / "circor-1.0.3.zip"


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        print(f"Already downloaded: {ZIP_PATH}")
        return
    tmp = ZIP_PATH.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(ZIP_PATH)


def extract():
    if any(RAW.glob("**/training_data.csv")):
        print("Already extracted.")
        return
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(RAW)
    print(f"Extracted to {RAW}")


if __name__ == "__main__":
    download()
    extract()
