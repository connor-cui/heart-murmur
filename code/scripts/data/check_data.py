"""Sanity-check the CirCor download and print the label counts the project depends on."""
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
SPOTS = ["AV", "PV", "TV", "MV"]


def main():
    csvs = list(RAW.glob("**/training_data.csv"))
    if not csvs:
        raise SystemExit("training_data.csv not found. Run scripts/data/download_data.py first.")
    csv = csvs[0]
    wav_dir = csv.parent / "training_data"
    df = pd.read_csv(csv)
    print(f"Patients: {len(df)}")
    print(f"WAV files: {len(list(wav_dir.glob('*.wav')))}\n")

    print("Murmur:\n", df["Murmur"].value_counts(), "\n")
    print("Outcome:\n", df["Outcome"].value_counts(), "\n")

    locs = df["Recording locations:"].fillna("").str.split("+")
    df["has_all_four"] = locs.apply(lambda l: all(s in l for s in SPOTS))
    print(f"Patients with all four spots (paper used 735): {df['has_all_four'].sum()}\n")

    present = df[df["Murmur"] == "Present"]
    for col in ["Most audible location", "Systolic murmur timing", "Systolic murmur shape",
                "Systolic murmur grading", "Systolic murmur pitch", "Systolic murmur quality"]:
        print(f"{col} (murmur present):\n", present[col].value_counts(dropna=False), "\n")

    first = sorted(wav_dir.glob("*.wav"))[0]
    info = sf.info(first)
    print(f"Example file {first.name}: {info.samplerate} Hz, {info.duration:.1f} s")


if __name__ == "__main__":
    main()
