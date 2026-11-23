"""Build data/processed/patients.csv and data/processed/recordings.csv from the raw CirCor files.

The raw download is never modified. Run:
    .venv\\Scripts\\python.exe -m hm.data.build_tables      (with PYTHONPATH=code/src)

Design notes (why, not what):
- The patient .txt file is the per-patient source of truth; training_data.csv is cross-checked
  against it so any disagreement between the two published copies is caught.
- Missing attribute labels stay missing (empty), never "normal". Task-specific label maps live in
  hm.data.labels so that the eligibility of each patient for each task is explicit.
- Recording validity is checked by actually reading every .wav (length, sample rate, NaN, clipping,
  flat signal) because a corrupt file would otherwise surface as a silent feature bug later.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from hm.utils import CIRCOR_DIR, DATASET_VERSION, PROCESSED, SPOTS, WAV_DIR, WORKSPACE

ATTRS = [
    "Murmur locations", "Most audible location",
    "Systolic murmur timing", "Systolic murmur shape", "Systolic murmur grading",
    "Systolic murmur pitch", "Systolic murmur quality",
    "Diastolic murmur timing", "Diastolic murmur shape", "Diastolic murmur grading",
    "Diastolic murmur pitch", "Diastolic murmur quality",
]
META = ["Age", "Sex", "Height", "Weight", "Pregnancy status", "Murmur", "Outcome", "Campaign", "Additional ID"]


def parse_patient_txt(path: Path) -> tuple[dict, list[dict]]:
    """Return (patient fields, list of recording entries) from one CirCor patient .txt."""
    lines = path.read_text().strip().splitlines()
    pid, n_rec, fs = lines[0].split()
    recs = []
    for ln in lines[1 : 1 + int(n_rec)]:
        loc, hea, wav, tsv = ln.split()
        recs.append({"location_txt": loc, "hea": hea, "wav": wav, "tsv": tsv})
    fields = {"Patient ID": int(pid), "n_recordings_txt": int(n_rec), "fs_txt": int(fs)}
    for ln in lines[1 + int(n_rec):]:
        m = re.match(r"#([^:]+):\s*(.*)$", ln)
        if m:
            fields[m.group(1).strip()] = m.group(2).strip()
    return fields, recs


def _clean(v):
    """CirCor writes missing values as the literal string 'nan'."""
    if v is None:
        return np.nan
    if isinstance(v, float) and np.isnan(v):
        return np.nan
    s = str(v).strip()
    return np.nan if s in ("", "nan", "NaN") else s


def audit_wav(path: Path) -> dict:
    x, fs = sf.read(path, dtype="float64", always_2d=False)
    info = sf.info(path)
    n = len(x)
    out = {
        "fs": fs, "n_samples": n, "duration_s": n / fs if fs else np.nan,
        "channels": info.channels, "subtype": info.subtype,
        "has_nan": bool(np.isnan(x).any()),
        "rms": float(np.sqrt(np.mean(x ** 2))) if n else 0.0,
        "peak_abs": float(np.max(np.abs(x))) if n else 0.0,
        "clip_frac": float(np.mean(np.abs(x) >= 0.999)) if n else 0.0,
    }
    out["flat"] = out["rms"] < 1e-6
    return out


def audit_tsv(path: Path) -> dict:
    if not path.exists():
        return {"tsv_exists": False, "tsv_n_rows": 0, "tsv_labelled_frac": 0.0, "tsv_n_s1": 0}
    seg = pd.read_csv(path, sep="\t", header=None, names=["start", "end", "label"])
    dur = (seg["end"] - seg["start"]).clip(lower=0)
    total = dur.sum()
    labelled = dur[seg["label"] != 0].sum()  # 0 = unannotated/noise in CirCor
    return {
        "tsv_exists": True, "tsv_n_rows": len(seg),
        "tsv_labelled_frac": float(labelled / total) if total > 0 else 0.0,
        "tsv_n_s1": int((seg["label"] == 1).sum()),
    }


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    csv = pd.read_csv(CIRCOR_DIR / "training_data.csv", dtype=str)
    csv["Patient ID"] = csv["Patient ID"].astype(int)
    csv = csv.set_index("Patient ID")

    patients, recordings = [], []
    for txt in sorted(WAV_DIR.glob("*.txt"), key=lambda p: int(p.stem)):
        fields, recs = parse_patient_txt(txt)
        pid = fields["Patient ID"]
        row = {"patient_id": pid, "n_recordings": fields["n_recordings_txt"], "fs_header": fields["fs_txt"]}
        for k in META + ATTRS:
            row[k] = _clean(fields.get(k))
        # Cross-check against the CSV copy of the same metadata.
        mismatches = []
        for k in META + ATTRS:
            a, b = row[k], _clean(csv.loc[pid, k]) if pid in csv.index else "MISSING_ROW"
            if not ((pd.isna(a) and pd.isna(b)) or a == b):
                mismatches.append(f"{k}: txt={a!r} csv={b!r}")
        row["txt_csv_mismatch"] = "; ".join(mismatches)
        row["csv_recording_locations"] = _clean(csv.loc[pid, "Recording locations:"]) if pid in csv.index else np.nan

        locs_present = []
        loc_counter: dict[str, int] = {}
        for r in recs:
            stem = Path(r["wav"]).stem  # e.g. 50001_AV_1
            loc = r["location_txt"]
            loc_counter[loc] = loc_counter.get(loc, 0) + 1
            suffix = stem.split("_", 1)[1]
            rep = int(suffix.split("_")[1]) if suffix.count("_") == 1 else 0
            wav_path = WAV_DIR / r["wav"]
            rec = {
                "patient_id": pid, "recording_id": stem, "location": loc,
                "repeat_index": rep, "is_primary_spot": loc in SPOTS,
                "wav_relpath": wav_path.relative_to(WORKSPACE).as_posix(),
                "hea_relpath": (WAV_DIR / r["hea"]).relative_to(WORKSPACE).as_posix(),
                "tsv_relpath": (WAV_DIR / r["tsv"]).relative_to(WORKSPACE).as_posix(),
                "wav_exists": wav_path.exists(), "hea_exists": (WAV_DIR / r["hea"]).exists(),
            }
            hea_line = (WAV_DIR / r["hea"]).read_text().splitlines()[0].split()
            rec["hea_fs"] = int(hea_line[2])
            rec["hea_n_samples"] = int(hea_line[3])
            rec.update(audit_wav(wav_path))
            rec.update(audit_tsv(WAV_DIR / r["tsv"]))
            rec["length_matches_header"] = rec["hea_n_samples"] == rec["n_samples"]
            recordings.append(rec)
            locs_present.append(loc)

        for s in SPOTS:
            row[f"n_{s}"] = loc_counter.get(s, 0)
        row["n_Phc"] = loc_counter.get("Phc", 0)
        row["locations_present"] = "+".join(sorted(set(locs_present), key=lambda l: (SPOTS + ["Phc"]).index(l) if l in SPOTS + ["Phc"] else 99))
        row["has_all_four_spots"] = all(loc_counter.get(s, 0) > 0 for s in SPOTS)
        row["has_repeated_spot"] = any(v > 1 for v in loc_counter.values())
        row["dataset_version"] = DATASET_VERSION
        patients.append(row)

    pat = pd.DataFrame(patients)
    rec = pd.DataFrame(recordings)
    rec["signal_valid"] = rec["wav_exists"] & ~rec["has_nan"] & ~rec["flat"] & rec["length_matches_header"] & (rec["fs"] == 4000)
    # A spot is usable only if at least one valid recording exists there.
    valid_spots = rec[rec["signal_valid"] & rec["is_primary_spot"]].groupby("patient_id")["location"].agg(set)
    pat["has_all_four_valid"] = pat["patient_id"].map(lambda p: set(SPOTS) <= valid_spots.get(p, set()))
    return pat, rec


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    pat, rec = build()
    pat.to_csv(PROCESSED / "patients_raw.csv", index=False)
    rec.to_csv(PROCESSED / "recordings.csv", index=False)
    summary = {
        "n_patients": int(len(pat)), "n_recordings": int(len(rec)),
        "n_txt_csv_mismatch": int((pat["txt_csv_mismatch"] != "").sum()),
        "n_invalid_recordings": int((~rec["signal_valid"]).sum()),
        "n_all_four": int(pat["has_all_four_spots"].sum()),
        "n_all_four_valid": int(pat["has_all_four_valid"].sum()),
    }
    (PROCESSED / "build_tables_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
