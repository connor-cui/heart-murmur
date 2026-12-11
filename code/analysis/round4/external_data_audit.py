"""Audit of the outside heart-sound datasets in data/external/datasets (no labels are modelled here).

Per dataset: every audio file is opened; counts of unreadable, multi-channel, silent (peak 0), clipped (>1% of
samples at full scale), very short (<2 s) and exact-duplicate files (same audio bytes); sample rates; total hours;
label table rows vs audio files. Writes results/tables/round4/external_audit.csv (summary) and a per-file
manifest data/external/datasets/manifest.csv (git-ignored): usable = readable, not an exact copy of an earlier file
and at least 2 s long. Multi-channel files are usable through their first channel.
"""
import glob
import hashlib
import os
from collections import Counter

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = "D:/Connor's_Drive/heart-murmur"
BASE = f"{ROOT}/data/external/datasets"
SETS = {
    "physionet2016": "physionet2016/training-*/*.wav",
    "zchsound": "zchsound/unzipped/ZCHSound/**/*.wav",
    "pascal": "pascal/unzipped/**/*.wav",
    "yaseen": "yaseen/wav/**/*.wav",
    "bmd_hs": "bmd_hs/repo/**/*.wav",
    "hls_cmds": "hls_cmds/HS/**/*.wav",
}


def audit(name, pattern):
    files = sorted(glob.glob(f"{BASE}/{pattern}", recursive=True))
    rates, hashes = Counter(), Counter()
    bad, multi, silent, clipped, short, secs = [], 0, 0, 0, 0, 0.0
    seen, records = {}, []
    for f in files:
        try:
            x, fs = sf.read(f, dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{os.path.relpath(f, BASE)}: {type(e).__name__}")
            continue
        rates[fs] += 1
        multi += x.shape[1] > 1
        x = x[:, 0]
        peak = np.max(np.abs(x)) if len(x) else 0
        silent += peak == 0
        clipped += peak > 0 and np.mean(np.abs(x) >= 0.999 * peak) > 0.01 and peak >= 0.99
        short += len(x) < 2 * fs
        secs += len(x) / fs
        hsh = hashlib.md5(x.tobytes()).hexdigest()
        hashes[hsh] += 1
        rel = os.path.relpath(f, BASE).replace(os.sep, '/')
        dup = seen.get(hsh, '')
        seen.setdefault(hsh, rel)
        records.append({'dataset': name, 'file': rel, 'fs': fs, 'seconds': round(len(x) / fs, 2), 'channels': int(sf.info(f).channels),
                        'duplicate_of': dup, 'usable': (dup == '') and len(x) >= 2 * fs})
    dups = sum(c - 1 for c in hashes.values() if c > 1)
    row = {"dataset": name, "files": len(files), "unreadable": len(bad), "multichannel": multi, "silent": silent,
           "clipped": clipped, "under_2s": short, "duplicate_audio": dups, "hours": round(secs / 3600, 2),
           "sample_rates": dict(rates)}
    print(row, flush=True)
    for b in bad[:5]:
        print("   unreadable:", b)
    MANIFEST.extend(records)
    return row


MANIFEST = []


def labels():
    out = {}
    out["physionet2016"] = sum(len(pd.read_csv(f, header=None)) for f in glob.glob(f"{BASE}/physionet2016/training-*/REFERENCE.csv"))
    z = glob.glob(f"{BASE}/zchsound/unzipped/ZCHSound/*.csv")
    out["zchsound"] = sum(len(pd.read_csv(f, encoding_errors="replace")) for f in z)
    out["bmd_hs"] = len(pd.read_csv(f"{BASE}/bmd_hs/repo/train.csv"))
    return out


if __name__ == "__main__":
    rows = [audit(n, p) for n, p in SETS.items()]
    lab = labels()
    for r in rows:
        r["label_rows"] = lab.get(r["dataset"], "folder names")
    os.makedirs(f"{ROOT}/results/tables/round4", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{ROOT}/results/tables/round4/external_audit.csv", index=False)
    m = pd.DataFrame(MANIFEST)
    m.to_csv(f"{BASE}/manifest.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="sample_rates").to_string(index=False))
    print(m.groupby("dataset").usable.agg(["sum", "count"]))
