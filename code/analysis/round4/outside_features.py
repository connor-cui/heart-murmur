"""C-simple's 835 per-recording features for every usable outside recording (for D56 pretraining).

Same steps as D45: audio resampled to 4 kHz (first channel), heartbeats found by the trained finder (fitted once on
1,200 CirCor recordings with the experts' marks, as in D45), then features_for_signal. Recordings listed as usable in
data/external/datasets/manifest.csv; HLS-CMDS (manikin) left out.
Pretraining label per recording, 1 = abnormal / murmur, 0 = normal, -1 = none:
  physionet2016 REFERENCE.csv (1 / -1); zchsound diagnosis != NORMAL; pascal *murmur* folders 1, *normal* folders 0,
  other folders -1; yaseen folder N 0, else 1; bmd_hs column N 0, else 1.
Writes data/external/datasets/outside_features.npz (git-ignored: X, n_beats, dataset, label, files).
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis")
import d45_outside_data as d45  # noqa: E402

BASE = f"{ROOT}/data/external/datasets"
WORKERS = 3


def label_table():
    m = pd.read_csv(f"{BASE}/manifest.csv")
    m = m[m.usable & (m.dataset != "hls_cmds")].reset_index(drop=True)
    name = m.file.str.split("/").str[-1].str.replace(".wav", "", regex=False)
    lab = np.full(len(m), -1)
    ref = pd.concat([pd.read_csv(f, header=None, names=["rec", "y"]) for f in
                     glob.glob(f"{BASE}/physionet2016/training-*/REFERENCE.csv")]).set_index("rec").y
    z = pd.concat([pd.read_csv(f"{BASE}/zchsound/unzipped/ZCHSound/Clean Heartsound Data Details.csv"),
                   pd.read_csv(f"{BASE}/zchsound/unzipped/ZCHSound/Noise Heartsound Data Details.csv", sep=";",
                               encoding="utf-8-sig")])
    zd = z.set_index(z.fileName.str.replace(".wav", "", regex=False)).diagnosis.str.strip().str.upper()
    bmd = pd.read_csv(f"{BASE}/bmd_hs/repo/train.csv")
    bmd_lab = {r: int(row.N == 0) for _, row in bmd.iterrows() for r in row.iloc[6:14]}
    for i, (ds, f, n) in enumerate(zip(m.dataset, m.file, name)):
        low = f.lower()
        if ds == "physionet2016":
            lab[i] = int(ref[n] == 1)
        elif ds == "zchsound":
            lab[i] = int(zd[n] != "NORMAL")
        elif ds == "pascal":
            lab[i] = 1 if "murmur" in low else 0 if "normal" in low else -1
        elif ds == "yaseen":
            lab[i] = 0 if "/N_New" in f else 1
        elif ds == "bmd_hs":
            lab[i] = bmd_lab[n]
    m["label"] = lab
    return m


def main():
    m = label_table()
    print(m.groupby("dataset").label.value_counts().unstack(fill_value=0), flush=True)
    paths = [f"{BASE}/{f}" for f in m.file]
    finder = d45.train_finder_on_circor(4000)
    feats = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for part in pool.map(d45.featurize_outside, [(finder, paths[i::WORKERS]) for i in range(WORKERS)]):
            feats.extend(part)
    by_path = {f[0]: f for f in feats}
    X = np.stack([by_path[p][1] for p in paths]).astype("float32")
    n_beats = np.array([by_path[p][2] for p in paths])
    np.savez_compressed(f"{BASE}/outside_features.npz", X=X, n_beats=n_beats, dataset=m.dataset.to_numpy().astype(str),
                        label=m.label.to_numpy(), files=m.file.to_numpy().astype(str))
    print("saved", X.shape, "recordings with 0 beats:", int((n_beats == 0).sum()), "NaN:", int(np.isnan(X).sum()))


if __name__ == "__main__":
    main()
