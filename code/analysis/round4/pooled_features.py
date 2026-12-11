"""Spot-pooled C-simple features for all 942 public CirCor children (expert heartbeat marks).

Per recording: C-simple's 835 numbers (same steps as code/model_c_simple/model_c_simple.py, re-implemented here:
20 Hz high-pass both ways, peak scaling, 40 ms / 5 ms STFT, 8 bands x 26 slices, two views, median + IQR, 3 extras).
Per child: recordings at the same spot are averaged; then the mean and the maximum over the spots the child has
(AV, PV, TV, MV), plus the number of spots: 835 x 2 + 1 = 1,671 numbers. A child with one spot gets the same
numbers for mean and max. Check: for four-spot children, the per-spot numbers must match the grid's feature cache.
Writes results/experiments/round4/pooled_features.npz (X, ids, n_spots).
"""
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402

BANDS = [[25, 80], [80, 150], [150, 250], [250, 400], [400, 600], [600, 900], [900, 1400], [1400, 2000]]
PHASES = ["S1", "systole", "S2", "diastole"]
BINS = {"S1": 3, "systole": 12, "S2": 3, "diastole": 8}
SPOTS = ["AV", "PV", "TV", "MV"]


def band_loudness(x, fs):
    x = sosfiltfilt(butter(4, 20.0, btype="high", fs=fs, output="sos"), x)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak
    f, t, Z = stft(x, fs=fs, nperseg=160, noverlap=140, boundary=None, padded=False)
    power = np.abs(Z) ** 2
    E = np.zeros((len(BANDS), len(t)))
    for b, (lo, hi) in enumerate(BANDS):
        E[b] = power[(f >= lo) & (f < hi)].sum(axis=0)
    return t, 10 * np.log10(E + 1e-10)


def heartbeats(marks):
    marks = marks[marks["label"].isin([1, 2, 3, 4])]
    s, e, lab = marks["start"].to_numpy(), marks["end"].to_numpy(), marks["label"].to_numpy()
    beats = []
    for i in range(len(lab) - 3):
        if list(lab[i:i + 4]) != [1, 2, 3, 4] or not np.allclose(s[i + 1:i + 4], e[i:i + 3], atol=0.03):
            continue
        beats.append({p: (float(s[i + j]), float(e[i + j])) for j, p in enumerate(PHASES)})
    return beats


def plausible(b):
    sy, di = b["systole"][1] - b["systole"][0], b["diastole"][1] - b["diastole"][0]
    return 0.05 <= sy <= 0.6 and 0.05 <= di <= 1.6


def slice_phase(t, E, start, end, n):
    edges = np.linspace(start, end, n + 1)
    out = np.zeros((E.shape[0], n))
    for i in range(n):
        inside = (t >= edges[i]) & (t < edges[i + 1])
        if inside.any():
            out[:, i] = E[:, inside].mean(axis=1)
        else:
            out[:, i] = E[:, np.argmin(np.abs(t - 0.5 * (edges[i] + edges[i + 1])))]
    return out


def recording_features(x, fs, beats):
    t, E = band_loudness(x, fs)
    grids = []
    for b in beats:
        if not plausible(b) or b["S1"][0] < t[0] or b["diastole"][1] > t[-1]:
            continue
        parts = [slice_phase(t, E, b[p][0], b[p][1], BINS[p]) for p in PHASES]
        absolute = np.concatenate(parts, axis=1)
        hs = np.concatenate([parts[0], parts[2]], axis=1).mean(axis=1, keepdims=True)
        grids.append(np.stack([absolute, absolute - hs]))
    if not grids:
        return np.zeros(835, dtype="float32")
    grids = np.array(grids)
    q25, med, q75 = np.percentile(grids, [25, 50, 75], axis=0)
    lengths, shares = [], []
    for b in beats:
        if plausible(b):
            L = b["diastole"][1] - b["S1"][0]
            lengths.append(L)
            shares.append((b["systole"][1] - b["systole"][0]) / max(1e-6, L))
    extra = [np.log1p(len(grids)), float(np.median(lengths)), float(np.median(shares))]
    return np.concatenate([med.ravel(), (q75 - q25).ravel(), extra]).astype("float32")


def main():
    p = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    r = pd.read_csv("data/processed/recordings.csv")
    r = r[r["is_primary_spot"] & r["location"].isin(SPOTS)].reset_index(drop=True)
    pos = {pid: i for i, pid in enumerate(p["patient_id"])}
    spot_sum = np.zeros((len(p), 4, 835))
    spot_n = np.zeros((len(p), 4))
    for i in range(len(r)):
        x, fs = sf.read(r.loc[i, "wav_relpath"], dtype="float32")
        marks = pd.read_csv(r.loc[i, "tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
        a, s = pos[r.loc[i, "patient_id"]], SPOTS.index(r.loc[i, "location"])
        spot_sum[a, s] += recording_features(x, fs, heartbeats(marks))
        spot_n[a, s] += 1
        if i % 500 == 0:
            print("recordings", i, "of", len(r), flush=True)
    has = spot_n > 0
    spot = spot_sum / np.maximum(spot_n, 1)[:, :, None]
    # check against the grid cache for the four-spot cohort (same code path as C-simple)
    co = fe.cohort()
    cache = fe.child_tensor(cref.ref_cell("expert"), "primary").reshape(len(co.ids), 4, 835)
    rows = np.array([pos[pid] for pid in co.ids])
    gap = np.nanmax(np.abs(spot[rows] - cache))
    print("max difference from the grid cache:", gap, flush=True)
    assert gap < 1e-3, "re-implemented features must match C-simple's"
    masked = np.where(has[:, :, None], spot, np.nan)
    X = np.concatenate([np.nanmean(masked, axis=1), np.nanmax(masked, axis=1), has.sum(1, keepdims=True)], axis=1)
    X = np.nan_to_num(X, nan=0.0)
    os.makedirs("results/experiments/round4", exist_ok=True)
    np.savez("results/experiments/round4/pooled_features.npz", X=X.astype("float32"), ids=p["patient_id"].to_numpy(),
             n_spots=has.sum(1))
    print("shape", X.shape, "children with 0 spots:", int((has.sum(1) == 0).sum()))


if __name__ == "__main__":
    main()
