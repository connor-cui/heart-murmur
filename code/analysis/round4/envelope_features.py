"""Murmur envelope descriptors per child (expert heartbeat marks), aimed at the timing and shape swaps.

Per beat, on two loudness envelopes (25-2,000 Hz broadband and 25-400 Hz low band, dB, 40 ms windows every 5 ms):
  floor          median loudness of the middle half of diastole (the beat's own background)
  active         systole samples louder than floor + 3 dB (S1 and S2 themselves are outside systole)
  onset_gap      time from the end of S1 to the first active sample, as a share of systole
  offset_gap     time from the last active sample to the start of S2, as a share of systole
  active_share   share of systole that is active
  excess         mean loudness above the floor over systole (dB)
  peak_pos       position of the loudest systole sample, as a share of systole
  slope          straight-line slope of loudness across systole (dB per systole length)
  curvature      quadratic term of a parabola fitted across systole (negative = diamond-like)
  plateau_share  share of systole within 3 dB of its loudest sample
  rise, fall     mean loudness change over the first and the last third of systole (dB)
Per spot: median and IQR over plausible beats. Per child: the 4 spots side by side plus a copy of the loudest spot
(highest median excess), so 12 descriptors x 2 envelopes x 2 stats x 5 = 240 numbers.
Writes results/experiments/round4/envelope_features.npz (X, names, patient ids).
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
import features as fe  # noqa: E402

SPOTS = ["AV", "PV", "TV", "MV"]
DESC = ["onset_gap", "offset_gap", "active_share", "excess", "peak_pos", "slope", "curvature", "plateau_share",
        "rise", "fall", "floor", "n_beats"]
ENVS = {"broad": (25, 2000), "low": (25, 400)}


def envelopes(x, fs):
    x = sosfiltfilt(butter(4, 20.0, btype="high", fs=fs, output="sos"), x)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak
    f, t, Z = stft(x, fs=fs, nperseg=160, noverlap=140, boundary=None, padded=False)
    power = np.abs(Z) ** 2
    out = {}
    for name, (lo, hi) in ENVS.items():
        out[name] = 10 * np.log10(power[(f >= lo) & (f < hi)].sum(0) + 1e-10)
    return t, out


def beats_from_marks(marks):
    marks = marks[marks["label"].isin([1, 2, 3, 4])]
    s, e, lab = marks["start"].to_numpy(), marks["end"].to_numpy(), marks["label"].to_numpy()
    beats = []
    for i in range(len(lab) - 3):
        if list(lab[i:i + 4]) != [1, 2, 3, 4] or not np.allclose(s[i + 1:i + 4], e[i:i + 3], atol=0.03):
            continue
        sys_len, dia_len = e[i + 1] - s[i + 1], e[i + 3] - s[i + 3]
        if 0.05 <= sys_len <= 0.6 and 0.05 <= dia_len <= 1.6:
            beats.append((s[i + 1], e[i + 1], s[i + 3], e[i + 3]))
    return beats


def beat_descriptors(t, env, beat):
    sys0, sys1, dia0, dia1 = beat
    dm = (t >= dia0 + 0.25 * (dia1 - dia0)) & (t <= dia1 - 0.25 * (dia1 - dia0))
    sm = (t >= sys0) & (t < sys1)
    if dm.sum() < 2 or sm.sum() < 4:
        return None
    floor = np.median(env[dm])
    e = env[sm]
    u = (t[sm] - sys0) / (sys1 - sys0)
    active = e > floor + 3
    if active.any():
        idx = np.where(active)[0]
        onset, offset = u[idx[0]], 1 - u[idx[-1]]
    else:
        onset, offset = 1.0, 1.0
    a2, a1, _ = np.polyfit(u, e, 2)
    slope = np.polyfit(u, e, 1)[0]
    third = max(1, len(e) // 3)
    return [onset, offset, active.mean(), np.mean(e - floor), u[np.argmax(e)], slope, a2,
            np.mean(e >= e.max() - 3), e[third - 1] - e[0], e[-1] - e[-third], floor]


def main():
    co = fe.cohort()
    rec = co.recordings
    per_spot = np.full((len(co.ids), 4, len(ENVS), len(DESC), 2), np.nan)
    excess_med = np.full((len(co.ids), 4), -np.inf)
    pos = {pid: i for i, pid in enumerate(co.ids)}
    acc = {}
    for r in range(len(rec)):
        x, fs = sf.read(rec.loc[r, "wav_relpath"], dtype="float32")
        marks = pd.read_csv(rec.loc[r, "tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
        t, envs = envelopes(x, fs)
        key = (pos[rec.loc[r, "patient_id"]], SPOTS.index(rec.loc[r, "location"]))
        for b in beats_from_marks(marks):
            if b[0] < t[0] or b[3] > t[-1]:
                continue
            row = []
            for name in ENVS:
                d = beat_descriptors(t, envs[name], b)
                if d is None:
                    break
                row.append(d)
            if len(row) == len(ENVS):
                acc.setdefault(key, []).append(row)
        if r % 300 == 0:
            print("recordings", r, "of", len(rec), flush=True)
    for (i, s), rows in acc.items():
        a = np.array(rows)  # beats x envs x 11
        q25, med, q75 = np.percentile(a, [25, 50, 75], axis=0)
        per_spot[i, s, :, :11, 0] = med
        per_spot[i, s, :, :11, 1] = q75 - q25
        per_spot[i, s, :, 11, 0] = np.log1p(len(rows))
        per_spot[i, s, :, 11, 1] = 0.0
        excess_med[i, s] = med[0, 3]
    loudest = np.argmax(excess_med, axis=1)
    loud_copy = per_spot[np.arange(len(co.ids)), loudest]
    X = np.concatenate([per_spot.reshape(len(co.ids), -1), loud_copy.reshape(len(co.ids), -1)], axis=1)
    names = [f"{sp}_{en}_{d}_{st}" for sp in SPOTS + ["loudest"] for en in ENVS for d in DESC for st in ["med", "iqr"]]
    # a spot with no usable beat gets the column mean later (training children only), marked here as NaN
    os.makedirs("results/experiments/round4", exist_ok=True)
    np.savez("results/experiments/round4/envelope_features.npz", X=X.astype("float32"), names=np.array(names),
             ids=co.ids)
    print("shape", X.shape, "nan share", np.isnan(X).mean().round(4))


if __name__ == "__main__":
    main()
