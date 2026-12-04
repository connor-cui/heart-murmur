"""(Claude, overnight run) Per-recording front ends for the D46 grid, computed once per segmentation source.

Only per-recording, unsupervised transforms happen here (no labels, nothing fitted), so computing them once for
all recordings is leakage-free. The D42 finder marks are already cross-fitted per partition (finder_marks.py).

A "source" is <segmenter>__<clean-up>:
  segmenter : expert (oracle: the experts' .tsv marks) | plain_<partition> (D42 trained finder) |
              wiener_<partition> (finder trained and run on Wiener-denoised sound) | fixed (fixed 0.8 s windows,
              no heartbeat alignment: negative control)
  clean-up  : none | trim (drop the first and last 1 s, Schmidt spike removal) |
              fdenoise (Wiener-denoise the FEATURE input: negative control)

Per recording it saves (B8 = the project's 8 bands 25-2,000 Hz; P9 = Potes' 9 bands 25-400 Hz;
H11 = P9 + 400-800 + 800-2,000 Hz; bins 26 = 3/12/3/8 per S1/systole/S2/diastole, 12 = 2/5/2/3, 4 = 1/1/1/1):
  b8_26_mediqr  the exact C-simple 835-vector (checked against the expert cache)
  b8_26_pct     10th/50th/90th percentile over beats + the 3 scalars
  b8_26_trim    20% trimmed mean + IQR + the 3 scalars
  b8_12_mediqr, b8_4_mediqr, p9_26_mediqr, h11_26_mediqr
  mfcc_state    13 MFCCs per state (26 mel filters 25-2,000 Hz), mean over a state's frames, median over beats (52)
  stats         durations (median, IQR of S1, systole, S2, diastole, beat), 3 duration ratios,
                skewness and kurtosis of the signal in each state (median over beats)  (21)
  env_sys, env_dia  log-energy envelope in 4 bands resampled to 32 points per beat, median over beats (128 each)
  beats_b8_26   the per-beat (2, 8, 26) matrices, for beat pooling (MIL) and the beat bootstrap
Run:  python code/analysis/overnight/grid/frontend_extract.py <source> [workers]
Out:  data/interim/overnight/frontend/<source>.npz
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft
from scipy.stats import kurtosis, skew, trim_mean
from scipy.fft import dct

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, Cohort, atomic_savez  # noqa: E402
from heart_murmur.methods.features.heartbeat_cycle_features import (  # noqa: E402
    PHASES, CycleConfig, _bin_phase, _plausible, band_energy_db, beat_matrices, beats_from_tsv, recording_vector)

CFG = CycleConfig()
B8 = CFG.bands
P9 = ((25, 45), (45, 65), (65, 85), (85, 105), (105, 125), (125, 150), (150, 200), (200, 300), (300, 400))
H11 = P9 + ((400, 800), (800, 2000))
BINS = {26: {"S1": 3, "systole": 12, "S2": 3, "diastole": 8},
        12: {"S1": 2, "systole": 5, "S2": 2, "diastole": 3},
        4: {"S1": 1, "systole": 1, "S2": 1, "diastole": 1}}
ENV_BANDS = ((25, 150), (150, 400), (400, 800), (800, 2000))
OUT = f"{INTERIM}/frontend"


# ------------------------------------------------------------------ segmentation and clean-up
def fixed_beats(duration):
    out, a = [], 0.2
    while a + 0.8 <= duration - 0.2:
        out.append({"S1": (a, a + 0.08), "systole": (a + 0.08, a + 0.32), "S2": (a + 0.32, a + 0.40),
                    "diastole": (a + 0.40, a + 0.80)})
        a += 0.8
    return out


def remove_spikes(x, fs):
    """Schmidt et al. (2010) spike removal: 500 ms windows; while a window's max |x| is above 3x the median
    window max, zero the spike from the zero-crossing before to the zero-crossing after its peak."""
    x = np.array(x, dtype="float64")
    w = fs // 2
    n = len(x) // w
    if n < 3:
        return x
    for _ in range(50):
        frames = x[: n * w].reshape(n, w)
        maa = np.abs(frames).max(1)
        if maa.max() <= 3 * np.median(maa):
            break
        i = int(np.argmax(maa))
        seg = frames[i]
        pk = int(np.argmax(np.abs(seg)))
        zc = np.flatnonzero(np.diff(np.signbit(seg).astype(int)) != 0)
        before = zc[zc < pk]
        after = zc[zc >= pk]
        a = before[-1] + 1 if len(before) else 0
        b = after[0] + 1 if len(after) else w
        x[i * w + a: i * w + b] = 0.0
    return x


def load_marks(segmenter):
    path = f"{INTERIM}/marks/{segmenter}.csv.gz"
    m = pd.read_csv(path)
    return {rid: g[["start", "end", "label"]].reset_index(drop=True) for rid, g in m.groupby("recording_id")}


# ------------------------------------------------------------------ features
def padded_energy(x, fs, bands):
    """Band energy (dB) from a zero-padded STFT (nfft 640, 6.25 Hz bin spacing) so 20 Hz-wide bands are not empty;
    same 40 ms window, 5 ms hop and pre-processing as the project's band_energy_db."""
    x = sosfiltfilt(butter(4, CFG.highpass_hz, btype="high", fs=fs, output="sos"), x)
    peak = np.max(np.abs(x))
    x = x / peak if peak > 0 else x
    f, t, Z = stft(x, fs=fs, nperseg=CFG.n_fft, noverlap=CFG.n_fft - CFG.hop, nfft=640, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    E = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in bands])
    return t, 10 * np.log10(E + 1e-10), f, P, x


def mel_filterbank(f, n_mels=26, lo=25.0, hi=2000.0):
    mel = lambda h: 2595 * np.log10(1 + h / 700)  # noqa: E731
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = imel(np.linspace(mel(lo), mel(hi), n_mels + 2))
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        a, c, b = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((f - a) / (c - a), (b - f) / (b - c)), 0, None)
    return fb


def matrices(t, E, beats, bins):
    cfg = CycleConfig(bins=bins)
    return beat_matrices(t, E, beats, cfg)


def aggregate(mats, beats, cfg_bins, kind, n_bands=8):
    cfg = CycleConfig(bins=cfg_bins)
    n_bins = sum(cfg_bins.values())
    if len(mats) == 0:
        size = {"mediqr": 2, "pct": 3, "trim": 2}[kind] * 2 * n_bands * n_bins
        return np.zeros(size + 3, dtype="float32")
    if kind == "mediqr":
        return recording_vector(mats, beats, cfg)[0]
    vec_scal = recording_vector(mats, beats, cfg)[0][-3:]
    if kind == "pct":
        q = np.percentile(mats, [10, 50, 90], axis=0)
        return np.concatenate([q.ravel(), vec_scal]).astype("float32")
    if kind == "trim":
        q25, q75 = np.percentile(mats, [25, 75], axis=0)
        return np.concatenate([trim_mean(mats, 0.2, axis=0).ravel(), (q75 - q25).ravel(), vec_scal]).astype("float32")
    raise ValueError(kind)


def state_frames(t, beat, phase):
    a, b = beat[phase]
    return (t >= a) & (t < b)


def per_recording(x, fs, beats, minimal=False):
    """All per-recording front-end arrays for one recording (see module docstring). minimal=True computes only what
    the grid's cells read from segmenter / clean-up sources other than the base ones (b8_26 median+IQR, per-state MFCC,
    per-state statistics); the arrays it does compute are identical to the full mode's."""
    out = {}
    t, E = band_energy_db(x, fs, CFG)
    m26 = beat_matrices(t, E, beats, CFG)
    out["b8_26_mediqr"] = recording_vector(m26, beats, CFG)[0]
    if minimal:
        t2, E9, f2, P2, xn = padded_energy(x, fs, H11)
        return _mfcc_stats(out, t, t2, f2, P2, xn, fs, beats, m26, minimal=True)
    out["b8_26_pct"] = aggregate(m26, beats, BINS[26], "pct") if len(m26) else np.zeros(3 * 416 + 3, "float32")
    out["b8_26_trim"] = aggregate(m26, beats, BINS[26], "trim") if len(m26) else np.zeros(835, "float32")
    out["b8_12_mediqr"] = aggregate(matrices(t, E, beats, BINS[12]), beats, BINS[12], "mediqr")
    out["b8_4_mediqr"] = aggregate(matrices(t, E, beats, BINS[4]), beats, BINS[4], "mediqr")
    t2, E9, f2, P2, xn = padded_energy(x, fs, H11)
    out["p9_26_mediqr"] = aggregate(matrices(t2, E9[:9], beats, BINS[26]), beats, BINS[26], "mediqr", 9)
    out["h11_26_mediqr"] = aggregate(matrices(t2, E9, beats, BINS[26]), beats, BINS[26], "mediqr", 11)
    return _mfcc_stats(out, t, t2, f2, P2, xn, fs, beats, m26, minimal=False)


def _mfcc_stats(out, t, t2, f2, P2, xn, fs, beats, m26, minimal):
    # MFCC per state
    fb = mel_filterbank(f2)
    mfcc = dct(np.log(fb @ P2 + 1e-10), type=2, axis=0, norm="ortho")[:13]   # (13, frames)
    good = [b for b in beats if _plausible(b, CFG) and b["S1"][0] >= t[0] and b["diastole"][1] <= t[-1]]
    per_beat_mfcc, per_beat_stats, env_s, env_d = [], [], [], []
    xs = np.arange(len(xn)) / fs
    envE = np.stack([10 * np.log10(P2[(f2 >= lo) & (f2 < hi)].sum(0) + 1e-10) for lo, hi in ENV_BANDS])
    for b in good:
        row = []
        for p in PHASES:
            m = state_frames(t2, b, p)
            row.append(mfcc[:, m].mean(1) if m.any() else mfcc[:, np.argmin(np.abs(t2 - np.mean(b[p])))])
        per_beat_mfcc.append(np.stack(row))
        st = []
        for p in PHASES:
            seg = xn[(xs >= b[p][0]) & (xs < b[p][1])]
            st += [skew(seg) if len(seg) > 3 else 0.0, kurtosis(seg) if len(seg) > 3 else 0.0]
        per_beat_stats.append(st)
        for name, store in ([] if minimal else (("systole", env_s), ("diastole", env_d))):
            m = state_frames(t2, b, name)
            seg = envE[:, m] if m.sum() >= 2 else envE[:, [np.argmin(np.abs(t2 - np.mean(b[name])))] * 2]
            grid = np.linspace(0, 1, 32)
            src = np.linspace(0, 1, seg.shape[1])
            store.append(np.stack([np.interp(grid, src, s) for s in seg]))
    if good:
        out["mfcc_state"] = np.median(np.stack(per_beat_mfcc), 0).ravel().astype("float32")
        d = np.array([[b[p][1] - b[p][0] for p in PHASES] + [b["diastole"][1] - b["S1"][0]] for b in good])
        q25, med, q75 = np.percentile(d, [25, 50, 75], axis=0)
        ratios = [np.median(d[:, 1] / d[:, 4]), np.median(d[:, 3] / d[:, 4]), np.median(d[:, 1] / d[:, 3])]
        out["stats"] = np.concatenate([med, q75 - q25, ratios, np.nan_to_num(np.median(np.array(per_beat_stats), 0))]
                                      ).astype("float32")
        if not minimal:
            out["env_sys"] = np.median(np.stack(env_s), 0).ravel().astype("float32")
            out["env_dia"] = np.median(np.stack(env_d), 0).ravel().astype("float32")
    else:
        out["mfcc_state"] = np.zeros(52, "float32")
        out["stats"] = np.zeros(21, "float32")
        if not minimal:
            out["env_sys"] = np.zeros(128, "float32")
            out["env_dia"] = np.zeros(128, "float32")
    out["beats_b8_26"] = m26.astype("float32")
    out["beat_dur"] = np.array([[b["diastole"][1] - b["S1"][0],
                                 (b["systole"][1] - b["systole"][0]) / max(1e-6, b["diastole"][1] - b["S1"][0])]
                                for b in good], dtype="float32").reshape(-1, 2)
    out["n_beats"] = np.array(len(m26))
    return out


def _work(args):
    source, rows = args[0], args[1]
    minimal = len(args) > 2 and args[2]
    seg, clean = source.split("__")
    marks = load_marks(seg) if seg.startswith(("plain_", "wiener_")) else None
    res = []
    for r in rows:
        x, fs = sf.read(r["wav_relpath"], dtype="float32")
        if seg == "expert":
            beats = beats_from_tsv(pd.read_csv(r["tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"]))
        elif seg == "fixed":
            beats = fixed_beats(len(x) / fs)
        else:
            mk = marks.get(r["recording_id"])
            beats = beats_from_tsv(mk) if mk is not None else []
        if clean == "trim":
            x = remove_spikes(x[fs: len(x) - fs], fs)
            beats = [{p: (a - 1.0, b - 1.0) for p, (a, b) in bt.items()} for bt in beats]
            beats = [bt for bt in beats if bt["S1"][0] >= 0 and bt["diastole"][1] <= len(x) / fs]
        elif clean == "fdenoise":
            from finder_marks import wiener_denoise
            x = wiener_denoise(x, fs)
        elif clean != "none":
            raise ValueError(clean)
        res.append((r["recording_id"], per_recording(x, fs, beats, minimal)))
    return res


def extract(source, workers=2, minimal=False):
    t0 = time.time()
    rec = Cohort().recordings
    rows = rec.to_dict("records")
    chunks = [(source, rows[i::workers], minimal) for i in range(workers)]
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(_work, chunks):
            results.extend(part)
    order = {rid: i for i, rid in enumerate(rec.recording_id)}
    results.sort(key=lambda r: order[r[0]])
    arrays = {"recording_id": np.array([r[0] for r in results])}
    vec_keys = [k for k in results[0][1] if k not in ("beats_b8_26", "beat_dur", "n_beats")]
    for k in vec_keys:
        arrays[k] = np.stack([r[1][k] for r in results]).astype("float32")
    arrays["n_beats"] = np.array([int(r[1]["n_beats"]) for r in results])
    arrays["beats_b8_26"] = np.concatenate([r[1]["beats_b8_26"].reshape(-1, 2, 8, 26) for r in results])
    arrays["beat_offsets"] = np.concatenate([[0], np.cumsum([len(r[1]["beats_b8_26"]) for r in results])])
    arrays["beat_dur"] = np.concatenate([r[1]["beat_dur"] for r in results])
    arrays["beat_dur_offsets"] = np.concatenate([[0], np.cumsum([len(r[1]["beat_dur"]) for r in results])])
    atomic_savez(f"{OUT}/{source}.npz", **arrays)
    msg = f"{source}: {len(results)} recordings, median beats {np.median(arrays['n_beats'])}, " \
          f"{round((time.time() - t0) / 60, 1)} min"
    if source == "expert__none":
        meta = pd.read_csv("data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv")
        X = np.load("data/interim/cycle/cycle_fefd1bf6d6e44cff.npz")["X"]
        row = dict(zip(meta.recording_id, range(len(meta))))
        same = np.mean([np.array_equal(X[row[r]], v) for r, v in zip(arrays["recording_id"], arrays["b8_26_mediqr"])])
        msg += f" | identical to the expert C-simple cache: {same:.4f}"
    if source.startswith("plain_") and source.endswith("__none"):
        p = source.split("__")[0].replace("plain_", "")
        d42 = f"data/interim/cycle/cycle_trained_{p}"
        if os.path.exists(d42 + ".npz"):
            meta = pd.read_csv(d42 + ".meta.csv")
            X = np.load(d42 + ".npz")["X"]
            row = dict(zip(meta.recording_id, range(len(meta))))
            same = np.mean([np.array_equal(X[row[r]], v) for r, v in zip(arrays["recording_id"], arrays["b8_26_mediqr"])])
            msg += f" | identical to the D42 cache: {same:.4f}"
    print(msg, flush=True)


if __name__ == "__main__":
    extract(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2, minimal="--minimal" in sys.argv)
