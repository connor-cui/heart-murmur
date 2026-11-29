"""Cardiac-cycle-synchronous features (D29): where in the heartbeat the sound energy sits.

Why: mean-pooling a 10.24 s AST embedding throws away *when* within systole a murmur occurs and how it
rises or falls, which is exactly what murmur timing (early/mid/holo) and shape (decrescendo/diamond/
plateau) describe. Here every heartbeat is cut into its four phases (S1, systole, S2, diastole), each
phase is time-normalised into a fixed number of bins, and the log energy in 8 frequency bands is
measured per bin. A recording is summarised by the median and IQR of these beat matrices across beats.

Two views of each bin:
  - "abs": dB relative to the recording's peak (the recording is peak-normalised), and
  - "rel": dB relative to the mean energy of the same beat's S1 and S2 bins in the same band, a
    murmur-to-heart-sound ratio that is closer to how loudness is judged at the bedside.

Input is the 4 kHz recording high-passed at 20 Hz only (not the 20-750 Hz band used elsewhere), so
energy up to 2 kHz is kept. Segmentation is either the expert .tsv (annotation-assisted, as M already
is for chunk alignment) or the automatic detector in `heart_murmur.methods.features.heartbeat_detector`.

Uses only the recording itself, so it is safe before splitting; features are cached by a hash key.
Run (FULL mode): PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.methods.features.heartbeat_cycle_features --segmentation expert
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, stft

from heart_murmur.methods.features.audio_cleaning import load_wav
from heart_murmur.methods.features.mfcc_features import select_recordings
from heart_murmur.methods.features.heartbeat_detector import SEG_CODE_VERSION, detect_s1_s2
from heart_murmur.support.paths_and_helpers import DATASET_VERSION, INTERIM, WORKSPACE, sha256_json

CYCLE_CODE_VERSION = "cycle-v1"
PHASES = ("S1", "systole", "S2", "diastole")
TSV_STATE = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}


@dataclass
class CycleConfig:
    segmentation: str = "expert"       # "expert" (.tsv, annotation-assisted) | "auto" (heart_murmur.methods.features.heartbeat_detector)
    fs: int = 4000
    highpass_hz: float = 20.0
    n_fft: int = 160                   # 40 ms window at 4 kHz (25 Hz resolution)
    hop: int = 20                      # 5 ms hop
    bands: tuple = ((25, 80), (80, 150), (150, 250), (250, 400), (400, 600), (600, 900), (900, 1400), (1400, 2000))
    bins: dict = field(default_factory=lambda: {"S1": 3, "systole": 12, "S2": 3, "diastole": 8})
    systole_s: tuple = (0.05, 0.6)     # plausible durations; beats outside are dropped
    diastole_s: tuple = (0.05, 1.6)
    auto_s1_len: float = 0.10          # auto segmentation: S1 / S2 durations from their onsets
    auto_s2_len: float = 0.08

    def as_dict(self):
        d = asdict(self)
        d["bands"] = [list(b) for b in self.bands]
        return d

    @property
    def n_bins(self) -> int:
        return sum(self.bins[p] for p in PHASES)

    @property
    def dim(self) -> int:
        # 2 views (abs, rel) x bands x bins x 2 stats (median, IQR) + 3 scalars
        return 2 * len(self.bands) * self.n_bins * 2 + 3


# ----------------------------------------------------------------------------- segmentation -> beats
def beats_from_tsv(seg: pd.DataFrame) -> list[dict]:
    """Complete beats S1 -> systole -> S2 -> diastole, in order and contiguous, from an expert .tsv."""
    # The expert file marks each stretch of sound as S1, systole, S2 or diastole (1-4).
    # A full beat is four marks in a row, in that order, with no gaps between them.
    rows = seg[seg["label"].isin(TSV_STATE)].reset_index(drop=True)
    out = []
    for i in range(len(rows) - 3):
        lab = rows.loc[i : i + 3, "label"].tolist()
        if lab != [1, 2, 3, 4]:
            continue
        r = rows.loc[i : i + 3]
        if not np.allclose(r["start"].to_numpy()[1:], r["end"].to_numpy()[:-1], atol=0.03):
            continue  # a gap (unannotated stretch) inside the beat
        out.append({p: (float(a), float(b)) for p, a, b in zip(PHASES, r["start"], r["end"])})
    return out


def beats_from_auto(x: np.ndarray, fs: int, cfg: CycleConfig) -> list[dict]:
    """Beats from the automatic detector: S1 onset, S2 onset, next S1 onset."""
    s1, s2, _ = detect_s1_s2(x, fs)
    s1, s2 = np.sort(s1), np.sort(s2)
    out = []
    for a, nxt in zip(s1[:-1], s1[1:]):
        mid = s2[(s2 > a) & (s2 < nxt)]
        if len(mid) != 1:
            continue
        b = float(mid[0])
        out.append({"S1": (a, a + cfg.auto_s1_len), "systole": (a + cfg.auto_s1_len, b),
                    "S2": (b, b + cfg.auto_s2_len), "diastole": (b + cfg.auto_s2_len, float(nxt))})
    return out


def _plausible(beat: dict, cfg: CycleConfig) -> bool:
    sy = beat["systole"][1] - beat["systole"][0]
    di = beat["diastole"][1] - beat["diastole"][0]
    return cfg.systole_s[0] <= sy <= cfg.systole_s[1] and cfg.diastole_s[0] <= di <= cfg.diastole_s[1]


# ----------------------------------------------------------------------------- features
def band_energy_db(x: np.ndarray, fs: int, cfg: CycleConfig) -> tuple[np.ndarray, np.ndarray]:
    """(frame_times_s, (n_bands, n_frames) dB) from a 20 Hz high-passed, peak-normalised signal."""
    # Frequency cleaning: remove rumble below 20 Hz (body movement, stethoscope handling).
    # filtfilt runs the filter forward and backward, so sounds are not shifted in time.
    x = sosfiltfilt(butter(4, cfg.highpass_hz, btype="high", fs=fs, output="sos"), x)
    # Scale so the loudest point is 1. Removes differences in how hard the stethoscope was pressed.
    peak = np.max(np.abs(x))
    x = x / peak if peak > 0 else x
    # Short-time Fourier transform: cut the sound into 40 ms windows every 5 ms and find
    # how much of each frequency is in each window.
    f, t, Z = stft(x, fs=fs, nperseg=cfg.n_fft, noverlap=cfg.n_fft - cfg.hop, boundary=None, padded=False)
    P = np.abs(Z) ** 2  # power (energy) at each frequency, per window
    # Add up the power inside each of the 8 frequency bands, from 25-80 Hz up to 1400-2000 Hz.
    E = np.stack([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in cfg.bands])
    # Convert to decibels (log scale), which matches how loudness is heard.
    return t, 10 * np.log10(E + 1e-10)


def _bin_phase(t: np.ndarray, E: np.ndarray, a: float, b: float, n: int) -> np.ndarray:
    """Mean energy in n equal sub-intervals of [a, b]; empty bins take the nearest frame."""
    # Split one phase (e.g. systole) into n equal slices. Slices stretch with the beat, so bin 6
    # of systole means "the middle of systole" for a fast or a slow heart alike.
    edges = np.linspace(a, b, n + 1)
    out = np.empty((E.shape[0], n))
    for i in range(n):
        m = (t >= edges[i]) & (t < edges[i + 1])
        out[:, i] = E[:, m].mean(1) if m.any() else E[:, np.argmin(np.abs(t - 0.5 * (edges[i] + edges[i + 1])))]
    return out


def beat_matrices(t: np.ndarray, E: np.ndarray, beats: list[dict], cfg: CycleConfig) -> np.ndarray:
    """(n_beats, 2, n_bands, n_bins): [abs dB, dB relative to the beat's S1/S2 energy]."""
    mats = []
    for bt in beats:
        # Skip beats with impossible timings (likely a marking error) or that run off the recording.
        if not _plausible(bt, cfg) or bt["S1"][0] < t[0] or bt["diastole"][1] > t[-1]:
            continue
        # Turn one beat into a grid of 8 bands x 26 bins: S1 (3 bins), systole (12), S2 (3), diastole (8).
        parts = [_bin_phase(t, E, *bt[p], cfg.bins[p]) for p in PHASES]
        absm = np.concatenate(parts, axis=1)
        # Average loudness of the two heart sounds (S1 "lub" and S2 "dub") in each band.
        hs = np.concatenate([parts[0], parts[2]], axis=1).mean(1, keepdims=True)  # S1 + S2 bins, per band
        # Keep two views: absolute loudness, and loudness compared with this beat's heart sounds
        # (in dB, subtracting = dividing). The second is closer to how a doctor judges a murmur.
        mats.append(np.stack([absm, absm - hs]))
    return np.asarray(mats) if mats else np.zeros((0, 2, len(cfg.bands), cfg.n_bins))


def recording_vector(mats: np.ndarray, beats: list[dict], cfg: CycleConfig) -> tuple[np.ndarray, int]:
    """Median and IQR across beats, flattened, plus [log1p(n_beats), median beat s, median systole fraction]."""
    n = len(mats)
    if n == 0:
        return np.zeros(cfg.dim, dtype="float32"), 0
    # Summarise all beats of the recording: the median is the typical beat (one noisy beat can't
    # pull it), and the IQR (75th - 25th percentile) is how much the beats vary.
    q25, med, q75 = np.percentile(mats, [25, 50, 75], axis=0)
    good = [b for b in beats if _plausible(b, cfg)]
    dur = np.array([b["diastole"][1] - b["S1"][0] for b in good])
    sysf = np.array([(b["systole"][1] - b["systole"][0]) / max(1e-6, b["diastole"][1] - b["S1"][0]) for b in good])
    # Three extra numbers: how many beats, typical beat length, and what share of the beat is systole.
    scal = [np.log1p(n), float(np.median(dur)), float(np.median(sysf))]
    # Flatten into one row of 835 numbers for this recording (one chest spot).
    return np.concatenate([med.ravel(), (q75 - q25).ravel(), scal]).astype("float32"), n


def features_for_signal(x: np.ndarray, fs: int, beats: list[dict], cfg: CycleConfig) -> tuple[np.ndarray, int]:
    t, E = band_energy_db(x, fs, cfg)
    return recording_vector(beat_matrices(t, E, beats, cfg), beats, cfg)


def _one(r: dict, cfg: CycleConfig):
    x, fs = load_wav(r["wav_relpath"])
    if fs != cfg.fs:
        raise ValueError(f"{r['recording_id']}: fs {fs} != {cfg.fs}")
    if cfg.segmentation == "expert":
        seg = pd.read_csv(WORKSPACE / r["tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
        beats = beats_from_tsv(seg)
    elif cfg.segmentation == "auto":
        beats = beats_from_auto(x, fs, cfg)
    else:
        raise ValueError(cfg.segmentation)
    return features_for_signal(x, fs, beats, cfg)


# ----------------------------------------------------------------------------- cache
def cache_key(rec_ids, cfg: CycleConfig) -> str:
    return sha256_json({"dataset": DATASET_VERSION, "cycle": cfg.as_dict(), "code": CYCLE_CODE_VERSION,
                        "seg": SEG_CODE_VERSION if cfg.segmentation == "auto" else None,
                        "recordings": sorted(rec_ids)})[:16]


def load_or_build(recordings: pd.DataFrame, cfg: CycleConfig = CycleConfig(), workers: int = 2):
    """-> (meta DataFrame [recording_id, patient_id, location, n_beats], (n_rec, dim) float32, key)."""
    key = cache_key(recordings["recording_id"].tolist(), cfg)
    base = INTERIM / "cycle" / f"cycle_{key}"
    if base.with_suffix(".npz").exists():
        return pd.read_csv(base.with_suffix(".meta.csv")), np.load(base.with_suffix(".npz"))["X"], key
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = recordings.to_dict("records")
    if workers > 1:
        from joblib import Parallel, delayed

        res = Parallel(n_jobs=workers)(delayed(_one)(r, cfg) for r in rows)
    else:
        res = [_one(r, cfg) for r in rows]
    X = np.stack([v for v, _ in res])
    meta = pd.DataFrame({"recording_id": [r["recording_id"] for r in rows], "patient_id": [r["patient_id"] for r in rows],
                         "location": [r["location"] for r in rows], "n_beats": [n for _, n in res]})
    np.savez_compressed(base.with_suffix(".npz"), X=X)
    meta.to_csv(base.with_suffix(".meta.csv"), index=False)
    (base.with_suffix(".manifest.json")).write_text(json.dumps(
        {"cache_key": key, "dataset_version": DATASET_VERSION, "code_version": CYCLE_CODE_VERSION, "config": cfg.as_dict(),
         "n_recordings": len(meta), "dim": int(X.shape[1]), "recordings_without_beats": int((meta["n_beats"] == 0).sum()),
         "median_beats": float(meta["n_beats"].median()), "seconds": round(time.time() - t0, 1),
         "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    return meta, X, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-patients", type=int, default=20, help="PREPARATION MODE: keep <= 20. 0 = all.")
    ap.add_argument("--segmentation", default="expert", choices=["expert", "auto"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    meta, X, key = load_or_build(select_recordings(a.max_patients), CycleConfig(segmentation=a.segmentation), a.workers)
    print("cache", key, "X", X.shape, "recordings without beats", int((meta["n_beats"] == 0).sum()),
          "median beats", float(meta["n_beats"].median()))


if __name__ == "__main__":
    main()
