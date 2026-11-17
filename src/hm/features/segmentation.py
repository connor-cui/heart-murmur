"""Automatic S1/S2 localisation from audio alone (no expert annotation, no training).

Why: the baseline and model use S1 onsets from CirCor's expert-checked .tsv files, which a deployed
system would not have. `alignment: auto` replaces them with this detector, so results can be reported
for a fully automatic system. It is a simple, transparent method, not the state of the art
(Springer's HSMM is the usual reference); its job is to be honest and reproducible.

Method:
  1. band-pass 25-150 Hz (S1/S2 energy; below most murmur energy), Hilbert envelope, low-pass 8 Hz,
     downsample to 100 Hz
  2. heart period from the envelope autocorrelation, searched over 0.27-1.5 s (40-220 bpm)
  3. prominent envelope peaks at least 0.15 s apart = candidate heart sounds
  4. label alternate peaks S1/S2: choose the parity whose S1->S2 gaps are closest to the expected
     systole for this heart period (~0.4*sqrt(period), a Bazett-type relation). "Systole is shorter
     than diastole" fails at high heart rates, which are common in children.
Uses only the recording itself, so it is safe before splitting.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

ENV_FS = 100


def envelope(x: np.ndarray, fs: int) -> np.ndarray:
    sos = butter(4, [25, min(150, fs / 2 - 1)], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x)
    env = np.abs(hilbert(y))
    sos_lp = butter(2, 8, btype="low", fs=fs, output="sos")
    env = sosfiltfilt(sos_lp, env)
    step = fs // ENV_FS
    env = env[::step]
    return (env - env.mean()) / (env.std() + 1e-9)


def heart_period(env: np.ndarray) -> float:
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    lo, hi = int(0.27 * ENV_FS), min(int(1.5 * ENV_FS), len(ac) - 1)
    if hi <= lo:
        return 0.6
    # The S1-S1 period is the strongest autocorrelation peak in the plausible range.
    return (lo + int(np.argmax(ac[lo:hi]))) / ENV_FS


def detect_s1_s2(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (s1_onsets_s, s2_onsets_s, period_s)."""
    env = envelope(x, fs)
    period = heart_period(env)
    peaks, _ = find_peaks(env, distance=max(1, int(0.15 * ENV_FS)), prominence=0.5)
    if len(peaks) < 3:
        return peaks / ENV_FS, np.array([]), period
    t = peaks / ENV_FS
    gaps = np.diff(t)
    even, odd = gaps[0::2], gaps[1::2]  # gaps that start at peaks 0,2,4,... vs 1,3,5,...
    sys_expected = float(np.clip(0.4 * np.sqrt(period), 0.2, 0.42))
    e_err, o_err = np.median(np.abs(even - sys_expected)), np.median(np.abs(odd - sys_expected))
    s1_parity = 0 if e_err <= o_err else 1
    if abs(e_err - o_err) < 0.1 * sys_expected:
        # Interval cue indecisive (systole ~ diastole): fall back to the spectral cue. S1 has relatively
        # more energy below 60 Hz than S2 (S2 is shorter and higher-pitched).
        lf = _low_freq_ratio(x, fs, t)
        s1_parity = 0 if np.mean(lf[0::2]) >= np.mean(lf[1::2]) else 1
    # Onset = a little before the envelope peak (heart sounds last ~0.1 s; the peak is mid-sound).
    onsets = np.clip(t - 0.03, 0, None)
    return onsets[s1_parity::2], onsets[1 - s1_parity::2], period


def _low_freq_ratio(x, fs, peak_times, half=0.05):
    """Energy(25-60 Hz) / Energy(60-150 Hz) in a +-50 ms window around each peak."""
    lo = sosfiltfilt(butter(4, [25, 60], btype="band", fs=fs, output="sos"), x)
    hi = sosfiltfilt(butter(4, [60, 150], btype="band", fs=fs, output="sos"), x)
    out = []
    for tp in peak_times:
        a, b = max(0, int((tp - half) * fs)), min(len(x), int((tp + half) * fs))
        out.append(np.sum(lo[a:b] ** 2) / (np.sum(hi[a:b] ** 2) + 1e-12))
    return np.asarray(out)


def auto_s1_onsets(x: np.ndarray, fs: int) -> np.ndarray:
    return detect_s1_s2(x, fs)[0]


def onset_agreement(pred: np.ndarray, ref: np.ndarray, tol: float = 0.06) -> dict:
    """Greedy one-to-one matching of predicted vs reference S1 onsets within +-tol seconds."""
    used = np.zeros(len(ref), bool)
    tp = 0
    for p in pred:
        if len(ref) == 0:
            break
        d = np.abs(ref - p)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            tp += 1
    prec = tp / len(pred) if len(pred) else 0.0
    rec = tp / len(ref) if len(ref) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "n_pred": int(len(pred)), "n_ref": int(len(ref)), "precision": prec, "recall": rec, "f1": f1}
