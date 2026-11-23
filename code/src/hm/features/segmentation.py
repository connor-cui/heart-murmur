"""Automatic S1/S2 localisation from audio alone (no expert annotation, no training).

Why: the baseline and model use S1 onsets from CirCor's expert-checked .tsv files, which a deployed
system would not have. `alignment: auto` replaces them with this detector, so results can be reported
for a fully automatic system. It is a simple, transparent method, not the state of the art
(Springer's HSMM is the usual reference); its job is to be honest and reproducible.

Method:
  1. band-pass 25-150 Hz (S1/S2 energy; below most murmur energy), Hilbert envelope, low-pass 8 Hz,
     downsample to 100 Hz
  2. heart period from the envelope autocorrelation, searched over 0.27-1.5 s (40-220 bpm)
  3. prominent envelope peaks at least 0.25*period (0.08-0.15 s) apart = candidate heart sounds
  4. classify each gap as systole / diastole (closest to the expected systole ~0.4*sqrt(period), a
     Bazett-type relation, or to period - systole) or as a full cycle (missed sound). Runs of sounds
     between full-cycle gaps alternate S1/S2, and each run's parity is chosen by its own gaps, or by
     the spectral cue (S1 has more energy below 60 Hz) when systole ~ diastole. "Systole is shorter
     than diastole" fails at high heart rates, which are common in children.
Uses only the recording itself, so it is safe before splitting.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

ENV_FS = 100
SEG_CODE_VERSION = "seg-v2-local-parity"  # part of feature cache keys when alignment="auto"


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
    """Return (s1_onsets_s, s2_onsets_s, period_s).

    Labels are decided LOCALLY (review 3): each gap between neighbouring sounds is classified as
    systole, diastole or a full cycle (a missed sound), and votes S1/S2 for its two end points.
    Runs of sounds separated by full-cycle/odd gaps are labelled independently, so one missed or
    extra sound no longer flips every later label.
    """
    env = envelope(x, fs)
    period = heart_period(env)
    min_gap = float(np.clip(0.25 * period, 0.08, 0.15))  # high heart rates have short diastoles
    peaks, _ = find_peaks(env, distance=max(1, int(min_gap * ENV_FS)), prominence=0.5)
    if len(peaks) < 3:
        return peaks / ENV_FS, np.array([]), period
    t = peaks / ENV_FS
    gaps = np.diff(t)
    sys_exp = float(np.clip(0.4 * np.sqrt(period), 0.2, 0.42))
    dia_exp = max(period - sys_exp, 0.05)
    lf = _low_freq_ratio(x, fs, t)
    interval_informative = abs(sys_exp - dia_exp) >= 0.06

    # Split into runs at gaps that are neither systole nor diastole (missed or extra sounds).
    kind = []
    for g in gaps:
        errs = {"sys": abs(g - sys_exp), "dia": abs(g - dia_exp), "cycle": abs(g - period)}
        k = min(errs, key=errs.get)
        if k != "cycle" and errs[k] > 0.35 * min(sys_exp, dia_exp) + 0.04:
            k = "other"
        kind.append(k)
    runs, cur = [], [0]
    for i, k in enumerate(kind):
        if k in ("cycle", "other"):
            runs.append(cur)
            cur = [i + 1]
        else:
            cur.append(i + 1)
    runs.append(cur)

    is_s1 = np.zeros(len(t), bool)
    for run in runs:
        idx = np.array(run)
        if len(idx) == 1:
            is_s1[idx[0]] = lf[idx[0]] >= np.median(lf)  # isolated sound: spectral cue only
            continue
        # Within a run sounds alternate; pick the parity that best explains its gaps (and spectrum).
        score = 0.0  # > 0 favours "first sound of the run is S1"
        if interval_informative:
            for j in range(len(idx) - 1):
                g = t[idx[j + 1]] - t[idx[j]]
                vote = abs(g - dia_exp) - abs(g - sys_exp)  # > 0: looks like systole
                score += vote if j % 2 == 0 else -vote
        else:
            score = float(np.mean(lf[idx[0::2]]) - np.mean(lf[idx[1::2]]))
        first_is_s1 = score >= 0
        for j, i in enumerate(idx):
            is_s1[i] = (j % 2 == 0) == first_is_s1
    # Onset = a little before the envelope peak (heart sounds last ~0.1 s; the peak is mid-sound).
    onsets = np.clip(t - 0.03, 0, None)
    return onsets[is_s1], onsets[~is_s1], period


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
