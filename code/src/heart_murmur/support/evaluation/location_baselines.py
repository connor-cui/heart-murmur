"""Simple baselines for the most-audible-location target (H2 comparisons).

- majority: the most common annotated location in the outer-TRAINING patients of each fold
- energy:   the recorded spot with the highest band-passed RMS (no training at all)
Both are evaluated on the same patients as the model's location head and attention argmax.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from heart_murmur.methods.features.audio_cleaning import AudioConfig, load_wav, preprocess
from heart_murmur.support.paths_and_helpers import SPOTS


def majority_per_fold(pat: pd.DataFrame, folds: pd.Series) -> pd.Series:
    """patient_id -> predicted location, using only other folds' annotations."""
    lab = pat.set_index("patient_id")["y_most_audible"].dropna()
    out = {}
    for k in sorted(folds.unique()):
        train_lab = lab[lab.index.map(folds) != k]
        maj = train_lab.value_counts().idxmax()
        for p in folds.index[folds == k]:
            out[p] = maj
    return pd.Series(out)


def rms_energy(recordings: pd.DataFrame, acfg: AudioConfig = AudioConfig()) -> pd.DataFrame:
    """Band-passed RMS per recording, BEFORE peak normalisation (peak-normalised audio would hide level).

    Caveat: absolute level depends on stethoscope pressure and gain, so this is a weak baseline.
    """
    rows = []
    raw_cfg = AudioConfig(**{**acfg.as_dict()})
    for r in recordings.itertuples():
        x, fs = load_wav(r.wav_relpath)
        from scipy.signal import butter, sosfiltfilt

        sos = butter(raw_cfg.filter_order, [raw_cfg.band_lo, raw_cfg.band_hi], btype="band", fs=fs, output="sos")
        y = sosfiltfilt(sos, x)
        rows.append({"patient_id": r.patient_id, "location": r.location, "rms": float(np.sqrt(np.mean(y ** 2)))})
    return pd.DataFrame(rows)


def energy_prediction(rms: pd.DataFrame) -> pd.Series:
    rms = rms[rms["location"].isin(SPOTS)]
    per_spot = rms.groupby(["patient_id", "location"])["rms"].mean().reset_index()
    idx = per_spot.groupby("patient_id")["rms"].idxmax()
    return per_spot.loc[idx].set_index("patient_id")["location"]
