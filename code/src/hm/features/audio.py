"""Recording-level audio operations and segment selection.

Everything in this file works on ONE recording at a time and uses no labels and no statistics
from other patients, so it is safe to run before splitting (it cannot leak test information).
Anything that is *fitted* (scalers, PCA, class weights, models) lives elsewhere and is only ever
fitted on training-fold patients.

Segment selection is ANNOTATION-ASSISTED: S1 onsets come from CirCor's expert-validated .tsv
segmentation files (label 1 = S1). A deployed system would need an automatic segmenter instead.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from hm.utils import WORKSPACE


@dataclass(frozen=True)
class AudioConfig:
    target_fs: int = 4000          # keep native rate for MFCC baseline
    band_lo: float = 20.0          # Hz; Nogueira companion paper (arXiv 2608.21499): 20-750 Hz Butterworth
    band_hi: float = 750.0
    filter_order: int = 4
    segment_s: float = 3.0         # representative segment length (paper: 3 s, S1-aligned)
    selection: str = "kmeans"      # "kmeans" (paper) | "medoid" | "first" | "max_energy"
    alignment: str = "s1"          # "s1" = expert S1 onsets (annotation-assisted) | "auto" = detected S1
                                   # (hm.features.segmentation, audio only) | "none" = no alignment
    hop_s: float = 1.0             # window step for alignment="none"

    def as_dict(self):
        return asdict(self)


def load_wav(relpath: str) -> tuple[np.ndarray, int]:
    x, fs = sf.read(WORKSPACE / relpath, dtype="float32", always_2d=False)
    return x, fs


def preprocess(x: np.ndarray, fs: int, cfg: AudioConfig) -> tuple[np.ndarray, int]:
    # Change the sample rate if a model needs a different one (the recordings are 4000 per second).
    if fs != cfg.target_fs:
        g = np.gcd(fs, cfg.target_fs)
        x = resample_poly(x, cfg.target_fs // g, fs // g).astype("float32")
        fs = cfg.target_fs
    # Frequency cleaning (band-pass, 20-750 Hz): keep the heart-sound range, removing low rumble
    # and higher-pitched noise. Run forward and backward so nothing shifts in time.
    if cfg.band_lo > 0 or cfg.band_hi < fs / 2:
        sos = butter(cfg.filter_order, [cfg.band_lo, min(cfg.band_hi, fs / 2 - 1)], btype="band", fs=fs, output="sos")
        x = sosfiltfilt(sos, x).astype("float32")
    # Per-recording amplitude normalisation: uses only this recording, so no leakage.
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak
    return x, fs


def s1_onsets(tsv_relpath: str) -> np.ndarray:
    seg = pd.read_csv(WORKSPACE / tsv_relpath, sep="\t", header=None, names=["start", "end", "label"])
    return seg.loc[seg["label"] == 1, "start"].to_numpy(dtype=float)


def candidate_segments(x: np.ndarray, fs: int, onsets_s: np.ndarray, seg_s: float) -> list[tuple[int, int]]:
    """All full-length windows starting at an annotated S1 onset."""
    L = int(round(seg_s * fs))
    out = []
    for t in onsets_s:
        a = int(round(t * fs))
        if a >= 0 and a + L <= len(x):
            out.append((a, a + L))
    return out


def pick_segment(x, fs, cands, featurize, how: str):
    """Choose ONE representative segment per recording.

    'medoid': the candidate whose feature vector is closest to the median of all candidates of
    the same recording — a cheap stand-in for clustering-based selection that discards
    noisy/atypical beats. Uses only this recording's own audio.
    """
    if not cands:
        return None, None
    if how == "first" or len(cands) == 1:
        a, b = cands[0]
        return (a, b), featurize(x[a:b])
    feats = np.stack([featurize(x[a:b]) for a, b in cands])
    if how == "kmeans":
        i = _kmeans_representative(feats)
        return cands[i], feats[i]
    if how == "max_energy":
        i = int(np.argmax([np.sum(x[a:b] ** 2) for a, b in cands]))
    elif how == "medoid":
        z = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
        i = int(np.argmin(np.linalg.norm(z - np.median(z, axis=0), axis=1)))
    else:
        raise ValueError(how)
    return cands[i], feats[i]


def _kmeans_representative(feats: np.ndarray, k_max: int = 6, seed: int = 0) -> int:
    """Nogueira et al. procedure: K-means over a recording's candidate segments, K chosen by
    silhouette, keep the largest cluster, return the segment closest to its centroid.
    k_max and the feature space for clustering are NOT given in the paper (declared choices)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
    n = len(z)
    if n < 3:
        return 0
    best_k, best_s, best_lab, best_km = 1, -np.inf, np.zeros(n, int), None
    for k in range(2, min(k_max, n - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
        if len(set(km.labels_)) < 2:
            continue
        s = silhouette_score(z, km.labels_)
        if s > best_s:
            best_k, best_s, best_lab, best_km = k, s, km.labels_, km
    if best_km is None:
        centre = z.mean(0)
        return int(np.argmin(np.linalg.norm(z - centre, axis=1)))
    big = np.bincount(best_lab).argmax()
    members = np.flatnonzero(best_lab == big)
    d = np.linalg.norm(z[members] - best_km.cluster_centers_[big], axis=1)
    return int(members[np.argmin(d)])


def windows_for_recording(x, fs, tsv_relpath, cfg: AudioConfig) -> list[tuple[int, int]]:
    """Candidate windows: S1-aligned (annotation-assisted) or a plain sliding grid (audio only).

    The "none" option uses no annotation at all, so results from it describe a system that could run
    on a new recording without an expert segmentation."""
    if cfg.alignment == "s1":
        return candidate_segments(x, fs, s1_onsets(tsv_relpath), cfg.segment_s)
    if cfg.alignment == "auto":
        from hm.features.segmentation import auto_s1_onsets

        return candidate_segments(x, fs, auto_s1_onsets(x, fs), cfg.segment_s)
    if cfg.alignment == "none":
        L, step = int(round(cfg.segment_s * fs)), int(round(cfg.hop_s * fs))
        return [(a, a + L) for a in range(0, len(x) - L + 1, step)]
    raise ValueError(cfg.alignment)


def fallback_segment(x, fs, seg_s):
    """Used only when a recording has no annotated S1 inside a full window: take the centre."""
    L = int(round(seg_s * fs))
    if len(x) <= L:
        return (0, len(x))
    a = (len(x) - L) // 2
    return (a, a + L)
