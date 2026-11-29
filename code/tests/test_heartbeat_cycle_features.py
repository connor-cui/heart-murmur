"""Cycle-synchronous features (D29) put energy in the right phase bins, on a signal with a known answer."""
import numpy as np
import pandas as pd

from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, band_energy_db, beat_matrices, beats_from_tsv, features_for_signal

FS = 4000


def _signal(early_murmur: bool, n_beats=8, period=0.6, sys_s=0.22, seed=0):
    """Clicks at S1 and S2 (60 Hz tone bursts) plus band noise in the first or second half of systole."""
    rng = np.random.default_rng(seed)
    x = 0.001 * rng.standard_normal(int(FS * (n_beats * period + 0.5)))
    rows = []
    for k in range(n_beats):
        s1 = 0.2 + k * period
        sy_a, s2 = s1 + 0.08, s1 + 0.08 + sys_s
        s2_end = s2 + 0.07
        for on in (s1, s2):
            i = int(on * FS)
            tt = np.arange(int(0.06 * FS)) / FS
            x[i : i + len(tt)] += np.sin(2 * np.pi * 60 * tt) * np.hanning(len(tt))
        a, b = (sy_a, sy_a + sys_s / 2) if early_murmur else (sy_a + sys_s / 2, s2)
        i, j = int(a * FS), int(b * FS)
        noise = rng.standard_normal(j - i)
        spec = np.fft.rfft(noise)
        f = np.fft.rfftfreq(len(noise), 1 / FS)
        spec[(f < 250) | (f > 400)] = 0
        x[i:j] += 0.3 * np.fft.irfft(spec, len(noise)) / np.std(np.fft.irfft(spec, len(noise)))
        rows += [(s1, sy_a, 1), (sy_a, s2, 2), (s2, s2_end, 3), (s2_end, s1 + period, 4)]
    return x.astype("float32"), pd.DataFrame(rows, columns=["start", "end", "label"])


def _systole_profile(early):
    cfg = CycleConfig()
    x, seg = _signal(early)
    beats = beats_from_tsv(seg)
    t, E = band_energy_db(x, FS, cfg)
    mats = beat_matrices(t, E, beats, cfg)
    band = [i for i, (lo, hi) in enumerate(cfg.bands) if lo == 250][0]
    s0 = cfg.bins["S1"]
    sys = np.median(mats[:, 1, band, s0 : s0 + cfg.bins["systole"]], axis=0)  # "rel" view
    return beats, mats, sys


def test_beats_parsed_and_early_murmur_sits_in_early_systole():
    beats, mats, sys = _systole_profile(early=True)
    assert len(beats) >= 7 and mats.shape[0] == len(beats)
    half = len(sys) // 2
    assert sys[:half].mean() > sys[half:].mean() + 10  # at least 10 dB more energy early than late


def test_late_murmur_sits_in_late_systole():
    _, _, sys = _systole_profile(early=False)
    half = len(sys) // 2
    assert sys[half:].mean() > sys[:half].mean() + 10


def test_vector_shape_and_implausible_beats_dropped():
    cfg = CycleConfig()
    x, seg = _signal(True)
    v, n = features_for_signal(x, FS, beats_from_tsv(seg), cfg)
    assert v.shape == (cfg.dim,) and np.isfinite(v).all() and n >= 7
    bad = [{"S1": (0.2, 0.28), "systole": (0.28, 0.29), "S2": (0.29, 0.36), "diastole": (0.36, 0.8)}]  # 10 ms systole
    v0, n0 = features_for_signal(x, FS, bad, cfg)
    assert n0 == 0 and not v0.any()


def test_gap_inside_beat_is_rejected():
    seg = pd.DataFrame([(0.0, 0.1, 1), (0.1, 0.3, 2), (0.5, 0.6, 3), (0.6, 0.9, 4)], columns=["start", "end", "label"])
    assert beats_from_tsv(seg) == []
