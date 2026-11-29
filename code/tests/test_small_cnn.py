"""D31 small CNN: per-recording targets and a tiny end-to-end train/embed pass."""
import numpy as np
import pandas as pd

from heart_murmur.methods.features.small_cnn import CNNConfig, SmallCNN, embed_all, recording_targets, train_fold


def _pat():
    return pd.DataFrame({"patient_id": [1, 2, 3], "Murmur": ["Present", "Absent", "Unknown"],
                         "Murmur locations": ["TV+MV", np.nan, np.nan],
                         **{f"y_{t}_B": [c, np.nan, np.nan] for t, c in
                            [("grading", "Soft"), ("timing", "Holo"), ("shape", "Plateau"), ("pitch", "Low"), ("quality", "Harsh")]}})


def test_recording_targets_only_where_heard():
    meta = pd.DataFrame({"patient_id": [1, 1, 2, 3], "location": ["AV", "TV", "MV", "PV"]})
    T = recording_targets(meta, _pat())
    assert T["audible"].tolist() == [0, 1, 0, -1]
    assert T["timing"].tolist() == [-1, 2, -1, -1]  # attribute label only at the spot where it is heard (Holo = 2)


def test_tiny_train_and_embed():
    cfg = CNNConfig(max_epochs=2, patience=1, batch_size=4, threads=1)
    rng = np.random.default_rng(0)
    n, L = 8, 300
    frames = rng.normal(size=(n * L, cfg.n_mels)).astype("float16")
    meta = pd.DataFrame({"patient_id": [1, 1, 2, 2, 3, 3, 1, 2], "location": ["AV", "TV"] * 4,
                         "start": np.arange(n) * L, "n_frames": [L] * n})
    T = recording_targets(meta, _pat())
    net, mu, sd, ep = train_fold(meta, frames, T, np.arange(6), np.arange(6, 8), cfg, log=lambda *a: None)
    E = embed_all(net, meta, frames, mu, sd, cfg)
    assert E.shape == (n, cfg.emb_dim) and np.isfinite(E).all() and ep >= 1
    assert sum(p.numel() for p in SmallCNN(cfg, {"grading": 2}).parameters()) < 200_000
