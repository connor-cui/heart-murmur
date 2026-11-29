"""Small heart-sound CNN trained from scratch at 4 kHz, one model per outer fold (D31).

Why: the 2022 PhysioNet Challenge murmur leaders were small log-mel CNNs trained from scratch on heart
sounds, not frozen general-audio encoders. This module trains such a CNN at the RECORDING level and then
uses its penultimate layer as the per-spot embedding for the unchanged multi-spot back end.

Leakage rule: the CNN used to embed outer fold k is trained only on the training children of fold k
(all cohorts, child-grouped folds from data/splits*/), with early stopping on that training set's inner
fold 0. Test-fold recordings are only ever embedded, never trained on.

Per-recording targets (training only):
  - audible: murmur heard at this spot ('Murmur locations'); Absent patients -> 0; Unknown -> masked
  - for audible recordings only: the patient's Formulation-B attribute classes (murmur-only classes).
    This avoids copying a patient's label to spots where the murmur was not heard.

Run (FULL mode): PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.methods.features.small_cnn --max-patients 0
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from heart_murmur.support.data.labels import CLASSES_B, TASKS
from heart_murmur.methods.features.audio_cleaning import load_wav
from heart_murmur.methods.features.mfcc_features import select_recordings
from heart_murmur.support.paths_and_helpers import DATASET_VERSION, INTERIM, PROCESSED, SPLIT_TAG, SPLITS, sha256_json

CNN_CODE_VERSION = "cnn-v1"


@dataclass
class CNNConfig:
    fs: int = 4000
    highpass_hz: float = 20.0
    n_fft: int = 256          # 64 ms
    hop: int = 64             # 16 ms
    n_mels: int = 64
    fmin: float = 25.0
    fmax: float = 2000.0
    crop_s: float = 4.0
    emb_hop_s: float = 2.0
    channels: tuple = (64, 64, 96, 128)   # 1-D conv channels over time; the 64 mel bands are the input channels
    kernels: tuple = (5, 5, 5, 3)
    emb_dim: int = 64
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 30
    patience: int = 5
    spec_t: int = 20          # SpecAugment: max time-mask width (frames)
    spec_f: int = 8           # max frequency-mask width (bands)
    aud_weight: float = 1.0
    seed: int = 0
    threads: int = 4          # fastest setting measured on this CPU

    def as_dict(self):
        d = asdict(self)
        d["channels"] = list(self.channels)
        d["kernels"] = list(self.kernels)
        return d

    @property
    def crop_frames(self) -> int:
        return int(round(self.crop_s * self.fs / self.hop))


# ----------------------------------------------------------------------------- log-mel cache
def logmel(x: np.ndarray, cfg: CNNConfig) -> np.ndarray:
    """(n_mels, frames) dB of a 20 Hz high-passed, peak-normalised 4 kHz signal."""
    import librosa
    from scipy.signal import butter, sosfiltfilt

    x = sosfiltfilt(butter(4, cfg.highpass_hz, btype="high", fs=cfg.fs, output="sos"), x)
    peak = np.max(np.abs(x))
    x = x / peak if peak > 0 else x
    S = librosa.feature.melspectrogram(y=x.astype("float32"), sr=cfg.fs, n_fft=cfg.n_fft, hop_length=cfg.hop,
                                       n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax, power=2.0)
    return (10 * np.log10(S + 1e-10)).astype("float32")


def logmel_cache(recordings: pd.DataFrame, cfg: CNNConfig):
    """-> (meta [recording_id, patient_id, location, start, n_frames], (frames_total, n_mels) float16, key)."""
    spec = {k: v for k, v in cfg.as_dict().items() if k in ("fs", "highpass_hz", "n_fft", "hop", "n_mels", "fmin", "fmax")}
    key = sha256_json({"dataset": DATASET_VERSION, "logmel": spec, "code": CNN_CODE_VERSION,
                       "recordings": sorted(recordings["recording_id"])})[:16]
    base = INTERIM / "cnn" / f"logmel_{key}"
    if base.with_suffix(".npy").exists():
        return pd.read_csv(base.with_suffix(".meta.csv")), np.load(base.with_suffix(".npy"), mmap_mode="r"), key
    base.parent.mkdir(parents=True, exist_ok=True)
    mats, rows, start = [], [], 0
    for r in recordings.to_dict("records"):
        x, fs = load_wav(r["wav_relpath"])
        if fs != cfg.fs:
            raise ValueError(f"{r['recording_id']}: fs {fs}")
        L = logmel(x, cfg).T.astype("float16")
        mats.append(L)
        rows.append({"recording_id": r["recording_id"], "patient_id": r["patient_id"], "location": r["location"],
                     "start": start, "n_frames": len(L)})
        start += len(L)
    np.save(base.with_suffix(".npy"), np.concatenate(mats))
    meta = pd.DataFrame(rows)
    meta.to_csv(base.with_suffix(".meta.csv"), index=False)
    return meta, np.load(base.with_suffix(".npy"), mmap_mode="r"), key


# ----------------------------------------------------------------------------- model
class SmallCNN(nn.Module):
    """1-D CNN over time with the mel bands as input channels (D31 amendment: 2-D convolutions were
    too slow on this CPU). 4 blocks of conv-BN-ReLU with max-pool(2) between, then mean+max over time
    -> embedding -> heads. After 3 poolings one step is 128 ms."""

    def __init__(self, cfg: CNNConfig, task_sizes: dict[str, int]):
        super().__init__()
        layers, cin = [], cfg.n_mels
        for i, (c, k) in enumerate(zip(cfg.channels, cfg.kernels)):
            layers += [nn.Conv1d(cin, c, k, padding=k // 2, bias=False), nn.BatchNorm1d(c), nn.ReLU()]
            if i < len(cfg.channels) - 1:
                layers.append(nn.MaxPool1d(2))
            cin = c
        self.body = nn.Sequential(*layers)
        self.emb = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(2 * cin, cfg.emb_dim), nn.ReLU())
        self.audible = nn.Linear(cfg.emb_dim, 1)
        self.heads = nn.ModuleDict({t: nn.Linear(cfg.emb_dim, k) for t, k in task_sizes.items()})

    def embed(self, x):  # x: (B, n_mels, T)
        h = self.body(x)                                # (B, C, T')
        return self.emb(torch.cat([h.mean(-1), h.amax(-1)], 1))

    def forward(self, x):
        e = self.embed(x)
        return {"audible": self.audible(e).squeeze(-1), **{t: h(e) for t, h in self.heads.items()}}


# ----------------------------------------------------------------------------- targets
def recording_targets(meta: pd.DataFrame, pat: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-recording targets; -1 = masked. Attribute targets only where the murmur is heard at that spot."""
    p = pat.set_index("patient_id")
    aud = np.full(len(meta), -1, dtype=int)
    for i, (pid, loc) in enumerate(zip(meta["patient_id"], meta["location"])):
        mur, locs = p.at[pid, "Murmur"], p.at[pid, "Murmur locations"]
        if mur == "Absent":
            aud[i] = 0
        elif mur == "Present" and isinstance(locs, str):
            aud[i] = int(loc in set(locs.split("+")))
    T = {"audible": aud}
    for t in TASKS:
        y = meta["patient_id"].map(p[f"y_{t}_B"]).map({c: j for j, c in enumerate(CLASSES_B[t])}).fillna(-1).astype(int).to_numpy()
        T[t] = np.where(aud == 1, y, -1)
    return T


def _class_weights(y, k):
    y = y[y >= 0]
    c = np.bincount(y, minlength=k).astype(float)
    return torch.tensor(np.where(c > 0, len(y) / (k * np.maximum(c, 1)), 0.0), dtype=torch.float32)


# ----------------------------------------------------------------------------- training
class _Crops:
    """Random crops (training) of fold-standardised log-mel recordings."""

    def __init__(self, meta, frames, idx, mu, sd, cfg, rng):
        self.meta, self.frames, self.idx, self.mu, self.sd, self.cfg, self.rng = meta, frames, idx, mu, sd, cfg, rng

    def crop(self, i, train=True):
        r = self.meta.iloc[i]
        n, L = int(r["n_frames"]), self.cfg.crop_frames
        a = int(self.rng.integers(0, max(1, n - L + 1))) if train else max(0, (n - L) // 2)
        x = np.asarray(self.frames[r["start"] + a : r["start"] + min(n, a + L)], dtype="float32")
        if len(x) < L:
            x = np.pad(x, ((0, L - len(x)), (0, 0)), mode="wrap") if len(x) else np.zeros((L, self.cfg.n_mels), "float32")
        x = ((x - self.mu) / self.sd).T
        if train:
            for size, axis in ((self.cfg.spec_t, 1), (self.cfg.spec_f, 0)):
                w = int(self.rng.integers(0, size + 1))
                s = int(self.rng.integers(0, max(1, x.shape[axis] - w)))
                if axis == 1:
                    x[:, s : s + w] = 0.0
                else:
                    x[s : s + w, :] = 0.0
        return x

    def batch(self, ids, train=True):
        return torch.tensor(np.stack([self.crop(i, train) for i in ids]))


def _loss(net, xb, ids, T, W):
    out = net(xb)
    a = torch.tensor(T["audible"][ids])
    keep = a >= 0
    loss = F.binary_cross_entropy_with_logits(out["audible"][keep], a[keep].float(), pos_weight=W["audible"]) if keep.any() else 0.0
    for t in TASKS:
        y = torch.tensor(T[t][ids])
        k = y >= 0
        if k.any():
            loss = loss + F.cross_entropy(out[t][k], y[k], weight=W[t])
    return loss


def train_fold(meta, frames, T, tr_idx, va_idx, cfg: CNNConfig, log=print):
    """Train on recordings tr_idx, early-stop on va_idx (mean validation loss over centre crops)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(cfg.threads)
    # fold-fitted per-band standardisation (training recordings only)
    sample = np.concatenate([np.asarray(frames[r.start : r.start + r.n_frames : 4], dtype="float32")
                             for r in meta.iloc[tr_idx].itertuples()])
    mu, sd = sample.mean(0), sample.std(0) + 1e-3
    W = {t: _class_weights(T[t][tr_idx], len(CLASSES_B[t])) for t in TASKS}
    a = T["audible"][tr_idx]
    W["audible"] = torch.tensor(float((a == 0).sum()) / max(1, int((a == 1).sum())))
    net = SmallCNN(cfg, {t: len(CLASSES_B[t]) for t in TASKS})
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    data = _Crops(meta, frames, tr_idx, mu, sd, cfg, rng)
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    for ep in range(cfg.max_epochs):
        t0 = time.time()
        net.train()
        perm = rng.permutation(tr_idx)
        for b in range(0, len(perm), cfg.batch_size):
            ids = perm[b : b + cfg.batch_size]
            opt.zero_grad()
            l = _loss(net, data.batch(ids, True), ids, T, W)
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = [float(_loss(net, data.batch(va_idx[b : b + 64], False), va_idx[b : b + 64], T, W)) for b in range(0, len(va_idx), 64)]
        v = float(np.mean(vl))
        log(f"  epoch {ep + 1} val_loss={v:.4f} sec={time.time() - t0:.0f}")
        if v < best - 1e-4:
            best, best_state, bad, best_ep = v, {k: x.clone() for k, x in net.state_dict().items()}, 0, ep + 1
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best_state)
    return net.eval(), mu, sd, best_ep


@torch.no_grad()
def embed_all(net, meta, frames, mu, sd, cfg: CNNConfig) -> np.ndarray:
    """Penultimate-layer embedding of every recording: mean over 4 s windows with a 2 s hop."""
    L, H = cfg.crop_frames, int(round(cfg.emb_hop_s * cfg.fs / cfg.hop))
    out = np.zeros((len(meta), cfg.emb_dim), dtype="float32")
    for i, r in enumerate(meta.itertuples()):
        x = (np.asarray(frames[r.start : r.start + r.n_frames], dtype="float32") - mu) / sd
        if len(x) < L:
            x = np.pad(x, ((0, L - len(x)), (0, 0)), mode="wrap") if len(x) else np.zeros((L, cfg.n_mels), "float32")
        wins = np.stack([x[s : s + L].T for s in range(0, len(x) - L + 1, H)])
        out[i] = net.embed(torch.tensor(wins)).mean(0).numpy()
    return out


# ----------------------------------------------------------------------------- per-fold embeddings
def fold_embeddings(recordings: pd.DataFrame, cfg: CNNConfig = CNNConfig(), log=print):
    """-> (meta, (n_folds, n_rec, emb_dim) float32, key). Fold k's embeddings come from a CNN that never saw
    fold k's children. Cached per partition (data/splits or data/splits_<tag>)."""
    meta, frames, mkey = logmel_cache(recordings, cfg)
    pat = pd.read_csv(PROCESSED / "patients.csv")
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    split_meta = json.loads((SPLITS / "splits_meta.json").read_text())
    key = sha256_json({"logmel": mkey, "cnn": cfg.as_dict(), "code": CNN_CODE_VERSION, "split": SPLIT_TAG or "primary",
                       "split_seed": split_meta.get("seed")})[:16]
    base = INTERIM / "cnn" / f"cnnemb_{key}"
    if base.with_suffix(".npz").exists():
        return meta, np.load(base.with_suffix(".npz"))["emb"], key
    T = recording_targets(meta, pat)
    f = meta["patient_id"].map(folds).to_numpy()
    n_folds = int(folds.max()) + 1
    E = np.zeros((n_folds, len(meta), cfg.emb_dim), dtype="float32")
    info = []
    for k in range(n_folds):
        t0 = time.time()
        inn = inner[(inner["outer_fold"] == k) & (inner["inner_fold"] == 0)]["patient_id"]
        va_mask = meta["patient_id"].isin(set(inn)).to_numpy()
        tr_idx = np.flatnonzero((f != k) & ~va_mask)
        va_idx = np.flatnonzero((f != k) & va_mask)
        assert not set(meta["patient_id"].iloc[tr_idx]) & set(meta["patient_id"][f == k]), "test patient in CNN training"
        log(f"fold {k}: train recordings {len(tr_idx)}, val {len(va_idx)}, test {(f == k).sum()}")
        net, mu, sd, ep = train_fold(meta, frames, T, tr_idx, va_idx, cfg, log)
        E[k] = embed_all(net, meta, frames, mu, sd, cfg)
        info.append({"fold": k, "best_epoch": ep, "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
                     "minutes": round((time.time() - t0) / 60, 1)})
        log(f"fold {k} done: best_epoch={ep} minutes={info[-1]['minutes']}")
    np.savez_compressed(base.with_suffix(".npz"), emb=E)
    base.with_suffix(".manifest.json").write_text(json.dumps(
        {"cache_key": key, "logmel_key": mkey, "split": SPLIT_TAG or "primary", "config": cfg.as_dict(),
         "code_version": CNN_CODE_VERSION, "folds": info, "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    return meta, E, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-patients", type=int, default=20, help="PREPARATION MODE: keep <= 20. 0 = all.")
    ap.add_argument("--logmel-only", action="store_true")
    a = ap.parse_args()
    rec = select_recordings(a.max_patients)
    if a.logmel_only:
        meta, frames, key = logmel_cache(rec, CNNConfig())
        print("logmel", key, frames.shape)
        return
    meta, E, key = fold_embeddings(rec)
    print("cnn embeddings", key, E.shape)


if __name__ == "__main__":
    main()
