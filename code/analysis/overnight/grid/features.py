"""(Claude, overnight run) Turn a cell's front-end spec into per-child arrays.

X has shape (children, 4 spots, p): each spot's vector is the mean over that spot's primary recordings, exactly as
model_c_probabilities.py builds it (a missing spot stays all zeros). Spot aggregation happens later, inside the
fitted pipeline, because one level (audibility weighting) is fitted on training children.
"""
import os

import numpy as np

from common import INTERIM, SPOTS, Cohort

_FRONT = {}
_COHORT = None


def cohort():
    global _COHORT
    if _COHORT is None:
        _COHORT = Cohort()
    return _COHORT


def source_name(spec, partition):
    seg = spec["seg"]
    if seg in ("plain", "wiener"):
        seg = f"{seg}_{partition}"
    return f"{seg}__{spec.get('clean', 'none')}"


def front(source):
    if source not in _FRONT:
        if len(_FRONT) >= 2:          # keep memory small: at most two sources loaded
            _FRONT.pop(next(iter(_FRONT)))
        path = f"{INTERIM}/frontend/{source}.npz"
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        _FRONT[source] = np.load(path)   # lazy: an array is read only when a cell asks for it (speed only)
    return _FRONT[source]


def recording_matrix(spec, partition):
    """(n_recordings, p) per-recording vectors for the spec's layout, beat aggregation and added families."""
    agg = spec.get("agg", "mediqr")
    layout = spec.get("layout", "b8_26")
    src = source_name(spec, partition)
    cache = {"expert__none": "data/interim/cycle/cycle_fefd1bf6d6e44cff",
             f"plain_{partition}__none": f"data/interim/cycle/cycle_trained_{partition}"}.get(src)
    if (layout, agg, spec.get("family", "none")) == ("b8_26", "mediqr", "none") and cache and \
            not os.path.exists(f"{INTERIM}/frontend/{src}.npz") and os.path.exists(cache + ".npz"):
        # the base front end is byte-identical to these D29/D42 caches (checked by frontend_extract.py)
        import pandas as pd
        return np.load(cache + ".npz")["X"].astype("float32"), pd.read_csv(cache + ".meta.csv")["recording_id"].to_numpy()
    f = front(src)
    base_key = f"{layout}_{agg if agg != 'mil' else 'mediqr'}"
    parts = [f[base_key]]
    fam = spec.get("family", "none")
    for name in ([] if fam == "none" else fam.split("+")):
        if name in ("mfcc", "stats"):
            parts.append(f[{"mfcc": "mfcc_state", "stats": "stats"}[name]])
        elif name in ("catch22", "scatter", "envpca"):
            parts.append(extra_family(name, f, source_name(spec, partition)))
        else:
            raise ValueError(name)
    return np.hstack(parts).astype("float32"), f["recording_id"]


def extra_family(name, f, source):
    """Families computed from the stored systolic / diastolic envelopes (once per source, cached)."""
    path = f"{INTERIM}/frontend/{source}.{name}.npy"
    if os.path.exists(path):
        return np.load(path)
    if name == "catch22":
        import pycatch22
        rows = []
        for es, ed in zip(f["env_sys"], f["env_dia"]):
            v = []
            for env in (es.reshape(4, 32), ed.reshape(4, 32)):
                for band in env:
                    v += pycatch22.catch22_all(band.astype(float).tolist())["values"]
            rows.append(v)
        out = np.nan_to_num(np.array(rows, dtype="float32"))
    elif name == "envpca":
        out = np.hstack([f["env_sys"], f["env_dia"]]).astype("float32")   # PCA is fitted per fold (spotpca)
    elif name == "scatter":
        import scipy.special as _sp
        if not hasattr(_sp, "sph_harm"):   # kymatio 0.3 imports sph_harm (3-D only); removed in scipy >= 1.17
            _sp.sph_harm = lambda m, n, theta, phi: _sp.sph_harm_y(n, m, phi, theta)
        from kymatio.numpy import Scattering1D
        S = Scattering1D(J=4, shape=32, Q=2)
        rows = []
        for es in f["env_sys"]:
            env = es.reshape(4, 32).astype("float64")
            rows.append(np.log1p(np.abs(S(env - env.mean(1, keepdims=True))).mean(-1)).ravel())
        out = np.array(rows, dtype="float32")
    else:
        raise ValueError(name)
    tmp = path + ".tmp.npy"
    np.save(tmp, out)
    os.replace(tmp, path)
    return out


def child_tensor(spec, partition):
    """(children, 4, p) float32."""
    R, rec_ids = recording_matrix(spec, partition)
    co = cohort()
    pos = {r: i for i, r in enumerate(rec_ids)}
    rec = co.recordings
    rows_of = [pos[r] for r in rec.recording_id]
    R = R[rows_of]                       # cohort recording order
    X = np.zeros((len(co.ids), 4, R.shape[1]), dtype="float32")
    for i, spots in enumerate(co.spot_rows()):
        for s in range(4):
            if len(spots[s]):
                X[i, s] = R[spots[s]].mean(axis=0)
    return X


def child_beats(spec, partition):
    """Per-beat instances for MIL: (n_beats, 416 + 4 spot one-hot) and the child index of each beat."""
    f = front(source_name(spec, partition))
    co = cohort()
    pos = {r: i for i, r in enumerate(f["recording_id"])}
    off = f["beat_offsets"]
    B = f["beats_b8_26"]
    feats, child = [], []
    for i, spots in enumerate(co.spot_rows()):
        for s in range(4):
            for r in spots[s]:
                j = pos[co.recordings.recording_id.iloc[r]]
                b = B[off[j]:off[j + 1]].reshape(-1, 416)
                if len(b):
                    oh = np.zeros((len(b), 4), dtype="float32")
                    oh[:, s] = 1
                    feats.append(np.hstack([b, oh]))
                    child.append(np.full(len(b), i))
    return np.vstack(feats).astype("float32"), np.concatenate(child)


def bootstrap_tensors(spec, partition, K=5, seed=0):
    """K beat-bootstrap copies of the base (b8_26, median+IQR+3 scalars) child tensor: in every recording, beats
    are drawn with replacement and the recording vector is recomputed (common random numbers: the draw depends
    only on the recording's position, the copy number and the seed). Added families are copied unchanged."""
    f = front(source_name(spec, partition))
    co = cohort()
    R, rec_ids = recording_matrix(spec, partition)
    off, B = f["beat_offsets"], f["beats_b8_26"]
    doff, D = f["beat_dur_offsets"], f["beat_dur"]
    out = []
    for k in range(K):
        Rk = R.copy()
        for j in range(len(rec_ids)):
            b = B[off[j]:off[j + 1]]
            n = len(b)
            if n == 0:
                continue
            rng = np.random.default_rng([seed, k, j])
            pick = rng.integers(0, n, n)
            q25, med, q75 = np.percentile(b[pick], [25, 50, 75], axis=0)
            d = D[doff[j]:doff[j + 1]]
            dp = d[pick % len(d)] if len(d) else np.zeros((1, 2))
            scal = [np.log1p(n), float(np.median(dp[:, 0])), float(np.median(dp[:, 1]))]
            Rk[j, :835] = np.concatenate([med.ravel(), (q75 - q25).ravel(), scal])
        pos = {r: i for i, r in enumerate(rec_ids)}
        Rk = Rk[[pos[r] for r in co.recordings.recording_id]]
        X = np.zeros((len(co.ids), 4, R.shape[1]), dtype="float32")
        for i, spots in enumerate(co.spot_rows()):
            for s in range(4):
                if len(spots[s]):
                    X[i, s] = Rk[spots[s]].mean(axis=0)
        out.append(X)
    return out


def heard_at(co=None):
    """(children, 4) 1 if the murmur is heard at that spot (CirCor 'Murmur locations'), else 0."""
    co = co or cohort()
    out = np.zeros((len(co.ids), 4), dtype=int)
    for i, loc in enumerate(co.patients["Murmur locations"].fillna("").astype(str)):
        for s, name in enumerate(SPOTS):
            out[i, s] = int(name in loc.split("+"))
    return out
