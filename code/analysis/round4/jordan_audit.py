"""D59: the Jordan regurgitation dataset (Fraiwan et al., Mendeley Data 10.17632/jfbdvjw6sf.1) next to CirCor.

100 patients x 4 spots (A, P, T, M), Littmann 3200 at 4 kHz, the stethoscope CirCor used. One folder per finding at
that spot: N (normal), MR, TR, AR (mitral, tricuspid, aortic regurgitation), ME (metal valve, left out).

  features   C-simple's 835 features per recording, same steps as outside_features.py (trained finder, D45).
  domain     as outside_audit2.py: AUROC for telling CirCor spot vectors from Jordan recordings, raw (L2 LR, C = 0.1)
             and after per-source z-scoring (gradient-boosted trees); per-spot raw AUROC; band loudness.
  transfer   D45's recording-level models (trained on CirCor only, fixed settings) score every Jordan recording.
             p_murmur = mean over the four attributes of 1 - P(Normal). AUROC regurgitation vs normal recordings, 95%
             interval from a patient bootstrap (2,000 draws, seed 0). Share of MR/TR recordings predicted Holo,
             Plateau, Blowing (the textbook pattern for both) next to the same shares in normal recordings.
Writes data/external/datasets/jordan_regurg/jordan_features.npz (local only) and results/tables/round4/jordan_*.csv.
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis")
sys.path.insert(0, f"{ROOT}/code/analysis/round4")
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import d45_outside_data as d45  # noqa: E402
import outside_audit2 as oa  # noqa: E402
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402

BASE = f"{ROOT}/data/external/datasets/jordan_regurg"
CACHE = f"{BASE}/jordan_features.npz"
OUT = "results/tables/round4"
SPOT = {"A": "AV", "P": "PV", "T": "TV", "M": "MV"}
WORKERS = 2


def table():
    paths = sorted(glob.glob(f"{BASE}/A Dataset of Heart Sound Regurgitation of Patients/*/*.wav"))
    paths = [p.replace("\\", "/") for p in paths]
    name = [os.path.basename(p)[:-4] for p in paths]
    return pd.DataFrame({"path": paths, "finding": [p.split("/")[-2] for p in paths],
                         "patient": [int(n.split("_")[2]) for n in name], "spot": [SPOT[n.split("_")[3]] for n in name]})


def featurize(t):
    if os.path.exists(CACHE):
        return np.load(CACHE)["X"], np.load(CACHE)["n_beats"]
    paths = t.path.tolist()
    finder = d45.train_finder_on_circor(4000)
    feats = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for part in pool.map(d45.featurize_outside, [(finder, paths[i::WORKERS]) for i in range(WORKERS)]):
            feats.extend(part)
    by = {f[0]: f for f in feats}
    X = np.stack([by[p][1] for p in paths]).astype("float32")
    nb = np.array([by[p][2] for p in paths])
    np.savez_compressed(CACHE, X=X, n_beats=nb, files=np.array(paths), finding=t.finding.to_numpy().astype(str))
    return X, nb


def patient_boot_auc(score, y, pat, draws=2000):
    rng = np.random.default_rng(0)
    ups = np.unique(pat)
    idx = {u: np.flatnonzero(pat == u) for u in ups}
    out = []
    for _ in range(draws):
        r = np.concatenate([idx[u] for u in rng.choice(ups, len(ups))])
        if len(np.unique(y[r])) == 2:
            out.append(roc_auc_score(y[r], score[r]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return round(float(roc_auc_score(y, score)), 3), round(float(lo), 3), round(float(hi), 3)


def domain(X, t):
    co = fe.cohort()
    ct = fe.child_tensor(cref.ref_cell("expert"), "primary")
    circ = ct.reshape(len(co.ids) * 4, 835)
    circ_spot = np.tile(np.arange(4), len(co.ids))
    ok = np.isfinite(circ).all(1)
    circ, circ_spot = circ[ok], circ_spot[ok]
    rows = [{"set": "circor", "n": len(circ), **dict(zip(oa.BANDS, [float(circ[:, b * 26:(b + 1) * 26].mean())
                                                                    for b in range(8)]))}]
    x = np.vstack([circ, X])
    y = np.r_[np.ones(len(circ)), np.zeros(len(X))].astype(int)
    p_raw = oa.oof_proba(x, y)
    p_z = oa.oof_proba(np.vstack([oa.zscore(circ), oa.zscore(X)]), y, nonlinear=True)
    like = p_z[len(circ):]
    rows.append({"set": "jordan", "n": len(X), "auroc_raw": round(roc_auc_score(y, p_raw), 3),
                 "auroc_z": round(roc_auc_score(y, p_z), 3), "likeness_median": round(float(np.median(like)), 3),
                 "likeness_share_above_0.5": round(float((like > 0.5).mean()), 3),
                 **dict(zip(oa.BANDS, [float(X[:, b * 26:(b + 1) * 26].mean()) for b in range(8)]))})
    for s, name in enumerate(["AV", "PV", "TV", "MV"]):
        a, b = circ[circ_spot == s], X[(t.spot == name).to_numpy()]
        ys = np.r_[np.ones(len(a)), np.zeros(len(b))].astype(int)
        rows.append({"set": f"jordan_{name}", "n": len(b),
                     "auroc_raw": round(roc_auc_score(ys, oa.oof_proba(np.vstack([a, b]), ys)), 3)})
    return pd.DataFrame(rows)


def transfer(X, t):
    models, _ = d45.fit_recording_models()
    tab = d45.add_probabilities(t.copy(), X, models)
    tab.drop(columns=["path"]).to_csv(f"{OUT}/jordan_predictions.csv", index=False)
    rows = []
    norm = tab.finding == "N"
    for f in ["MR", "TR", "AR", "MR+TR+AR"]:
        ab = tab.finding.isin(f.split("+"))
        sub = tab[ab | norm]
        auc, lo, hi = patient_boot_auc(sub.p_murmur.to_numpy(), (sub.finding != "N").to_numpy().astype(int),
                                       sub.patient.to_numpy())
        rows.append({"finding": f, "n_abnormal": int(ab.sum()), "n_normal": int(norm.sum()), "auroc": auc,
                     "ci_lo": lo, "ci_hi": hi,
                     **{f"share_{c}": round(float((tab[ab][f"pred_{k}"] == c).mean()), 3)
                        for k, c in [("timing", "Holo"), ("shape", "Plateau"), ("quality", "Blowing")]}})
    rows.append({"finding": "N", "n_normal": int(norm.sum()),
                 **{f"share_{c}": round(float((tab[norm][f"pred_{k}"] == c).mean()), 3)
                    for k, c in [("timing", "Holo"), ("shape", "Plateau"), ("quality", "Blowing")]}})
    return pd.DataFrame(rows)


def main():
    t = table()
    print(t.finding.value_counts().to_dict(), t.patient.nunique(), "patients", flush=True)
    X, nb = featurize(t)
    print("features", X.shape, "recordings with 0 beats:", int((nb == 0).sum()), flush=True)
    keep = (nb > 0) & np.isfinite(X).all(1) & (t.finding != "ME").to_numpy()
    t, X = t[keep].reset_index(drop=True), X[keep]
    os.makedirs(OUT, exist_ok=True)
    d = domain(X, t)
    d.to_csv(f"{OUT}/jordan_domain_audit.csv", index=False)
    print(d.to_string(), flush=True)
    r = transfer(X, t)
    r.to_csv(f"{OUT}/jordan_transfer.csv", index=False)
    print(r.to_string(), flush=True)


if __name__ == "__main__":
    main()
