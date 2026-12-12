"""How different is each outside dataset from CirCor, in C-simple's 835 features? (research report rank 3)

  domain AUROC   a class-weighted L2 logistic regression (C = 0.1, 5-fold stratified CV) tells CirCor spot vectors
                 (598 children x 4 spots, expert marks) from one outside dataset's recordings. 0.5 = indistinguishable,
                 1.0 = perfectly separable. Run on raw features, and after z-scoring each source by its own mean and
                 spread with gradient-boosted trees (a linear model on separately z-scored sources gives out-of-fold
                 scores below 0.5 by construction, so it cannot measure the remaining difference).
  band loudness  mean absolute band loudness (dB, median over beats, averaged over the 26 slices) for the 8 bands; a
                 band near the floor means the recordings hold nothing there (PhysioNet 2016 is sampled at 2 kHz).
  likeness       one pooled gradient-boosted classifier (z-scored features), CirCor vs all outside; each outside recording's out-of-fold
                 probability of "CirCor" is saved for filtering in D58.
Writes results/tables/round4/outside_domain_audit.csv and data/external/datasets/circor_likeness.npz (local only).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402

BANDS = ["25-80", "80-150", "150-250", "250-400", "400-600", "600-900", "900-1400", "1400-2000"]


def zscore(a):
    s = a.std(0)
    s[s < 1e-9] = 1
    return (a - a.mean(0)) / s


def oof_proba(x, y, nonlinear=False):
    if nonlinear:
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced", random_state=0)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]


def main():
    co = fe.cohort()
    circ = fe.child_tensor(cref.ref_cell("expert"), "primary").reshape(len(co.ids) * 4, 835)
    circ = circ[np.isfinite(circ).all(1)]
    z = np.load("data/external/datasets/outside_features.npz")
    keep = z["n_beats"] > 0
    X, ds = z["X"][keep], z["dataset"][keep]
    rows = []
    loud = lambda a: [float(a[:, b * 26:(b + 1) * 26].mean()) for b in range(8)]  # noqa: E731
    rows.append({"dataset": "circor", "n": len(circ), "auroc_raw": np.nan, "auroc_z": np.nan,
                 **dict(zip(BANDS, loud(circ)))})
    for d in sorted(set(ds)):
        o = X[ds == d]
        y = np.r_[np.ones(len(circ)), np.zeros(len(o))]
        a_raw = roc_auc_score(y, oof_proba(np.r_[circ, o], y))
        a_z = roc_auc_score(y, oof_proba(np.r_[zscore(circ), zscore(o)], y, nonlinear=True))
        rows.append({"dataset": d, "n": len(o), "auroc_raw": round(a_raw, 3), "auroc_z": round(a_z, 3),
                     **dict(zip(BANDS, loud(o)))})
        print(d, len(o), "AUROC raw", round(a_raw, 3), "z-scored", round(a_z, 3), flush=True)
    Xz = np.vstack([zscore(X[ds == d]) for d in sorted(set(ds))])
    order = np.concatenate([np.flatnonzero(ds == d) for d in sorted(set(ds))])
    y = np.r_[np.ones(len(circ)), np.zeros(len(Xz))]
    p = oof_proba(np.r_[zscore(circ), Xz], y, nonlinear=True)[len(circ):]
    like = np.full(len(z["X"]), np.nan)
    like[np.flatnonzero(keep)[order]] = p
    np.savez("data/external/datasets/circor_likeness.npz", likeness=like, files=z["files"], dataset=z["dataset"])
    for d in sorted(set(ds)):
        q = like[z["dataset"] == d]
        q = q[np.isfinite(q)]
        print(d, "likeness median", round(float(np.median(q)), 3), "share above 0.5", round(float((q > 0.5).mean()), 3))
    out = pd.DataFrame(rows).round(2)
    os.makedirs("results/tables/round4", exist_ok=True)
    out.to_csv("results/tables/round4/outside_domain_audit.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
