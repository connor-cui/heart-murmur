"""D53: the envelope descriptor block added to the timing and shape heads (expert marks), one partition.

C-simple's 17-setup menu and nested selection, unchanged, on X = C-simple's 3,340 numbers + the 240 envelope
descriptors (code/analysis/round4/envelope_features.py). Missing descriptors (a spot with no usable beat) are filled
with the median of the training children of each fit. Pitch and quality keep C-simple's own predictions.
Usage: python d53.py <partition>   (writes results/experiments/round4/<partition>/d53_<task>.npz)
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
from common import CLASSES, Folds  # noqa: E402

TASKS = ["timing", "shape"]


def fit_predict(name, setting, Xtr, ytr, Xte, K):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr).astype("float32")
    Xte = np.where(np.isnan(Xte), med, Xte).astype("float32")
    return cref.train_and_predict_proba(name, setting, Xtr, ytr, Xte, K)


def run(partition, task, X):
    path = f"results/experiments/round4/{partition}/d53_{task}.npz"
    if os.path.exists(path):
        return
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    y = co.labels[task]
    K = len(CLASSES[task])
    n = len(y)
    test_all = np.full((n, K), np.nan, dtype="float32")
    scores = np.full((5, len(cref.setups)), np.nan)
    chosen = np.full(5, -1)
    for k in range(5):
        train = (folds.outer != k) & (y >= 0)
        test = folds.outer == k
        inner = folds.inner_split(k, 0)
        oof = [np.full((n, K), np.nan) for _ in cref.setups]
        for j in range(4):
            tr, va = train & (inner != j), train & (inner == j)
            for i, (nm, st) in enumerate(cref.setups):
                oof[i][va] = fit_predict(nm, st, X[tr], y[tr], X[va], K)
        best_score, best = -1.0, 0
        for i in range(len(cref.setups)):
            s = cref.macro_recall(y[train], oof[i][train].argmax(1))
            scores[k, i] = s
            if s > best_score:
                best_score, best = s, i
        chosen[k] = best
        nm, st = cref.setups[best]
        test_all[test] = fit_predict(nm, st, X[train], y[train], X[test], K)
        print(partition, task, "fold", k, "chose", nm, st, round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"partition": partition, "task": task, "n_features": int(X.shape[1]), "seconds": round(time.time() - t0, 1)}
    np.savez(path, test=test_all, scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))


def main(partition):
    co = fe.cohort()
    base = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), -1)
    env = np.load("results/experiments/round4/envelope_features.npz")
    assert (env["ids"] == co.ids).all()
    X = np.hstack([base, env["X"]]).astype("float32")
    del base
    for task in TASKS:
        run(partition, task, X)


if __name__ == "__main__":
    main(sys.argv[1])
