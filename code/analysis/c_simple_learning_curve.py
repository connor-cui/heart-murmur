"""Learning curve for the final model (C-simple, expert heartbeat marks, primary partition).

- For each task and outer fold, the setting C-simple chose for that fold is refitted on a label-stratified random
  25 / 50 / 75 % of the fold's training children (3 draws, seeds 0-2) and on 100 %, then predicts the untouched
  outer test fold. Selection is not redone at smaller sizes (same method as the D36 curve).
- Uses the frozen C-simple copy (code/analysis/overnight/grid/csimple_ref.py); model_c_simple.py is not imported.
- Writes results/tables/diagnostics/overnight/primary/learning_curve_csimple/learning_curve.csv and summary.json.

    .venv/Scripts/python.exe code/analysis/c_simple_learning_curve.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path[:0] = ["code/src", "code/analysis/overnight/grid"]
import csimple_ref as cr  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, Folds  # noqa: E402

OUT = "results/tables/diagnostics/overnight/primary/learning_curve_csimple"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
DRAWS = (0, 1, 2)
TASKS = ["timing", "shape", "pitch", "quality"]


def subsample(y, rows, frac, seed):
    # - a random share of the rows, drawn within each class so every class keeps at least one child
    if frac == 1.0:
        return rows
    rng = np.random.default_rng(seed)
    keep = [rng.choice(rows[y[rows] == c], size=max(1, int(round(frac * np.sum(y[rows] == c)))), replace=False)
            for c in np.unique(y[rows])]
    return np.sort(np.concatenate(keep))


def unit(X, y, train_rows, test_rows, setup, n_classes, frac, draw):
    sub = subsample(y, train_rows, frac, draw)
    proba = cr.train_and_predict_proba(setup[0], setup[1], X[sub], y[sub], np.vstack([X[test_rows], X[sub]]),
                                       n_classes)
    return proba[: len(test_rows)].argmax(1), cr.macro_recall(y[sub], proba[len(test_rows):].argmax(1)), len(sub)


def main():
    cell = cr.ref_cell("expert")
    ref = np.load(runner.cell_path(cell, "primary", "real"), allow_pickle=True)
    co = fe.cohort()
    folds = Folds(co, "primary")
    labels = co.labels
    X = fe.child_tensor(cell, "primary").reshape(len(co.ids), -1)
    jobs = []
    for task in TASKS:
        y = labels[task]
        for k in range(5):
            train_rows = np.where((folds.outer != k) & (y >= 0))[0]
            test_rows = np.where((folds.outer == k) & (y >= 0))[0]
            setup = cr.setups[int(ref[f"{task}__chosen"][k])]
            for frac in FRACTIONS:
                for draw in (DRAWS if frac < 1 else (0,)):
                    jobs.append((task, k, frac, draw, train_rows, test_rows, setup))
    res = Parallel(n_jobs=6)(delayed(unit)(X, labels[t], tr, te, s, len(CLASSES[t]), f, d)
                             for t, k, f, d, tr, te, s in jobs)
    rows = []
    for (task, k, frac, draw, tr, te, s), (pred, train_ums, n) in zip(jobs, res):
        rows.append({"task": task, "fold": k, "fraction": frac, "draw": draw, "n_train": n, "train_ums": train_ums,
                     "test_rows": te, "pred": pred})
    out = []
    for (task, frac, draw), g in pd.DataFrame(rows).groupby(["task", "fraction", "draw"]):
        y = labels[task]
        te = np.concatenate(g.test_rows.to_list())
        pred = np.concatenate(g.pred.to_list())
        out.append({"task": task, "fraction": frac, "draw": draw, "test_ums": cr.macro_recall(y[te], pred),
                    "train_ums": g.train_ums.mean(), "n_train_mean": g.n_train.mean()})
    out = pd.DataFrame(out)
    # - check: at 100 % the refit must reproduce the reference cell's own test predictions
    for task in TASKS:
        y = labels[task]
        ok = y >= 0
        ref_ums = cr.macro_recall(y[ok], ref[f"{task}__test"][ok].argmax(1))
        new = out[(out.task == task) & (out.fraction == 1.0)].test_ums.iloc[0]
        assert abs(ref_ums - new) < 1e-9, (task, ref_ums, new)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(f"{OUT}/learning_curve.csv", index=False)
    g = out.groupby(["fraction", "draw"]).agg(test=("test_ums", "mean"), train=("train_ums", "mean"),
                                              n=("n_train_mean", "mean")).reset_index()
    s = g.groupby("fraction").agg(test=("test", "mean"), test_sd=("test", "std"), train=("train", "mean"),
                                  n=("n", "mean")).round(4)
    json.dump({"main_score_by_fraction": s.reset_index().to_dict("records"), "model": "C-simple, expert marks",
               "check": "100% refit equals the reference cell's test predictions"},
              open(f"{OUT}/summary.json", "w"), indent=1)
    print(s.to_string())


if __name__ == "__main__":
    main()
