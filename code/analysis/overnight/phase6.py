"""(Claude, overnight run) Phase 6 (D49): two past methods rerun in C-simple's own pipeline.

  python code/analysis/overnight/phase6.py aud <partition>           D30 rerun: audibility-weighted spot summary
  python code/analysis/overnight/phase6.py timing_extra <partition>  D44 rerun: partial-spot children, timing only

Both keep C-simple exactly (expert marks, the same 17 setups, standardisation, class weights, nested inner CV, the
menu-order tie rule; functions imported from csimple_ref.py, a verbatim copy of model_c_probabilities.py). Only the
named change differs:
  aud          : each child's features are the 4 concatenated spots (3,340) plus one audibility-weighted mean of the
                 4 spot vectors (835). The weights come from an L2 logistic regression that predicts "murmur heard at
                 this spot" (CirCor Murmur locations) from the spot's own vector, fitted on the training children of
                 that fit only (training children's own weights cross-fitted 4-fold; runner.audibility_weights).
  timing_extra : for the timing task only, the 344 children without all four spots join the training folds (never
                 inner validation or test). Missing spots are filled with the training children's mean, and 4
                 missing-spot indicators are added; four-spot children have indicators 0. The other tasks are
                 C-simple's own predictions.
Output: results/experiments/overnight_phase6/<variant>_<partition>/predictions.csv (C-simple layout)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid"))
import csimple_ref as cr  # noqa: E402
import features as fe  # noqa: E402
import models as md  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, SPOTS, TASKS, Folds, split_folder  # noqa: E402


def nested(X_of, y, fold_ind, inner_of_k, tasks_classes, train_extra=None, val_mask=None, test_mask=None):
    """C-simple's nested CV. X_of(train_idx, test_idx) -> (x_train, x_test) lets a fitted feature step see only
    the training rows of each fit. Returns rows (patient index, fold, pred, proba, setup)."""
    n_classes = tasks_classes
    out = []
    n = len(y)
    val_mask = np.ones(n, bool) if val_mask is None else val_mask
    test_mask = np.ones(n, bool) if test_mask is None else test_mask
    for k in range(5):
        train = (fold_ind != k) & (y >= 0)
        test = test_mask & (fold_ind == k)
        inner_of = inner_of_k(k)
        inner_true, inner_proba = [], [[] for _ in cr.setups]
        for j in range(4):
            itr = np.flatnonzero(train & (inner_of != j))
            iva = np.flatnonzero(train & val_mask & (inner_of == j))
            inner_true.append(y[iva])
            xa, xb = X_of(itr, iva)
            for i in range(len(cr.setups)):
                inner_proba[i].append(cr.train_and_predict_proba(cr.setups[i][0], cr.setups[i][1], xa, y[itr], xb,
                                                                 n_classes))
        inner_true = np.concatenate(inner_true)
        best_score, best = -1, 0
        for i in range(len(cr.setups)):
            s = cr.macro_recall(inner_true, np.concatenate(inner_proba[i]).argmax(1))
            if s > best_score:
                best_score, best = s, i
        tr, te = np.flatnonzero(train), np.flatnonzero(test & (y >= 0))
        xa, xb = X_of(tr, te)
        proba = cr.train_and_predict_proba(cr.setups[best][0], cr.setups[best][1], xa, y[tr], xb, n_classes)
        for r, i in enumerate(te):
            out.append((i, k, int(proba[r].argmax()), proba[r], f"{cr.setups[best][0]} {cr.setups[best][1]}",
                        best_score))
    return out


def to_frame(rows, ids, task, y):
    recs = []
    for i, k, pred, p, setup, inner in rows:
        r = {"patient_id": ids[i], "task": task, "fold": k, "y_true": CLASSES[task][y[i]],
             "y_pred": CLASSES[task][pred], "setup": setup, "inner_score": inner}
        for c, name in enumerate(CLASSES[task]):
            r["p_" + name] = p[c]
        recs.append(r)
    return pd.DataFrame(recs)


def run_aud(partition):
    co = fe.cohort()
    folds = Folds(co, partition)
    X3 = fe.child_tensor(cr.ref_cell("expert"), partition)       # (n, 4, 835), the C-simple features
    heard = fe.heard_at()

    def X_of(tr, te):
        w_tr, w_te = runner.audibility_weights(X3[tr], X3[te], heard[tr], md.ConvergenceLog(), co.groups[tr])
        a = np.concatenate([X3[tr].reshape(len(tr), -1), np.einsum("nsp,ns->np", X3[tr], w_tr)], 1).astype("float32")
        b = np.concatenate([X3[te].reshape(len(te), -1), np.einsum("nsp,ns->np", X3[te], w_te)], 1).astype("float32")
        return a, b

    frames = []
    for task in TASKS:
        y = co.labels[task]
        print("task", task, flush=True)
        rows = nested(X_of, y, folds.outer, lambda k: folds.inner_split(k, 0), len(CLASSES[task]))
        frames.append(to_frame(rows, co.ids, task, y))
    return pd.concat(frames)


def run_timing_extra(partition):
    p = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    cohort = p["has_all_four_spots"].to_numpy()
    ids = p["patient_id"].to_numpy()
    folder = split_folder(partition)
    fold_ind = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id").loc[ids, "fold"].to_numpy()
    inner = pd.read_csv(folder + "/inner_folds.csv")
    y = np.full(len(p), -1)
    for i, n in enumerate(p["y_timing_A"].to_numpy()):
        if n in CLASSES["timing"]:
            y[i] = CLASSES["timing"].index(n)
    # expert-mark features of every primary-spot recording (the C-simple cache covers all CirCor recordings)
    meta = pd.read_csv("data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv")
    Xr = np.load("data/interim/cycle/cycle_fefd1bf6d6e44cff.npz")["X"]
    row = dict(zip(meta.recording_id, range(len(meta))))
    rec = pd.read_csv("data/processed/recordings.csv")
    rec = rec[rec.is_primary_spot & rec.patient_id.isin(ids)]
    X = np.full((len(ids), 4, 835), np.nan, dtype="float32")
    pos = {pid: i for i, pid in enumerate(ids)}
    for (pid, loc), g in rec.groupby(["patient_id", "location"]):
        if loc in SPOTS and all(r in row for r in g.recording_id):
            X[pos[pid], SPOTS.index(loc)] = Xr[[row[r] for r in g.recording_id]].mean(0)
    missing = np.isnan(X[:, :, 0]).astype("float32")                # (n, 4) indicators

    def X_of(tr, te):
        mean = np.nanmean(X[tr], axis=0)                             # training children's mean per spot
        a, b = X[tr].copy(), X[te].copy()
        for arr in (a, b):
            m = np.isnan(arr)
            arr[m] = np.broadcast_to(mean, arr.shape)[m]
        a = np.concatenate([a.reshape(len(tr), -1), missing[tr]], 1)
        b = np.concatenate([b.reshape(len(te), -1), missing[te]], 1)
        return a.astype("float32"), b.astype("float32")

    def inner_of_k(k):
        sub = inner[inner.outer_fold == k].set_index("patient_id")["inner_fold"]
        return np.array([sub.get(pid, -1) for pid in ids])

    rows = nested(X_of, y, fold_ind, inner_of_k, 4, val_mask=cohort, test_mask=cohort)
    timing = to_frame(rows, ids, "timing", y)
    print("training children with a timing label outside the cohort:", int(((~cohort) & (y >= 0)).sum()), flush=True)
    return timing


if __name__ == "__main__":
    variant, partition = sys.argv[1], sys.argv[2]
    t0 = time.time()
    df = run_aud(partition) if variant == "aud" else run_timing_extra(partition)
    out = f"results/experiments/overnight_phase6/{variant}_{partition}"
    os.makedirs(out, exist_ok=True)
    df.to_csv(out + "/predictions.csv", index=False)
    print("saved", out, "minutes", round((time.time() - t0) / 60, 1), flush=True)
