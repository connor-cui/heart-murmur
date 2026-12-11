"""D54: train on all 942 public CirCor children with spot-pooled features; test on the same four-spot children.

Features: results/experiments/round4/pooled_features.npz (mean and max over the spots each child has, plus the spot
count; 1,671 numbers). C-simple's 17-setup menu and nested selection, unchanged.
  S0  training children = the four-spot outer-training children only (isolates the feature change)
  S   training children = S0 + the 344 children without all four spots whose outer fold is not the test fold
      (they keep the project's grouped folds, so both visits of one child stay together). They are never in an inner
      validation fold; a child that shares a group with an inner-validation child is left out of that inner fit.
Test children: the four-spot children of the outer test fold, exactly as C-simple.
Usage: python d54.py <partition>   (writes results/experiments/round4/<partition>/d54_<arm>_<task>.npz)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
from common import CLASSES, Folds, split_folder  # noqa: E402

TASKS = ["timing", "shape", "pitch", "quality"]


def run(partition, arm, task, X, y, outer, inner_all, cohort, groups):
    path = f"results/experiments/round4/{partition}/d54_{arm}_{task}.npz"
    if os.path.exists(path):
        return
    t0 = time.time()
    K = len(CLASSES[task])
    n = len(y)
    test_all = np.full((n, K), np.nan, dtype="float32")
    scores = np.full((5, len(cref.setups)), np.nan)
    chosen = np.full(5, -1)
    pool = cohort if arm == "S0" else np.ones(n, dtype=bool)
    for k in range(5):
        train = (outer != k) & (y >= 0) & pool
        test = (outer == k) & cohort
        inner = inner_all[k]
        oof = [np.full((n, K), np.nan) for _ in cref.setups]
        for j in range(4):
            va = train & cohort & (inner == j)
            blocked = np.isin(groups, groups[va])
            tr = train & ~va & ~(blocked & ~cohort)
            for i, (nm, st) in enumerate(cref.setups):
                oof[i][va] = cref.train_and_predict_proba(nm, st, X[tr], y[tr], X[va], K)
        val_rows = train & cohort
        best_score, best = -1.0, 0
        for i in range(len(cref.setups)):
            s = cref.macro_recall(y[val_rows], oof[i][val_rows].argmax(1))
            scores[k, i] = s
            if s > best_score:
                best_score, best = s, i
        chosen[k] = best
        nm, st = cref.setups[best]
        test_all[test] = cref.train_and_predict_proba(nm, st, X[train], y[train], X[test], K)
        print(partition, arm, task, "fold", k, "chose", nm, st, "train", int(train.sum()), round(time.time() - t0),
              "s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"partition": partition, "arm": arm, "task": task, "seconds": round(time.time() - t0, 1)}
    np.savez(path, test=test_all, scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))


def main(partition):
    p = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    z = np.load("results/experiments/round4/pooled_features.npz")
    assert (z["ids"] == p["patient_id"].to_numpy()).all()
    X = z["X"]
    cohort = p["has_all_four_spots"].to_numpy(dtype=bool)
    groups = p["group_id"].astype(str).to_numpy()
    outer = pd.read_csv(split_folder(partition) + "/outer_folds.csv").set_index("patient_id").loc[
        p["patient_id"], "fold"].to_numpy()
    co = fe.cohort()
    folds = Folds(co, partition)
    assert (folds.outer == outer[cohort]).all()
    inner_all = []
    for k in range(5):
        inner = np.full(len(p), -1)
        inner[cohort] = folds.inner_split(k, 0)
        inner_all.append(inner)
    for task in TASKS:
        y = np.full(len(p), -1)
        for i, v in enumerate(p["y_" + task + "_A"]):
            if v in CLASSES[task]:
                y[i] = CLASSES[task].index(v)
        assert (y[cohort] == co.labels[task]).all()
        for arm in ["S0", "S"]:
            run(partition, arm, task, X, y, outer, inner_all, cohort, groups)


if __name__ == "__main__":
    main(sys.argv[1])
