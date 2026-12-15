"""D63: B4 with trained-finder marks for the test cohort, against C-simple on the same marks.

python code/analysis/round4/d63.py            fits MRf on every partition (saved work is skipped), then scores
Writes results/tables/round4/d63_contrasts.csv and d63_verdict.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
for d in ("code/src", "code/analysis/overnight/grid", "code/analysis/overnight/round3", "code/analysis/round4"):
    sys.path.insert(0, f"{ROOT}/{d}")
import chain  # noqa: E402
import d58  # noqa: E402
from chain import MAIN, Folds, StratifiedChildBootstrap, cref, fe, load_cell, runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4", "rep5"]
PAIRS = [("B4f", "C-simple"), ("B4f", "A"), ("MRf", "C-simple")]


def pool(spots):
    return np.concatenate([spots.mean(1), spots.max(1), np.full((len(spots), 1), 4.0)], axis=1)


def fit(part, patients, X_expert, labels, cohort):
    co = fe.cohort()
    expert = fe.child_tensor(cref.ref_cell("expert"), part).reshape(len(co.ids), 4, 835).astype("float64")
    gap = np.abs(pool(expert) - X_expert[cohort]).max()
    assert gap < 1e-2, f"pooling must match pooled_features.npz (gap {gap})"
    finder = fe.child_tensor(cref.ref_cell("plain"), part).reshape(len(co.ids), 4, 835).astype("float64")
    X = X_expert.copy()
    X[cohort] = pool(finder)
    assert np.isfinite(X).all()
    folder = "data/splits" if part == "primary" else f"data/splits_{part}"
    outer = (pd.read_csv(f"{folder}/outer_folds.csv").set_index("patient_id")
             .loc[patients["patient_id"], "fold"].to_numpy())
    folds = Folds(co, part)
    assert (folds.outer == outer[cohort]).all()
    inner_all = []
    for k in range(5):
        inner = np.full(len(patients), -1)
        inner[cohort] = folds.inner_split(k, 0)
        inner_all.append(inner)
    d58.run_mt(part, "MRf", X, labels, cohort, patients["group_id"].astype(str).to_numpy(), outer, inner_all,
               finder, None)


def predictions(part):
    preds, _ = chain.all_predictions(part)
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), part, "real"))
    c = {t: ref[f"{t}__test"] for t in MAIN}
    mr = {t: np.load(f"results/experiments/round4/{part}/d58_MRf_{t}.npz")["test"] for t in MAIN}
    return {"C-simple": preds["C-simple"], "A": preds["A"],
            "MRf": {t: mr[t].argmax(1) for t in MAIN},
            "B4f": {t: ((c[t] + mr[t]) / 2).argmax(1) for t in MAIN}}


def score():
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    rows = []
    for part in PARTS:
        preds = predictions(part)
        for a, b in PAIRS:
            r = chain.contrast(part, a, b, preds, boot, "main")
            rows.append({"partition": part, "contrast": f"{a} - {b}", "diff": r["diff"], "lo95": r["ci95"][0],
                         "hi95": r["ci95"][1], "lo90": r["ci90"][0], "hi90": r["ci90"][1]})
    d = pd.DataFrame(rows)
    d.to_csv("results/tables/round4/d63_contrasts.csv", index=False, float_format="%.4f")
    main = d[d.contrast == "B4f - C-simple"]
    if (main.lo95 > 0).all():
        verdict = "Better"
    elif (main.lo90 > -0.03).all() and (main.hi90 < 0.03).all():
        verdict = "Equivalent"
    else:
        verdict = "Inconclusive"
    with open("results/tables/round4/d63_verdict.json", "w") as f:
        json.dump({"contrast": "B4f - C-simple", "verdict": verdict}, f)
    print(d.round(3).to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    patients = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    z = np.load("results/experiments/round4/pooled_features.npz")
    assert (z["ids"] == patients["patient_id"].to_numpy()).all()
    for part in PARTS:
        fit(part, patients, z["X"].astype("float64"), d58.labels_all(patients),
            patients["has_all_four_spots"].to_numpy(dtype=bool))
    score()
