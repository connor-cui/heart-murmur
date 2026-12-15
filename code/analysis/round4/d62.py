"""D62 (confirmatory): B4 - C-simple on the fresh partition rep6, expert marks, main score."""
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

PART = "rep6"


def fit():
    print(cref.run_ref("expert", PART), flush=True)
    p = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    z = np.load("results/experiments/round4/pooled_features.npz")
    assert (z["ids"] == p["patient_id"].to_numpy()).all()
    cohort = p["has_all_four_spots"].to_numpy(dtype=bool)
    outer = (pd.read_csv(f"data/splits_{PART}/outer_folds.csv").set_index("patient_id")
             .loc[p["patient_id"], "fold"].to_numpy())
    co = fe.cohort()
    folds = Folds(co, PART)
    assert (folds.outer == outer[cohort]).all()
    inner_all = []
    for k in range(5):
        inner = np.full(len(p), -1)
        inner[cohort] = folds.inner_split(k, 0)
        inner_all.append(inner)
    spot = fe.child_tensor(cref.ref_cell("expert"), PART).reshape(len(co.ids), 4, 835)
    d58.run_mt(PART, "MR", z["X"].astype("float64"), d58.labels_all(p), cohort,
               p["group_id"].astype(str).to_numpy(), outer, inner_all, spot, None)


def score():
    co = fe.cohort()
    _, ref = load_cell(runner.cell_path(cref.ref_cell("expert"), PART, "real"))
    c = {t: ref[f"{t}__test"] for t in MAIN}
    mr = {t: np.load(f"results/experiments/round4/{PART}/d58_MR_{t}.npz")["test"] for t in MAIN}
    preds = {"C-simple": {t: c[t].argmax(1) for t in MAIN},
             "B4": {t: ((c[t] + mr[t]) / 2).argmax(1) for t in MAIN}}
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    r = chain.contrast(PART, "B4", "C-simple", preds, boot, "main")
    r["verdict"] = "Confirmed" if r["ci95"][0] > 0 else "Not confirmed"
    with open("results/tables/round4/d62_contrast.json", "w") as f:
        json.dump(r, f, indent=1, default=float)
    print(json.dumps(r, default=float))


if __name__ == "__main__":
    fit()
    score()
