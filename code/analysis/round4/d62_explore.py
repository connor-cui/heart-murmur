"""Exploratory: does D51's decision step add to D58's B4? Expert marks, the five partitions already seen.

The gate is C-simple's presence head, the murmur classes are shifted with tau 1.5, and lambda for the joint
timing x shape decoding comes from C-simple's inner-fold probabilities (MR saved outer-test probabilities only).
Writes results/tables/round4/d62_explore.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
for d in ("code/src", "code/analysis/overnight/grid", "code/analysis/overnight/round3"):
    sys.path.insert(0, f"{ROOT}/{d}")
import chain  # noqa: E402
from chain import CLASSES, LAMBDAS, MAIN, Folds, StratifiedChildBootstrap, cells, cref, fe, joint, load_cell  # noqa: E402
from chain import mo_recall0, pmi_table, runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4"]
PAIRS = [("B4", "ref"), ("A", "ref"), ("B4A", "ref"), ("B4A", "B4"), ("B4A", "A"), ("MRA", "MR")]


def decision_step(partition, test, oof, gate):
    co = fe.cohort()
    folds = Folds(co, partition)
    yt, ys = co.labels["timing"], co.labels["shape"]
    preds = {t: np.zeros(len(co.ids), dtype=int) for t in MAIN}
    for k in range(5):
        te = folds.outer == k

        def shift(task, p):
            y = co.labels[task]
            tra = (folds.outer != k) & (y >= 0)
            prior = (np.bincount(y[tra], minlength=len(CLASSES[task])) / tra.sum())[1:]
            return softmax(cells.shifted_murmur_scores(p[:, 1:], prior), axis=1)

        for task in ("pitch", "quality"):
            preds[task][te] = np.where(gate[te], 1 + shift(task, test[task][te]).argmax(1), 0)
        tr = (folds.outer != k) & (yt > 0) & (ys > 0)
        pmi = pmi_table(yt[tr] - 1, ys[tr] - 1)
        inner = [shift(t, oof[t][k][tr]) for t in ("timing", "shape")]
        best, lam = -1.0, 0.0
        for cand in LAMBDAS:
            a, b = joint(*inner, pmi, cand)
            score = (mo_recall0(yt[tr] - 1, a) + mo_recall0(ys[tr] - 1, b)) / 2
            if score > best + 1e-12:
                best, lam = score, cand
        a, b = joint(shift("timing", test["timing"][te]), shift("shape", test["shape"][te]), pmi, lam)
        preds["timing"][te] = np.where(gate[te], a + 1, 0)
        preds["shape"][te] = np.where(gate[te], b + 1, 0)
    return preds


def arm_predictions(partition):
    _, ref = load_cell(runner.cell_path(cref.ref_cell("expert"), partition, "real"))
    c = {t: ref[f"{t}__test"] for t in MAIN}
    oof = {t: ref[f"{t}__oof"] for t in MAIN}
    mr = {t: np.load(f"results/experiments/round4/{partition}/d58_MR_{t}.npz")["test"] for t in MAIN}
    b4 = {t: (c[t] + mr[t]) / 2 for t in MAIN}
    gate = ref["presence__test"][:, 1] >= 0.5
    out = {name: {t: p[t].argmax(1) for t in MAIN} for name, p in (("ref", c), ("MR", mr), ("B4", b4))}
    for name, p in (("A", c), ("MRA", mr), ("B4A", b4)):
        out[name] = decision_step(partition, p, oof, gate)
    return out


if __name__ == "__main__":
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    rows = []
    for part in PARTS:
        preds = arm_predictions(part)
        for a, b in PAIRS:
            r = chain.contrast(part, a, b, preds, boot, "main")
            rows.append({"partition": part, "contrast": f"{a} - {b}", "diff": r["diff"],
                         "lo95": r["ci95"][0], "hi95": r["ci95"][1]})
    d = pd.DataFrame(rows)
    d.to_csv("results/tables/round4/d62_explore.csv", index=False, float_format="%.4f")
    for c, g in d.groupby("contrast", sort=False):
        print(f"{c:10s} mean {g['diff'].mean():+.3f}  LB>0 {int((g.lo95 > 0).sum())}/5  "
              + " ".join(f"{x:+.3f}[{l:+.3f},{h:+.3f}]" for x, l, h in zip(g["diff"], g.lo95, g.hi95)))
