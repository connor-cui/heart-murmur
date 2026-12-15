"""Exploratory: does TabICL add to B4? Equal average of C-simple, MR and T, expert marks, five seen partitions.

Uses saved outer-test probabilities only. Writes results/tables/round4/d64_explore.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
for d in ("code/src", "code/analysis/overnight/grid", "code/analysis/overnight/round3"):
    sys.path.insert(0, f"{ROOT}/{d}")
import chain  # noqa: E402
from chain import MAIN, StratifiedChildBootstrap, cref, fe, load_cell, runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4"]
PAIRS = [("B4T", "B4"), ("MR+T", "B4"), ("B4T", "C-simple")]

co = fe.cohort()
boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
rows = []
for part in PARTS:
    _, ref = load_cell(runner.cell_path(cref.ref_cell("expert"), part, "real"))
    folder = f"results/experiments/round4/{part}"
    c = {t: ref[f"{t}__test"] for t in MAIN}
    mr = {t: np.load(f"{folder}/d58_MR_{t}.npz")["test"] for t in MAIN}
    tab = {t: np.load(f"{folder}/d57_T_{t}.npz")["test"] for t in MAIN}
    members = {"C-simple": [c], "B4": [c, mr], "B4T": [c, mr, tab], "MR+T": [mr, tab]}
    preds = {name: {t: sum(m[t] for m in ms).argmax(1) for t in MAIN} for name, ms in members.items()}
    for a, b in PAIRS:
        r = chain.contrast(part, a, b, preds, boot, "main")
        rows.append({"partition": part, "contrast": f"{a} - {b}", "diff": r["diff"],
                     "lo95": r["ci95"][0], "hi95": r["ci95"][1]})

d = pd.DataFrame(rows)
d.to_csv("results/tables/round4/d64_explore.csv", index=False, float_format="%.4f")
for name, g in d.groupby("contrast", sort=False):
    cells = " ".join(f"{x:+.3f}[{l:+.3f},{h:+.3f}]" for x, l, h in zip(g["diff"], g.lo95, g.hi95))
    print(f"{name:15s} mean {g['diff'].mean():+.3f}  LB>0 {int((g.lo95 > 0).sum())}/5  {cells}")
