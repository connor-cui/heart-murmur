"""Table 1 for the DPH 2027 abstract, built only from saved result tables.

Reads d58_contrasts.csv (primary to rep4), d62_contrast.json (rep6), d65_detection.csv, d65_baseline.csv and
d65_missed.csv in results/tables/round4; writes docs/dph2027/table1.csv and prints the summary numbers the text uses.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
T = "results/tables/round4"
TASKS = ["timing", "shape", "pitch", "quality"]

d58 = pd.read_csv(f"{T}/d58_contrasts.csv")
d58 = d58[(d58.contrast == "B4 - ref") & (d58.scope == "MAIN")].set_index("partition")
d62 = json.load(open(f"{T}/d62_contrast.json"))
det = pd.read_csv(f"{T}/d65_detection.csv")
det = det[det.model == "B4"].set_index("partition")
base = pd.read_csv(f"{T}/d65_baseline.csv")
base = base[base.contrast == "B4 - B0-cw"].set_index("partition")
miss = pd.read_csv(f"{T}/d65_missed.csv")

rows = []
for part in ["primary", "rep1", "rep2", "rep3", "rep4", "rep6"]:
    if part == "rep6":
        c = np.mean([d62["per_task"][t]["b"] for t in TASKS])
        b = np.mean([d62["per_task"][t]["a"] for t in TASKS])
        diff, lo, hi = d62["diff"], *d62["ci95"]
    else:
        r = d58.loc[part]
        c, b, diff, lo, hi = r.b, r.a, r["diff"], r.lo95, r.hi95
    k = det.loc[part]
    rows.append({"partition": part, "c_simple": c, "b4": b, "gain": diff, "gain_lo95": lo, "gain_hi95": hi,
                 "auroc": k.auroc, "auroc_lo95": k.auroc_lo, "auroc_hi95": k.auroc_hi,
                 "b4_minus_recipe": base.loc[part, "diff"] if part in base.index else np.nan,
                 "recipe_lo95": base.loc[part, "lo95"] if part in base.index else np.nan,
                 "recipe_hi95": base.loc[part, "hi95"] if part in base.index else np.nan,
                 "recipe_main": base.loc[part, "b"] if part in base.index else np.nan})
tab = pd.DataFrame(rows)
os.makedirs("docs/dph2027", exist_ok=True)
tab.to_csv("docs/dph2027/table1.csv", index=False)
print(tab.round(3).to_string(index=False))
print("means over six partitions: C-simple %.3f  B4 %.3f  gain %.3f  AUROC %.3f"
      % (tab.c_simple.mean(), tab.b4.mean(), tab.gain.mean(), tab.auroc.mean()))
print("first five gains %.3f to %.3f" % (tab.gain[:5].min(), tab.gain[:5].max()))
b4 = det
print("B4 sensitivity %.3f (%.3f-%.3f), specificity %.3f (%.3f-%.3f)" % (
    b4.sensitivity.mean(), b4.sensitivity.min(), b4.sensitivity.max(),
    b4.specificity.mean(), b4.specificity.min(), b4.specificity.max()))
m = miss.groupby("model")["mean"].agg(["mean", "min", "max"])
print("murmur children called Normal by a task head, mean over tasks:\n", m.round(3))
