"""D52 readout: contrasts A - C-simple and B - C-simple (main score), exploratory C - C-simple, on five partitions.

Paired child-level bootstrap (both visits of a child move together), 2,000 resamples, seed 0, predictions fixed.
Writes results/tables/round4/d52_contrasts.csv and .json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import features as fe  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4"]
MAIN = ["timing", "shape", "pitch", "quality"]
TASKS = ["grading"] + MAIN
N_BOOT = 2000


def macro_recall(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    return np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


co = fe.cohort()
_, gidx = np.unique(co.groups, return_inverse=True)
rows_of = [np.where(gidx == g)[0] for g in range(gidx.max() + 1)]
rng = np.random.default_rng(0)
draws = [np.concatenate([rows_of[g] for g in rng.integers(0, len(rows_of), len(rows_of))]) for _ in range(N_BOOT)]

rows = []
for part in PARTS:
    path = f"results/experiments/round4/{part}/d52.npz"
    if not os.path.exists(path):
        print("missing", part)
        continue
    z = np.load(path)
    for arm in ["A", "B", "C"]:
        for scope in TASKS + ["MAIN"]:
            tasks = MAIN if scope == "MAIN" else [scope]

            def score(idx, which):
                return np.mean([macro_recall(co.labels[t][idx], z[f"{t}__{which}"][idx]) for t in tasks])

            full = np.arange(len(co.ids))
            est = score(full, arm) - score(full, "ref")
            boots = np.array([score(d, arm) - score(d, "ref") for d in draws])
            rows.append({"partition": part, "arm": arm, "scope": scope, "ref": score(full, "ref"),
                         "arm_score": score(full, arm), "diff": est,
                         "lo95": np.percentile(boots, 2.5), "hi95": np.percentile(boots, 97.5),
                         "lo97_5": np.percentile(boots, 1.25), "hi97_5": np.percentile(boots, 98.75),
                         "lo90": np.percentile(boots, 5), "hi90": np.percentile(boots, 95)})
        print(part, arm, "done", flush=True)

df = pd.DataFrame(rows)
os.makedirs("results/tables/round4", exist_ok=True)
df.to_csv("results/tables/round4/d52_contrasts.csv", index=False)

verdicts = {}
for arm in ["A", "B"]:
    m = df[(df.arm == arm) & (df.scope == "MAIN")]
    if len(m) < len(PARTS):
        verdicts[arm] = "incomplete"
        continue
    task_rows = df[(df.arm == arm) & (df.scope.isin(MAIN))]
    harm = any((task_rows[task_rows.scope == t].hi95 < 0).sum() >= 2 for t in MAIN)
    if (m.lo97_5 > 0).all():
        v = "Better"
    elif ((m.lo90 > -0.03) & (m.hi90 < 0.03)).all():
        v = "Equivalent"
    else:
        v = "Inconclusive"
    verdicts[arm] = v + (" (harm flag)" if harm else "")
json.dump({"verdicts": verdicts, "rule": "docs/decisions.md D52"}, open("results/tables/round4/d52_contrasts.json", "w"),
          indent=1)
print(verdicts)
