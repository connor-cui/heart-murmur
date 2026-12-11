"""D56 readout on five partitions (expert marks): P1 - C-simple and P2 - C-simple (confirmatory); P1 - N1 and P2 - N2 (explanatory: the effect of the outside data).

Main score = mean macro recall over timing, shape, pitch, quality. Paired child-level bootstrap, 2,000, seed 0.
Writes results/tables/round4/d56_contrasts.csv and .json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4"]
MAIN = ["timing", "shape", "pitch", "quality"]
N_BOOT = 2000


def macro_recall(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    return np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


co = fe.cohort()
cohort_ids = co.ids
all_ids = pd.read_csv("data/processed/patients.csv").sort_values("patient_id")["patient_id"].to_numpy()
cohort_rows = np.searchsorted(all_ids, cohort_ids)
_, gidx = np.unique(co.groups, return_inverse=True)
rows_of = [np.where(gidx == g)[0] for g in range(gidx.max() + 1)]
rng = np.random.default_rng(0)
draws = [np.concatenate([rows_of[g] for g in rng.integers(0, len(rows_of), len(rows_of))]) for _ in range(N_BOOT)]


def preds_for(part):
    ref = np.load(runner.cell_path(cref.ref_cell("expert"), part, "real"))
    out = {"ref": {t: ref[f"{t}__test"].argmax(1) for t in MAIN}}
    for arm, pre in [("N1", "d55"), ("N2", "d55"), ("P1", "d56"), ("P2", "d56")]:
        files = [f"results/experiments/round4/{part}/{pre}_{arm}_{t}.npz" for t in MAIN]
        if all(os.path.exists(f) for f in files):
            out[arm] = {t: np.load(f)["test"].argmax(1) for t, f in zip(MAIN, files)}
    return out


rows = []
for part in PARTS:
    pr = preds_for(part)
    for a, b in [("P1", "ref"), ("P2", "ref"), ("P1", "N1"), ("P2", "N2")]:
        if a not in pr or b not in pr:
            continue
        for scope in MAIN + ["MAIN"]:
            tasks = MAIN if scope == "MAIN" else [scope]

            def score(idx, w):
                return np.mean([macro_recall(co.labels[t][idx], pr[w][t][idx]) for t in tasks])

            full = np.arange(len(co.ids))
            boots = np.array([score(d, a) - score(d, b) for d in draws])
            rows.append({"partition": part, "contrast": f"{a} - {b}", "scope": scope, "a": score(full, a),
                         "b": score(full, b), "diff": score(full, a) - score(full, b),
                         "lo95": np.percentile(boots, 2.5), "hi95": np.percentile(boots, 97.5),
                         "lo90": np.percentile(boots, 5), "hi90": np.percentile(boots, 95)})
    print(part, "done", sorted(pr), flush=True)

df = pd.DataFrame(rows)
os.makedirs("results/tables/round4", exist_ok=True)
df.to_csv("results/tables/round4/d56_contrasts.csv", index=False)
verdicts = {}
for c, harm_tasks in [("P1 - ref", MAIN), ("P2 - ref", MAIN)]:
    m = df[(df.contrast == c) & (df.scope == "MAIN")]
    if len(m) < len(PARTS):
        verdicts[c] = f"incomplete ({len(m)} partitions)"
        continue
    tr = df[(df.contrast == c) & df.scope.isin(harm_tasks)]
    harm = any((tr[tr.scope == t].hi95 < 0).sum() >= 2 for t in harm_tasks)
    if (m.lo95 > 0).all():
        v = "Better"
    elif ((m.lo90 > -0.03) & (m.hi90 < 0.03)).all():
        v = "Equivalent"
    else:
        v = "Inconclusive"
    verdicts[c] = v + (" (harm flag)" if harm else "")
json.dump({"verdicts": verdicts, "rule": "docs/decisions.md D56"},
          open("results/tables/round4/d56_contrasts.json", "w"), indent=1)
print(verdicts)
