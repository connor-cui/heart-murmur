"""D58 readout on five partitions (expert marks).
Confirmatory: MR - C-simple, CL - C-simple, B4 - C-simple (B4 = equal average of C-simple and MR probabilities).
Explanatory: MRo - MR (outside recordings), MR - R (D57: more children and multi-task), CL flag counts per class, and
C-simple per-class recall by recording-quality third (share of each recording the annotators left unmarked).
Main score = mean macro recall over timing, shape, pitch, quality. Paired child-level bootstrap, 2,000, seed 0.
Writes results/tables/round4/d58_contrasts.csv / .json, d58_flags.csv and d58_quality.csv.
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
from common import CLASSES  # noqa: E402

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


def load(part, pre, arm):
    files = [f"results/experiments/round4/{part}/{pre}_{arm}_{t}.npz" for t in MAIN]
    if all(os.path.exists(f) for f in files):
        return {t: np.load(f)["test"] for t, f in zip(MAIN, files)}
    return None


def preds_for(part):
    ref = np.load(runner.cell_path(cref.ref_cell("expert"), part, "real"))
    prob = {"ref": {t: ref[f"{t}__test"] for t in MAIN}}
    for arm, pre in [("R", "d57"), ("MR", "d58"), ("MRo", "d58"), ("CL", "d58")]:
        p = load(part, pre, arm)
        if p is not None:
            prob[arm] = p
    blends = {"B4": ["ref", "MR"]}
    for name, members in blends.items():
        if all(m in prob for m in members):
            prob[name] = {t: np.mean([prob[m][t] for m in members], axis=0) for t in MAIN}
    PROB[part] = prob
    return {k: {t: v[t].argmax(1) for t in MAIN} for k, v in prob.items()}


PROB = {}


rows = []
for part in PARTS:
    pr = preds_for(part)
    for a, b in [("MR", "ref"), ("CL", "ref"), ("B4", "ref"), ("MRo", "MR"), ("MR", "R")]:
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
df.to_csv("results/tables/round4/d58_contrasts.csv", index=False)
verdicts = {}
for c, harm_tasks in [("MR - ref", MAIN), ("CL - ref", MAIN), ("B4 - ref", MAIN)]:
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
json.dump({"verdicts": verdicts, "rule": "docs/decisions.md D58"},
          open("results/tables/round4/d58_contrasts.json", "w"), indent=1)
print(verdicts)


flag_rows = []
for part in PARTS:
    for t in MAIN:
        f = f"results/experiments/round4/{part}/d58_CL_{t}.npz"
        if not os.path.exists(f):
            continue
        fl = np.load(f)["flagged"].any(0)
        y = co.labels[t]
        for c in np.unique(y[y >= 0]):
            flag_rows.append({"partition": part, "task": t, "class": CLASSES[t][c], "n": int((y == c).sum()),
                              "flagged_in_any_fold": int((fl & (y == c)).sum())})
pd.DataFrame(flag_rows).to_csv("results/tables/round4/d58_flags.csv", index=False)

rec = pd.read_csv("data/processed/recordings.csv")
rec = rec[rec["is_primary_spot"] & rec["patient_id"].isin(cohort_ids)]
unmarked = {}
for pid, tsv in zip(rec["patient_id"], rec["tsv_relpath"]):
    m = pd.read_csv(tsv, sep="	", header=None, names=["start", "end", "label"])
    span = m["end"].max() - m["start"].min()
    unmarked.setdefault(pid, []).append(float((m["end"] - m["start"])[m["label"] == 0].sum() / span) if span > 0 else 1.0)
q = np.array([np.mean(unmarked.get(pid, [np.nan])) for pid in cohort_ids])
third = pd.qcut(q, 3, labels=["cleanest", "middle", "noisiest"]).astype(str)
qrows = []
for part in PARTS:
    if part not in PROB:
        continue
    for t in MAIN:
        y, pred = co.labels[t], PROB[part]["ref"][t].argmax(1)
        for c in np.unique(y[y >= 0]):
            for g in ["cleanest", "middle", "noisiest"]:
                r = (y == c) & (third == g)
                if r.sum():
                    qrows.append({"partition": part, "task": t, "class": CLASSES[t][c], "third": g, "n": int(r.sum()),
                                  "recall": float((pred[r] == c).mean())})
pd.DataFrame(qrows).to_csv("results/tables/round4/d58_quality.csv", index=False)
