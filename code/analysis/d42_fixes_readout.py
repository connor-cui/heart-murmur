"""D42 readout: did the fixes work? Compares prediction sets made by model_c_probabilities.py.

Main score = average macro recall over timing, shape, pitch and quality (as everywhere in the project).
Differences come with a paired bootstrap over children: the same children are drawn for both versions,
2,000 times, so the interval shows how much the difference could change with a different set of children.

Run from the project root:  python code/analysis/d42_fixes_readout.py primary
"""
import json
import os
import sys

import numpy as np
import pandas as pd

os.chdir("D:/Connor's_Drive/heart-murmur")
partition = sys.argv[1] if len(sys.argv) > 1 else "primary"
MAIN = ["timing", "shape", "pitch", "quality"]
FOLDER = "results/experiments/c_probabilities"


def macro_recall(y_true, y_pred):
    return np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)])


def load(kind, column):
    p = pd.read_csv(f"{FOLDER}/{kind}_{partition}/predictions.csv")
    return p[["patient_id", "task", "y_true", column]].rename(columns={column: "y_pred"})


def main_score(preds):
    return np.mean([macro_recall(preds[preds.task == t].y_true.to_numpy(), preds[preds.task == t].y_pred.to_numpy())
                    for t in MAIN])


def paired_difference(a, b, draws=2000):
    """Main score of a minus b, with a 95% paired bootstrap interval over children."""
    both = a.merge(b, on=["patient_id", "task", "y_true"], suffixes=("_a", "_b"))
    children = np.array(sorted(both.patient_id.unique()))
    by_task = {t: both[both.task == t] for t in MAIN}
    index = {t: {pid: np.where(by_task[t].patient_id.to_numpy() == pid)[0] for pid in children} for t in MAIN}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(draws):
        pick = rng.choice(children, size=len(children), replace=True)
        scores = []
        for t in MAIN:
            rows = np.concatenate([index[t][pid] for pid in pick])
            d = by_task[t].iloc[rows]
            y = d.y_true.to_numpy()
            if len(np.unique(y)) < len(np.unique(by_task[t].y_true)):
                break  # a class went missing in this draw; skip it
            scores.append(macro_recall(y, d.y_pred_a.to_numpy()) - macro_recall(y, d.y_pred_b.to_numpy()))
        if len(scores) == len(MAIN):
            diffs.append(np.mean(scores))
    point = main_score(a) - main_score(b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "draws_used": len(diffs)}


versions = {}
for kind in ["expert", "auto", "trained"]:
    if os.path.exists(f"{FOLDER}/{kind}_{partition}/predictions.csv"):
        versions[kind] = load(kind, "y_pred")
        versions[kind + "+offset"] = load(kind, "y_pred_offset")
# The saved C-simple (experts' marks) has the same labels as the "expert" rerun (D41), so it stands in for it
if "expert" not in versions:
    saved = pd.read_csv(f"results/experiments/simple_c/{partition}/predictions.csv")
    versions["expert"] = saved[["patient_id", "task", "y_true", "y_pred"]]
# Model M, the reference for fully automatic use (D36)
M_RUNS = {"primary": "20261117-215827_m_attention_mtl_full", "rep1": "20261118-102941_m_attention_mtl_full_split-rep1",
          "rep2": "20261118-121449_m_attention_mtl_full_split-rep2"}
m = pd.read_csv(f"results/experiments/{M_RUNS[partition]}/predictions.csv")
versions["M"] = m[["patient_id", "task", "y_true", "y_pred"]]

print("Main score per version:")
for name, p in versions.items():
    per_task = {t: round(macro_recall(p[p.task == t].y_true.to_numpy(), p[p.task == t].y_pred.to_numpy()), 3)
                for t in ["grading"] + MAIN}
    print(f"  {name:16s} {main_score(p):.3f}  {per_task}")

comparisons = [("trained", "auto", "Fix 1: trained finder vs old automatic finder"),
               ("trained", "expert", "Fix 1: trained finder vs experts' marks"),
               ("trained", "M", "Fix 1: trained finder vs model M"),
               ("auto", "M", "Old automatic finder vs model M"),
               ("expert+offset", "expert", "Fix 2: Normal offset, expert features"),
               ("auto+offset", "auto", "Fix 2: Normal offset, old automatic features"),
               ("trained+offset", "trained", "Fix 2: Normal offset, trained-finder features")]
out = {}
print("\nPaired differences (main score):")
for a, b, label in comparisons:
    if a in versions and b in versions:
        r = paired_difference(versions[a], versions[b])
        out[label] = r
        print(f"  {label}: {r['difference']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
os.makedirs(f"results/tables/diagnostics/{partition}", exist_ok=True)
with open(f"results/tables/diagnostics/{partition}/d42_fixes.json", "w") as f:
    json.dump(out, f, indent=1)
