"""D44 readout: did C-simple-plus (extra children + where-in-systole features) beat C-simple?

Same paired bootstrap as D42/D43: main score = average macro recall over timing, shape, pitch and quality;
2,000 draws over children, seed 0. Rule (docs/decisions.md, D44): an improvement if the lower bound is above 0
on the primary partition and the difference is above 0 on rep1 and rep2.

Run from the project root:  python code/analysis/d44_readout.py
"""
import json
import os

import numpy as np
import pandas as pd

os.chdir("D:/Connor's_Drive/heart-murmur")
MAIN = ["timing", "shape", "pitch", "quality"]
PLUS = "results/experiments/c_simple_plus"


def macro_recall(y_true, y_pred):
    return np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)])


def load(path):
    p = pd.read_csv(path)
    return p[["patient_id", "task", "y_true", "y_pred"]]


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
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(main_score(a) - main_score(b), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "draws_used": len(diffs)}


out = {}
for partition in ["primary", "rep1", "rep2"]:
    base = load(f"results/experiments/simple_c/{partition}/predictions.csv")
    for variant in ["plus", "extra", "timing"]:
        path = f"{PLUS}/{variant}_{partition}/predictions.csv"
        if not os.path.exists(path):
            continue
        new = load(path)
        r = paired_difference(new, base)
        grading = {name: float(round(macro_recall(p[p.task == "grading"].y_true.to_numpy(),
                                                  p[p.task == "grading"].y_pred.to_numpy()), 3))
                   for name, p in [("new", new), ("C-simple", base)]}
        r.update({"main_score": float(round(main_score(new), 4)), "c_simple": float(round(main_score(base), 4)),
                  "grading": grading})
        out[f"{variant} {partition}"] = r
        print(f"{variant:7s} {partition:8s} {r['main_score']:.3f} vs C-simple {r['c_simple']:.3f}: "
              f"{r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  grading {grading}")
os.makedirs("results/tables/diagnostics", exist_ok=True)
with open("results/tables/diagnostics/d44_c_simple_plus.json", "w") as f:
    json.dump(out, f, indent=1)
