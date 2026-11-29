"""D25 rule 3 (declared before results): does grading track loudness beyond murmur spread?

Within the stratum of murmurs heard at ALL FOUR spots (Soft vs Loud only), compute the macro recall
(mean of Soft recall and Loud recall, where a prediction counts only if it equals the true class) with a
child-level stratified bootstrap. Grading "tracks loudness" only if the lower 95% bound exceeds 0.5,
the value of the spread-only reference rule in this stratum (it calls every all-four murmur Loud).

Outside the hashed `src/heart_murmur` package, so it does not change code_hash. Usage:
  HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/grade_stratum_test.py RUN_DIR [RUN_DIR ...] [--out FILE]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from heart_murmur.support.evaluation.grade_spread import spread
from heart_murmur.support.paths_and_helpers import PROCESSED, ROOT

pat = pd.read_csv(PROCESSED / "patients.csv")
sp = spread(pat)
groups = pat.set_index("patient_id")["group_id"]
args = sys.argv[1:]
dest = ROOT / "results" / "tables" / "grade_stratum_test.json"
if "--out" in args:  # D34: later readouts write their own file and leave the D25 one untouched
    i = args.index("--out")
    dest = Path(args[i + 1])
    args = args[:i] + args[i + 2:]
out = {}
for run in args:
    run = Path(run)
    p = pd.read_csv(run / "predictions.csv")
    g = p[(p.task == "grading") & p.y_true.isin(["Soft", "Loud"])].copy()
    g = g[g.patient_id.map(sp) >= 4]
    g["hit"] = (g.y_pred == g.y_true).astype(float)
    g["child"] = g.patient_id.map(groups)

    def macro(d):
        return float(np.mean([d[d.y_true == c].hit.mean() for c in ["Soft", "Loud"]]))

    rng = np.random.default_rng(0)
    by = {c: {k: v for k, v in g[g.y_true == c].groupby("child")} for c in ["Soft", "Loud"]}
    boots = []
    for _ in range(4000):
        parts = []
        for c, d in by.items():
            keys = list(d)
            parts += [d[k] for k in rng.choice(keys, size=len(keys), replace=True)]
        boots.append(macro(pd.concat(parts)))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    out[run.name] = {"n_soft": int((g.y_true == "Soft").sum()), "n_loud": int((g.y_true == "Loud").sum()),
                     "recall_soft": float(g[g.y_true == "Soft"].hit.mean()),
                     "recall_loud": float(g[g.y_true == "Loud"].hit.mean()),
                     "macro": macro(g), "ci95": [float(lo), float(hi)], "n_boot": 4000,
                     "tracks_loudness_rule3": bool(lo > 0.5)}
    print(run.name, json.dumps(out[run.name]))
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", dest)
