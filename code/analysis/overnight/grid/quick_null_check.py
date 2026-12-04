"""(Claude, overnight run) Quick null check before real labels (D46 null rule, single inner run, no shortlist re-score):
the nested estimate of the procedure on the label-permutation null must sit at chance (0.271). The full null
analysis with the shortlist re-score is analyze.py --labels null1.
Out: results/tables/overnight/primary_null1/quick_null_check.json"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import procedure as pr  # noqa: E402
import runner  # noqa: E402
from common import MAIN, TABLES, TASKS, Cohort, Folds, atomic_write_json  # noqa: E402
from grid_run import load_cells  # noqa: E402

co = Cohort()
folds = Folds(co, "primary")
labels = runner.labels_for("null1", co)
paths = [runner.cell_path(c["spec"], "primary", "null1") for c in load_cells()]
paths = [p for p in paths if os.path.exists(p)]
proc = pr.Procedure(paths, folds, labels)
preds, log = pr.nested_predictions(proc, tasks=TASKS, rescore=None)
ms, per = pr.main_score(preds, labels)
boot = pr.StratifiedChildBootstrap(labels, co.groups)
import numpy as np  # noqa: E402
d = np.zeros(boot.n_boot)
for t in MAIN:
    y = labels[t]
    from common import CLASSES
    for b, rows in enumerate(boot.rows[t]):
        d[b] += pr.ums_fixed(y[rows], preds[t][rows], len(CLASSES[t])) / len(MAIN)
lo, hi = np.quantile(d, [0.025, 0.975])
out = {"n_cells": len(paths), "nested_main_null": ms, "per_task": per, "ci95": [float(lo), float(hi)], "chance": 0.2708,
       "ci_includes_chance": bool(lo <= 0.2708 <= hi), "mean_inner_of_winners": float(log.inner.mean()),
       "note": "single inner run, no shortlist re-score; quick gate before real labels"}
atomic_write_json(f"{TABLES}/primary_null1/quick_null_check.json", out)
print(json.dumps(out, indent=1))
