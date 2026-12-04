"""(Claude, overnight run) Phase 1 negative control: C-simple's own pipeline (expert marks, primary partition) on
grouped label permutations (runner.labels_for('null<s>'): whole children permuted, children seen twice permuted
among themselves, all task labels moving together). UMS should sit at chance (1/K per task; main score 0.271).

  python code/analysis/overnight/perm_null_summary.py
Out: results/tables/overnight/perm_null_csimple.csv (one row per permutation and task) and .json (summary)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid"))
import csimple_ref as cr  # noqa: E402
import procedure as pr  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, MAIN, TABLES, TASKS, Cohort, atomic_write_json  # noqa: E402

co = Cohort()
rows = []
for s in range(1, 21):
    mode = f"null{s}"
    path = runner.cell_path(cr.ref_cell("expert"), "primary", mode)
    if not os.path.exists(path):
        continue
    z = np.load(path)
    lab = runner.labels_for(mode, co)
    boot = pr.StratifiedChildBootstrap(lab, co.groups, tasks=TASKS)
    preds = {t: z[f"{t}__test"].argmax(1) for t in TASKS}
    for t in TASKS:
        y = lab[t]
        m = y >= 0
        ums = pr.ums_fixed(y[m], preds[t][m], len(CLASSES[t]))
        bs = [pr.ums_fixed(y[r], preds[t][r], len(CLASSES[t])) for r in boot.rows[t]]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rows.append({"permutation": s, "task": t, "ums": ums, "ci95_lo": lo, "ci95_hi": hi,
                     "chance": 1 / len(CLASSES[t]), "ci_includes_chance": lo <= 1 / len(CLASSES[t]) <= hi,
                     "mean_inner_score_chosen": float(np.nanmean(z[f"{t}__scores"].max(1)))})
df = pd.DataFrame(rows)
os.makedirs(TABLES, exist_ok=True)
df.to_csv(f"{TABLES}/perm_null_csimple.csv", index=False)
main = df[df.task.isin(MAIN)].groupby("permutation")["ums"].mean()
summary = {"n_permutations": int(df.permutation.nunique()), "main_score_per_permutation": main.round(4).to_dict(),
           "main_score_mean": float(main.mean()), "main_score_min": float(main.min()), "main_score_max": float(main.max()),
           "chance_main": float(np.mean([1 / len(CLASSES[t]) for t in MAIN])),
           "task_rows_with_ci_including_chance": int(df.ci_includes_chance.sum()), "task_rows": int(len(df)),
           "note": "C-simple on real features with permuted labels; bootstrap holds predictions fixed"}
atomic_write_json(f"{TABLES}/perm_null_csimple.json", summary)
print(json.dumps(summary, indent=1))
