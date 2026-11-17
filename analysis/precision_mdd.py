"""Minimum detectable paired difference (label counts only; critique round 1, item 4).

For each task, and for the primary macro endpoint, simulate two HYPOTHETICAL classifiers on the real
label distribution with the same child-level paired bootstrap as the real analysis, and find the
smallest true UMS difference whose 95% CI excludes 0 in >= 80% of simulations (power 0.8).
Also: CI half-width for location accuracy at n=120. No model output is used.

Run: PYTHONPATH=src .venv/Scripts/python.exe analysis/precision_mdd.py
"""
import json

import numpy as np
import pandas as pd

from hm.data.labels import CLASSES_A, LOCATION_CLASSES
from hm.eval import metrics as M
from hm.utils import PROCESSED, RESULTS

rng = np.random.default_rng(0)
pat = pd.read_csv(PROCESSED / "patients.csv")
four = pat[pat["has_all_four_spots"]]


def fake_preds(y, classes, recall, corr_with=None, rho=0.6):
    """Predictions with per-class recall ~recall; optionally correlated with another model's correctness."""
    out = y.copy()
    for i, t in enumerate(y):
        if corr_with is not None and rng.random() < rho:
            ok = corr_with[i] == t
        else:
            ok = rng.random() < recall
        if not ok:
            out[i] = rng.choice([c for c in classes if c != t])
    return out


def power(y, g, classes, base, delta, n_sim=40, n_boot=300):
    hits = 0
    for _ in range(n_sim):
        a = fake_preds(y, classes, base)
        b = fake_preds(y, classes, base + delta, corr_with=a)
        d = M.paired_bootstrap_diff(y, b, a, classes, n_boot=n_boot, seed=int(rng.integers(1e9)), groups=g)
        hits += d["lo"] > 0
    return hits / n_sim


rows = {}
for t in ["grading", "timing", "shape", "pitch", "quality"]:
    d = four[four[f"y_{t}_A"].notna()]
    y, g = d[f"y_{t}_A"].to_numpy(dtype=object), d["group_id"].to_numpy()
    mdd = None
    for delta in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        if power(y, g, CLASSES_A[t], 0.6, delta) >= 0.8:
            mdd = delta
            break
    rows[t] = {"n": int(len(y)), "base_recall_assumed": 0.6, "mdd_ums_power0.8": mdd}
    print(t, rows[t])

n = int(four["y_most_audible"].notna().sum())
for acc in (0.4, 0.6):
    rows[f"location_acc_{acc}_ci_halfwidth"] = round(1.96 * np.sqrt(acc * (1 - acc) / n), 3)
rows["location_n"] = n
out = RESULTS / "tables" / "precision_mdd_label_counts_only.json"
out.write_text(json.dumps(rows, indent=1))
print(json.dumps(rows, indent=1))
