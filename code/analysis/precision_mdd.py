"""Minimum detectable paired difference (label counts only; critique round 1, item 4).

For each task, and for the primary macro endpoint, simulate two HYPOTHETICAL classifiers on the real
label distribution with the same child-level paired bootstrap as the real analysis, and find the
smallest true UMS difference whose 95% CI excludes 0 in >= 80% of simulations (power 0.8).
Also: CI half-width for location accuracy at n=120. No model output is used.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/precision_mdd.py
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


def fake_preds(y, classes, recall, corr_with=None, rho=0.6, base=None):
    """Predictions with expected per-class recall = `recall`.

    With corr_with (model A's predictions) the two models share mistakes: with probability rho the
    correctness of A is copied, otherwise correctness is drawn with recall r2 chosen so that the
    OVERALL recall is still `recall` (bug fix 17:41: the first version let the copying dilute the
    intended difference to 0.4*delta, which is why every MDD came out null).
    """
    out = y.copy()
    r2 = recall if corr_with is None else min(1.0, (recall - rho * base) / (1 - rho))
    for i, t in enumerate(y):
        if corr_with is not None and rng.random() < rho:
            ok = corr_with[i] == t
        else:
            ok = rng.random() < r2
        if not ok:
            out[i] = rng.choice([c for c in classes if c != t])
    return out


def power(y, g, classes, base, delta, n_sim=40, n_boot=300):
    hits = 0
    for _ in range(n_sim):
        a = fake_preds(y, classes, base)
        b = fake_preds(y, classes, base + delta, corr_with=a, base=base)
        d = M.paired_bootstrap_diff(y, b, a, classes, n_boot=n_boot, seed=int(rng.integers(1e9)), groups=g)
        hits += d["lo"] > 0
    return hits / n_sim


def power_macro(frames, groups, base, delta, n_sim=30, n_boot=200):
    """Power for the primary endpoint (macro over 4 tasks), same construction per task."""
    hits = 0
    for _ in range(n_sim):
        fa, fb = {}, {}
        for t, d in frames.items():
            y = d["y"].to_numpy(dtype=object)
            a = fake_preds(y, CLASSES_A[t], base)
            b = fake_preds(y, CLASSES_A[t], base + delta, corr_with=a, base=base)
            fa[t] = pd.DataFrame({"patient_id": d["patient_id"], "y_true": y, "y_pred": a})
            fb[t] = pd.DataFrame({"patient_id": d["patient_id"], "y_true": y, "y_pred": b})
        r = M.paired_bootstrap_macro(fb, fa, CLASSES_A, groups, n_boot=n_boot, seed=int(rng.integers(1e9)))
        hits += r["lo"] > 0
    return hits / n_sim


rows = {}
for t in ["grading", "timing", "shape", "pitch", "quality"]:
    d = four[four[f"y_{t}_A"].notna()]
    y, g = d[f"y_{t}_A"].to_numpy(dtype=object), d["group_id"].to_numpy()
    mdd = None
    for delta in [0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]:
        if power(y, g, CLASSES_A[t], 0.6, delta) >= 0.8:
            mdd = delta
            break
    rows[t] = {"n": int(len(y)), "base_recall_assumed": 0.6, "mdd_ums_power0.8": mdd}
    print(t, rows[t])

frames = {t: four[four[f"y_{t}_A"].notna()][["patient_id", f"y_{t}_A"]].rename(columns={f"y_{t}_A": "y"})
          for t in ["timing", "shape", "pitch", "quality"]}
groups = dict(zip(four["patient_id"], four["group_id"]))
for delta in [0.02, 0.03, 0.04, 0.06, 0.08]:
    pw = power_macro(frames, groups, 0.6, delta)
    print("primary macro delta", delta, "power", pw)
    if pw >= 0.8:
        rows["primary_macro_4tasks_mdd_power0.8"] = delta
        break
rows["primary_macro_assumptions"] = "base recall 0.6, rho 0.6 shared-correctness between models"
n = int(four["y_most_audible"].notna().sum())
for acc in (0.4, 0.6):
    rows[f"location_acc_{acc}_ci_halfwidth"] = round(1.96 * np.sqrt(acc * (1 - acc) / n), 3)
rows["location_n"] = n
out = RESULTS / "tables" / "precision_mdd_label_counts_only.json"
out.write_text(json.dumps(rows, indent=1))
print(json.dumps(rows, indent=1))
