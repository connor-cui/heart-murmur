"""Planning aid: how precise can UMS be on this cohort? Uses LABEL COUNTS ONLY.

For each task (four-spot cohort, Formulation A):
  - points_per_patient_rarest: UMS change (percentage points) from flipping ONE patient of the rarest class
  - simulated 95% CI half-width of UMS for a HYPOTHETICAL classifier whose per-class recall equals r
    (errors spread uniformly over the other classes), using the same child-level stratified bootstrap
    as the real evaluation.
No model is trained and no real prediction is used, so this is not a research result.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.evaluation.precision_analysis
"""
import numpy as np
import pandas as pd

from heart_murmur.support.data.labels import CLASSES_A, TASKS
from heart_murmur.support.evaluation import metrics as M
from heart_murmur.support.paths_and_helpers import PROCESSED, RESULTS


def simulate(y, groups, classes, recall, rng, n_boot=500):
    y = np.asarray(y, dtype=object)
    p = y.copy()
    for i, t in enumerate(y):
        if rng.random() > recall:
            p[i] = rng.choice([c for c in classes if c != t])
    b = M.bootstrap_metric(y, p, classes, "ums", n_boot=n_boot, seed=int(rng.integers(1e9)), groups=groups)
    return (b.hi - b.lo) / 2


def main():
    pat = pd.read_csv(PROCESSED / "patients.csv")
    four = pat[pat["has_all_four_spots"]]
    rng = np.random.default_rng(0)
    rows = []
    for t in TASKS:
        d = four[four[f"y_{t}_A"].notna()]
        y, g = d[f"y_{t}_A"].to_numpy(), d["group_id"].to_numpy()
        counts = {c: int((y == c).sum()) for c in CLASSES_A[t]}
        k = len(CLASSES_A[t])
        rarest = min(counts, key=counts.get)
        row = {"task": t, "n": len(y), "classes": k, "rarest_class": rarest, "rarest_n": counts[rarest],
               "points_per_patient_rarest": round(100 / (k * counts[rarest]), 2)}
        for r in (0.6, 0.8):
            hw = np.mean([simulate(y, g, CLASSES_A[t], r, rng) for _ in range(5)])
            row[f"sim_ci_halfwidth_pts_recall{r}"] = round(100 * hw, 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = RESULTS / "tables" / "precision_analysis_label_counts_only.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
