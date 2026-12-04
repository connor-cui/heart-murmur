"""Partition-independent tables (written to results/tables/diagnostics/overnight/common/).

Table 10, label stability between visits: children with two visits (two patient_ids sharing a group_id;
the visits are CC2014 and CC2015, about a year apart). For each task's Formulation-A label and for murmur
presence (y_presence), compare the two visits' labels. Pairs where either label is missing are dropped.
Reported for all such children and for the subset where both visits have all four spots. Percent
agreement with a Wilson 95% CI; Cohen's kappa with a bootstrap 95% CI over children (2,000 draws,
seed 0, children resampled with replacement; draws where kappa is undefined are dropped). Descriptive
only: real change in a year and label noise are mixed together.

Table 11, synthetic negative control: every saved run under data/interim/synthetic_null*/results/
experiments/, its per-task UMS and stored 95% CI from metrics.json, chance = 1/K, and whether the CI
contains chance. The first line of each folder's SYNTHETIC_DATA_README.txt is copied to say whether the
data really were generated in null mode.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from registry import CLASSES, ROOT, TASKS
from stats import N_BOOT, SEED, kappa, percentile_ci, wilson

PRESENCE = ["Absent", "Present", "Unknown"]


def label_stability(out_dir):
    pat = pd.read_csv(f"{ROOT}/data/processed/patients.csv")
    two = pat.groupby("group_id")["patient_id"].transform("size") == 2
    p = pat[two].sort_values(["group_id", "Campaign"])
    first = p.groupby("group_id").nth(0).set_index("group_id")
    second = p.groupby("group_id").nth(1).set_index("group_id")
    four = first["has_all_four_spots"] & second["has_all_four_spots"]
    rows, tabs = [], []
    for target, col, labels in [(t, f"y_{t}_A", CLASSES[t]) for t in TASKS] + [("presence", "y_presence", PRESENCE)]:
        for subset, keep in [("all two-visit children", pd.Series(True, index=first.index)),
                             ("both visits four-spot", four)]:
            a = first.loc[keep, col]
            b = second.loc[keep, col]
            ok = a.isin(labels) & b.isin(labels)
            a, b = a[ok].to_numpy(), b[ok].to_numpy()
            n = len(a)
            agree = int((a == b).sum())
            lo, hi = wilson(agree, n)
            k = kappa(a, b, labels)
            rng = np.random.default_rng(SEED)
            boots = []
            for _ in range(N_BOOT):
                i = rng.integers(0, n, n)
                boots.append(kappa(a[i], b[i], labels))
            klo, khi = percentile_ci(boots)
            rows.append({"label": target, "subset": subset, "n_children": n, "n_agree": agree,
                         "percent_agreement": agree / n if n else np.nan, "agree_lo": lo, "agree_hi": hi,
                         "kappa": k, "kappa_lo": klo, "kappa_hi": khi,
                         "n_changed_murmur_to_normal": int(np.sum((a != labels[0]) & (b == labels[0]))) if target != "presence" else np.nan,
                         "n_changed_normal_to_murmur": int(np.sum((a == labels[0]) & (b != labels[0]))) if target != "presence" else np.nan})
            ct = pd.crosstab(pd.Series(a, name="visit_1_CC2014"), pd.Series(b, name="visit_2_CC2015"))
            ct = ct.reindex(index=labels, columns=labels, fill_value=0)
            for i in labels:
                for j in labels:
                    tabs.append({"label": target, "subset": subset, "visit_1_CC2014": i, "visit_2_CC2015": j,
                                 "n": int(ct.loc[i, j])})
    pd.DataFrame(rows).to_csv(f"{out_dir}/label_stability.csv", index=False)
    pd.DataFrame(tabs).to_csv(f"{out_dir}/label_stability_crosstab.csv", index=False)
    return pd.DataFrame(rows)


def synthetic_controls(out_dir):
    rows = []
    for ds in sorted(glob.glob(f"{ROOT}/data/interim/synthetic_null*")):
        readme = f"{ds}/SYNTHETIC_DATA_README.txt"
        note = open(readme, encoding="utf-8").readline().strip() if os.path.exists(readme) else ""
        null_mode = "null_signal=True" in note
        for run in sorted(glob.glob(f"{ds}/results/experiments/*")):
            f = f"{run}/metrics.json"
            if not os.path.exists(f):
                continue
            m = json.load(open(f, encoding="utf-8"))
            for t in TASKS:
                if t not in m or not isinstance(m[t], dict) or "ums" not in m[t]:
                    continue
                ci = m[t].get("ums_ci95", {})
                chance = 1 / len(m[t].get("classes", CLASSES[t]))
                rows.append({"dataset": os.path.basename(ds), "readme_says": note, "null_mode": null_mode,
                             "run": os.path.basename(run), "task": t, "n": m[t].get("n"), "ums": m[t]["ums"],
                             "ci_lo": ci.get("lo"), "ci_hi": ci.get("hi"), "chance": chance,
                             "ci_contains_chance": (ci.get("lo", np.nan) <= chance <= ci.get("hi", np.nan))})
    d = pd.DataFrame(rows)
    d.to_csv(f"{out_dir}/synthetic_negative_control.csv", index=False)
    return d
