"""Declared secondary analysis: is "grading" just "how many spots carry the murmur"?

In the four-spot cohort, grade I/VI murmurs were all heard at < 4 spots and III/VI at all 4. This
module splits grading recall by spread (from CirCor 'Murmur locations' — analysis only, never a model
input) and scores the annotation-based reference rule "Loud iff heard at all four primary spots".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from heart_murmur.support.paths_and_helpers import PROCESSED, SPOTS


def spread(pat: pd.DataFrame) -> pd.Series:
    """patient_id -> number of primary spots where the murmur was annotated (NaN if no murmur)."""
    n = pat["Murmur locations"].apply(
        lambda v: sum(s in SPOTS for s in v.split("+")) if isinstance(v, str) else np.nan)
    return pd.Series(n.values, index=pat["patient_id"])


def grade_spread_table(preds: pd.DataFrame, pat: pd.DataFrame | None = None) -> pd.DataFrame:
    """preds: grading rows (patient_id, y_true, y_pred). Returns recall per (true class, spread group)."""
    pat = pd.read_csv(PROCESSED / "patients.csv") if pat is None else pat
    g = preds[preds["task"] == "grading"].copy()
    sp = spread(pat)
    g["spread_group"] = g["patient_id"].map(sp).map(lambda n: "no murmur" if pd.isna(n) else ("all 4" if n >= 4 else "<4"))
    rows = []
    for (cls, grp), d in g.groupby(["y_true", "spread_group"]):
        rows.append({"true_class": cls, "spread": grp, "n": len(d), "recall": float((d["y_pred"] == cls).mean())})
    # Reference rule (annotation-based, not a model): Normal if no murmur, Loud iff heard at all four.
    ref = g["spread_group"].map({"no murmur": "Normal", "all 4": "Loud", "<4": "Soft"})
    for cls in sorted(g["y_true"].unique()):
        m = g["y_true"] == cls
        rows.append({"true_class": cls, "spread": "REFERENCE RULE", "n": int(m.sum()),
                     "recall": float((ref[m] == cls).mean())})
    return pd.DataFrame(rows)
