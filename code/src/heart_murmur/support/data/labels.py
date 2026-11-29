"""Per-task label definitions and eligibility.

Two formulations are kept strictly apart (see docs/method_plan.md):

Formulation A ("full-task", Nogueira-style): classes = Normal + the paper's murmur subclasses.
    Normal  = Murmur == "Absent".
    Murmur subclasses = the systolic attribute value, mapped as in Nogueira et al. Table 1.
    NOT eligible (left out of the task, never relabelled as Normal):
      - Murmur == "Unknown"                         (status not determinable from recordings)
      - Murmur == "Present" with no systolic label  (e.g. diastolic-only murmur)
      - attribute values the paper does not model   (Late-systolic, Crescendo, Musical)
Formulation B ("conditional"): only Murmur == "Present" patients with a modelled attribute value;
    classes are the murmur subclasses only.

Grading follows the paper's text: soft = Levine I-II/VI, loud = III-IV/VI. CirCor v1.0.3 contains
only I/VI, II/VI and III/VI systolic grades.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TASKS = ["grading", "timing", "shape", "pitch", "quality"]
SOURCE_COL = {
    "grading": "Systolic murmur grading", "timing": "Systolic murmur timing",
    "shape": "Systolic murmur shape", "pitch": "Systolic murmur pitch", "quality": "Systolic murmur quality",
}
# raw CirCor value -> project class name. Values absent from a map are "not modelled".
VALUE_MAP = {
    "grading": {"I/VI": "Soft", "II/VI": "Soft", "III/VI": "Loud"},
    "timing": {"Early-systolic": "Early", "Mid-systolic": "Mid", "Holosystolic": "Holo"},
    "shape": {"Decrescendo": "Decrescendo", "Diamond": "Diamond", "Plateau": "Plateau"},
    "pitch": {"Low": "Low", "Medium": "Medium", "High": "High"},
    "quality": {"Blowing": "Blowing", "Harsh": "Harsh"},
}
NORMAL = "Normal"
CLASSES_A = {t: [NORMAL] + list(dict.fromkeys(VALUE_MAP[t].values())) for t in TASKS}
CLASSES_B = {t: list(dict.fromkeys(VALUE_MAP[t].values())) for t in TASKS}
# D32: CirCor's clinical Outcome label (expert's overall judgement); not one of the murmur TASKS.
OUTCOME_CLASSES = ["Normal", "Abnormal"]
CLASSES_A["outcome"] = OUTCOME_CLASSES
CLASSES_B["outcome"] = OUTCOME_CLASSES

# Severity order used ONLY for grading's late fusion (Normal < Soft < Loud), which is ordinal.
# For the nominal tasks the paper gives no order; see heart_murmur.methods.models.baseline_b0_random_forest for the declared rule.
GRADING_SEVERITY = {"Normal": 0, "Soft": 1, "Loud": 2}

PRESENCE_CLASSES = ["Absent", "Present", "Unknown"]
LOCATION_CLASSES = ["AV", "PV", "TV", "MV"]


def task_label_A(row: pd.Series, task: str):
    """Return the Formulation-A label, or None if the patient is not eligible for this task."""
    if row["Murmur"] == "Absent":
        return NORMAL
    if row["Murmur"] != "Present":
        return None
    raw = row[SOURCE_COL[task]]
    if pd.isna(raw):
        return None
    return VALUE_MAP[task].get(raw)  # None for unmodelled values (Late-systolic, Crescendo, Musical)


def task_label_B(row: pd.Series, task: str):
    if row["Murmur"] != "Present":
        return None
    raw = row[SOURCE_COL[task]]
    return None if pd.isna(raw) else VALUE_MAP[task].get(raw)


def ineligibility_reason(row: pd.Series, task: str) -> str:
    if row["Murmur"] == "Absent":
        return ""
    if row["Murmur"] == "Unknown":
        return "murmur_unknown"
    if pd.isna(row[SOURCE_COL[task]]):
        return "no_systolic_label"
    if row[SOURCE_COL[task]] not in VALUE_MAP[task]:
        return f"unmodelled_value:{row[SOURCE_COL[task]]}"
    return ""


def most_audible_label(row: pd.Series):
    """Valid only for Present patients whose annotated most-audible spot is one of the four."""
    v = row["Most audible location"]
    if row["Murmur"] != "Present" or pd.isna(v) or v not in LOCATION_CLASSES:
        return None
    return v


def add_task_columns(pat: pd.DataFrame) -> pd.DataFrame:
    pat = pat.copy()
    for t in TASKS:
        pat[f"y_{t}_A"] = pat.apply(lambda r: task_label_A(r, t), axis=1)
        pat[f"y_{t}_B"] = pat.apply(lambda r: task_label_B(r, t), axis=1)
        pat[f"inelig_{t}"] = pat.apply(lambda r: ineligibility_reason(r, t), axis=1)
    pat["y_presence"] = pat["Murmur"]
    pat["y_most_audible"] = pat.apply(most_audible_label, axis=1)
    # A most-audible label is only meaningful in the 4-spot model if that spot was recorded.
    pat["most_audible_recorded"] = pat.apply(
        lambda r: bool(r["y_most_audible"]) and r.get(f"n_{r['y_most_audible']}", 0) > 0 if r["y_most_audible"] else False,
        axis=1)
    return pat


def task_frame(pat: pd.DataFrame, task: str, formulation: str = "A") -> pd.DataFrame:
    col = f"y_{task}_{formulation}"
    return pat.loc[pat[col].notna(), ["patient_id", col]].rename(columns={col: "y"})
