"""D32 readouts on one partition: Outcome performance of M-out, Out-only and the murmur rule.

Murmur rule (no training): Abnormal if the reference M run's presence head predicted Present or Unknown.
Reports Outcome UMS (balanced accuracy), Abnormal sensitivity and specificity for each, paired child-level
bootstrap differences against the rule (question 2), and Abnormal recall among patients WITHOUT a murmur
(explanatory). Outside the hashed package. Usage:
  HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/outcome_readouts.py --m M_RUN --mout MOUT_RUN --outonly OUTONLY_RUN --out FILE.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from heart_murmur.support.data.labels import OUTCOME_CLASSES
from heart_murmur.support.evaluation import metrics as Mx
from heart_murmur.support.paths_and_helpers import PROCESSED

ap = argparse.ArgumentParser()
ap.add_argument("--m", required=True)
ap.add_argument("--mout", required=True)
ap.add_argument("--outonly", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

pat = pd.read_csv(PROCESSED / "patients.csv").set_index("patient_id")
m = pd.read_csv(Path(a.m) / "predictions_wide.csv").set_index("patient_id")
mo = pd.read_csv(Path(a.mout) / "predictions_wide.csv").set_index("patient_id")
oo = pd.read_csv(Path(a.outonly) / "predictions_wide.csv").set_index("patient_id")
pids = mo.index[mo.index.map(pat["Outcome"]).notna()]
assert set(pids) <= set(oo.index) and set(pids) <= set(m.index), "runs cover different patients"
assert (mo.loc[pids, "fold"] == oo.loc[pids, "fold"]).all() and (mo.loc[pids, "fold"] == m.loc[pids, "fold"]).all(), "folds differ"
y = pat.loc[pids, "Outcome"].to_numpy()
groups = pat.loc[pids, "group_id"].to_numpy()
preds = {
    "m_out": mo.loc[pids, "outcome_pred"].to_numpy(),
    "out_only": oo.loc[pids, "outcome_pred"].to_numpy(),
    "murmur_rule": m.loc[pids, "presence_pred"].map(lambda s: "Abnormal" if s in ("Present", "Unknown") else "Normal").to_numpy(),
}
out = {"n": int(len(pids)), "class_counts": {c: int((y == c).sum()) for c in OUTCOME_CLASSES}, "arms": {}, "paired_vs_rule": {}}
no_murmur = pat.loc[pids, "Murmur"].eq("Absent").to_numpy()
for name, p in preds.items():
    rec = Mx.per_class_recall(y, p, OUTCOME_CLASSES)
    ci = Mx.bootstrap_metric(y, p, OUTCOME_CLASSES, "ums", groups=groups).as_dict()
    nm = y[no_murmur] == "Abnormal"
    out["arms"][name] = {"ums": float(sum(rec.values()) / 2), "ums_ci95": [ci["lo"], ci["hi"]],
                         "sensitivity_abnormal": float(rec["Abnormal"]), "specificity": float(rec["Normal"]),
                         "abnormal_recall_among_no_murmur": float((p[no_murmur][nm] == "Abnormal").mean()),
                         "n_abnormal_no_murmur": int(nm.sum())}
for name in ("m_out", "out_only"):
    d = Mx.paired_bootstrap_diff(y, preds[name], preds["murmur_rule"], OUTCOME_CLASSES, groups=groups)
    out["paired_vs_rule"][name] = {"diff": d["diff"], "ci95": [d["lo"], d["hi"]]}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
