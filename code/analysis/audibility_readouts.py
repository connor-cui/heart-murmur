"""D30 secondary readouts for a finished audibility run (declared before results; CIs only, no p-values).

1. Grading decoded by CirCor's rule (grading_rule_pred) vs the grading head (grading_pred), same run, same
   patients: paired child-level bootstrap of the UMS difference.
2. Soft-vs-Loud macro recall within the "heard at all four spots" stratum for both readouts (D25 rule 3).
3. Per-spot audibility: balanced accuracy at p > 0.5 and AUROC, over recorded spots of murmur-present
   patients with known locations (out-of-fold).

Outside the hashed package. Usage:
  HM_DATASET=circor PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/audibility_readouts.py RUN_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from heart_murmur.support.data.labels import CLASSES_A
from heart_murmur.support.evaluation import metrics as Mx
from heart_murmur.support.evaluation.grade_spread import spread
from heart_murmur.run.train_test_model_m import audibility_targets
from heart_murmur.support.paths_and_helpers import PROCESSED, SPOTS

run = Path(sys.argv[1])
wide = pd.read_csv(run / "predictions_wide.csv")
pat = pd.read_csv(PROCESSED / "patients.csv").set_index("patient_id")
groups = pat["group_id"]
out = {"run": run.name}

# 1. rule-decoded grading vs grading head
w = wide[wide["patient_id"].map(pat["y_grading_A"]).notna()].copy()
w["y"] = w["patient_id"].map(pat["y_grading_A"])
cls = CLASSES_A["grading"]
d = Mx.paired_bootstrap_diff(w["y"].to_numpy(), w["grading_rule_pred"].to_numpy(), w["grading_pred"].to_numpy(), cls,
                             groups=w["patient_id"].map(groups).to_numpy())
out["grading_rule_minus_head"] = {"ums_rule": Mx.ums(w["y"], w["grading_rule_pred"], cls),
                                  "ums_head": Mx.ums(w["y"], w["grading_pred"], cls),
                                  "diff": d["diff"], "ci95": [d["lo"], d["hi"]], "n": int(len(w))}

# 2. Soft vs Loud within the all-four stratum
sp = w["patient_id"].map(spread(pat.reset_index()))
s = w[(sp >= 4) & w["y"].isin(["Soft", "Loud"])]
for col in ["grading_pred", "grading_rule_pred"]:
    rec = {c: float((s.loc[s.y == c, col] == c).mean()) for c in ["Soft", "Loud"]}
    out[f"stratum_all4_{col}"] = {**rec, "macro": float(np.mean(list(rec.values()))),
                                  "n_soft": int((s.y == "Soft").sum()), "n_loud": int((s.y == "Loud").sum())}

# 3. per-spot audibility quality
A = audibility_targets(pat.loc[wide["patient_id"]].reset_index())
P = wide[[f"aud_p_{s_}" for s_ in SPOTS]].to_numpy()
present = wide["patient_id"].map(pat["Murmur"]).eq("Present").to_numpy()
y, p = A[present].ravel(), P[present].ravel()
keep = y >= 0
y, p = y[keep], p[keep]
out["audibility_present_patients"] = {"n_entries": int(keep.sum()), "positives": int(y.sum()),
                                      "balanced_accuracy_p05": float(balanced_accuracy_score(y, p > 0.5)),
                                      "auroc": float(roc_auc_score(y, p))}
dest = run / "audibility_readouts.json"
dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
