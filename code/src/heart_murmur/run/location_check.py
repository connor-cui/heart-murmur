"""H2: most-audible-location analysis for a finished unified-model run.

Compares on the SAME patients (four-spot, Murmur Present, annotated location recorded):
  - the model's location head
  - attention argmax (attention-pooling runs only) — an ANALYSIS of agreement, not an explanation
  - majority location from training folds
  - band-passed RMS energy (no training)
and also reports presence UMS from the same run.

PREPARATION MODE (default): validates inputs on the smoke run and computes NO metrics.
FULL MODE: --full-mode --i-confirm-isef-forms-signed
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.location_check --run results/experiments/<RUN_ID> --full-mode --i-confirm-isef-forms-signed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from heart_murmur.support.data.labels import LOCATION_CLASSES, PRESENCE_CLASSES
from heart_murmur.support.evaluation import metrics as M
from heart_murmur.support.evaluation.location_baselines import energy_prediction, majority_per_fold, rms_energy
from heart_murmur.support.paths_and_helpers import IS_SYNTHETIC, PROCESSED, SPLITS, WORKSPACE, assert_synthetic_workspace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--i-confirm-isef-forms-signed", action="store_true")
    ap.add_argument("--user-authorized", action="store_true",
                    help="class project: real-data runs authorised by the user (docs/compliance_review.md)")
    a = ap.parse_args()
    full = (a.full_mode and (a.i_confirm_isef_forms_signed or a.user_authorized)) or IS_SYNTHETIC
    run = Path(a.run)
    assert_synthetic_workspace()
    import yaml

    run_mode = yaml.safe_load((run / "config.yaml").read_text()).get("mode")
    if IS_SYNTHETIC and WORKSPACE not in run.resolve().parents:
        raise SystemExit("Synthetic mode only analyses runs inside the synthetic workspace.")
    if full and run_mode not in ("full", "synthetic" if IS_SYNTHETIC else "full"):
        raise SystemExit(f"{run} is a {run_mode} run; location metrics need a FULL-mode run.")
    wide = pd.read_csv(run / "predictions_wide.csv")
    pat = pd.read_csv(PROCESSED / "patients.csv").set_index("patient_id")
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]

    w = wide.copy()
    w["y_loc"] = w["patient_id"].map(pat["y_most_audible"].where(pat["most_audible_recorded"]))
    w = w[w["y_loc"].notna()]
    rec = pd.read_csv(PROCESSED / "recordings.csv")
    rec = rec[rec["patient_id"].isin(w["patient_id"]) & rec["is_primary_spot"]]
    w["energy_pred"] = w["patient_id"].map(energy_prediction(rms_energy(rec)))
    # Majority from the TRAINING folds of the same cohort (four-spot), recomputed per outer fold.
    cohort = pat.reset_index()
    cohort = cohort[cohort["has_all_four_spots"] & cohort["most_audible_recorded"]]
    w["majority_pred"] = w["patient_id"].map(majority_per_fold(cohort, folds))
    w.to_csv(run / "location_predictions.csv", index=False)
    if not full:
        print(f"prep mode: {len(w)} location-eligible patients assembled; no metrics computed")
        return

    out = {"n": int(len(w)), "class_counts": w["y_loc"].value_counts().to_dict()}
    for col in ["location_pred", "attention_argmax", "audibility_argmax", "majority_pred", "energy_pred"]:
        if col not in w or w[col].isna().all():
            continue
        y, p = w["y_loc"].tolist(), w[col].tolist()
        res = M.all_metrics(y, p, LOCATION_CLASSES)
        res["accuracy_ci95"] = M.bootstrap_metric(y, p, LOCATION_CLASSES, "accuracy",
                                                  groups=pat.loc[w["patient_id"], "group_id"].to_numpy()).as_dict()
        out[col] = res
    if "presence_pred" in wide:
        out["presence"] = M.all_metrics(wide["presence_true"].tolist(), wide["presence_pred"].tolist(), PRESENCE_CLASSES)
    (run / "location_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v.get("accuracy") if isinstance(v, dict) else v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
