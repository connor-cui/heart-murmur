"""How well does the automatic S1 detector agree with CirCor's expert segmentation?

Compares detected S1 onsets with the expert .tsv S1 onsets INSIDE the expert-annotated stretch of each
recording (label-0 regions were never checked by experts, so they are excluded). Reports precision,
recall and F1 at +-60 ms, overall and per spot.

On real data this is an analysis of the dataset, so it runs only in FULL mode (or on synthetic data):
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.heartbeat_detector_check --full-mode --i-confirm-isef-forms-signed
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from heart_murmur.methods.features.audio_cleaning import load_wav
from heart_murmur.methods.features.heartbeat_detector import auto_s1_onsets, onset_agreement
from heart_murmur.support.paths_and_helpers import IS_SYNTHETIC, PROCESSED, RESULTS, WORKSPACE, assert_synthetic_workspace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--i-confirm-isef-forms-signed", action="store_true")
    ap.add_argument("--user-authorized", action="store_true",
                    help="class project: real-data runs authorised by the user (docs/compliance_review.md)")
    ap.add_argument("--tol", type=float, default=0.06)
    a = ap.parse_args()
    assert_synthetic_workspace()
    if not (IS_SYNTHETIC or (a.full_mode and (a.i_confirm_isef_forms_signed or a.user_authorized))):
        raise SystemExit("Real-data segmentation agreement is an analysis: FULL mode only (see compliance_review.md).")
    rec = pd.read_csv(PROCESSED / "recordings.csv")
    rec = rec[rec["is_primary_spot"]]
    rows = []
    for r in rec.itertuples():
        x, fs = load_wav(r.wav_relpath)
        seg = pd.read_csv(WORKSPACE / r.tsv_relpath, sep="\t", header=None, names=["start", "end", "label"])
        lab = seg[seg["label"] > 0]
        if lab.empty:
            continue
        ref = seg.loc[seg["label"] == 1, "start"].to_numpy()
        pred = auto_s1_onsets(x, fs)
        # Keep detections inside expert-labelled stretches only (label-0 gaps were never checked).
        inside = np.zeros(len(pred), bool)
        for s0, s1 in zip(lab["start"], lab["end"]):
            inside |= (pred >= s0 - a.tol) & (pred <= s1)
        pred = pred[inside]
        rows.append({"recording_id": r.recording_id, "location": r.location, **onset_agreement(pred, ref, a.tol)})
    df = pd.DataFrame(rows)
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "segmentation_agreement_per_recording.csv", index=False)

    def pooled(d):
        tp, npred, nref = d["tp"].sum(), d["n_pred"].sum(), d["n_ref"].sum()
        p, r = tp / max(npred, 1), tp / max(nref, 1)
        return {"n_recordings": int(len(d)), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
                "median_recording_f1": float(d["f1"].median())}

    # Agreement by the patient's murmur pitch: if detection fails more for some pitch classes, the
    # alignment="auto" arms are confounded with that label (review 3). Labels are used for this
    # breakdown only, never as detector input.
    pat = pd.read_csv(PROCESSED / "patients.csv").set_index("patient_id")
    df["pitch"] = df["recording_id"].str.split("_").str[0].astype(int).map(pat["Systolic murmur pitch"]).fillna("no murmur")
    summary = {"tolerance_s": a.tol, "synthetic": IS_SYNTHETIC, "overall": pooled(df),
               "by_location": {k: pooled(g) for k, g in df.groupby("location")},
               "by_murmur_pitch": {k: pooled(g) for k, g in df.groupby("pitch")}}
    (out / "segmentation_agreement.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary["overall"], indent=1, default=float))


if __name__ == "__main__":
    main()
