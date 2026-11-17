"""How well does the automatic S1 detector agree with CirCor's expert segmentation?

Compares detected S1 onsets with the expert .tsv S1 onsets INSIDE the expert-annotated stretch of each
recording (label-0 regions were never checked by experts, so they are excluded). Reports precision,
recall and F1 at +-60 ms, overall and per spot.

On real data this is an analysis of the dataset, so it runs only in FULL mode (or on synthetic data):
    PYTHONPATH=src .venv/Scripts/python.exe -m hm.run_segmentation_check --full-mode --i-confirm-isef-forms-signed
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from hm.features.audio import load_wav
from hm.features.segmentation import auto_s1_onsets, onset_agreement
from hm.utils import IS_SYNTHETIC, PROCESSED, RESULTS, WORKSPACE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--i-confirm-isef-forms-signed", action="store_true")
    ap.add_argument("--tol", type=float, default=0.06)
    a = ap.parse_args()
    if not (IS_SYNTHETIC or (a.full_mode and a.i_confirm_isef_forms_signed)):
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
        a0, a1 = lab["start"].min(), lab["end"].max()
        ref = seg.loc[seg["label"] == 1, "start"].to_numpy()
        pred = auto_s1_onsets(x, fs)
        pred = pred[(pred >= a0 - a.tol) & (pred <= a1)]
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

    summary = {"tolerance_s": a.tol, "synthetic": IS_SYNTHETIC, "overall": pooled(df),
               "by_location": {k: pooled(g) for k, g in df.groupby("location")}}
    (out / "segmentation_agreement.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary["overall"], indent=1, default=float))


if __name__ == "__main__":
    main()
