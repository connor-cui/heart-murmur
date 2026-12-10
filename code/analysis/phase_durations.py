"""Median length of each heartbeat phase in the experts' marks (four-spot cohort), and the slice length that
C-simple's 3 / 12 / 3 / 8 slices give each phase.

Run:  .venv/Scripts/python.exe code/analysis/phase_durations.py
Out:  results/tables/diagnostics/phase_durations.csv
"""
import numpy as np
import pandas as pd

# - durations of every marked S1, systole, S2 and diastole stretch
rec = pd.read_csv("data/processed/recordings.csv")
pat = pd.read_csv("data/processed/patients.csv")
rec = rec[rec.is_primary_spot & rec.patient_id.isin(set(pat[pat.has_all_four_spots].patient_id))]
dur = {1: [], 2: [], 3: [], 4: []}
for path in rec.tsv_relpath:
    m = pd.read_csv(path, sep="\t", header=None, names=["start", "end", "label"])
    for lab in dur:
        dur[lab] += list((m.end - m.start)[m.label == lab])

# - median length and slice length per phase
rows = []
for lab, name, n in [(1, "S1", 3), (2, "systole", 12), (3, "S2", 3), (4, "diastole", 8)]:
    med = float(np.median(dur[lab]))
    rows.append({"phase": name, "n_marked": len(dur[lab]), "median_s": round(med, 3), "slices": n,
                 "median_slice_ms": round(1000 * med / n, 1)})
out = pd.DataFrame(rows)
out.to_csv("results/tables/diagnostics/phase_durations.csv", index=False)
print(len(rec), "recordings")
print(out.to_string(index=False))
