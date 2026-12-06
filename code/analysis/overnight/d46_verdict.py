"""Applies the D46 decision rule (docs/decisions.md, D46 'Confirmatory contrasts') to the four partitions and writes
results/tables/overnight/d46_verdict.json and d46_verdict.csv.

Rule, per contrast (deployable = primary contrast, oracle-labelled = second):
  Better       : 95% lower bound > 0 on all four partitions
  Equivalent   : 90% CI inside [-0.03, +0.03] on all four
  Inconclusive : otherwise
Run: .venv/Scripts/python.exe code/analysis/overnight/d46_verdict.py
"""
import csv
import json
import os

ROOT = "D:/Connor's_Drive/heart-murmur/results/tables/overnight"
PARTS = ["primary", "rep1", "rep2", "rep3"]
DELTA = 0.03


def verdict(rows):
    if all(r["ci95"][0] > 0 for r in rows):
        return "Better"
    if all(-DELTA <= r["ci90"][0] and r["ci90"][1] <= DELTA for r in rows):
        return "Equivalent"
    return "Inconclusive"


def main():
    out, flat = {}, []
    for proc in ["deployable", "oracle"]:
        rows = []
        for p in PARTS:
            d = json.load(open(f"{ROOT}/{p}_real/contrast_{proc}.json"))
            wc = json.load(open(f"{ROOT}/{p}_real/winners_curse.json"))
            r = {"partition": p, "diff": d["diff"], "ci95": d["ci95"], "ci90": d["ci90"],
                 "ci95_shared_draw": d["sensitivity_shared_child_draw"]["ci95"],
                 "nested_main": d["nested_main"], "reference_main": d["reference_main"],
                 "nested_per_task": d["nested_per_task"], "reference_per_task": d["reference_per_task"],
                 "best_fixed_main": wc["best_fixed_main"],
                 "gap_best_fixed_minus_nested_oracle": wc["gap_best_minus_nested_oracle"]}
            rows.append(r)
            flat.append({"procedure": proc, "partition": p, "diff": round(d["diff"], 4),
                         "ci95_lo": round(d["ci95"][0], 4), "ci95_hi": round(d["ci95"][1], 4),
                         "ci90_lo": round(d["ci90"][0], 4), "ci90_hi": round(d["ci90"][1], 4),
                         "nested_main": round(d["nested_main"], 4), "reference_main": round(d["reference_main"], 4)})
        out[proc] = {"verdict": verdict(rows), "rows": rows,
                     "lower95_above_0": sum(r["ci95"][0] > 0 for r in rows),
                     "ci90_inside_delta": sum(-DELTA <= r["ci90"][0] and r["ci90"][1] <= DELTA for r in rows)}
    null = json.load(open(f"{ROOT}/primary_null1/winners_curse.json"))
    out["null_primary"] = {k: null[k] for k in ["nested_deployable", "nested_oracle", "best_fixed_main",
                                                "gap_best_minus_nested_oracle"]}
    out["rule"] = "D46: Better if 95% lower bound > 0 on all four; Equivalent if 90% CI within +/-0.03 on all four; else Inconclusive"
    json.dump(out, open(f"{ROOT}/d46_verdict.json", "w"), indent=1)
    with open(f"{ROOT}/d46_verdict.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    for proc in ["deployable", "oracle"]:
        print(proc, out[proc]["verdict"], "lower95>0 on", out[proc]["lower95_above_0"], "of 4;",
              "ci90 inside delta on", out[proc]["ci90_inside_delta"], "of 4")


if __name__ == "__main__":
    main()
