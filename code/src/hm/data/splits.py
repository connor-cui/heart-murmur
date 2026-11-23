"""Fixed patient-level (child-level) 5-fold cross-validation assignments.

Why this design:
- Grouping unit is `group_id`, not `patient_id`: 140 public records are the same children seen in
  both campaigns (CirCor 'Additional ID'). Splitting by patient_id alone would leak a child.
- Every one of the 942 patients gets an outer fold, so any cohort (four-spot, all spots) inherits
  the same assignment and comparisons stay matched.
- Stratification label combines cohort membership, murmur status and the rarest attribute classes.
  Nogueira et al. did not release folds or name their stratification variable, so these folds
  are a faithful methodological reproduction, NOT the paper's partitions.
- Seed selection uses LABEL COUNTS ONLY (never model outputs): among candidate seeds we keep the
  one whose folds have the most even per-class counts, so no test fold lacks a rare class.
- Inner folds (for hyper-parameter/early-stopping choices) are drawn inside each outer training set
  with the same grouping, and saved too.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m hm.data.splits
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from hm.data.labels import CLASSES_A, TASKS
from hm.utils import PROCESSED, SPLITS

N_OUTER, N_INNER = 5, 4
CANDIDATE_SEEDS = range(100)


def strat_label(pat: pd.DataFrame) -> pd.Series:
    # Rare classes first: if a patient has one, that is what we stratify on.
    rare = []
    for _, r in pat.iterrows():
        tag = r["Murmur"]
        if r["Murmur"] == "Present":
            for t, rare_cls in [("shape", "Decrescendo"), ("timing", "Mid"), ("shape", "Diamond"), ("grading", "Loud")]:
                if r[f"y_{t}_A"] == rare_cls:
                    tag = f"P_{rare_cls}"
                    break
            else:
                tag = "P_other"
        rare.append(f"{'4' if r['has_all_four_spots'] else 'x'}|{tag}")
    return pd.Series(rare, index=pat.index)


def imbalance(pat: pd.DataFrame, fold: np.ndarray) -> float:
    """Worst relative deviation of any (task, class) fold count from its ideal, four-spot cohort."""
    four = pat["has_all_four_spots"].to_numpy()
    worst = 0.0
    for t in TASKS:
        y = pat[f"y_{t}_A"].to_numpy()
        for c in CLASSES_A[t]:
            m = four & (y == c)
            ideal = m.sum() / N_OUTER
            counts = np.array([(m & (fold == k)).sum() for k in range(N_OUTER)])
            if counts.min() == 0:
                return np.inf
            worst = max(worst, np.abs(counts - ideal).max() / ideal)
    return worst


def make_outer(pat: pd.DataFrame, rank: int = 0):
    """Candidate seeds ranked by label-count imbalance (ties -> lower seed). rank 0 = the primary partition;
    ranks 1, 2 are the pre-declared repeated-partition replicates (D25). Label counts only, no model output."""
    strat = strat_label(pat)
    scored = []
    for seed in CANDIDATE_SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
        fold = np.full(len(pat), -1)
        for k, (_, te) in enumerate(sgkf.split(pat, strat, groups=pat["group_id"])):
            fold[te] = k
        scored.append((imbalance(pat, fold), seed, fold.copy()))
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[rank]


def make_inner(pat: pd.DataFrame, outer: np.ndarray, seed: int) -> pd.DataFrame:
    strat = strat_label(pat)
    rows = []
    for k in range(N_OUTER):
        tr = np.flatnonzero(outer != k)
        sgkf = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=seed + 1000 + k)
        for j, (_, va) in enumerate(sgkf.split(pat.iloc[tr], strat.iloc[tr], groups=pat["group_id"].iloc[tr])):
            for i in tr[va]:
                rows.append({"outer_fold": k, "inner_fold": j, "patient_id": int(pat["patient_id"].iloc[i])})
    return pd.DataFrame(rows)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=0, help="0 = primary partition; 1, 2 = repeated-partition replicates")
    a = ap.parse_args()
    if a.rank != 0 and SPLITS.name == "splits":
        raise SystemExit("rank > 0 must be written to an alternative partition: set HM_SPLIT_TAG (e.g. rep1)")
    pat = pd.read_csv(PROCESSED / "patients.csv")
    score, seed, fold = make_outer(pat, a.rank)
    SPLITS.mkdir(parents=True, exist_ok=True)
    out = pat[["patient_id", "group_id", "has_all_four_spots", "Murmur"]].copy()
    out["fold"] = fold
    out.to_csv(SPLITS / "outer_folds.csv", index=False)
    inner = make_inner(pat, fold, seed)
    inner.to_csv(SPLITS / "inner_folds.csv", index=False)

    # Per-fold class counts for every task, both cohorts (label counts only, no model output).
    tables = []
    for coh, mask in [("four_spot", pat["has_all_four_spots"]), ("all", pd.Series(True, index=pat.index))]:
        for t in TASKS + ["presence", "most_audible"]:
            col = {"presence": "Murmur", "most_audible": "y_most_audible"}.get(t, f"y_{t}_A")
            ct = pd.crosstab(pat.loc[mask, col], fold[mask.to_numpy()])
            ct.columns = [f"fold{c}" for c in ct.columns]
            ct.insert(0, "task", t)
            ct.insert(0, "cohort", coh)
            tables.append(ct.reset_index().rename(columns={col: "class"}))
    counts = pd.concat(tables)
    counts.to_csv(SPLITS / "fold_class_counts.csv", index=False)
    meta = {"seed": int(seed), "rank": int(a.rank), "imbalance_score": float(score), "n_outer": N_OUTER, "n_inner": N_INNER,
            "grouping": "group_id (Patient ID joined with Additional ID)",
            "candidate_seeds": f"{min(CANDIDATE_SEEDS)}..{max(CANDIDATE_SEEDS)}",
            "selection_criterion": "min worst relative deviation of four-spot Formulation-A class counts per fold"}
    (SPLITS / "splits_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(counts[counts.cohort == "four_spot"].to_string(index=False))


if __name__ == "__main__":
    main()
