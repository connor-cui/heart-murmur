"""Round 2 cell R3 of decision D50 (exploratory, conditional): R1's hurdle with a TabICL head.

Plain-language summary
----------------------
R3 keeps everything about R1 except the attribute model. Same presence model and gate (Normal if C-simple's
P(murmur) < 0.5), same murmur-only training children, same prior shift (tau = 1.5 on murmur-class frequencies).
The head is TabICL (a pretrained "tabular foundation model" that predicts by looking at the training rows in
context, no gradient training), with its defaults and random_state = 0.

Features (95, under D50's cap of 100), built inside each outer fold so test children never shape them:
  * PCA-64 of C-simple's 3,340 standardised phase-band features. The scaler and PCA are fitted on all
    outer-training children (label-free, so Normal children can be used without leaking labels);
  * the 31 physics descriptors of the loudest spot (the last 31 columns of cells.physics_child).
No inner menu: TabICL is a single fixed model, so there is nothing to select.

Exploratory only (D50): R3 is reported beside R0 and R1 and never used to name a model.

Run:  .venv/Scripts/python.exe code/analysis/overnight/round2/r3_tabicl.py <partition|all> [fit|score|all]
Out:  results/experiments/round2/<partition>/R3.npz; results/tables/overnight/round2/cells/r3_tabicl.json|csv
"""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grid"))
sys.path.insert(0, HERE)
import cells  # noqa: E402
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
from common import CLASSES, MAIN, PARTITIONS, Folds, atomic_savez, atomic_write_json  # noqa: E402
from procedure import StratifiedChildBootstrap  # noqa: E402

N_PCA = 64
SEED = 0


def tabicl_proba(Xtr, ytr, Xte, K):
    """TabICL (defaults, random_state=0) probabilities over the K murmur classes, columns in class order."""
    from tabicl import TabICLClassifier
    clf = TabICLClassifier(random_state=SEED, device="cpu")
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)
    out = np.zeros((len(Xte), K))
    out[:, np.asarray(clf.classes_, dtype=int)] = p      # a class missing from training keeps probability 0
    return out


def r3_cell(partition):
    path = f"{cells.OUT}/{partition}/R3.npz"
    if os.path.exists(path):
        return path
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    X = fe.child_tensor(cref.ref_cell("plain"), partition).reshape(len(co.ids), -1).astype("float64")
    phys_loud = cells.physics_child(partition)[:, -31:].astype("float64")
    arrays, log = {}, []
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task]) - 1
        test_all = np.full((len(y), K), np.nan, dtype="float32")
        for k in range(5):
            outer_train = folds.outer != k
            train = outer_train & (y > 0)
            test = folds.outer == k
            sc = StandardScaler().fit(X[outer_train])
            pca = PCA(n_components=N_PCA, random_state=SEED).fit(sc.transform(X[outer_train]))
            Z = np.hstack([pca.transform(sc.transform(X)), phys_loud])
            test_all[test] = tabicl_proba(Z[train], y[train] - 1, Z[test], K)
            log.append(f"{task} k={k} n_train={int(train.sum())} n_test={int(test.sum())}")
        arrays[f"{task}__test"] = test_all
    arrays["meta"] = np.array(json.dumps({"cell": "R3", "partition": partition, "n_features": N_PCA + 31,
                                          "pca_fitted_on": "all outer-training children (label-free)",
                                          "tabicl": "2.2.1 defaults, random_state=0, cpu",
                                          "seconds": round(time.time() - t0, 1), "log": log}))
    atomic_savez(path, **arrays)
    return path


def r3_predictions(partition, preds):
    """Adds R3 to cells.predictions(partition): same gate and murmur-class prior shift as R1."""
    co = fe.cohort()
    folds = Folds(co, partition)
    from procedure import load_cell
    import runner
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    gate = ref["presence__test"][:, 1] >= 0.5
    head = np.load(f"{cells.OUT}/{partition}/R3.npz")
    preds["R3"] = {}
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task])
        out = np.zeros(len(y), dtype=int)
        for k in range(5):
            te = folds.outer == k
            trm = (folds.outer != k) & (y > 0)
            prior_m = np.bincount(y[trm] - 1, minlength=K - 1) / trm.sum()
            s = cells.shifted_murmur_scores(head[f"{task}__test"][te], prior_m)
            out[te] = np.where(gate[te], 1 + s.argmax(1), 0)
        preds["R3"][task] = out
    return preds


def score():
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    pairs = {"R3_minus_R1": ("R3", "R1"), "R3_minus_R0": ("R3", "R0"), "R3_minus_R2": ("R3", "R2")}
    out, rows = {n: [] for n in pairs}, []
    for p in PARTITIONS:
        preds = r3_predictions(p, cells.predictions(p))
        for name, (a, b) in pairs.items():
            r = cells.contrast(p, a, b, preds, boot)
            out[name].append(r)
            rows.append({"contrast": name, "partition": p, "murmur_only_diff": round(r["murmur_only_diff"], 4),
                         "mo_ci975_lo": round(r["murmur_only_ci975"][0], 4),
                         "mo_ci975_hi": round(r["murmur_only_ci975"][1], 4),
                         "main_diff": round(r["main_diff"], 4), "main_ci95_lo": round(r["main_ci95"][0], 4),
                         "main_ci95_hi": round(r["main_ci95"][1], 4),
                         **{f"{t}_mo_diff": round(r["per_task"][t]["murmur_only_diff"], 4) for t in MAIN},
                         "R3_murmur_only": round(float(np.mean([r["per_task"][t]["a_murmur_only"] for t in MAIN])), 4),
                         "R3_main": round(float(np.mean([r["per_task"][t]["a_main"] for t in MAIN])), 4)})
    bayes = {n: cells.bayes_correlated_ttest(sum((r["fold_murmur_only_diffs"] for r in out[n]), [])) for n in pairs}
    atomic_write_json(f"{cells.TABLES}/r3_tabicl.json", {"status": "exploratory (D50); never used to name a model",
                                                          "bayes_correlated_ttest": bayes, "contrasts": out})
    with open(f"{cells.TABLES}/r3_tabicl.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    for n, b in bayes.items():
        print(n, {k: round(v, 3) for k, v in b.items() if k.startswith("p_")})


if __name__ == "__main__":
    parts = PARTITIONS if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    if what in ("fit", "all"):
        for p in parts:
            print(p, "R3", r3_cell(p), flush=True)
    if what in ("score", "all") and len(parts) == len(PARTITIONS):
        score()
