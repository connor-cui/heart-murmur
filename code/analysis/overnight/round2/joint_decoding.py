"""Round 2 cell T of decision D50 (exploratory, no refit): joint timing x shape decoding.

Plain-language summary
----------------------
Timing and shape are labelled by the same person about the same murmur, and some pairs almost always go together
(in public CirCor every Mid-systolic murmur is Diamond). Normally each task picks its class on its own. Here, for
a child the gate calls "murmur", we pick the (timing, shape) PAIR that maximises

    log p(timing) + log p(shape) + lambda * log[ P(timing, shape) / (P(timing) P(shape)) ]

where p(.) are the model's (prior-shifted) probabilities and P(.,.) is how often each pair occurs among the
outer-training children (add-one smoothed). lambda = 0 is the ordinary independent decision. lambda is chosen
from {0, 0.5, 1} by the pooled inner out-of-fold murmur-only score, so outer-test labels never pick it.
Applied to R0 (all-children heads) and R1 (murmur-only heads). Descriptive only; never used to choose a model.

Run:  .venv/Scripts/python.exe code/analysis/overnight/round2/joint_decoding.py
Out:  results/tables/overnight/round2/cells/joint_decoding.json and .csv
"""
import csv
import os
import sys

import numpy as np
from scipy.special import softmax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grid"))
sys.path.insert(0, HERE)
import cells  # noqa: E402
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import PARTITIONS, Folds, atomic_write_json  # noqa: E402
from procedure import StratifiedChildBootstrap, load_cell  # noqa: E402

LAMBDAS = [0.0, 0.5, 1.0]


def pmi_table(yt, ys):
    """log P(t,s)/(P(t)P(s)) over the 3 x 3 murmur classes, add-one smoothed; yt, ys in 0..2."""
    C = np.ones((3, 3))
    for a, b in zip(yt, ys):
        C[a, b] += 1
    P = C / C.sum()
    return np.log(P / np.outer(P.sum(1), P.sum(0)))


def decode(pt, ps, pmi, lam):
    """pt, ps: (n, 3) murmur-class probabilities. Returns (timing, shape) class indices 0..2."""
    S = np.log(np.clip(pt, 1e-12, 1))[:, :, None] + np.log(np.clip(ps, 1e-12, 1))[:, None, :] + lam * pmi[None]
    flat = S.reshape(len(S), -1).argmax(1)
    return flat // 3, flat % 3


def mo_recall(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(3) if np.any(y == c)]))


def murmur_probs(source, task, rows, k, prior_m, which):
    """Prior-shifted murmur-class probabilities for `rows`: from the saved R0 cell (all-children head, murmur
    columns) or from R1 (murmur-only head). which = 'test' or 'oof' (inner out-of-fold of outer fold k)."""
    if source == "R0":
        arr = REF[task + "__test"] if which == "test" else REF[task + "__oof"][k]
        p = arr[rows][:, 1:]
    else:
        arr = R1[task + "__test"] if which == "test" else R1[task + "__oof"][k]
        p = arr[rows]
    return softmax(cells.shifted_murmur_scores(p, prior_m), axis=1)


def run_partition(partition):
    global REF, R1
    co = fe.cohort()
    folds = Folds(co, partition)
    _, REF = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    R1 = np.load(f"{cells.OUT}/{partition}/R1.npz")
    gate = REF["presence__test"][:, 1] >= 0.5
    yt, ys = co.labels["timing"], co.labels["shape"]
    out = {}
    for source in ["R0", "R1"]:
        pred_t = np.zeros(len(yt), dtype=int)
        pred_s = np.zeros(len(ys), dtype=int)
        base_t = np.zeros(len(yt), dtype=int)
        base_s = np.zeros(len(ys), dtype=int)
        chosen = []
        for k in range(5):
            tr = (folds.outer != k) & (yt > 0) & (ys > 0)
            te = folds.outer == k
            pmi = pmi_table(yt[tr] - 1, ys[tr] - 1)
            pri_t = np.bincount(yt[(folds.outer != k) & (yt > 0)] - 1, minlength=3) / np.sum((folds.outer != k) & (yt > 0))
            pri_s = np.bincount(ys[(folds.outer != k) & (ys > 0)] - 1, minlength=3) / np.sum((folds.outer != k) & (ys > 0))
            if source == "R0":   # R0's shift uses all-class priors; murmur columns only (same argmax as cells.py)
                tra = (folds.outer != k) & (yt >= 0)
                pri_t = (np.bincount(yt[tra], minlength=4) / tra.sum())[1:]
                tra = (folds.outer != k) & (ys >= 0)
                pri_s = (np.bincount(ys[tra], minlength=4) / tra.sum())[1:]
            # lambda chosen on pooled inner OOF of murmur children (both labels known) in the outer-training set
            pt_in = murmur_probs(source, "timing", tr, k, pri_t, "oof")
            ps_in = murmur_probs(source, "shape", tr, k, pri_s, "oof")
            best, best_lam = -1, 0.0
            for lam in LAMBDAS:                          # first maximum = smallest lambda (simplest)
                a, b = decode(pt_in, ps_in, pmi, lam)
                sc = (mo_recall(yt[tr] - 1, a) + mo_recall(ys[tr] - 1, b)) / 2
                if sc > best + 1e-12:
                    best, best_lam = sc, lam
            chosen.append(best_lam)
            pt_te = murmur_probs(source, "timing", te, k, pri_t, "test")
            ps_te = murmur_probs(source, "shape", te, k, pri_s, "test")
            a, b = decode(pt_te, ps_te, pmi, best_lam)
            a0, b0 = decode(pt_te, ps_te, pmi, 0.0)
            g = gate[te]
            pred_t[te] = np.where(g, a + 1, 0)
            pred_s[te] = np.where(g, b + 1, 0)
            base_t[te] = np.where(g, a0 + 1, 0)
            base_s[te] = np.where(g, b0 + 1, 0)
        out[source] = {"lambda_per_fold": chosen, "pred": (pred_t, pred_s), "base": (base_t, base_s)}
    return out


def mo(y, pred, K=4):
    m = y > 0
    return float(np.mean([np.mean(pred[m & (y == c)] == c) for c in range(1, K)]))


def main():
    co = fe.cohort()
    yt, ys = co.labels["timing"], co.labels["shape"]
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=["timing", "shape"])
    res, rows = {}, []
    for p in PARTITIONS:
        o = run_partition(p)
        res[p] = {}
        for source in ["R0", "R1"]:
            (pt, ps), (bt, bs) = o[source]["pred"], o[source]["base"]
            point = {"timing_joint": mo(yt, pt), "timing_indep": mo(yt, bt), "shape_joint": mo(ys, ps),
                     "shape_indep": mo(ys, bs)}
            d = np.zeros(boot.n_boot)
            for task, y, a, b in [("timing", yt, pt, bt), ("shape", ys, ps, bs)]:
                for i, r in enumerate(boot.rows[task]):
                    rm = r[y[r] > 0]
                    d[i] += (mo(y[rm], a[rm]) - mo(y[rm], b[rm])) / 2
            diff = (point["timing_joint"] - point["timing_indep"] + point["shape_joint"] - point["shape_indep"]) / 2
            res[p][source] = {**point, "lambda_per_fold": o[source]["lambda_per_fold"], "diff_joint_minus_indep": diff,
                              "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                              "mid_recall_joint": float(np.mean(pt[yt == 2] == 2)),
                              "mid_recall_indep": float(np.mean(bt[yt == 2] == 2)),
                              "diamond_recall_joint": float(np.mean(ps[ys == 2] == 2)),
                              "diamond_recall_indep": float(np.mean(bs[ys == 2] == 2))}
            r = res[p][source]
            rows.append({"partition": p, "source": source, "lambdas": "/".join(map(str, r["lambda_per_fold"])),
                         "timing_mo_indep": round(r["timing_indep"], 4), "timing_mo_joint": round(r["timing_joint"], 4),
                         "shape_mo_indep": round(r["shape_indep"], 4), "shape_mo_joint": round(r["shape_joint"], 4),
                         "diff": round(diff, 4), "ci95_lo": round(r["ci95"][0], 4), "ci95_hi": round(r["ci95"][1], 4),
                         "mid_indep": round(r["mid_recall_indep"], 3), "mid_joint": round(r["mid_recall_joint"], 3)})
    atomic_write_json(f"{cells.TABLES}/joint_decoding.json", res)
    with open(f"{cells.TABLES}/joint_decoding.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
