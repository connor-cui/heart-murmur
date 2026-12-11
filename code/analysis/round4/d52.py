"""D52: two fixes aimed at the evaluation deep dive's main problems, run on one partition.

  A  shared gate + inner-tuned prior shift (no refit): every task uses the presence head's call (P(murmur) >= 0.5);
     murmur children get argmax over murmur classes of log p_c - tau * log pi_c, with tau in {0, 0.5, 1, 1.5} chosen per
     outer fold on the inner out-of-fold probabilities (inner macro recall, ties to the smaller tau).
  B  top-3 average: the 3 setups with the best pooled inner macro recall (ties to the earlier setup), each refitted on all
     outer-training children, test probabilities averaged with equal weight, then argmax.
  C  exploratory: B's probabilities with A's shared gate and tau = 0.
Usage: python d52.py <partition>   (expert marks; writes results/experiments/round4/<partition>/d52.npz)
"""
import json
import os
import sys
import time

import numpy as np

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, Folds  # noqa: E402

TASKS = ["grading", "timing", "shape", "pitch", "quality"]
TAUS = [0.0, 0.5, 1.0, 1.5]
TOP_K = 3


def macro_recall(y, p):
    keep = y >= 0
    y, p = y[keep], p[keep]
    return np.mean([np.mean(p[y == c] == c) for c in np.unique(y)])


def gated_decision(prob, gate, tau, log_pi):
    score = np.log(np.clip(prob[:, 1:], 1e-12, 1)) - tau * log_pi
    return np.where(gate, 1 + score.argmax(1), 0)


def main(partition):
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition).outer
    cell = np.load(runner.cell_path(cref.ref_cell("expert"), partition, "real"), allow_pickle=True)
    X = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), -1)
    gate_test = cell["presence__test"][:, 1] >= 0.5
    out, info = {}, {"partition": partition, "tau": {}, "top3": {}}
    for task in TASKS:
        y = co.labels[task]
        k_cls = len(CLASSES[task])
        pred_ref = cell[f"{task}__test"].argmax(1)
        pred_a = np.zeros(len(y), dtype=int)
        prob_b = np.zeros((len(y), k_cls))
        info["tau"][task], info["top3"][task] = [], []
        for k in range(5):
            train = (folds != k) & (y >= 0)
            test = folds == k
            pi = np.array([np.sum(y[train] == c) for c in range(1, k_cls)], dtype=float)
            log_pi = np.log(pi / pi.sum())
            # A: tau chosen on the inner out-of-fold probabilities of the chosen setup
            oof = cell[f"{task}__oof"][k]
            gate_oof = cell["presence__oof"][k][:, 1] >= 0.5
            rows = train & ~np.isnan(oof).any(1) & ~np.isnan(cell["presence__oof"][k]).any(1)
            best_tau, best = None, -1
            for tau in TAUS:
                s = macro_recall(y[rows], gated_decision(oof[rows], gate_oof[rows], tau, log_pi))
                if s > best + 1e-12:
                    best_tau, best = tau, s
            info["tau"][task].append(best_tau)
            pred_a[test] = gated_decision(cell[f"{task}__test"][test], gate_test[test], best_tau, log_pi)
            # B: top-3 setups by pooled inner macro recall, refitted and averaged
            scores = cell[f"{task}__scores"][k]
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            assert order[0] == cell[f"{task}__chosen"][k], "top-1 must be C-simple's own choice"
            top = order[:TOP_K]
            info["top3"][task].append([" ".join(map(str, cref.setups[i])) for i in top])
            probs = [cref.train_and_predict_proba(cref.setups[i][0], cref.setups[i][1], X[train], y[train], X[test],
                                                  k_cls) for i in top]
            prob_b[test] = np.mean(probs, axis=0)
        out[f"{task}__ref"] = pred_ref
        out[f"{task}__A"] = pred_a
        out[f"{task}__B"] = prob_b.argmax(1)
        out[f"{task}__B_prob"] = prob_b
        out[f"{task}__C"] = np.where(gate_test, 1 + prob_b[:, 1:].argmax(1), 0)
        print(partition, task, "ref", round(macro_recall(y, pred_ref), 3), "A", round(macro_recall(y, pred_a), 3),
              "B", round(macro_recall(y, out[f"{task}__B"]), 3), "C", round(macro_recall(y, out[f"{task}__C"]), 3),
              "tau", info["tau"][task], flush=True)
    os.makedirs(f"results/experiments/round4/{partition}", exist_ok=True)
    np.savez(f"results/experiments/round4/{partition}/d52.npz", **out)
    info["seconds"] = round(time.time() - t0, 1)
    json.dump(info, open(f"results/experiments/round4/{partition}/d52_info.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
