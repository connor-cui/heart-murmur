"""D65 (descriptive): screening view and baseline contrasts for B4, from saved predictions (expert marks).

  detection  P(murmur) = 1 - mean over timing, shape, pitch, quality of P(Normal); AUROC against the presence
             label, and sensitivity / specificity at P(murmur) >= 0.5, for C-simple, MR and B4 on primary to rep6.
  baseline   B4 - B0-cw and C-simple - B0-cw on the main score (primary, rep1, rep2: the partitions B0-cw ran on).
  per class  recall per class for B0-cw, C-simple and B4, averaged over the partitions each ran on.
  missed     per task head, the share of murmur children whose predicted class is Normal, and its mean over tasks.
Writes results/tables/round4/d65_detection.csv, d65_baseline.csv, d65_per_class.csv, d65_missed.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
for d in ("code/src", "code/analysis/overnight/grid", "code/analysis/overnight/round3"):
    sys.path.insert(0, f"{ROOT}/{d}")
import chain  # noqa: E402
from chain import CLASSES, MAIN, StratifiedChildBootstrap, cref, fe, load_cell, runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4", "rep6"]
B0_RUNS = {"primary": "20261117-164557_b0_class_weighted_full",
           "rep1": "20261118-103150_b0_class_weighted_full_split-rep1",
           "rep2": "20261118-132402_b0_class_weighted_full_split-rep2"}
OUT = "results/tables/round4"
N_BOOT = 2000

co = fe.cohort()
presence = np.where(co.labels["timing"] >= 0, (co.labels["timing"] > 0).astype(int), -1)


def probabilities(part):
    _, ref = load_cell(runner.cell_path(cref.ref_cell("expert"), part, "real"))
    c = {t: ref[f"{t}__test"] for t in MAIN}
    mr = {t: np.load(f"results/experiments/round4/{part}/d58_MR_{t}.npz")["test"] for t in MAIN}
    return {"C-simple": c, "MR": mr, "B4": {t: (c[t] + mr[t]) / 2 for t in MAIN}}


def b0_predictions(part):
    p = pd.read_csv(f"results/experiments/{B0_RUNS[part]}/predictions.csv")
    pos = {pid: i for i, pid in enumerate(co.ids)}
    out = {}
    for t in MAIN:
        rows = p[p.task == t]
        pred = np.zeros(len(co.ids), dtype=int)
        for pid, y in zip(rows.patient_id, rows.y_pred):
            if pid in pos and y in CLASSES[t]:
                pred[pos[pid]] = CLASSES[t].index(y)
        out[t] = pred
    return out


def detection(prob, rng):
    pm = 1 - np.mean([prob[t][:, 0] for t in MAIN], axis=0)
    keep = presence >= 0
    y, s = presence[keep], pm[keep]
    call = s >= 0.5
    idx_pos, idx_neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs = []
    for _ in range(N_BOOT):
        b = np.r_[rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))]
        aucs.append(roc_auc_score(y[b], s[b]))
    return {"auroc": roc_auc_score(y, s), "auroc_lo": np.quantile(aucs, 0.025), "auroc_hi": np.quantile(aucs, 0.975),
            "sensitivity": call[y == 1].mean(), "specificity": 1 - call[y == 0].mean(),
            "n_murmur": int((y == 1).sum()), "n_none": int((y == 0).sum())}


def per_class(pred):
    rows = []
    for t in MAIN:
        y = co.labels[t]
        for k, name in enumerate(CLASSES[t]):
            m = y == k
            if m.any():
                rows.append({"task": t, "class": name, "n": int(m.sum()), "recall": float(np.mean(pred[t][m] == k))})
    return rows


def missed(pred):
    out = {}
    for t in MAIN:
        m = (presence == 1) & (co.labels[t] >= 0)
        out[t] = float(np.mean(pred[t][m] == 0))
    out["mean"] = float(np.mean([out[t] for t in MAIN]))
    return out


def main():
    rng = np.random.default_rng(0)
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    det, base, cls, miss = [], [], [], []
    for part in PARTS:
        prob = probabilities(part)
        preds = {name: {t: p[t].argmax(1) for t in MAIN} for name, p in prob.items()}
        for name in ("C-simple", "MR", "B4"):
            det.append({"partition": part, "model": name, **detection(prob[name], rng)})
            cls += [{"partition": part, "model": name, **r} for r in per_class(preds[name])]
            miss.append({"partition": part, "model": name, **missed(preds[name])})
        if part in B0_RUNS:
            preds["B0-cw"] = b0_predictions(part)
            cls += [{"partition": part, "model": "B0-cw", **r} for r in per_class(preds["B0-cw"])]
            miss.append({"partition": part, "model": "B0-cw", **missed(preds["B0-cw"])})
            for a in ("B4", "C-simple"):
                r = chain.contrast(part, a, "B0-cw", preds, boot, "main")
                base.append({"partition": part, "contrast": f"{a} - B0-cw", "diff": r["diff"],
                             "lo95": r["ci95"][0], "hi95": r["ci95"][1],
                             "a": np.mean([r["per_task"][t]["a"] for t in MAIN]),
                             "b": np.mean([r["per_task"][t]["b"] for t in MAIN])})
        print(part, "done", flush=True)
    det, base, cls = pd.DataFrame(det), pd.DataFrame(base), pd.DataFrame(cls)
    det.to_csv(f"{OUT}/d65_detection.csv", index=False)
    base.to_csv(f"{OUT}/d65_baseline.csv", index=False)
    summary = cls.groupby(["model", "task", "class"], sort=False).agg(n=("n", "first"), recall=("recall", "mean"),
                                                                       partitions=("partition", "nunique"))
    summary.reset_index().to_csv(f"{OUT}/d65_per_class.csv", index=False)
    miss = pd.DataFrame(miss)
    miss.to_csv(f"{OUT}/d65_missed.csv", index=False)
    print(miss.groupby("model")["mean"].agg(["mean", "min", "max"]).round(3))
    print(det.groupby("model")[["auroc", "sensitivity", "specificity"]].agg(["mean", "min", "max"]).round(3))
    print(det[det.partition == "rep6"].round(3).to_string(index=False))
    print(base.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
