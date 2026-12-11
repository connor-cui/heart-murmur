"""Full evaluation of the final model (C-simple) from its saved grid cells.

Reads the C-simple reference cells (expert marks: primary, rep1-rep3; trained finder: primary, rep1-rep4),
never refits anything, and writes every metric to results/tables/eval_deep_dive/.
  hard-label metrics: accuracy, macro recall, macro precision, macro F1, weighted F1, MCC, Cohen's kappa,
    quadratic-weighted kappa (grading), geometric-mean recall, worst-class recall, murmur-only macro recall
  error split: missed murmurs (murmur -> Normal), false alarms (Normal -> murmur), wrong murmur class
  probability metrics: macro AUROC and AUPRC (one-vs-rest), multiclass Brier, log loss, top-label ECE
  presence: AUROC, AUPRC, sensitivity, specificity, PPV, NPV at 0.5
  spread: per-fold scores, child-level bootstrap 95% intervals, inner-validation vs test, train vs test
  strata (primary, expert marks): murmur heard at all four spots or fewer, Soft vs Loud, age group, sex
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, Folds  # noqa: E402

OUT = "results/tables/eval_deep_dive"
os.makedirs(OUT, exist_ok=True)
TASKS = ["grading", "timing", "shape", "pitch", "quality"]
MAIN = ["timing", "shape", "pitch", "quality"]
CELLS = [("expert", p) for p in ["primary", "rep1", "rep2", "rep3"]] + \
        [("plain", p) for p in ["primary", "rep1", "rep2", "rep3", "rep4"]]
SEG_NAME = {"expert": "expert marks", "plain": "trained finder"}
N_BOOT = 2000


# ---- metrics from a confusion matrix (fast enough for the bootstrap) ----
def confusion(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def recalls(cm):
    sup = cm.sum(1)
    return np.where(sup > 0, np.diag(cm) / np.maximum(sup, 1), np.nan)


def precisions(cm):
    col = cm.sum(0)
    return np.where(col > 0, np.diag(cm) / np.maximum(col, 1), np.nan)


def mcc(cm):
    t, p, c, s = cm.sum(1), cm.sum(0), np.trace(cm), cm.sum()
    den = np.sqrt((s * s - (p * p).sum()) * (s * s - (t * t).sum()))
    return (c * s - (t * p).sum()) / den if den > 0 else 0.0


def kappa(cm, weights=None):
    k = len(cm)
    w = np.ones((k, k)) - np.eye(k) if weights is None else weights
    n = cm.sum()
    exp = np.outer(cm.sum(1), cm.sum(0)) / n
    return 1 - (w * cm).sum() / (w * exp).sum()


def hard_metrics(cm):
    r, pr = recalls(cm), precisions(cm)
    present = cm.sum(1) > 0
    f1 = np.where((r + pr) > 0, 2 * r * pr / np.where((r + pr) > 0, r + pr, 1), 0.0)
    f1 = np.where(np.isnan(f1), 0.0, f1)
    k = len(cm)
    quad = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    rp = r[present]
    murmur = present.copy()
    murmur[0] = False
    out = {
        "accuracy": np.trace(cm) / cm.sum(),
        "macro_recall": np.nanmean(rp),
        "macro_precision": np.nanmean(np.nan_to_num(pr[present])),
        "macro_f1": f1[present].mean(),
        "weighted_f1": (f1 * cm.sum(1))[present].sum() / cm.sum(),
        "mcc": mcc(cm),
        "kappa": kappa(cm),
        "qw_kappa": kappa(cm, quad),
        "gmean_recall": float(np.exp(np.mean(np.log(np.maximum(rp, 1e-9))))),
        "worst_recall": np.nanmin(rp),
        "murmur_only_macro_recall": np.nanmean(r[murmur]),
        "false_alarm_rate": cm[0, 1:].sum() / max(cm[0].sum(), 1),
        "missed_murmur_rate": cm[1:, 0].sum() / max(cm[1:].sum(), 1),
        "wrong_murmur_class_rate": (cm[1:, 1:].sum() - np.trace(cm[1:, 1:])) / max(cm[1:].sum(), 1),
    }
    return out


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def prob_metrics(prob, y, k):
    prob = np.clip(prob, 1e-12, 1)
    prob = prob / prob.sum(1, keepdims=True)
    onehot = np.eye(k)[y]
    out = {"brier": ((prob - onehot) ** 2).sum(1).mean(),
           "log_loss": -np.log(prob[np.arange(len(y)), y]).mean(),
           "ece_top_label": ece(prob, y)}
    aucs, aps = [], []
    for c in range(k):
        if 0 < (y == c).sum() < len(y):
            aucs.append(roc_auc_score(y == c, prob[:, c]))
            aps.append(average_precision_score(y == c, prob[:, c]))
            out[f"auroc_{CLASSES_CUR[c]}"] = aucs[-1]
            out[f"auprc_{CLASSES_CUR[c]}"] = aps[-1]
            out[f"auprc_chance_{CLASSES_CUR[c]}"] = (y == c).mean()
    out["auroc_macro"] = np.mean(aucs)
    out["auprc_macro"] = np.mean(aps)
    return out


def load(seg, partition):
    z = np.load(runner.cell_path(cref.ref_cell(seg), partition, "real"), allow_pickle=True)
    return {k: z[k] for k in z.files}


co = fe.cohort()
groups = co.groups
uniq_groups, group_idx = np.unique(groups, return_inverse=True)
rows_of_group = [np.where(group_idx == g)[0] for g in range(len(uniq_groups))]
heard = fe.heard_at(co).sum(1)
age = co.patients["Age"].fillna("Unknown").to_numpy()
sex = co.patients["Sex"].fillna("Unknown").to_numpy()
grade = co.labels["grading"]

long_rows, class_rows, conf_rows, fold_rows, boot_rows, sel_rows, strata_rows, presence_rows = ([] for _ in range(8))
rng = np.random.default_rng(0)
boot_draws = [rng.integers(0, len(uniq_groups), len(uniq_groups)) for _ in range(N_BOOT)]
boot_rows_idx = [np.concatenate([rows_of_group[g] for g in d]) for d in boot_draws]

for seg, part in CELLS:
    cell = load(seg, part)
    folds = Folds(co, part).outer
    model = f"C-simple ({SEG_NAME[seg]})"
    main_per_fold = np.zeros(5)
    preds = {}
    for task in TASKS:
        CLASSES_CUR = CLASSES[task]
        k = len(CLASSES_CUR)
        y_all = co.labels[task]
        keep = y_all >= 0
        prob = cell[f"{task}__test"].astype(float)
        pred_all = prob.argmax(1)
        preds[task] = pred_all
        y, p, pr = y_all[keep], pred_all[keep], prob[keep]
        cm = confusion(y, p, k)
        m = hard_metrics(cm)
        m.update(prob_metrics(pr, y, k))
        m.update({"model": model, "seg": seg, "partition": part, "task": task, "n": int(keep.sum())})
        # inner validation and training scores of the chosen setups
        chosen = cell[f"{task}__chosen"]
        inner_best = cell[f"{task}__scores"][np.arange(5), chosen]
        fold_test = []
        for f in range(5):
            mf = keep & (folds == f)
            fold_test.append(hard_metrics(confusion(y_all[mf], pred_all[mf], k))["macro_recall"])
            fold_rows.append({"model": model, "partition": part, "task": task, "fold": f,
                              "test_macro_recall": fold_test[-1], "inner_val_macro_recall": inner_best[f],
                              "train_macro_recall": cell[f"{task}__train_ums"][f],
                              "chosen_setup": " ".join(map(str, cref.setups[chosen[f]])),
                              "ties": int(cell[f"{task}__ties"][f])})
            if task in MAIN:
                main_per_fold[f] += fold_test[-1] / 4
        m["test_macro_recall_fold_sd"] = float(np.std(fold_test, ddof=1))
        m["inner_val_mean"] = float(inner_best.mean())
        m["train_mean"] = float(cell[f"{task}__train_ums"].mean())
        m["optimism_inner_minus_test"] = m["inner_val_mean"] - m["macro_recall"]
        m["gap_train_minus_test"] = m["train_mean"] - m["macro_recall"]
        long_rows.append(m)
        r, pc = recalls(cm), precisions(cm)
        for c in range(k):
            tp, sup, pcol = cm[c, c], cm[c].sum(), cm[:, c].sum()
            f1 = 2 * tp / (sup + pcol) if (sup + pcol) else 0.0
            class_rows.append({"model": model, "partition": part, "task": task, "class": CLASSES_CUR[c],
                               "support": int(sup), "predicted": int(pcol), "recall": r[c], "precision": pc[c],
                               "f1": f1, "auroc": m.get(f"auroc_{CLASSES_CUR[c]}", np.nan),
                               "auprc": m.get(f"auprc_{CLASSES_CUR[c]}", np.nan),
                               "auprc_chance": m.get(f"auprc_chance_{CLASSES_CUR[c]}", np.nan)})
        for a in range(k):
            for b in range(k):
                conf_rows.append({"model": model, "partition": part, "task": task, "true": CLASSES_CUR[a],
                                  "pred": CLASSES_CUR[b], "count": int(cm[a, b])})
        # child-level bootstrap (both visits of a child move together)
        bm = {"macro_recall": [], "macro_f1": [], "mcc": [], "murmur_only_macro_recall": []}
        for idx in boot_rows_idx:
            idx = idx[keep[idx]]
            hm = hard_metrics(confusion(y_all[idx], pred_all[idx], k))
            for key in bm:
                bm[key].append(hm[key])
        for key, vals in bm.items():
            boot_rows.append({"model": model, "partition": part, "task": task, "metric": key,
                              "estimate": m[key], "lo95": np.nanpercentile(vals, 2.5),
                              "hi95": np.nanpercentile(vals, 97.5)})
    # main score and its bootstrap
    main = np.mean([r["macro_recall"] for r in long_rows if r["model"] == model and r["partition"] == part
                    and r["task"] in MAIN])
    vals = []
    for idx in boot_rows_idx:
        s = []
        for task in MAIN:
            yk = co.labels[task]
            ii = idx[yk[idx] >= 0]
            s.append(hard_metrics(confusion(yk[ii], preds[task][ii], len(CLASSES[task])))["macro_recall"])
        vals.append(np.mean(s))
    boot_rows.append({"model": model, "partition": part, "task": "MAIN (4 tasks)", "metric": "macro_recall",
                      "estimate": main, "lo95": np.percentile(vals, 2.5), "hi95": np.percentile(vals, 97.5)})
    for f in range(5):
        fold_rows.append({"model": model, "partition": part, "task": "MAIN (4 tasks)", "fold": f,
                          "test_macro_recall": main_per_fold[f]})
    # presence head
    yp = co.labels["presence"]
    kp = yp >= 0
    pp = cell["presence__test"][kp, 1].astype(float)
    yv = yp[kp]
    hard = pp >= 0.5
    tp, tn = (hard & (yv == 1)).sum(), (~hard & (yv == 0)).sum()
    fp, fn = (hard & (yv == 0)).sum(), (~hard & (yv == 1)).sum()
    presence_rows.append({"model": model, "partition": part, "n": int(kp.sum()), "murmurs": int(yv.sum()),
                          "auroc": roc_auc_score(yv, pp), "auprc": average_precision_score(yv, pp),
                          "auprc_chance": yv.mean(), "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                          "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
                          "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp))})
    # strata, primary only
    if part == "primary":
        for task in TASKS:
            y_all, pred_all = co.labels[task], preds[task]
            k = len(CLASSES[task])
            strata = {"heard at all 4 spots": heard >= 4, "heard at 1-3 spots": (heard >= 1) & (heard <= 3),
                      "Soft murmur": grade == 1, "Loud murmur": grade == 2}
            for a in np.unique(age):
                strata[f"age {a}"] = age == a
            for s_ in np.unique(sex):
                strata[f"sex {s_}"] = sex == s_
            for name, mask in strata.items():
                mm = mask & (y_all > 0)
                if mm.sum() == 0:
                    continue
                cm = confusion(y_all[mm], pred_all[mm], k)
                strata_rows.append({"model": model, "task": task, "stratum": name, "murmur_children": int(mm.sum()),
                                    "found_as_murmur": (pred_all[mm] > 0).mean(),
                                    "right_class": (pred_all[mm] == y_all[mm]).mean(),
                                    "murmur_only_macro_recall": np.nanmean(recalls(cm)[1:])})
                nm = mask & (y_all == 0)
                if nm.sum() and not name.startswith(("Soft", "Loud", "heard")):
                    strata_rows.append({"model": model, "task": task, "stratum": name + " (Normal children)",
                                        "normal_children": int(nm.sum()),
                                        "false_alarm_rate": (pred_all[nm] > 0).mean()})
    print("done", model, part, "main", round(main, 3), flush=True)

pd.DataFrame(long_rows).to_csv(f"{OUT}/metrics_by_task.csv", index=False)
pd.DataFrame(class_rows).to_csv(f"{OUT}/per_class.csv", index=False)
pd.DataFrame(conf_rows).to_csv(f"{OUT}/confusion.csv", index=False)
pd.DataFrame(fold_rows).to_csv(f"{OUT}/per_fold.csv", index=False)
pd.DataFrame(boot_rows).to_csv(f"{OUT}/bootstrap_ci.csv", index=False)
pd.DataFrame(presence_rows).to_csv(f"{OUT}/presence.csv", index=False)
pd.DataFrame(strata_rows).to_csv(f"{OUT}/strata_primary.csv", index=False)
json.dump({"cells": CELLS, "bootstrap": N_BOOT, "seed": 0}, open(f"{OUT}/run_info.json", "w"), indent=1)
print("written to", OUT)
