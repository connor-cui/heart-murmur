"""Per model x task tables: recall/precision/agreement (table 1), confusion + per-fold spread (table 2),
probabilities and calibration (table 5), murmur-only views (table 6).

All numbers are computed from the saved out-of-fold predictions loaded by registry.load_model().
Bootstrap intervals use stats.py (stratified child bootstrap, 2,000 draws, seed 0) so they equal what
heart_murmur.support.evaluation.metrics.bootstrap_metric(..., groups=group_id) would give.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from registry import CLASSES, MAIN_TASKS, TASKS, prob_matrix
from stats import (child_weights, ece, kappa, percentile_ci, stratified_child_weights, ums_from_weights,
                   wilson)

ORDINAL = {"grading": ["Normal", "Soft", "Loud"], "pitch": ["Low", "Medium", "High"]}

_W_CACHE = {}


def strat_weights(sub, group_of):
    """Cached stratified-child bootstrap count matrix for this exact set of rows (ordered)."""
    key = (tuple(sub["patient_id"]), tuple(sub["y_true"]))
    if key not in _W_CACHE:
        _W_CACHE[key] = stratified_child_weights(sub["y_true"].to_numpy(), sub["patient_id"].map(group_of).to_numpy())
    return _W_CACHE[key]


def encode(sub, task):
    classes = CLASSES[task]
    idx = {c: i for i, c in enumerate(classes)}
    y = sub["y_true"].map(idx).to_numpy()
    p = sub["y_pred"].map(idx).fillna(-1).astype(int).to_numpy()
    return y, p


def confusion(y, p, k):
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        if b >= 0:
            cm[a, b] += 1
    return cm


def mcc_multiclass(cm):
    t = cm.sum(1).astype(float)
    pr = cm.sum(0).astype(float)
    c = np.trace(cm)
    s = cm.sum()
    num = c * s - t @ pr
    den = np.sqrt(s * s - pr @ pr) * np.sqrt(s * s - t @ t)
    return float(num / den) if den > 0 else np.nan


def table1_row(sub, task, group_of):
    """Table 1 (recall_precision.csv): one row per model x task.

    UMS = mean per-class recall over the fixed class list (pooled out-of-fold), with the stratified
    child bootstrap CI. Per-class recall/precision with Wilson 95% intervals. weighted_recall is
    always equal to accuracy (support-weighted recall = correct / n); kept only to show that.
    kappa_quadratic only for grading (ordinal). adjacent_error_share: grading = share of errors that are
    one step off on Normal<Soft<Loud; pitch = among errors where both true and predicted are murmur
    pitches, share one step off on Low<Medium<High (pitch_errors_involving_normal gives the rest).
    """
    classes = CLASSES[task]
    k = len(classes)
    y, p = encode(sub, task)
    cm = confusion(y, p, k)
    row = {"task": task, "n": len(y), "n_children": int(sub["patient_id"].map(group_of).nunique())}
    rec = np.diag(cm) / cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(cm.sum(0) > 0, np.diag(cm) / np.maximum(cm.sum(0), 1), np.nan)
    row["ums"] = float(rec.mean())
    W = strat_weights(sub, group_of)
    lo, hi = percentile_ci(ums_from_weights(W, y, y == p, k))
    row["ums_ci_lo"], row["ums_ci_hi"] = lo, hi
    for i, c in enumerate(classes):
        row[f"n_true_{c}"] = int(cm[i].sum())
        row[f"n_pred_{c}"] = int(cm[:, i].sum())
        row[f"recall_{c}"] = rec[i]
        row[f"recall_{c}_lo"], row[f"recall_{c}_hi"] = wilson(cm[i, i], cm[i].sum())
        row[f"precision_{c}"] = prec[i]
        row[f"precision_{c}_lo"], row[f"precision_{c}_hi"] = wilson(cm[i, i], cm[:, i].sum())
    f1 = []
    for i in range(k):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
        f1.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    row["macro_f1"] = float(np.mean(f1))
    row["balanced_accuracy"] = float(rec.mean())  # identical to UMS by definition (all classes present)
    row["accuracy"] = float(np.trace(cm) / len(y))
    row["weighted_recall"] = float(np.sum(rec * cm.sum(1)) / cm.sum())
    row["mcc"] = mcc_multiclass(cm)
    yl, pl = sub["y_true"].to_numpy(), sub["y_pred"].to_numpy()
    row["kappa"] = kappa(yl, pl, classes) if (p >= 0).all() else np.nan
    if task == "grading":
        row["kappa_quadratic"] = kappa(yl, pl, classes, weights="quadratic")
    err = y != p
    row["n_errors"] = int(err.sum())
    if task == "grading":
        row["adjacent_error_share"] = float(np.mean(np.abs(y[err] - p[err]) == 1)) if err.sum() else np.nan
        row["adjacent_error_n"] = int(err.sum())
    if task == "pitch":
        both = err & (y > 0) & (p > 0)
        row["adjacent_error_share"] = float(np.mean(np.abs(y[both] - p[both]) == 1)) if both.sum() else np.nan
        row["adjacent_error_n"] = int(both.sum())
        row["pitch_errors_involving_normal"] = int((err & ((y == 0) | (p == 0))).sum())
    return row, cm


def per_fold(sub, task):
    """Table 2b: UMS per outer fold (mean recall over the classes present in that fold's test children)."""
    classes = CLASSES[task]
    out = []
    for f, g in sub.groupby("fold"):
        y, p = encode(g, task)
        present = [i for i in range(len(classes)) if (y == i).any()]
        rec = [np.mean(p[y == i] == i) for i in present]
        out.append({"task": task, "fold": int(f), "n": len(g), "ums": float(np.mean(rec)),
                    "classes_missing": len(classes) - len(present)})
    return out


def main_endpoint_draws(preds, group_of, pids=None):
    """Main endpoint (mean UMS over timing, shape, pitch, quality) for every draw of the plain child
    bootstrap (same draws as metrics.paired_bootstrap_macro). pids: restrict to these patient ids."""
    sub = preds[preds["task"].isin(MAIN_TASKS)]
    if pids is not None:
        sub = sub[sub["patient_id"].isin(pids)]
    allp = sorted(set(sub["patient_id"]))
    W, pidx = _child_w(tuple(allp), group_of)
    vals, point = [], []
    for t in MAIN_TASKS:
        s = sub[sub["task"] == t]
        y, p = encode(s, t)
        cols = np.array([pidx[q] for q in s["patient_id"]])
        vals.append(ums_from_weights(W[:, cols], y, y == p, len(CLASSES[t])))
        point.append(np.mean([np.mean(p[y == i] == i) for i in range(len(CLASSES[t]))]))
    return float(np.mean(point)), np.mean(vals, axis=0)


_CW = {}


def _child_w(pids, group_of):
    if pids not in _CW:
        _CW[pids] = child_weights(list(pids), group_of)
    return _CW[pids]


def main_endpoint_table(all_preds, group_of, refs):
    """main_endpoint.csv: each model's main endpoint with its child-bootstrap CI, grading UMS, and the
    paired difference to each reference model (same children in both; children = group_id;
    2,000 draws, seed 0; draws where a class vanishes are dropped and counted)."""
    rows = []
    for name, preds in all_preds.items():
        if not set(MAIN_TASKS) <= set(preds["task"]):
            continue
        point, draws = main_endpoint_draws(preds, group_of)
        lo, hi = percentile_ci(draws)
        row = {"model": name, "main_endpoint": point, "ci_lo": lo, "ci_hi": hi,
               "failed_draws": int(np.isnan(draws).sum())}
        for t in TASKS:
            s = preds[preds["task"] == t]
            if len(s):
                y, p = encode(s, t)
                row[f"ums_{t}"] = float(np.mean([np.mean(p[y == i] == i) for i in range(len(CLASSES[t]))]))
        for ref in refs:
            if ref not in all_preds or ref == name or not set(MAIN_TASKS) <= set(all_preds[ref]["task"]):
                continue
            a = preds[preds["task"].isin(MAIN_TASKS)]
            b = all_preds[ref][all_preds[ref]["task"].isin(MAIN_TASKS)]
            common = set(zip(a.patient_id, a.task)) & set(zip(b.patient_id, b.task))
            pids = sorted({p for p, _ in common})
            if len(common) != len(a) or len(common) != len(b):
                row[f"diff_vs_{ref}_note"] = f"restricted to {len(common)} shared rows"
            pa, da = main_endpoint_draws(a, group_of, pids)
            pb, db = main_endpoint_draws(b, group_of, pids)
            d = da - db
            dlo, dhi = percentile_ci(d)
            row[f"diff_vs_{ref}"] = pa - pb
            row[f"diff_vs_{ref}_lo"], row[f"diff_vs_{ref}_hi"] = dlo, dhi
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ table 5: probabilities
def train_priors(pat, folds, task, fold):
    """pi_c = share of class c among labelled four-spot visits in the training folds of this outer fold."""
    d = pat[pat["has_all_four_spots"]][["patient_id", f"y_{task}_A"]].merge(folds[["patient_id", "fold"]],
                                                                             on="patient_id")
    d = d[(d["fold"] != fold) & d[f"y_{task}_A"].isin(CLASSES[task])]
    counts = d[f"y_{task}_A"].value_counts()
    v = np.array([counts.get(c, 0) for c in CLASSES[task]], dtype=float)
    return v / v.sum()


def prior_correct(P, sub, pat, folds, task):
    """p'_c proportional to p_c x pi_c (pi from that row's outer-fold training children), renormalised."""
    out = P.copy()
    for f in np.unique(sub["fold"]):
        m = (sub["fold"] == f).to_numpy()
        q = P[m] * train_priors(pat, folds, task, f)
        out[m] = q / q.sum(axis=1, keepdims=True)
    return out


def prob_rows(sub, task, P, label):
    """One row of probability_metrics.csv for probabilities P (rows aligned with sub)."""
    classes = CLASSES[task]
    y, _ = encode(sub, task)
    onehot = np.eye(len(classes))[y]
    row = {"task": task, "probabilities": label, "n": len(y)}
    aucs, aps, eces = [], [], []
    for k, c in enumerate(classes):
        if 0 < onehot[:, k].sum() < len(y):
            row[f"auroc_{c}"] = roc_auc_score(onehot[:, k], P[:, k])
            row[f"auprc_{c}"] = average_precision_score(onehot[:, k], P[:, k])
            row[f"auprc_chance_{c}"] = onehot[:, k].mean()
            aucs.append(row[f"auroc_{c}"])
            aps.append(row[f"auprc_{c}"])
        row[f"ece_{c}"], _ = ece(P[:, k], onehot[:, k])
        eces.append(row[f"ece_{c}"])
        row[f"mean_prob_{c}"] = P[:, k].mean()
        row[f"true_rate_{c}"] = onehot[:, k].mean()
    row["auroc_macro"] = float(np.mean(aucs))
    row["auprc_macro"] = float(np.mean(aps))
    row["brier"] = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
    row["log_loss"] = float(log_loss(y, np.clip(P, 1e-15, 1), labels=list(range(len(classes)))))
    am = P.argmax(axis=1)
    row["ece_top_label"], _ = ece(P.max(axis=1), am == y)
    row["ece_classwise_mean"] = float(np.mean(eces))
    row["argmax_ums"] = float(np.mean([np.mean(am[y == i] == i) for i in range(len(classes))]))
    row["argmax_accuracy"] = float(np.mean(am == y))
    row["argmax_false_alarm_rate"] = float(np.mean(am[y == 0] != 0))
    if task == "grading":
        row["argmax_soft_recall"] = float(np.mean(am[y == 1] == 1))
    return row


def reliability_plot(path, curves, title):
    """curves: {(task, label): (P, y)}; draws top-label reliability (observed accuracy vs mean confidence
    per 15-bin) for raw and prior-corrected probabilities, one column per task."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = [t for t in TASKS if any(k[0] == t for k in curves)]
    labels = sorted({k[1] for k in curves})
    fig, axes = plt.subplots(len(labels), len(tasks), figsize=(3.0 * len(tasks), 3.0 * len(labels)), squeeze=False)
    for r, lab in enumerate(labels):
        for c, t in enumerate(tasks):
            ax = axes[r][c]
            ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
            if (t, lab) in curves:
                P, y = curves[(t, lab)]
                e, tab = ece(P.max(axis=1), P.argmax(axis=1) == y)
                ax.plot(tab["mean_prob"], tab["observed_rate"], marker="o", ms=3, color="#2a6fb0")
                ax.set_title(f"{t} | {lab}\nECE={e:.3f}", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=7)
            if c == 0:
                ax.set_ylabel("observed accuracy", fontsize=7)
            if r == len(labels) - 1:
                ax.set_xlabel("mean top-label probability", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------ table 6: murmur-only views
def murmur_view_row(sub, task, grade_of, group_of):
    """murmur_views.csv: murmur-class UMS on true-murmur children (a Normal prediction is a miss), the
    presence view (any murmur class vs Normal, derived from this task's labels), and soft/loud detection."""
    classes = CLASSES[task]
    y, p = encode(sub, task)
    row = {"task": task}
    mur = y > 0
    rec = [np.mean(p[y == i] == i) for i in range(1, len(classes))]
    row["murmur_class_ums"] = float(np.mean(rec))
    row["n_true_murmur"] = int(mur.sum())
    s = sub[mur]
    ys, ps = y[mur] - 1, p[mur] - 1  # Normal prediction -> -1 (a miss)
    W = strat_weights(s.assign(y_true=s["y_true"]), group_of)
    row["murmur_class_ums_lo"], row["murmur_class_ums_hi"] = percentile_ci(
        ums_from_weights(W, ys, ys == ps, len(classes) - 1))
    tp, fn = int(np.sum(mur & (p > 0))), int(np.sum(mur & (p == 0)))
    tn, fp = int(np.sum(~mur & (p == 0))), int(np.sum(~mur & (p > 0)))
    row["presence_sensitivity"] = tp / (tp + fn)
    row["presence_sensitivity_lo"], row["presence_sensitivity_hi"] = wilson(tp, tp + fn)
    row["presence_specificity"] = tn / (tn + fp)
    row["false_alarm_rate"] = fp / (tn + fp)
    row["false_alarm_rate_lo"], row["false_alarm_rate_hi"] = wilson(fp, tn + fp)
    row["presence_balanced_accuracy"] = (row["presence_sensitivity"] + row["presence_specificity"]) / 2
    row["murmur_errors_called_normal"] = fn
    row["murmur_errors_wrong_type"] = int(np.sum(mur & (p > 0) & (p != y)))
    grade = sub["patient_id"].map(grade_of).to_numpy()
    for g in ["Soft", "Loud"]:
        pick = mur & (grade == g)
        row[f"n_{g}_murmurs"] = int(pick.sum())
        row[f"detected_{g}_murmurs"] = float(np.mean(p[pick] > 0)) if pick.sum() else np.nan
        row[f"correct_{g}_murmurs"] = float(np.mean(p[pick] == y[pick])) if pick.sum() else np.nan
    return row


def presence_any_task(preds, pat):
    """Presence from all five task outputs: a child is called 'murmur' if any task predicts a murmur class;
    compared with y_presence (Present vs Absent; Unknown children excluded)."""
    pr = preds.assign(called=preds["y_pred"] != "Normal").groupby("patient_id")["called"].any()
    truth = pat.set_index("patient_id")["y_presence"]
    d = pd.DataFrame({"called": pr, "truth": truth.reindex(pr.index)})
    d = d[d["truth"].isin(["Present", "Absent"])]
    pos = d["truth"] == "Present"
    tp, fn = int((d.called & pos).sum()), int((~d.called & pos).sum())
    fp, tn = int((d.called & ~pos).sum()), int((~d.called & ~pos).sum())
    return {"task": "any of 5 tasks vs y_presence", "n_true_murmur": tp + fn,
            "presence_sensitivity": tp / max(1, tp + fn), "presence_specificity": tn / max(1, tn + fp),
            "false_alarm_rate": fp / max(1, tn + fp),
            "presence_balanced_accuracy": (tp / max(1, tp + fn) + tn / max(1, tn + fp)) / 2}


def grade_all_four(sub, spread_of, group_of):
    """Amendment A / D25 rule 3: within murmurs heard at all four spots, mean of Soft and Loud recall,
    stratified child bootstrap (2,000 draws, seed 0; the D25 file used 4,000). 'tracks loudness' iff
    the lower bound > 0.5."""
    g = sub[sub["y_true"].isin(["Soft", "Loud"])]
    g = g[g["patient_id"].map(spread_of) >= 4]
    if len(g) == 0:
        return None
    y = (g["y_true"] == "Loud").astype(int).to_numpy()
    p = g["y_pred"].map({"Soft": 0, "Loud": 1}).fillna(-1).astype(int).to_numpy()
    W = stratified_child_weights(g["y_true"].to_numpy(), g["patient_id"].map(group_of).to_numpy())
    lo, hi = percentile_ci(ums_from_weights(W, y, y == p, 2))
    rs, rl = float(np.mean(p[y == 0] == 0)), float(np.mean(p[y == 1] == 1))
    return {"n_soft": int((y == 0).sum()), "n_loud": int((y == 1).sum()), "recall_soft": rs, "recall_loud": rl,
            "macro": (rs + rl) / 2, "ci_lo": lo, "ci_hi": hi, "tracks_loudness_rule3": bool(lo > 0.5)}


def location_rows(folder):
    """location_accuracy.csv from a run's location_predictions.csv (120 four-spot murmur children with a
    most-audible location): accuracy of each saved location column vs y_loc, Wilson 95% CI."""
    f = os.path.join(folder, "location_predictions.csv")
    if not os.path.exists(f):
        return []
    d = pd.read_csv(f)
    rows = []
    for col in ["location_pred", "attention_argmax", "energy_pred", "majority_pred"]:
        if col in d.columns:
            k = int((d[col] == d["y_loc"]).sum())
            lo, hi = wilson(k, len(d))
            rows.append({"predictor": col, "n": len(d), "accuracy": k / len(d), "ci_lo": lo, "ci_hi": hi})
    return rows


def presence_head_row(folder):
    """M-type runs only: the presence head (Absent/Present/Unknown), UMS and per-class recall, from
    predictions_wide.csv columns presence_pred / presence_true (all four-spot children)."""
    f = os.path.join(folder, "predictions_wide.csv")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, usecols=lambda c: c in ("patient_id", "presence_pred", "presence_true"))
    if "presence_true" not in d.columns:
        return None
    row = {"n": len(d)}
    recs = []
    for c in ["Absent", "Present", "Unknown"]:
        m = d["presence_true"] == c
        if m.sum():
            row[f"recall_{c}"] = float((d.loc[m, "presence_pred"] == c).mean())
            row[f"n_{c}"] = int(m.sum())
            recs.append(row[f"recall_{c}"])
    row["presence_ums"] = float(np.mean(recs))
    return row
