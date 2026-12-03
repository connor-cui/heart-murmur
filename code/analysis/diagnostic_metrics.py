"""Diagnostic metrics for every method, so we can see WHY a method failed, not just that it did.

Reads saved predictions only (no model is retrained). For each method and task it prints and saves:
  accuracy, per-class precision / recall / F1, macro and weighted averages, balanced accuracy,
  Cohen's kappa (quadratic-weighted for grading), MCC, the confusion matrix, how often each class
  is predicted vs how often it is true, a split of murmur errors into "missed the murmur" vs
  "found the murmur but wrong type", recall on soft vs loud murmurs, per-fold spread,
  and, when the run saved probabilities: ROC AUC, PR AUC (average precision), Brier score, log loss.
For C-type runs it also prints the train / inner-validation / outer-test gap (overfitting check).

Run from the project root:  python code/analysis/diagnostic_metrics.py
Outputs: results/tables/diagnostics/primary/
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

EXP = "results/experiments"
OUT = "results/tables/diagnostics/primary"
os.makedirs(OUT, exist_ok=True)

TASKS = ["grading", "timing", "shape", "pitch", "quality"]
CLASSES = {"grading": ["Normal", "Soft", "Loud"],
           "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
           "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}

# (name, group, folder or file). Primary fold partition only.
RUNS = [
    ("C-simple", "presented", "simple_c/primary/predictions.csv"),
    ("C (13 families)", "reference", "20261123-003546_c_cycle_full"),
    ("M (AST attention)", "reference", "20261117-215827_m_attention_mtl_full"),
    ("B0-cw (paper, weighted)", "baseline", "20261117-164557_b0_class_weighted_full"),
    ("B0 (paper)", "baseline", "20261117-185319_b0_late_fusion_full"),
    ("B1 (AST + LR)", "baseline", "20261117-230106_b1_ast_probe_full"),
    ("C-auto (D36)", "failed: automatic heartbeats", "20261125-114414_c_cycle_auto_full"),
    ("M-cycle-auto (D29)", "failed: automatic heartbeats", "20261118-225057_m_cycle_auto_full"),
    ("M-cycle+AST-auto (D29)", "failed: automatic heartbeats", "20261118-225404_m_cycle_ast_auto_full"),
    ("M-auto-S1", "failed: automatic heartbeats", "20261118-011513_m_auto_s1_full"),
    ("M-audio-only", "failed: automatic heartbeats", "20261118-033407_m_audio_only_full"),
    ("B0-auto-S1", "failed: automatic heartbeats", "20261117-230346_b0_auto_s1_full"),
    ("B0-audio-only", "failed: automatic heartbeats", "20261118-052957_b0_audio_only_full"),
    ("C-ast (D36)", "failed: other features", "20261125-001627_c_ast_full"),
    ("M-cnn14 (D27)", "failed: other features", "20261118-011214_m_cnn14_8k_full"),
    ("M-cnn (D31)", "failed: other features", "20261119-011218_m_cnn_full"),
    ("M-cnn+AST (D31)", "failed: other features", "20261119-005556_m_cnn_ast_full"),
    ("M-cycle (D29)", "failed: other features", "20261118-224750_m_cycle_full"),
    ("M-cycle+AST (D29)", "failed: other features", "20261118-224429_m_cycle_ast_full"),
    ("M-aud (D30)", "failed: extra supervision", "20261118-233937_m_aud_full"),
    ("M-cycle-aud (D30)", "failed: extra supervision", "20261118-234315_m_cycle_aud_full"),
    ("M-out (D32)", "failed: extra supervision", "20261122-211532_m_out_full"),
    ("C-lda (D38)", "failed: simpler menu", "20261123-003546_c_cycle_full/families/lda"),
]
# D42 reruns of C-simple that kept probabilities (only listed once they exist)
for kind, label in [("expert", "C-simple"), ("auto", "C-simple, old automatic finder"),
                    ("trained", "C-simple, trained finder (D42 fix 1)")]:
    file = f"c_probabilities/{kind}_primary/predictions.csv"
    if os.path.exists(os.path.join(EXP, file)):
        RUNS.append((label + " [probabilities]", "D42 reruns", file))
        RUNS.append((label + " + Normal offset (D42 fix 2)", "D42 reruns", file + "#offset"))
# D43 fixes of the neural networks (the newest finished run of each, only listed once it exists)
for name, label in [("m_cnn14_8k_adabn", "M-cnn14 + AdaBN, band 1950 Hz (D43 fix A)"),
                    ("m_cnn14_8k_adabn_750", "M-cnn14 + AdaBN, band 750 Hz (D43 fix A)"),
                    ("m_cnn_ensemble", "M-cnn, 5-CNN ensemble (D43 fix B)"),
                    ("m_cycle_trained", "M-cycle, trained finder (D43 fix C)")]:
    done = sorted(f for f in glob.glob(os.path.join(EXP, f"2026*_{name}_full"))
                  if os.path.exists(os.path.join(f, "metrics.json")))
    if done:
        RUNS.append((label, "D43 fixes", os.path.basename(done[-1])))


def load_predictions(path):
    """Long table: patient_id, task, fold, y_true, y_pred (+ p_<class> columns when saved)."""
    if ".csv" in path:
        # a single predictions file; "#offset" means: use the D42 tuned-rule labels instead of the usual ones
        file, _, variant = path.partition("#")
        preds = pd.read_csv(os.path.join(EXP, file))
        if variant == "offset":
            preds["y_pred"] = preds["y_pred_offset"]
        return preds, ("in_predictions" if "p_Normal" in preds.columns else None)
    folder = os.path.join(EXP, path)
    preds = pd.read_csv(os.path.join(folder, "predictions.csv"))
    preds = preds[preds["task"].isin(TASKS)]
    # M-type runs keep class probabilities in location_predictions.csv, but only for children with a
    # murmur, so they cannot give ROC curves over all children (probability_matrix then returns None)
    probs = None
    loc_file = os.path.join(folder, "location_predictions.csv")
    if os.path.exists(loc_file):
        wide = pd.read_csv(loc_file)
        if "grading_p_Normal" in wide.columns:
            probs = wide
    # B0 / B1 keep probabilities in predictions.csv as p_<class>
    if "p_Normal" in preds.columns:
        probs = "in_predictions"
    return preds, probs


def probability_matrix(task, sub, probs):
    """Rows aligned with sub, one column per class of the task. None if the run saved no probabilities."""
    classes = CLASSES[task]
    if probs is None:
        return None
    if isinstance(probs, str):  # p_<class> columns, filled only for this task's classes
        cols = ["p_" + c for c in classes]
        if not all(c in sub.columns for c in cols):
            return None
        p = sub[cols].to_numpy(dtype=float)
    else:
        cols = [f"{task}_p_{c}" for c in classes]
        if not all(c in probs.columns for c in cols):
            return None
        p = sub[["patient_id"]].merge(probs[["patient_id"] + cols], on="patient_id", how="left")[cols]
        p = p.to_numpy(dtype=float)
    if np.isnan(p).any():
        return None
    return p / p.sum(axis=1, keepdims=True)


def task_metrics(task, sub, probs, grade_of):
    classes = CLASSES[task]
    y = sub["y_true"].to_numpy()
    yhat = sub["y_pred"].to_numpy()
    row = {"task": task, "n": len(y)}

    # (Connor's) the basic ones from class
    row["accuracy"] = accuracy_score(y, yhat)
    row["macro_recall"] = balanced_accuracy_score(y, yhat)  # = UMS, the project's main score
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=classes, zero_division=0)
    for c, pc, rc, fc, sc in zip(classes, p, r, f, s):
        row[f"precision_{c}"] = pc
        row[f"recall_{c}"] = rc
        row[f"f1_{c}"] = fc
        row[f"n_true_{c}"] = int(sc)
        row[f"n_pred_{c}"] = int(np.sum(yhat == c))
    row["macro_precision"] = np.mean(p)
    row["macro_f1"] = f1_score(y, yhat, labels=classes, average="macro", zero_division=0)
    # weighted recall is always equal to accuracy, so it hides rare-class failures
    row["weighted_recall"] = np.sum(r * s) / np.sum(s)
    row["weighted_precision"] = np.sum(p * s) / np.sum(s)
    row["weighted_f1"] = f1_score(y, yhat, labels=classes, average="weighted", zero_division=0)

    # (Claude) agreement scores that correct for chance
    row["mcc"] = matthews_corrcoef(y, yhat)
    row["kappa"] = cohen_kappa_score(y, yhat, labels=classes)
    if task == "grading":  # Normal < Soft < Loud is an order, so a 2-step miss should count more
        row["kappa_quadratic"] = cohen_kappa_score(y, yhat, labels=classes, weights="quadratic")

    # (Claude) error split for the murmur-type tasks: was the murmur missed, or found with the wrong type?
    has_murmur = y != "Normal"
    if task != "grading" and has_murmur.sum() > 0:
        m_y, m_yhat = y[has_murmur], yhat[has_murmur]
        wrong = m_y != m_yhat
        row["murmur_errors"] = int(wrong.sum())
        row["murmur_errors_called_normal"] = int(np.sum(wrong & (m_yhat == "Normal")))
        row["murmur_errors_wrong_type"] = int(np.sum(wrong & (m_yhat != "Normal")))
        found = m_yhat != "Normal"
        row["type_recall_when_found"] = (balanced_accuracy_score(m_y[found], m_yhat[found])
                                         if found.sum() > 0 and len(np.unique(m_y[found])) > 1 else np.nan)
        # false alarms: no murmur, but the model named a murmur type
        row["false_alarm_rate"] = np.mean(yhat[~has_murmur] != "Normal")
        # soft vs loud murmurs: are the quiet ones the problem?
        grade = sub["patient_id"].map(grade_of).to_numpy()
        for g in ["Soft", "Loud"]:
            pick = has_murmur & (grade == g)
            row[f"murmur_recall_{g}_murmurs"] = np.mean(y[pick] == yhat[pick]) if pick.sum() else np.nan
            row[f"murmur_detected_{g}_murmurs"] = np.mean(yhat[pick] != "Normal") if pick.sum() else np.nan

    # per-fold spread of the main score
    per_fold = [balanced_accuracy_score(g["y_true"], g["y_pred"]) for _, g in sub.groupby("fold")]
    row["macro_recall_fold_min"] = np.min(per_fold)
    row["macro_recall_fold_max"] = np.max(per_fold)
    row["macro_recall_fold_sd"] = np.std(per_fold, ddof=1)

    # (Connor's ROC/AUC from class; Claude added PR AUC, Brier and log loss) only when probabilities were saved
    pm = probability_matrix(task, sub, probs)
    if pm is not None:
        onehot = np.array([[1 if yi == c else 0 for c in classes] for yi in y])
        for k, c in enumerate(classes):
            if 0 < onehot[:, k].sum() < len(y):
                row[f"roc_auc_{c}"] = roc_auc_score(onehot[:, k], pm[:, k])
                row[f"pr_auc_{c}"] = average_precision_score(onehot[:, k], pm[:, k])
                row[f"pr_auc_chance_{c}"] = onehot[:, k].mean()
            # calibration in the large: average predicted chance vs how often the class really happens.
            # Class weights make rare classes look more likely than they are, so these should differ.
            row[f"mean_prob_{c}"] = pm[:, k].mean()
            row[f"true_rate_{c}"] = onehot[:, k].mean()
        row["roc_auc_macro"] = np.nanmean([row.get(f"roc_auc_{c}", np.nan) for c in classes])
        row["pr_auc_macro"] = np.nanmean([row.get(f"pr_auc_{c}", np.nan) for c in classes])
        row["brier"] = np.mean(np.sum((pm - onehot) ** 2, axis=1))
        row["log_loss"] = log_loss(onehot.argmax(axis=1), pm, labels=list(range(len(classes))))
        # if the most likely class were picked from these probabilities, what would macro recall be?
        argmax = np.array(classes)[pm.argmax(axis=1)]
        row["macro_recall_if_argmax"] = balanced_accuracy_score(y, argmax)

    cm = confusion_matrix(y, yhat, labels=classes)
    return row, cm


def overfit_gap(folder):
    """(Claude) For C-type runs: training score, inner-validation score and outer-test score of the chosen setup."""
    sel_file = os.path.join(EXP, folder, "selected.csv")
    inner_file = os.path.join(EXP, folder, "inner_scores.csv")
    if not (os.path.exists(sel_file) and os.path.exists(inner_file)):
        return None
    sel = pd.read_csv(sel_file)
    sel = sel[(sel["selection"] == "overall") & sel["task"].isin(TASKS)]
    inner = pd.read_csv(inner_file)
    rows = []
    for _, s in sel.iterrows():
        match = inner[(inner["task"] == s["task"]) & (inner["outer_fold"] == s["outer_fold"])
                      & (inner["config"] == s["config"])]
        rows.append({"task": s["task"], "outer_fold": s["outer_fold"], "config": s["config"],
                     "train_score": match["inner_train_score"].mean(),
                     "inner_val_score": s["inner_val_score"]})
    return pd.DataFrame(rows)


def grade_lookup():
    preds = pd.read_csv(os.path.join(EXP, "20261123-003546_c_cycle_full", "predictions.csv"))
    g = preds[preds["task"] == "grading"]
    return dict(zip(g["patient_id"], g["y_true"]))


grade_of = grade_lookup()
all_rows = []
cms = {}
gaps = []
for name, group, path in RUNS:
    preds, probs = load_predictions(path)
    for task in TASKS:
        sub = preds[preds["task"] == task].reset_index(drop=True)
        if len(sub) == 0:
            continue
        row, cm = task_metrics(task, sub, probs, grade_of)
        row["method"] = name
        row["group"] = group
        all_rows.append(row)
        cms[f"{name} | {task}"] = cm.tolist()
    gap = overfit_gap(path)
    if gap is not None:
        outer = {}
        for task in TASKS:
            for fold, g in preds[preds["task"] == task].groupby("fold"):
                outer[(task, fold)] = balanced_accuracy_score(g["y_true"], g["y_pred"])
        gap["outer_test_score"] = [outer[(t, f)] for t, f in zip(gap["task"], gap["outer_fold"])]
        gap["method"] = name
        gaps.append(gap)

table = pd.DataFrame(all_rows)
front = ["method", "group", "task", "n", "macro_recall", "accuracy", "weighted_recall", "macro_precision",
         "macro_f1", "weighted_f1", "mcc", "kappa", "kappa_quadratic", "roc_auc_macro", "pr_auc_macro",
         "brier", "log_loss", "macro_recall_if_argmax"]
table = table[[c for c in front if c in table.columns] + [c for c in table.columns if c not in front]]
table.to_csv(os.path.join(OUT, "metrics_by_method_task.csv"), index=False)
with open(os.path.join(OUT, "confusion_matrices.json"), "w") as f:
    json.dump({"classes": CLASSES, "rows_are_true_columns_are_predicted": cms}, f, indent=1)
if gaps:
    gap_table = pd.concat(gaps)
    gap_table.to_csv(os.path.join(OUT, "overfitting_gap.csv"), index=False)

# ---------------------------------------------------------------- readable printout
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)
print("\n=== Main scores, mean over the 5 tasks ===")
summary = table.groupby(["group", "method"], sort=False)[
    [c for c in ["macro_recall", "accuracy", "macro_precision", "macro_f1", "mcc", "kappa", "roc_auc_macro",
                 "pr_auc_macro", "brier"] if c in table.columns]].mean().round(3)
print(summary)
summary.to_csv(os.path.join(OUT, "summary_mean_over_tasks.csv"))

print("\n=== Murmur-type tasks: missed murmur vs wrong type (summed over timing, shape, pitch, quality) ===")
err = table[table["task"] != "grading"].groupby(["group", "method"], sort=False)[
    ["murmur_errors", "murmur_errors_called_normal", "murmur_errors_wrong_type"]].sum()
err["share_missed"] = (err["murmur_errors_called_normal"] / err["murmur_errors"]).round(2)
quiet = table[table["task"] != "grading"].groupby(["group", "method"], sort=False)[
    ["murmur_detected_Soft_murmurs", "murmur_detected_Loud_murmurs", "type_recall_when_found",
     "false_alarm_rate"]].mean().round(3)
print(err.join(quiet))
err.join(quiet).to_csv(os.path.join(OUT, "murmur_error_split.csv"))

print("\n=== Per task: macro recall (rows = method) ===")
print(table.pivot_table(index="method", columns="task", values="macro_recall", sort=False).round(3))

if gaps:
    print("\n=== Overfitting check (C-type runs): mean over folds of the chosen setup ===")
    print(gap_table.groupby(["method", "task"], sort=False)[["train_score", "inner_val_score",
                                                              "outer_test_score"]].mean().round(3))
print(f"\nSaved to {OUT}/")
