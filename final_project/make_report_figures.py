"""Figures 1-7 of the final report (Google Doc). Every number is read from a saved results file.

Run from the project root:  PYTHONPATH=code/src .venv/Scripts/python.exe final_project/make_report_figures.py
Writes final_project/figures/report_*.png
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, "code/src")
sys.path.insert(0, "code/analysis/overnight/diag")
import registry  # noqa: E402
from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig  # noqa: E402

OUT = "final_project/figures"
DIAG = "results/tables/diagnostics"
TASKS = ["timing", "shape", "pitch", "quality"]
CLASSES = {"grading": ["Normal", "Soft", "Loud"], "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"], "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}

# - the four models: (label, main-score row, metrics row, prediction name, colour)
MODELS = [
    ("Published baseline", "B0-cw", "B0-cw (paper, weighted)", "B0-cw", "gray"),
    ("Small CNN", "M-cnn (D31)", "M-cnn (D31)", "M-cnn (D31)", "tab:orange"),
    ("Final model, expert heartbeat marks", "C-simple (expert marks)", "C-simple", "C-simple (expert marks)",
     "tab:green"),
    ("Final model, automatic heartbeat finder", "C-simple (trained finder)",
     "C-simple, trained finder (D42 fix 1) [probabilities]", "C-simple (trained finder)", "tab:blue"),
]

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 8.5, "figure.dpi": 100})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", name)


main = pd.read_csv(f"{DIAG}/overnight/primary/main_endpoint.csv").set_index("model")
met = pd.read_csv(f"{DIAG}/primary/metrics_by_method_task.csv")
folds = pd.read_csv(f"{DIAG}/overnight/primary/per_fold_ums.csv")
d46 = pd.read_csv("results/tables/overnight/d46_verdict.csv")
d46 = d46[d46.procedure == "deployable"].set_index("partition")

# - ROC curves and AUCs from each model's out-of-fold probabilities
models, _ = registry.model_list("primary")
by = {m["name"]: m for m in models}
curves, aucs = {}, []
for lab, _, _, pname, _ in MODELS:
    preds = registry.load_model(by[pname], "primary", {})
    for t in ["grading"] + TASKS:
        sub = preds[preds.task == t]
        p = registry.prob_matrix(sub, t)
        y = sub.y_true.map({c: i for i, c in enumerate(CLASSES[t])}).to_numpy()
        per = [roc_auc_score(y == c, p[:, c]) for c in range(len(CLASSES[t]))]
        aucs.append({"model": pname, "task": t, "macro_auc": float(np.mean(per)),
                     "murmur_auc": float(roc_auc_score(y > 0, 1 - p[:, 0]))})
        if t == "grading":
            curves[pname] = roc_curve(y > 0, 1 - p[:, 0])
        if t == "pitch" and pname == "C-simple (expert marks)":
            curves["pitch"] = [(CLASSES[t][c], roc_curve(y == c, p[:, c]), per[c]) for c in range(1, 4)]
aucs = pd.DataFrame(aucs)
aucs.to_csv(f"{OUT}/roc_auc.csv", index=False)

# - Figure 1: overall score with 95% interval, and score per task
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.4]})
for i, (lab, mrow, _, _, col) in enumerate(MODELS):
    r = main.loc[mrow]
    a.barh(i, r.main_endpoint, color=col, height=0.6,
           xerr=[[r.main_endpoint - r.ci_lo], [r.ci_hi - r.main_endpoint]], capsize=3)
    a.text(r.ci_hi + 0.01, i, f"{r.main_endpoint:.3f}", va="center")
a.axvline(0.271, color="k", ls="--", lw=1, label="Chance (0.271)")
a.set_yticks(range(4), [m[0].replace(", ", ",\n") for m in MODELS])
a.set_xlim(0, 0.8)
a.set_xlabel("Main score (average macro recall)")
a.set_title("(a) Overall score")
a.legend(loc="lower right")
w = 0.2
for i, (lab, mrow, _, _, col) in enumerate(MODELS):
    b.bar(np.arange(5) + (i - 1.5) * w, [main.loc[mrow, f"ums_{t}"] for t in TASKS + ["grading"]], w,
          color=col, label=lab)
b.set_xticks(range(5), ["Timing", "Shape", "Pitch", "Quality", "Grading"])
b.set_ylim(0, 1.15)
b.set_yticks(np.arange(0, 1.01, 0.2))
b.set_ylabel("Macro recall")
b.set_title("(b) Score on each task")
b.legend(loc="upper left", ncol=2)
save(fig, "report_scores.png")

# - Figure 2: five metrics averaged over the four main tasks
names = [("macro_recall", "Macro recall"), ("macro_f1", "Macro F1"), ("kappa", "Cohen's kappa")]
groups = [n[1] for n in names] + ["Macro ROC AUC", "Murmur ROC AUC"]
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, (lab, _, mrow, pname, col) in enumerate(MODELS):
    s = met[(met.method == mrow) & met.task.isin(TASKS)]
    r = aucs[aucs.model == pname]
    vals = [s[c].mean() for c, _ in names] + [r[r.task.isin(TASKS)].macro_auc.mean(),
                                              r[r.task == "grading"].murmur_auc.iloc[0]]
    x = np.arange(len(groups)) + (i - 1.5) * w
    ax.bar(x, vals, w, color=col, label=lab)
    if i == 3:
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(len(groups)), groups)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Value")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
save(fig, "report_metrics.png")

# - Figure 3: ROC curves (murmur vs none, pitch classes) and macro AUC per task
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for lab, _, _, pname, col in MODELS:
    fpr, tpr, _ = curves[pname]
    auc = aucs[(aucs.model == pname) & (aucs.task == "grading")].murmur_auc.iloc[0]
    axes[0].plot(fpr, tpr, color=col, label=f"{lab} ({auc:.3f})")
for (cls, (fpr, tpr, _), auc), col in zip(curves["pitch"], ["tab:purple", "tab:brown", "tab:olive"]):
    axes[1].plot(fpr, tpr, color=col, label=f"{cls} vs rest ({auc:.3f})")
for ax, title in zip(axes[:2], ["(a) Murmur vs no murmur", "(b) Final model, pitch classes"]):
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=7.5)
for j, (lab, _, _, pname, col) in enumerate(MODELS):
    s = aucs[aucs.model == pname].set_index("task")
    axes[2].bar(np.arange(5) + (j - 1.5) * w, [s.loc[t, "macro_auc"] for t in ["grading"] + TASKS], w, color=col)
axes[2].set_xticks(range(5), ["Grading", "Timing", "Shape", "Pitch", "Quality"])
axes[2].set_ylim(0.5, 1)
axes[2].set_ylabel("Macro ROC AUC")
axes[2].set_title("(c) AUC per task")
save(fig, "report_roc.png")

# - Figure 4: score on each test fold, and on four different splits
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
for lab, mrow, _, _, col in MODELS:
    s = folds[(folds.model == mrow) & folds.task.isin(TASKS)].groupby("fold").ums.mean()
    a.plot(s.index + 1, s.values, "o-", color=col, label=lab)
a.set_xticks(range(1, 6))
a.set_xlabel("Test fold")
a.set_ylim(0.3, 0.8)
a.set_ylabel("Main score")
a.set_title("(a) Score on each test fold")
a.legend(loc="lower left", fontsize=7.5)
parts = ["primary", "rep1", "rep2", "rep3"]
b.plot(range(1, 5), d46.loc[parts, "reference_main"], "o-", color="tab:blue",
       label="Final model, automatic heartbeat finder")
b.set_xticks(range(1, 5))
b.set_xlabel("Split of the 568 children")
b.set_ylim(0.6, 0.72)
b.set_ylabel("Main score")
b.set_title("(b) Same children, four different splits")
b.legend(loc="upper left", fontsize=7.5)
for x, v in zip(range(1, 5), d46.loc[parts, "reference_main"]):
    b.text(x, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
save(fig, "report_folds.png")

# - Figure 5: learning curve of the final model (expert marks) on 25% to 100% of each training set
lc = pd.read_csv(f"{DIAG}/overnight/primary/learning_curve_csimple/learning_curve.csv")
g = lc.groupby(["fraction", "draw"]).agg(test=("test_ums", "mean"), train=("train_ums", "mean"),
                                          n=("n_train_mean", "mean")).reset_index()
s = g.groupby("fraction").agg(test=("test", "mean"), test_sd=("test", "std"), train=("train", "mean"),
                              n=("n", "mean")).reset_index()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(s.n, s.train, "o-", color="tab:orange", label="Children it trained on")
ax.errorbar(s.n, s.test, yerr=s.test_sd.fillna(0), fmt="o-", color="tab:blue", capsize=3,
            label="New children it never saw")
for x, v in zip(s.n, s.test):
    ax.text(x, v - 0.045, f"{v:.3f}", ha="center", fontsize=8, color="tab:blue")
ax.set_xticks(s.n, [f"{int(f * 100)}%\n({n:.0f})" for f, n in zip(s.fraction, s.n)])
ax.set_xlabel("Share of the training set used (children)")
ax.set_ylabel("Main score")
ax.set_ylim(0.4, 1)
ax.legend(loc="center right")
save(fig, "report_learning_curve.png")
print(s.round(3).to_string(index=False))

# - Figure 6: share of model weight in each pitch band and time slice (each panel on its own colour scale)
wts = pd.read_csv(f"{DIAG}/overnight/primary/coefficient_maps/coef_weights_long.csv")
bands = [f"{lo}-{hi}" for lo, hi in CycleConfig().bands]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
mats = {}
for ax, t in zip(axes, TASKS):
    m = wts[wts.task == t].groupby(["band", "bin"]).importance.sum().unstack().reindex(index=range(8),
                                                                                        columns=range(26))
    mats[t] = (m / m.to_numpy().sum()).to_numpy()
    ph = wts[wts.task == t].groupby("phase").importance.sum()
    print(t, (ph / ph.sum()).round(3).to_dict())
for ax, t in zip(axes, TASKS):
    ax.imshow(mats[t], aspect="auto", origin="lower", cmap="Blues", vmin=0)
    for xb in [2.5, 14.5, 17.5]:
        ax.axvline(xb, color="k", lw=0.6)
    ax.set_xticks([1, 8.5, 16, 21.5], ["S1", "Systole", "S2", "Diastole"], fontsize=8)
    ax.set_title(t.capitalize())
axes[0].set_yticks(range(8), bands, fontsize=8)
axes[0].set_ylabel("Pitch band (Hz)")
save(fig, "report_feature_map.png")

# - Figure 7: recall for every murmur class: baseline, small CNN and final model
classes = [(t, c) for t in TASKS for c in CLASSES[t][1:]]
fig, ax = plt.subplots(figsize=(12, 3.8))
for i, (lab, _, mrow, _, col) in enumerate(MODELS[:3]):
    vals = [met[(met.method == mrow) & (met.task == t)][f"recall_{c}"].iloc[0] for t, c in classes]
    xs = np.arange(len(classes)) + (i - 1) * 0.27
    ax.bar(xs, vals, 0.27, color=col, label=lab)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=6)
ax.set_xticks(range(len(classes)), [f"{c}\n({t})" for t, c in classes], fontsize=8.5)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Recall")
ax.legend(loc="upper left", ncol=3)
save(fig, "report_class_recall.png")
