"""Figures for the final report (Google Doc version). Every number is read from a saved results file.

Run from the project root:  .venv/Scripts/python.exe final_project/make_report_figures.py
Writes final_project/figures/report_*.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = "D:/Connor's_Drive/heart-murmur"
OUT = f"{ROOT}/final_project/figures"
DIAG = f"{ROOT}/results/tables/diagnostics"
TASKS = ["timing", "shape", "pitch", "quality"]

# one fixed colour per model, baseline in neutral gray (validated categorical slots 1-3)
MODELS = [  # (label, main_endpoint row, metrics row, roc row, colour)
    ("Published baseline (B0-cw)", "B0-cw", "B0-cw (paper, weighted)", "B0-cw", "#9a9a9a"),
    ("Transformer network (M)", "M (AST attention)", "M (AST attention)", "M (AST attention)", "#f47230"),
    ("Final model, expert heartbeat marks", "C-simple (expert marks)", "C-simple", "C-simple (expert marks)", "#00b894"),
    ("Final model, automatic heartbeat finder", "C-simple (trained finder)",
     "C-simple, trained finder (D42 fix 1) [probabilities]", "C-simple (trained finder)", "#257de0"),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def bar_ends(ax):
    for p in ax.patches:
        p.set_linewidth(0)


main = pd.read_csv(f"{DIAG}/overnight/primary/main_endpoint.csv").set_index("model")
met = pd.read_csv(f"{DIAG}/primary/metrics_by_method_task.csv")
roc = pd.read_csv(f"{ROOT}/final_project/figures/roc_auc.csv")
folds = pd.read_csv(f"{DIAG}/overnight/primary/per_fold_ums.csv")
d46 = pd.read_csv(f"{ROOT}/results/tables/overnight/d46_verdict.csv")
d46 = d46[d46.procedure == "deployable"]

# ---------------------------------------------------------------- 1. main score + per-task recall
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
for i, (lab, mrow, _, _, col) in enumerate(MODELS):
    r = main.loc[mrow]
    a.barh(i, r.main_endpoint, color=col, height=0.6)
    a.errorbar(r.main_endpoint, i, xerr=[[r.main_endpoint - r.ci_lo], [r.ci_hi - r.main_endpoint]],
               color=TEXT, capsize=3, lw=1.2)
    a.text(r.ci_hi + 0.01, i, f"{r.main_endpoint:.3f}", va="center", color=TEXT, fontsize=10)
a.axvline(0.271, color=MUTED, ls="--", lw=1)
a.text(0.278, -0.62, "chance 0.271", color=MUTED, fontsize=9)
a.set_yticks(range(4), [m[0] for m in MODELS])
a.set_xlim(0, 0.8)
a.set_ylim(-0.75, 3.5)
a.set_xlabel("Main score (average macro recall)")
a.set_title("A. Overall score with 95% interval")
a.grid(axis="x", color=GRID)
a.set_axisbelow(True)
w = 0.2
for i, (lab, mrow, _, _, col) in enumerate(MODELS):
    vals = [main.loc[mrow, f"ums_{t}"] for t in TASKS + ["grading"]]
    b.bar(np.arange(5) + (i - 1.5) * w, vals, w - 0.02, color=col, label=lab)
b.set_xticks(range(5), ["Timing", "Shape", "Pitch", "Quality", "Grading\n(reported apart)"])
b.set_ylim(0, 1)
b.set_ylabel("Macro recall")
b.set_title("B. Score on each task")
b.grid(axis="y", color=GRID)
b.set_axisbelow(True)
b.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
fig.tight_layout()
save(fig, "report_scores.png")

# ---------------------------------------------------------------- 2. many metrics, averaged over the 4 main tasks
names = [("macro_recall", "Macro recall"), ("macro_f1", "Macro F1"), ("accuracy", "Accuracy"),
         ("mcc", "Matthews corr."), ("kappa", "Cohen's kappa")]
fig, ax = plt.subplots(figsize=(12, 3.8))
groups = [n[1] for n in names] + ["Macro ROC AUC", "Murmur detection\nROC AUC"]
for i, (lab, _, mrow, rrow, col) in enumerate(MODELS):
    s = met[(met.method == mrow) & met.task.isin(TASKS)]
    vals = [s[c].mean() for c, _ in names]
    rr = roc[(roc.model == rrow)]
    vals += [rr[rr.task.isin(TASKS)].macro_auc.mean(), rr[rr.task == "grading"].murmur_auc.iloc[0]]
    x = np.arange(len(groups)) + (i - 1.5) * w
    ax.bar(x, vals, w - 0.02, color=col, label=lab)
    if i == 3:
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=TEXT)
ax.set_xticks(range(len(groups)), groups)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Value (higher is better)")
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout()
save(fig, "report_metrics.png")

# ---------------------------------------------------------------- 3. per fold + per partition
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
for lab, mrow, _, _, col in MODELS:
    s = folds[(folds.model == mrow) & folds.task.isin(TASKS)].groupby("fold").ums.mean()
    a.plot(s.index + 1, s.values, "-o", color=col, lw=2, ms=7, label=lab)
a.set_xticks(range(1, 6), [f"Fold {k}" for k in range(1, 6)])
a.set_ylim(0.3, 0.8)
a.set_ylabel("Main score on that test fold")
a.set_title("A. Score on each of the 5 test folds")
a.grid(axis="y", color=GRID)
a.legend(frameon=False, fontsize=8.5, loc="lower left")
parts = ["primary", "rep1", "rep2", "rep3"]
x = np.arange(4)
b.plot(x, d46.set_index("partition").loc[parts, "reference_main"], "-o", color="#257de0", lw=2, ms=7,
       label="Final model, automatic heartbeat finder")
b.plot(x, d46.set_index("partition").loc[parts, "nested_main"], "-o", color="#6a4ce2", lw=2, ms=7,
       label="Pre-registered search (110 configurations)")
b.set_xticks(x, ["Split 1", "Split 2", "Split 3", "Split 4"])
b.set_ylim(0.6, 0.72)
b.set_ylabel("Main score (whole split)")
b.set_title("B. Same children, four different fold splits")
b.grid(axis="y", color=GRID)
b.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout()
save(fig, "report_folds.png")

# ---------------------------------------------------------------- 4. recall for every class: baseline vs final model
classes = [("timing", "Early"), ("timing", "Mid"), ("timing", "Holo"), ("shape", "Decrescendo"),
           ("shape", "Diamond"), ("shape", "Plateau"), ("pitch", "Low"), ("pitch", "Medium"), ("pitch", "High"),
           ("quality", "Blowing"), ("quality", "Harsh")]
sel = [MODELS[0], MODELS[2]]
fig, ax = plt.subplots(figsize=(12, 3.8))
for i, (lab, _, mrow, _, col) in enumerate(sel):
    vals = [met[(met.method == mrow) & (met.task == t)][f"recall_{c}"].iloc[0] for t, c in classes]
    xs = np.arange(len(classes)) + (i - 0.5) * 0.36
    ax.bar(xs, vals, 0.34, color=col, label=lab)
    for xi, v in zip(xs, vals):
        if v < 0.005:
            ax.text(xi, 0.015, "0", ha="center", fontsize=8.5, color=MUTED)
    if i == 1:
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, color=TEXT)
ax.set_xticks(range(len(classes)), [f"{c}\n({t})" for t, c in classes], fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Recall (share found)")
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
save(fig, "report_class_recall.png")
