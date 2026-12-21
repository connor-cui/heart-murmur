"""Figure 1 for the DPH 2027 abstract: per-class recall of the published recipe, C-simple and B4.

Reads results/tables/round4/d65_per_class.csv; writes results/figures/dph2027/fig1_per_class_recall.{png,pdf}.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
MODELS = [("B0-cw", "Published recipe, rebuilt (3 partitions)", "#B8B8B8"),
          ("C-simple", "Linear model (6 partitions)", "#7FB8E0"),
          ("B4", "Combined model (6 partitions)", "#1F5A99")]
TASKS = [("timing", "Timing"), ("shape", "Shape"), ("pitch", "Pitch"), ("quality", "Quality")]

d = pd.read_csv("results/tables/round4/d65_per_class.csv")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True,
                         gridspec_kw={"width_ratios": [4, 4.6, 4, 3.4], "wspace": 0.1})
width = 0.26
for ax, (task, title) in zip(axes, TASKS):
    sub = d[d.task == task]
    classes = list(dict.fromkeys(sub["class"]))
    x = np.arange(len(classes))
    for i, (model, _, colour) in enumerate(MODELS):
        r = sub[sub.model == model].set_index("class").loc[classes, "recall"]
        ax.bar(x + (i - 1) * width, r, width, color=colour, edgecolor="white", linewidth=0.4)
    n = sub[sub.model == "B4"].set_index("class").loc[classes, "n"]
    short = {"Decrescendo": "Decr."}
    ax.set_xticks(x, [f"{short.get(c, c)}\n(n={k})" for c, k in zip(classes, n)], fontsize=7)
    ax.set_title(title, fontsize=9.5, pad=4)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, linewidth=0.4, color="#DDDDDD")
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)
axes[0].set_ylabel("Recall (share of class identified)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in MODELS]
fig.legend(handles, [label for _, label, _ in MODELS], loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.07), fontsize=8)
os.makedirs("results/figures/dph2027", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"results/figures/dph2027/fig1_per_class_recall.{ext}", dpi=300, bbox_inches="tight")
print(d[d["class"] != "Normal"].pivot_table(index=["task", "class"], columns="model", values="recall").round(2))
