"""(Claude, overnight run) Phase 8: explanation figures and tables for the D46 grid. Descriptive only: nothing here
feeds back into any selection.

  python code/analysis/overnight/grid/explain.py --partition primary

1. Specification curve: every Tier-1 cell (tau = 1, no gate, its own grid choice) sorted by outer main score, with an
   indicator panel of factor levels. Oracle (expert-mark) cells are marked.
2. Effects per attribute: on each fully crossed block (B1: family x classifier x reduction; B2+B1 slice: segmenter x
   family x classifier; B3: beat aggregation x spot aggregation x classifier), a classical ANOVA decomposition of
   outer UMS per task into main effects and pairwise interactions (share of the total sum of squares). Because the
   blocks are full factorials, the decomposition is exact (the same quantity fANOVA estimates).
3. Winner's curse: nested estimate vs best fixed configuration, real labels and null labels.
Outputs: results/tables/overnight/<partition>_real/effects_per_attribute.csv, figures in results/figures/overnight/.
"""
import argparse
import itertools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MAIN, TABLES, TASKS  # noqa: E402

FIG = "results/figures/overnight"
FACTORS = ["seg", "clean", "layout", "agg", "family", "spot", "reduce", "clf", "imb"]


def cell_table(partition, labels):
    c = pd.read_csv(f"{TABLES}/{partition}_{labels}/candidates_outer.csv")
    c = c[c.candidate.str.endswith("|tau1.0|none") & ~c.candidate.str.startswith("vote[")]
    c = c[c.candidate.str.contains(r"\|None\|") | c.candidate.str.contains(r"\|mean\|")]
    specs = c.members.apply(lambda s: json.loads(s)[0])
    for f in FACTORS:
        c[f] = specs.apply(lambda d: d.get(f))
    return c.reset_index(drop=True)


def anova_shares(df, factors, y):
    """Sums of squares of main effects and pairwise interactions on a full factorial (one value per cell)."""
    d = df.dropna(subset=[y])
    grand = d[y].mean()
    total = ((d[y] - grand) ** 2).sum()
    out = {}
    for f in factors:
        m = d.groupby(f)[y].transform("mean")
        out[f] = ((m - grand) ** 2).sum()
    for a, b in itertools.combinations(factors, 2):
        mab = d.groupby([a, b])[y].transform("mean")
        ma = d.groupby(a)[y].transform("mean")
        mb = d.groupby(b)[y].transform("mean")
        out[f"{a} x {b}"] = ((mab - ma - mb + grand) ** 2).sum()
    return {k: (v / total if total > 0 else np.nan) for k, v in out.items()}, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="primary")
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    c = cell_table(a.partition, "real")
    # 1. specification curve
    s = c.dropna(subset=["main"]).sort_values("main").reset_index(drop=True)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 2]}, sharex=True)
    col = np.where(s.seg == "expert", "tab:orange", "tab:blue")
    ax.scatter(range(len(s)), s["main"], c=col, s=12)
    ref = s[s.clf == "csimple"]
    for i, r in ref.iterrows():
        ax.axhline(r["main"], ls=":", c="gray", lw=0.8)
    ax.set_ylabel("outer main score (mean UMS)")
    ax.set_title("Every Tier-1 cell (tau = 1, no gate). Descriptive: orange = expert marks (oracle). "
                 "Dotted = C-simple reference cells.", fontsize=9)
    rows = []
    for f in ["seg", "clean", "layout", "agg", "family", "spot", "reduce", "clf", "imb"]:
        for lev in sorted(s[f].dropna().unique()):
            rows.append((f, lev))
    for j, (f, lev) in enumerate(rows):
        idx = np.flatnonzero(s[f] == lev)
        ax2.scatter(idx, np.full(len(idx), j), s=4, c="k")
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([f"{f}={lev}" for f, lev in rows], fontsize=6)
    ax2.set_xlabel("cells, sorted by outer main score")
    fig.tight_layout()
    fig.savefig(f"{FIG}/specification_curve_{a.partition}.png", dpi=130)
    plt.close(fig)
    # 2. effects per attribute on the crossed blocks
    blocks = {
        "B1 family x classifier x reduction": (c[(c.seg == "plain") & (c.agg == "mediqr") & (c.spot == "concat") &
                                                (c.layout == "b8_26") & (c.clean == "none") & (c.imb == "cw") &
                                                c.clf.isin(["l2lr", "l1lr", "plslr", "pcalda", "slda", "nsc"])],
                                              ["family", "clf", "reduce"]),
        "B2 segmenter x family x classifier": (c[c.seg.isin(["plain", "expert", "wiener"]) & (c.reduce == "none") &
                                                 (c.agg == "mediqr") & (c.spot == "concat") & (c.layout == "b8_26") &
                                                 (c.clean == "none") & (c.imb == "cw") &
                                                 c.clf.isin(["l2lr", "plslr", "pcalda", "slda"])],
                                               ["seg", "family", "clf"]),
        "B3 aggregation x classifier": (c[(c.seg == "plain") & (c.reduce == "none") & (c.family == "none") &
                                          (c.layout == "b8_26") & (c.clean == "none") & (c.imb == "cw") &
                                          c.agg.isin(["mediqr", "pct"]) & c.spot.isin(["concat", "sym"]) &
                                          c.clf.isin(["l2lr", "plslr", "pcalda", "slda"])],
                                        ["agg", "spot", "clf"]),
    }
    rows = []
    for name, (d, factors) in blocks.items():
        for t in TASKS + ["main"]:
            shares, n = anova_shares(d, factors, t)
            for k, v in shares.items():
                rows.append({"block": name, "task": t, "term": k, "share_of_ss": v, "n_cells": n,
                             "range_of_level_means": (d.groupby(k)[t].mean().max() - d.groupby(k)[t].mean().min())
                             if " x " not in k else np.nan})
    eff = pd.DataFrame(rows)
    eff.to_csv(f"{TABLES}/{a.partition}_real/effects_per_attribute.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (name, _) in zip(axes, blocks.items()):
        e = eff[eff.block == name].pivot(index="term", columns="task", values="share_of_ss")[MAIN + ["grading"]]
        im = ax.imshow(e.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(e)))
        ax.set_yticklabels(e.index, fontsize=7)
        ax.set_xticks(range(e.shape[1]))
        ax.set_xticklabels(e.columns, fontsize=7, rotation=30)
        ax.set_title(name, fontsize=8)
        for i in range(e.shape[0]):
            for j in range(e.shape[1]):
                ax.text(j, i, f"{e.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of sum of squares (descriptive)")
    fig.savefig(f"{FIG}/effects_per_attribute_{a.partition}.png", dpi=130)
    plt.close(fig)
    # 3. winner's curse, real vs null
    pts = []
    for lab in ["real", "null1"]:
        p = f"{TABLES}/{a.partition}_{lab}/winners_curse.json"
        if os.path.exists(p):
            w = json.load(open(p))
            pts.append((lab, w["nested_oracle"], w["nested_deployable"], w["best_fixed_main"]))
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (lab, no, nd, best) in enumerate(pts):
            ax.bar(i * 3, nd, color="tab:blue", label="nested (deployable)" if i == 0 else None)
            ax.bar(i * 3 + 1, best, color="tab:red", label="best fixed configuration (non-nested)" if i == 0 else None)
            ax.text(i * 3 + 0.5, best + 0.01, f"gap {best - no:+.3f}", ha="center", fontsize=8)
        ax.axhline(0.2708, ls="--", c="gray", lw=0.8, label="chance (0.271)")
        ax.set_xticks([i * 3 + 0.5 for i in range(len(pts))])
        ax.set_xticklabels([p[0] for p in pts])
        ax.set_ylabel("outer main score")
        ax.legend(fontsize=7)
        ax.set_title("Winner's curse: real labels vs label-permutation null", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{FIG}/winners_curse_{a.partition}.png", dpi=130)
        plt.close(fig)
    print("written", FIG, f"{TABLES}/{a.partition}_real/effects_per_attribute.csv")


if __name__ == "__main__":
    main()
