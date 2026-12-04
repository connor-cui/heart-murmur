"""(Claude, overnight run) Writes code/configs/grid/grid.yaml: the D46 Round-1 grid, declared before any grid result.

Each cell gets a block, a priority (H / M / L / C / REF), and a cost estimate from the D46 pilot timings
(results/tables/overnight/pilot_timing.csv; one worker, measured on the shared, loaded laptop). Cells run in the
order listed. Run:  python code/analysis/overnight/grid/grid_spec.py
"""
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT  # noqa: E402,F401

BASE = {"seg": "plain", "clean": "none", "layout": "b8_26", "agg": "mediqr", "family": "none", "spot": "concat",
        "reduce": "none", "clf": "l2lr", "imb": "cw", "aug": "none", "ens": "none"}
# minutes per cell, one worker (pilot); keys clf/reduce
EST = {("l2lr", "none"): 8.0, ("l1lr", "none"): 9.0, ("plslr", "none"): 4.0, ("pcalda", "none"): 1.5,
       ("slda", "none"): 1.4, ("nsc", "none"): 1.1, ("ridge", "none"): 0.8, ("enet", "none"): 68.0,
       ("lgbm", "none"): 36.6,
       ("l2lr", "anova"): 5.4, ("l1lr", "anova"): 4.3, ("plslr", "anova"): 3.0, ("pcalda", "anova"): 1.0,
       ("slda", "anova"): 0.8, ("nsc", "anova"): 0.5, ("ridge", "anova"): 0.5, ("enet", "anova"): 15.0,
       ("l2lr", "spotpca"): 1.5, ("l1lr", "spotpca"): 3.0, ("plslr", "spotpca"): 1.5, ("pcalda", "spotpca"): 1.2,
       ("slda", "spotpca"): 1.8, ("nsc", "spotpca"): 1.3, ("ridge", "spotpca"): 0.8, ("lgbm", "spotpca"): 8.0}
SIZE = {"b8_26": 1.0, "b8_12": 0.47, "b8_4": 0.16, "p9_26": 1.12, "h11_26": 1.37}


def cell(block, priority, **kw):
    c = dict(BASE)
    c.update(kw)
    est = EST.get((c["clf"], c["reduce"]), 5.0)
    scale = SIZE[c["layout"]] * (1.5 if c["agg"] == "pct" else 1.0)
    scale *= {"concat": 1.0, "sym": 0.6, "concatmean": 1.25, "aud": 1.35, "perspot": 1.6}[c["spot"]]
    if c["reduce"] != "none":
        scale = 1.0 if scale > 0.5 else scale
    if c["imb"] == "bag" or c["ens"] == "bag":
        est *= 30 * 0.25          # 30 fits per grid point; bagged cells use a 2-point grid (about 1/4 of points)
    if c["aug"] == "beatboot":
        est *= 4.0
    if c["agg"] == "mil":
        est = 13.0          # 4-point grid
    return {"block": block, "priority": priority, "est_min": round(est * scale, 1), "spec": c}


def build():
    cells, cuts = [], []
    # REF: C-simple itself (its own 17-setup menu and menu-order ties), with the D42 finder and with expert marks
    cells.append({"block": "reference", "priority": "REF", "est_min": 60.0,
                  "spec": dict(BASE, clf="csimple")})
    cells.append({"block": "reference", "priority": "REF", "est_min": 60.0,
                  "spec": dict(BASE, seg="expert", clf="csimple")})
    # B1 (H): added family x classifier x reduction, D42 finder (crossed pairs: family x classifier, reduction x classifier)
    for fam in ["none", "mfcc", "stats"]:
        for red in ["none", "anova", "spotpca"]:
            for clf in ["l2lr", "l1lr", "plslr", "pcalda", "slda", "nsc"]:
                cells.append(cell("B1 family x classifier x reduction", "H", family=fam, reduce=red, clf=clf))
    # B2 (H; C for fixed windows): segmenter x family (crossed pair), four linear families, no reduction
    for seg in ["expert", "wiener"]:
        for fam in ["none", "mfcc", "stats"]:
            for clf in ["l2lr", "plslr", "pcalda", "slda"]:
                cells.append(cell("B2 segmenter x family", "H", seg=seg, family=fam, clf=clf))
    for clf in ["l2lr", "plslr", "pcalda", "slda"]:
        cells.append(cell("B2 segmenter x family (control: fixed windows)", "C", seg="fixed", clf=clf))
    # B3 (H): beat aggregation x spot aggregation (aggregation x task: chosen per task by the procedure)
    for agg, spot in [("pct", "concat"), ("mediqr", "sym"), ("pct", "sym")]:
        for clf in ["l2lr", "plslr", "pcalda", "slda"]:
            cells.append(cell("B3 aggregation x task", "H", agg=agg, spot=spot, clf=clf))
    # B4 (M): resampler x classifier (balanced bagging); SMOTE only with LR after selection (L)
    cells.append(cell("B4 resampler x classifier", "M", clf="l2lr", reduce="spotpca", imb="bag"))
    cells.append(cell("B4 resampler x classifier", "M", clf="pcalda", reduce="anova", imb="bag"))
    cells.append(cell("B4 resampler x classifier", "L", clf="l2lr", reduce="anova", imb="smote"))
    # Beat-dependent phase bins crossed with the D42 finder, the oracle and an untrained segmenter (M, screened)
    for bins in ["b8_12", "b8_4"]:
        for seg in ["plain", "expert", "fixed"]:
            for clf in ["l2lr", "slda"]:
                cells.append(cell("M phase bins x segmenter", "M", layout=bins, seg=seg, clf=clf))
    # MIL beat pooling crossed with the same three segmenters (M)
    for seg in ["plain", "expert", "fixed"]:
        cells.append(cell("M MIL x segmenter", "M", agg="mil", seg=seg, clf="mil"))
    # Band layout (H in the research table, screened one at a time with the four vote families)
    for lay in ["p9_26", "h11_26"]:
        for clf in ["l2lr", "plslr", "pcalda", "slda"]:
            cells.append(cell("M band layout", "H", layout=lay, clf=clf))
    # M levels one at a time from the base, with one LR and one LDA classifier
    for clf in ["l2lr", "pcalda"]:
        cells.append(cell("M signal clean-up", "M", clean="trim", clf=clf))
        cells.append(cell("M signal clean-up (control: feature-input denoising)", "C", clean="fdenoise", clf=clf))
        cells.append(cell("M added family", "M", family="catch22", clf=clf))
        cells.append(cell("M beat aggregation", "M", agg="trim", clf=clf))
    cells.append(cell("M spot aggregation", "M", spot="aud", clf="pcalda"))
    cells.append(cell("M spot aggregation", "M", spot="concatmean", clf="pcalda"))
    for clf in ["l2lr", "pcalda"]:
        cells.append(cell("H decision-level spot fusion (per-spot models)", "H", spot="perspot", clf=clf))
    cells.append(cell("M classifier", "M", clf="ridge", reduce="none"))
    cells.append(cell("M classifier", "M", clf="ridge", reduce="anova"))
    # L levels: one cell each
    cells.append(cell("L classifier", "L", clf="lgbm", reduce="spotpca"))
    cells.append(cell("L added family", "L", family="scatter", clf="l2lr"))
    cells.append(cell("L added family (envelope FPCA)", "L", family="envpca", reduce="spotpca", clf="l2lr"))
    cuts += [
        {"level": "elastic-net LR (M)", "why": "budget: 68 min per cell without reduction, ~15 with ANOVA (pilot)"},
        {"level": "balanced bagging of shrinkage LDA; bagged-winner L2-LR; audibility/concat+mean spots with L2-LR",
         "why": "budget; each kept with one classifier (LR for bagging, PCA->LDA for the rest)"},
        {"level": "beat bootstrap augmentation (M)", "why": "budget: the grid was 4.7% over the cap; cut (code kept and tested)"},
        {"level": "bagged winner (M ensembling)", "why": "budget: as above; balanced bagging (B4) keeps the bagging idea"},
        {"level": "stability-selected L1 (reduction)", "why": "budget: about 50 L1 fits per training fold (> 2 h per cell)"},
        {"level": "elastic net without reduction", "why": "budget: 68 min per cell (pilot); kept after ANOVA top-k"},
        {"level": "joint stacking on all-task OOF probabilities", "why": "needs nested OOF inside each inner loop; budget"},
        {"level": "ordinal grading (Frank-Hall)", "why": "grading is outside the main score; budget (L)"},
        {"level": "B2 with L1-LR, B3 with L1-LR", "why": "budget: L1-LR is the slowest kept family; so the 4-family soft "
                                                         "vote exists only for B1 front ends"},
        {"level": "PLS-DA k = 16", "why": "budget (PLS cost grows with k); k = 1 added at the chosen edge instead"},
    ]
    excluded = [
        {"level": "SMOTE x {LDA, shrinkage LDA, shrunken centroids, QDA}", "why": "X: does nothing or harms these rules "
                                                                                    "in high dimensions (Blagus & Lusa 2013)"},
        {"level": "label-corrupting augmentation (pitch shift, time stretch, time reversal, gain)", "why": "X: changes the "
                                                                                                         "label it is meant to keep"},
        {"level": "frozen AST, CNN14, BEATs encoders", "why": "X: already run (C-ast 0.555, CNN14+AdaBN 0.500); linear probing insufficient"},
        {"level": "MiniRocket / MultiRocket (aeon)", "why": "installing aeon would downgrade numpy 2.5.5->2.3.5, pandas, scipy in the "
                                                            "project venv and could change C-simple's reproduction; a hand-written version "
                                                            "would not be the published method"},
        {"level": "pyPCG Springer segmenter", "why": "its install needs Microsoft C++ Build Tools (a dependency compiles from source)"},
        {"level": "TabPFN v2", "why": "TABPFN_TOKEN not set (licence login is the student's); listed in next_actions"},
        {"level": "CardioPHON encoder", "why": "L; weights download and torch inference not budgeted"},
        {"level": "partial-spot children (extra data)", "why": "Phase 6 only (D49), scored on rep3 after the D46 contrasts"},
    ]
    return cells, cuts, excluded


if __name__ == "__main__":
    cells, cuts, excluded = build()
    total = sum(c["est_min"] for c in cells)
    doc = {"version": "D46 round 1", "partition_round1": "primary",
           "selection": {"metric": "pooled inner out-of-fold UMS over the fixed class list",
                         "shortlist": 20, "extra_inner_repeats": 2,
                         "tie_break_new_cells": "most regularised grid point (within cell), then fewest features, then "
                                                "simplest family, then simplest Tier-2 level; tie counts logged",
                         "tie_break_reference": "C-simple's own menu order"},
           "tier2": {"calibration": "temperature per (cell, task, outer fold), fitted on inner OOF",
                     "total_tau": [1.0, 0.5, 0.0, 1.5], "gates": ["none", "soft", "hard"],
                     "vote": "soft vote of l2lr, l1lr, plslr, pcalda on the same front end and reduction",
                     "spot_fusion": ["mean", "geo"]},
           "budget": {"est_total_worker_min": round(total, 0), "n_cells": len(cells),
                      "planning_workers": 4, "rule": "sum t <= 0.5 x 30 h x W / 6 = 10 h at W = 4"},
           "cells": cells, "cut_for_budget": cuts, "excluded": excluded}
    os.makedirs("code/configs/grid", exist_ok=True)
    with open("code/configs/grid/grid.yaml", "w") as f:
        yaml.safe_dump(doc, f, sort_keys=False, width=120)
    print(len(cells), "cells, est", round(total), "worker-minutes",
          {p: sum(1 for c in cells if c["priority"] == p) for p in ["REF", "H", "M", "L", "C"]})
