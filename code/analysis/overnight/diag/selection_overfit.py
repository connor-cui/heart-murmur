"""Tables 3 and 4: overfitting (train vs inner-validation vs outer-test) and selection stability.

Sources:
- C (13 families) runs: selected.csv (selection == 'overall': chosen config and its inner-validation
  score per task x outer fold; selection == <family>: the best config of that family) and
  inner_scores.csv (inner_train_score = mean training-fold score over the 4 inner folds for that config).
  Outer-test score = UMS of that fold's test children in predictions.csv (families/<f>/predictions.csv
  for the per-family rows).
- C-simple (simple_c/<partition>/choices.csv): family, config and inner-validation score per task x fold.
  No training score was saved, so train_score is empty.
- C-simple reruns (c_probabilities): method/setting and inner_score per task x fold, from predictions.csv.
Grid edge = the chosen value of a numeric hyper-parameter is the smallest or largest value its family
offers. C-simple grid (declared in model_c_simple.py): L2 C {0.0003..0.1}, L1 C {0.01..0.3},
PLS k {2..16}, PCA+LDA k {16, 32, 64}. C (13 families): grid read from that run's inner_scores.csv.
"""
import os
import re

import numpy as np
import pandas as pd

from registry import CLASSES, EXP, TASKS

CSIMPLE_GRID = {"lr_l2": {"C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]},
                "lr_l1": {"C": [0.01, 0.03, 0.1, 0.3]},
                "pls_lr": {"k": [2, 4, 8, 16]},
                "lda": {"k": [16, 32, 64]}}


def parse_config(cfg):
    """'pls_lr[k=4]' -> ('pls_lr', {'k': 4.0}); non-numeric values are kept as strings."""
    m = re.match(r"^([^\[]+)\[(.*)\]", str(cfg).split(" b=")[0])
    if not m:
        return str(cfg), {}
    out = {}
    for part in m.group(2).split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                out[k.strip()] = v.strip()
    return m.group(1), out


def grid_from_inner(inner):
    grid = {}
    for cfg in inner["config"].unique():
        fam, params = parse_config(cfg)
        for k, v in params.items():
            if isinstance(v, float):
                grid.setdefault(fam, {}).setdefault(k, set()).add(v)
    return {f: {k: sorted(v) for k, v in d.items()} for f, d in grid.items()}


def edge_flag(cfg, grid):
    fam, params = parse_config(cfg)
    flags = []
    for k, v in params.items():
        vals = grid.get(fam, {}).get(k)
        if not vals or len(vals) < 2 or not isinstance(v, float):
            continue
        if v == min(vals):
            flags.append(f"{k}=min")
        elif v == max(vals):
            flags.append(f"{k}=max")
    return ";".join(flags)


def fold_ums(preds):
    out = {}
    for (t, f), g in preds.groupby(["task", "fold"]):
        cls = CLASSES[t]
        rec = [np.mean(g.loc[g.y_true == c, "y_pred"] == c) for c in cls if (g.y_true == c).any()]
        out[(t, int(f))] = float(np.mean(rec))
    return out


def selection_and_gap(name, model, preds):
    """Returns (choices rows, gap rows, family rows) for one model."""
    outer = fold_ums(preds)
    choices, gaps, fams = [], [], []
    if model["kind"] == "run":
        folder = f"{EXP}/{model['source']}"
        sel_f, inn_f = f"{folder}/selected.csv", f"{folder}/inner_scores.csv"
        if not (os.path.exists(sel_f) and os.path.exists(inn_f)):
            return choices, gaps, fams
        sel = pd.read_csv(sel_f)
        sel = sel[sel["task"].isin(TASKS)]
        inner = pd.read_csv(inn_f)
        grid = grid_from_inner(inner)
        tr = inner.set_index(["task", "outer_fold", "config"])["inner_train_score"].to_dict()
        for _, s in sel[sel["selection"] == "overall"].iterrows():
            key = (s["task"], int(s["outer_fold"]))
            fam, _ = parse_config(s["config"])
            choices.append({"model": name, "task": s["task"], "fold": key[1], "family": fam, "config": s["config"],
                            "inner_val_score": s["inner_val_score"], "outer_test_score": outer.get(key, np.nan),
                            "grid_edge": edge_flag(s["config"], grid)})
            gaps.append({"model": name, "task": s["task"], "fold": key[1], "config": s["config"],
                         "train_score": tr.get((s["task"], key[1], s["config"]), np.nan),
                         "inner_val_score": s["inner_val_score"], "outer_test_score": outer.get(key, np.nan)})
        # per family: best config of each family (selection == family), scored on that family's own predictions
        if os.path.isdir(f"{folder}/families"):
            for fam in sorted(os.listdir(f"{folder}/families")):
                fp = f"{folder}/families/{fam}/predictions.csv"
                if not os.path.exists(fp):
                    continue
                fpred = pd.read_csv(fp)
                fpred = fpred[fpred["task"].isin(TASKS)]
                fo = fold_ums(fpred)
                for _, s in sel[sel["selection"] == fam].iterrows():
                    key = (s["task"], int(s["outer_fold"]))
                    fams.append({"model": name, "family": fam, "task": s["task"], "fold": key[1],
                                 "config": s["config"], "train_score": tr.get((s["task"], key[1], s["config"]), np.nan),
                                 "inner_val_score": s["inner_val_score"], "outer_test_score": fo.get(key, np.nan),
                                 "grid_edge": edge_flag(s["config"], grid)})
    elif "config" in preds.columns:
        ch = preds.groupby(["task", "fold"]).agg(family=("family", "first"), config=("config", "first"),
                                                 inner_score=("inner_score", "first")).reset_index()
        for _, s in ch.iterrows():
            key = (s["task"], int(s["fold"]))
            choices.append({"model": name, "task": s["task"], "fold": key[1], "family": s["family"],
                            "config": s["config"], "inner_val_score": s["inner_score"],
                            "outer_test_score": outer.get(key, np.nan),
                            "grid_edge": edge_flag(s["config"], CSIMPLE_GRID)})
            gaps.append({"model": name, "task": s["task"], "fold": key[1], "config": s["config"],
                         "train_score": np.nan, "inner_val_score": s["inner_score"],
                         "outer_test_score": outer.get(key, np.nan)})
    return choices, gaps, fams


def stability_summary(choices):
    """selection_stability.csv: per model x task, how often the most common family / config was chosen
    over the 5 outer folds, how many distinct configs, and how many choices sat on a grid edge."""
    rows = []

    def ranked(g, col):  # most often chosen first; ties broken by higher mean inner score, then name
        s = g.groupby(col).agg(n=(col, "size"), inner=("inner_val_score", "mean")).reset_index()
        s = s.sort_values(["n", "inner", col], ascending=[False, False, True])
        return pd.Series(s["n"].to_numpy(), index=s[col].to_numpy())

    for (m, t), g in choices.groupby(["model", "task"], sort=False):
        fam = ranked(g, "family")
        cfg = ranked(g, "config")
        rows.append({"model": m, "task": t, "n_folds": len(g), "top_family": fam.index[0],
                     "top_family_folds": int(fam.iloc[0]), "n_distinct_families": len(fam),
                     "top_config": cfg.index[0], "top_config_folds": int(cfg.iloc[0]),
                     "n_distinct_configs": len(cfg), "n_grid_edge": int((g["grid_edge"] != "").sum()),
                     "mean_inner_val": g["inner_val_score"].mean(), "mean_outer_test": g["outer_test_score"].mean(),
                     "inner_minus_outer": g["inner_val_score"].mean() - g["outer_test_score"].mean()})
    return pd.DataFrame(rows)
