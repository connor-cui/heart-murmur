"""D36 explanatory readouts for model C (primary partition). Outside the hashed package.

1. Learning curve: for each task and outer fold, the pipeline C selected for that fold ("overall" in the
   run's selected.csv) is refitted on a label-stratified random 25 / 50 / 75 % of that fold's training
   records (3 draws, seeds 0-2) and on 100 %, and predicts the untouched outer test fold. Pooled
   outer-test UMS and mean training UMS per fraction. Selection is not redone at smaller sizes.
2. Grid-edge check: L2 logistic regression scored by the same inner CV (training children only; outer
   test folds never used) at C in {1e-5, 3e-5, 1e-4} next to the declared edge value 3e-4.

Writes results/tables/course_arms/learning_curve.csv, learning_curve_summary.json, grid_edge.csv,
grid_edge_summary.json and results/figures/course_arms/learning_curve.png.

    PYTHONPATH=code/src .venv/Scripts/python.exe -W ignore code/analysis/model_c_learning_curve.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FRACTIONS = (0.25, 0.5, 0.75)
DRAWS = (0, 1, 2)
EDGE_C = (0.00001, 0.00003, 0.0001, 0.0003)  # 0.0003 is the declared D34 edge value
PRIMARY = ["timing", "shape", "pitch", "quality"]
TASKS = ["grading"] + PRIMARY


def stratified_subsample(y: np.ndarray, rows: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """A random `frac` of `rows`, drawn separately within each label so every class keeps >= 1 row."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[rows]):
        rc = rows[y[rows] == c]
        n = max(1, int(round(frac * len(rc))))
        keep.append(rng.choice(rc, size=n, replace=False))
    return np.sort(np.concatenate(keep))


def _lc_unit(Xf, y, tr_rows, te_rows, cfg, frac, draw, n_cls):
    from heart_murmur.methods.models.model_c_course_methods import fit_predict, macro_recall

    sub = tr_rows if frac == 1.0 else stratified_subsample(y, tr_rows, frac, draw)
    p_te, p_tr = fit_predict(cfg, Xf[sub], y[sub], [Xf[te_rows], Xf[sub]], seed=0)
    return p_te, macro_recall(y[sub], p_tr, n_cls), len(sub)


def main(workers: int = 3):
    from joblib import Parallel, delayed

    from heart_murmur.support.data.labels import CLASSES_A
    from heart_murmur.methods.features.mfcc_features import select_recordings
    from heart_murmur.methods.models.model_c_course_methods import CourseConfig, inner_unit, macro_recall, menu
    from heart_murmur.run.train_test_model_c import load_features
    from heart_murmur.run.train_test_model_m import patient_tensors, targets
    from heart_murmur.support.paths_and_helpers import PROCESSED, SPLIT_TAG, SPLITS

    assert not SPLIT_TAG, "D36 readouts are declared for the primary partition only"
    E = ROOT / "results" / "experiments"
    T = ROOT / "results" / "tables" / "course_arms"
    F = ROOT / "results" / "figures" / "course_arms"
    run = sorted(p for p in E.glob("*_c_cycle_full") if p.is_dir())[-1]
    print("C-cycle run:", run.name, flush=True)
    import yaml

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    pat = pd.read_csv(PROCESSED / "patients.csv")
    pat = pat[pat["has_all_four_spots"]].sort_values("patient_id").reset_index(drop=True)
    pids = pat["patient_id"].tolist()
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id").loc[pids, "fold"].to_numpy()
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    meta, R, _ = load_features(cfg, select_recordings(0), print)
    keep = meta["patient_id"].isin(pids).to_numpy()
    X, _ = patient_tensors(meta[keep].reset_index(drop=True), R[keep].astype("float32"), pids)
    Xf = X.reshape(len(pids), -1)
    Y = targets(pat, "A")
    by_label = {c.label: c for c in menu()}
    sel = pd.read_csv(run / "selected.csv")
    sel = sel[sel["selection"] == "overall"].set_index(["task", "outer_fold"])["config"]

    # ------------------------------------------------------------ 1. learning curve
    units = []
    for t in TASKS:
        y = Y[t]
        for k in sorted(set(folds)):
            tr = np.flatnonzero((folds != k) & (y >= 0))
            te = np.flatnonzero((folds == k) & (y >= 0))
            c = by_label[sel.loc[(t, k)]]
            units.append((t, k, tr, te, c, 1.0, 0))
            units += [(t, k, tr, te, c, f, d) for f in FRACTIONS for d in DRAWS]
    t0 = time.time()
    out = Parallel(n_jobs=workers)(delayed(_lc_unit)(Xf, Y[t], tr, te, c, f, d, len(CLASSES_A[t]))
                                   for t, k, tr, te, c, f, d in units)
    print(f"learning curve: {len(units)} fits in {(time.time() - t0) / 60:.1f} min", flush=True)
    acc = {}
    for (t, k, tr, te, c, f, d), (p_te, tr_score, n_tr) in zip(units, out):
        a = acc.setdefault((t, f, d), {"yt": [], "yp": [], "tr": [], "n": []})
        a["yt"].append(Y[t][te]); a["yp"].append(p_te); a["tr"].append(tr_score); a["n"].append(n_tr)
    rows = [{"task": t, "fraction": f, "draw": d, "n_train_mean": float(np.mean(a["n"])),
             "test_ums": macro_recall(np.concatenate(a["yt"]), np.concatenate(a["yp"]), len(CLASSES_A[t])),
             "train_ums": float(np.mean(a["tr"]))} for (t, f, d), a in acc.items()]
    lc = pd.DataFrame(rows).sort_values(["task", "fraction", "draw"])
    T.mkdir(parents=True, exist_ok=True)
    lc.to_csv(T / "learning_curve.csv", index=False)

    prim = lc[lc.task.isin(PRIMARY)].groupby(["fraction", "draw"])[["test_ums", "train_ums"]].mean().reset_index()
    summ = {"run": run.name, "note": "D36; selected pipeline refitted on label-stratified subsets of each outer "
                                     "fold's training records; outer test folds untouched; selection not redone",
            "primary_macro": {}, "grading": {}}
    for f, g in prim.groupby("fraction"):
        summ["primary_macro"][str(f)] = {"test_mean": float(g.test_ums.mean()), "test_min": float(g.test_ums.min()),
                                         "test_max": float(g.test_ums.max()), "train_mean": float(g.train_ums.mean()),
                                         "n_train_mean": float(lc[lc.fraction == f].n_train_mean.mean())}
    for f, g in lc[lc.task == "grading"].groupby("fraction"):
        summ["grading"][str(f)] = {"test_mean": float(g.test_ums.mean()), "test_min": float(g.test_ums.min()),
                                   "test_max": float(g.test_ums.max()), "train_mean": float(g.train_ums.mean())}
    p = summ["primary_macro"]
    rise = p["1.0"]["test_mean"] - p["0.75"]["test_mean"]
    spread = p["0.75"]["test_max"] - p["0.75"]["test_min"]
    summ["rise_75_to_100"] = rise
    summ["spread_of_draws_at_75"] = spread
    summ["reading"] = ("still rising: more data expected to help (variance-limited)" if rise > spread
                       else "flat within draw spread: limit is features/labels more than sample size")
    (T / "learning_curve_summary.json").write_text(json.dumps(summ, indent=2))

    # ------------------------------------------------------------ 2. grid-edge check (inner folds only)
    edge_cfgs = [(i, CourseConfig("lr_l2", (("C", c),))) for i, c in enumerate(EDGE_C)]
    gunits = []
    for t in TASKS:
        y = Y[t]
        for k in sorted(set(folds)):
            tr_all = np.flatnonzero((folds != k) & (y >= 0))
            ik = inner[inner["outer_fold"] == k]
            for j in sorted(ik["inner_fold"].unique()):
                va = np.isin(np.array(pids)[tr_all], ik.loc[ik["inner_fold"] == j, "patient_id"].to_numpy())
                gunits.append((t, k, tr_all[~va], tr_all[va]))
    t0 = time.time()
    gres = Parallel(n_jobs=workers)(delayed(inner_unit)(Xf, Y[t], tr, va, edge_cfgs, 0) for t, k, tr, va in gunits)
    print(f"grid edge: {len(gunits)} inner folds in {(time.time() - t0) / 60:.1f} min", flush=True)
    pool = {}
    for (t, k, tr, va), u in zip(gunits, gres):
        for ci, p_va, tr_score, _ in u:
            d = pool.setdefault((t, k, ci), {"yt": [], "yp": [], "tr": []})
            d["yt"].append(Y[t][va]); d["yp"].append(p_va); d["tr"].append(tr_score)
    g = pd.DataFrame([{"task": t, "outer_fold": k, "C": EDGE_C[ci],
                       "inner_val_score": macro_recall(np.concatenate(d["yt"]), np.concatenate(d["yp"]),
                                                       len(CLASSES_A[t])),
                       "inner_train_score": float(np.mean(d["tr"]))} for (t, k, ci), d in pool.items()])
    g = g.sort_values(["task", "C", "outer_fold"])
    g.to_csv(T / "grid_edge.csv", index=False)
    per_task = g.groupby(["task", "C"])[["inner_val_score", "inner_train_score"]].mean().reset_index()
    gs = {"note": "D36; L2 LR inner-CV score (mean over 5 outer folds of pooled inner macro recall)", "tasks": {}}
    n_beaten = 0
    for t, d in per_task.groupby("task"):
        d = d.set_index("C")
        edge = float(d.loc[0.0003, "inner_val_score"])
        best_ext = float(d.drop(index=0.0003)["inner_val_score"].max())
        beaten = best_ext - edge > 0.01
        n_beaten += beaten
        gs["tasks"][t] = {"by_C": {str(c): {"val": float(r.inner_val_score), "train": float(r.inner_train_score)}
                                   for c, r in d.iterrows()},
                          "edge_value_0.0003": edge, "best_extended": best_ext, "extended_beats_edge_by_0.01": bool(beaten)}
    gs["tasks_where_extended_wins"] = int(n_beaten)
    gs["verdict"] = ("D34 grid too narrow for lr_l2 (limitation)" if n_beaten >= 3
                     else "D34 grid adequate for lr_l2 (the optimum is at or near the edge, not beyond it by > 0.01)")
    (T / "grid_edge_summary.json").write_text(json.dumps(gs, indent=2))

    # ------------------------------------------------------------ figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, sub) in zip(axes, [("Primary endpoint (4 tasks)", prim),
                                      ("Grading", lc[lc.task == "grading"])]):
        m = sub.groupby("fraction")[["test_ums", "train_ums"]].agg(["mean", "min", "max"])
        x = m.index.to_numpy()
        for col, lab, sty in [("test_ums", "outer test", "o-"), ("train_ums", "training", "s--")]:
            ax.plot(x, m[(col, "mean")], sty, label=lab)
            ax.fill_between(x, m[(col, "min")], m[(col, "max")], alpha=0.2)
        ax.set_xlabel("fraction of each fold's training records")
        ax.set_ylabel("macro recall (UMS)")
        ax.set_title(name)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Model C learning curve (selected pipeline per fold; band = 3 random draws)")
    fig.tight_layout()
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / "learning_curve.png", dpi=130)
    print(json.dumps({"learning_curve": summ["primary_macro"], "rise_75_to_100": rise, "spread": spread,
                      "grid_edge": gs["verdict"], "tasks_where_extended_wins": n_beaten}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
