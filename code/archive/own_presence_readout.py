"""D37 readout: murmur presence the P3 way, with the student's own code (primary partition, explanatory).

P3 (`ML_Class_26-27/P3.py`) standardised by hand, trained sigmoid logistic regression by gradient
descent, compared models by ROC AUC and put false negatives first ("missing a malignant tumor could delay
treatment"). Here the positive class is "murmur present" and a false negative is a missed murmur.

1. Model: ZMUV -> OwnLogisticRegression (binary sigmoid, L2) on C's cycle features of the four spots.
   C in {0.0001, 0.0003, 0.001, 0.003, 0.01}, chosen per outer fold by pooled inner-fold ROC AUC on that
   fold's training children only. Unknown-murmur children are left out (no label).
2. Threshold, fixed on the training side: the highest threshold whose pooled inner out-of-fold recall is
   >= 0.90 for the chosen C. Reported next to P3's default of 0.5.
3. Outer test: pooled scores -> ROC curve, AUC (child-level stratified bootstrap, 2,000 resamples),
   recall, specificity, false negatives and false positives at both thresholds.
4. Comparison with M (paired, same children and resamples): M's murmur score is 1 - P(Normal) from its
   grading head. C-cycle's operating point ("grading not Normal") is drawn on the ROC for reference.
5. Final model (P3's model.py): refit on every labelled child with the most-chosen C; ZMUV folded into
   raw-feature weights (w / std, b - mean . w / std), checked to give the same scores. The standardised
   weights are drawn as a spot x band x cardiac-phase map.

Writes results/tables/own_methods/presence_*.{json,csv} and results/figures/own_methods/presence_*.png.
    PYTHONPATH=code/src .venv/Scripts/python.exe -W ignore code/archive/own_presence_readout.py [workers]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01)
TARGET_RECALL = 0.90
N_BOOT = 2000


def auc(y, s):
    """ROC AUC as the probability that a random positive outscores a random negative (ties count half)."""
    from scipy.stats import rankdata

    y = np.asarray(y)
    r = rankdata(s)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def threshold_for_recall(y, s, target):
    """Highest threshold t with recall(score >= t) >= target."""
    pos = np.sort(s[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def confusion_at(y, s, t):
    p = s >= t
    tp, fn = int(np.sum(p & (y == 1))), int(np.sum(~p & (y == 1)))
    tn, fp = int(np.sum(~p & (y == 0))), int(np.sum(p & (y == 0)))
    return {"threshold": float(t), "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
            "false_negatives": fn, "false_positives": fp, "n_pos": tp + fn, "n_neg": tn + fp}


def _fit_score(Xtr, ytr, Xte_list, C):
    from archive.own_methods import ZMUV, OwnLogisticRegression

    z = ZMUV().fit(Xtr)
    m = OwnLogisticRegression(C=C).fit(z.transform(Xtr), ytr)
    return [m.decision_function(z.transform(X)) for X in Xte_list]


def main(workers: int = 3):
    from joblib import Parallel, delayed

    from heart_murmur.support.evaluation.metrics import _GroupSampler
    from heart_murmur.methods.features.mfcc_features import select_recordings
    from heart_murmur.run.train_test_model_c import load_features
    from heart_murmur.run.train_test_model_m import patient_tensors, targets
    from heart_murmur.support.paths_and_helpers import PROCESSED, SPLIT_TAG, SPLITS, SPOTS

    assert not SPLIT_TAG, "D37 readouts are declared for the primary partition only"
    T = ROOT / "results" / "tables" / "own_methods"
    F = ROOT / "results" / "figures" / "own_methods"
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)

    pat_all = pd.read_csv(PROCESSED / "patients.csv")
    pat = pat_all[pat_all["has_all_four_spots"]].sort_values("patient_id").reset_index(drop=True)
    pids = pat["patient_id"].tolist()
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id").loc[pids, "fold"].to_numpy()
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    meta, R, key = load_features({"features": "cycle", "cycle_segmentation": "expert"}, select_recordings(0), print)
    keep = meta["patient_id"].isin(pids).to_numpy()
    X, _ = patient_tensors(meta[keep].reset_index(drop=True), R[keep].astype("float32"), pids)
    Xf = X.reshape(len(pids), -1).astype(np.float64)
    pres = targets(pat, "A")["presence"]  # 0 Absent, 1 Present, 2 Unknown
    lab = pres <= 1
    y = (pres == 1).astype(int)
    pid_arr = np.array(pids)
    print(f"presence: {int(y[lab].sum())} present, {int((y[lab] == 0).sum())} absent, {int((~lab).sum())} unknown (left out)")

    # ------------------------------------------------------------ inner CV: choose C and the threshold
    units = []
    for k in sorted(set(folds)):
        tr_all = np.flatnonzero((folds != k) & lab)
        ik = inner[inner["outer_fold"] == k]
        for j in sorted(ik["inner_fold"].unique()):
            va = np.isin(pid_arr[tr_all], ik.loc[ik["inner_fold"] == j, "patient_id"].to_numpy())
            units += [(k, j, C, tr_all[~va], tr_all[va]) for C in C_GRID]
    t0 = time.time()
    res = Parallel(n_jobs=workers)(delayed(_fit_score)(Xf[tr], y[tr], [Xf[va]], C) for k, j, C, tr, va in units)
    print(f"inner CV: {len(units)} fits in {(time.time() - t0) / 60:.1f} min", flush=True)
    pooled = {}
    for (k, j, C, tr, va), (s,) in zip(units, res):
        d = pooled.setdefault((k, C), {"y": [], "s": []})
        d["y"].append(y[va]); d["s"].append(s)
    inner_rows, choice = [], {}
    for (k, C), d in sorted(pooled.items()):
        yy, ss = np.concatenate(d["y"]), np.concatenate(d["s"])
        inner_rows.append({"outer_fold": int(k), "C": C, "inner_auc": auc(yy, ss)})
    inner_df = pd.DataFrame(inner_rows)
    for k, g in inner_df.groupby("outer_fold"):
        best = g.sort_values(["inner_auc", "C"], ascending=[False, True]).iloc[0]  # ties -> stronger penalty
        d = pooled[(k, best["C"])]
        yy, ss = np.concatenate(d["y"]), np.concatenate(d["s"])
        choice[k] = {"C": float(best["C"]), "inner_auc": float(best["inner_auc"]),
                     "threshold": threshold_for_recall(yy, ss, TARGET_RECALL)}
    inner_df.to_csv(T / "presence_inner_auc.csv", index=False)

    # ------------------------------------------------------------ outer test
    scores = np.full(len(pids), np.nan)
    thr = np.full(len(pids), np.nan)
    for k in sorted(set(folds)):
        tr = np.flatnonzero((folds != k) & lab)
        te = np.flatnonzero(folds == k)
        (s,) = _fit_score(Xf[tr], y[tr], [Xf[te]], choice[k]["C"])
        scores[te] = s
        thr[te] = choice[k]["threshold"]
    ev = lab
    ys, ss = y[ev], scores[ev]
    pred_inner_thr = (scores >= thr)[ev]
    at_half = confusion_at(ys, 1 / (1 + np.exp(-ss)), 0.5)  # P3's default: probability >= 0.5
    tp, fn = int(np.sum(pred_inner_thr & (ys == 1))), int(np.sum(~pred_inner_thr & (ys == 1)))
    tn, fp = int(np.sum(~pred_inner_thr & (ys == 0))), int(np.sum(pred_inner_thr & (ys == 0)))
    at_inner = {"threshold": "per fold, from inner CV (recall >= 0.90)", "recall": tp / (tp + fn),
                "specificity": tn / (tn + fp), "false_negatives": fn, "false_positives": fp}

    # M's murmur score and C-cycle's operating point, same children
    E = ROOT / "results" / "experiments"
    m = pd.read_csv(E / "20261117-215827_m_attention_mtl_full" / "predictions_wide.csv").set_index("patient_id")
    m_score = (1 - m.loc[pid_arr[ev], "grading_p_Normal"]).to_numpy()
    c_run = sorted(p for p in E.glob("*_c_cycle_full") if p.is_dir())[-1]
    c = pd.read_csv(c_run / "predictions_wide.csv").set_index("patient_id")
    c_pos = (c.loc[pid_arr[ev], "grading_pred"] != "Normal").to_numpy()
    c_point = {"recall": float(np.mean(c_pos[ys == 1])), "specificity": float(np.mean(~c_pos[ys == 0])),
               "false_negatives": int(np.sum(~c_pos & (ys == 1))), "false_positives": int(np.sum(c_pos & (ys == 0)))}

    groups = pat.set_index("patient_id").loc[pid_arr[ev], "group_id"].to_numpy()
    sampler = _GroupSampler(ys, groups)
    rng = np.random.default_rng(0)
    a_own, a_m = auc(ys, ss), auc(ys, m_score)
    boots = []
    for _ in range(N_BOOT):
        idx = sampler(rng)
        boots.append((auc(ys[idx], ss[idx]), auc(ys[idx], m_score[idx])))
    boots = np.array(boots)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    diff = boots[:, 0] - boots[:, 1]
    summary = {
        "note": "D37; primary partition; own-code sigmoid LR (ZMUV + gradient descent) on cycle features; "
                "C and threshold chosen on inner folds only",
        "n_present": int(ys.sum()), "n_absent": int((ys == 0).sum()), "n_unknown_left_out": int((~lab).sum()),
        "chosen_per_fold": {int(k): v for k, v in choice.items()},
        "auc_own": a_own, "auc_own_ci": ci(boots[:, 0]),
        "auc_M": a_m, "auc_M_ci": ci(boots[:, 1]),
        "auc_own_minus_M": a_own - a_m, "auc_own_minus_M_ci": ci(diff),
        "reading_vs_M": ("own better" if ci(diff)[0] > 0 else "own worse" if ci(diff)[1] < 0 else "not distinguishable"),
        "at_probability_0.5": at_half, "at_inner_threshold": at_inner, "C_cycle_grading_not_normal": c_point,
    }

    # ------------------------------------------------------------ final model + raw weights (P3 model.py)
    from archive.own_methods import ZMUV, OwnLogisticRegression

    C_final = pd.Series([v["C"] for v in choice.values()]).mode().min()
    z = ZMUV().fit(Xf[lab])
    fm = OwnLogisticRegression(C=C_final).fit(z.transform(Xf[lab]), y[lab])
    w_std = fm.coef_[0]
    raw_w = w_std / z.std_
    raw_b = float(fm.intercept_[0] - z.mean_ @ raw_w)
    check = np.max(np.abs((Xf[lab] @ raw_w + raw_b) - fm.decision_function(z.transform(Xf[lab]))))
    summary["final_model"] = {"C": float(C_final), "n_children_records": int(lab.sum()),
                              "raw_weight_formula_max_abs_diff": float(check),
                              "note": "refit on all labelled records; no new performance estimate (as in P3)"}

    # feature names: per spot [median (view, band, bin) | IQR (view, band, bin) | 3 scalars]
    phases = [("S1", 3), ("systole", 12), ("S2", 3), ("diastole", 8)]
    bins = [f"{p}{i + 1}" for p, n in phases for i in range(n)]
    bands = ["25-80", "80-150", "150-250", "250-400", "400-600", "600-900", "900-1400", "1400-2000"]
    names = []
    for sp in SPOTS:
        for stat in ("median", "iqr"):
            for view in ("abs", "rel"):
                for b in bands:
                    names += [f"{sp}|{stat}|{view}|{b}Hz|{bn}" for bn in bins]
        names += [f"{sp}|n_beats_log", f"{sp}|beat_s", f"{sp}|systole_fraction"]
    assert len(names) == Xf.shape[1], (len(names), Xf.shape[1])
    pd.DataFrame({"feature": names, "raw_weight": raw_w, "standardised_weight": w_std}).to_csv(
        T / "presence_final_weights.csv", index=False)
    pd.DataFrame({"feature": ["intercept"], "raw_weight": [raw_b]}).to_csv(T / "presence_final_intercept.csv", index=False)

    n_bins = len(bins)
    per_spot = len(names) // len(SPOTS)
    W = np.abs(w_std).reshape(len(SPOTS), per_spot)[:, :-3].reshape(len(SPOTS), 2, 2, len(bands), n_bins)
    phase_of_bin = np.array([p for p, n in phases for _ in range(n)])
    share = {p: float(W[..., phase_of_bin == p].sum() / W.sum()) for p, _ in phases}
    summary["weight_share_by_phase"] = share
    summary["systole_share_of_bins"] = 12 / n_bins
    summary["weight_share_by_spot"] = {sp: float(W[i].sum() / W.sum()) for i, sp in enumerate(SPOTS)}
    (T / "presence_summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------ figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def roc_points(yv, sv):
        o = np.argsort(-sv)
        tpr = np.concatenate([[0], np.cumsum(yv[o] == 1) / yv.sum()])
        fpr = np.concatenate([[0], np.cumsum(yv[o] == 0) / (yv == 0).sum()])
        return fpr, tpr

    fig, ax = plt.subplots(figsize=(5.2, 5))
    for sv, lab_, sty in [(ss, f"own LR (AUC {a_own:.3f})", "-"), (m_score, f"M, 1 - P(Normal) (AUC {a_m:.3f})", "--")]:
        fpr, tpr = roc_points(ys, sv)
        ax.plot(fpr, tpr, sty, label=lab_)
    ax.plot(1 - at_inner["specificity"], at_inner["recall"], "o", label="own LR, inner-CV threshold")
    ax.plot(1 - at_half["specificity"], at_half["recall"], "s", label="own LR, p >= 0.5")
    ax.plot(1 - c_point["specificity"], c_point["recall"], "^", label="C-cycle grading (not Normal)")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("false positive rate (1 - specificity)")
    ax.set_ylabel("true positive rate (recall)")
    ax.set_title("Murmur presence, outer test folds")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "presence_roc.png", dpi=130)

    Wm = w_std.reshape(len(SPOTS), per_spot)[:, :-3].reshape(len(SPOTS), 2, 2, len(bands), n_bins)[:, 0, 0]  # median, abs dB
    fig, axes = plt.subplots(1, len(SPOTS), figsize=(15, 3.6), sharey=True)
    lim = np.abs(Wm).max()
    edges = np.cumsum([n for _, n in phases])[:-1] - 0.5
    for i, (ax, sp) in enumerate(zip(axes, SPOTS)):
        im = ax.imshow(Wm[i], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
        for e in edges:
            ax.axvline(e, color="k", lw=0.8)
        ax.set_xticks([1, 8.5, 16, 21.5], ["S1", "systole", "S2", "diastole"], fontsize=8)
        ax.set_title(sp)
        if i == 0:
            ax.set_yticks(range(len(bands)), bands, fontsize=7)
            ax.set_ylabel("band (Hz)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="standardised weight (+ = murmur)")
    fig.suptitle("Own logistic regression for murmur presence: weights on median band energy (absolute dB)")
    fig.savefig(F / "presence_weight_map.png", dpi=130, bbox_inches="tight")
    print(json.dumps({k: summary[k] for k in ("auc_own", "auc_own_ci", "auc_M", "auc_own_minus_M_ci", "reading_vs_M",
                                              "at_probability_0.5", "at_inner_threshold", "C_cycle_grading_not_normal",
                                              "weight_share_by_phase")}, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
