"""Baseline B0: spot-specific MFCC classifiers + patient-level max-severity late fusion.

Re-implements Nogueira et al. (arXiv 2611.03654) as far as the paper specifies it; every unstated
choice is a declared default here and listed in docs/evaluation_protocol.md.

Leakage guard: `fit_spot_models` only ever receives training-patient recordings; the inner-fold
selection (`select_config`) only uses outer-TRAINING patients. Nothing here is fitted on test data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from hm.data.labels import GRADING_SEVERITY, NORMAL
from hm.utils import SPOTS


@dataclass(frozen=True)
class SpotModelConfig:
    model: str = "rf"      # "rf" | "xgb" | "logreg" (B1: linear probe on frozen embeddings)
    n_mfcc: int = 4        # one of {2,3,4,6}
    seed: int = 0


def make_estimator(cfg: SpotModelConfig, n_features: int, n_classes: int, n_jobs: int = -1):
    if cfg.model == "rf":
        # Paper: 400 trees, mtry = 65, max 50 terminal nodes. No class balancing in main results.
        return RandomForestClassifier(n_estimators=400, max_features=min(65, n_features), max_leaf_nodes=50,
                                      n_jobs=n_jobs, random_state=cfg.seed)
    if cfg.model == "xgb":
        from xgboost import XGBClassifier

        # Paper: gbtree, multi:softprob, <=100 rounds. eta/max_depth unstated -> xgboost defaults.
        return XGBClassifier(n_estimators=100, objective="multi:softprob" if n_classes > 2 else "binary:logistic",
                             tree_method="hist", n_jobs=n_jobs, random_state=cfg.seed, verbosity=0)
    if cfg.model == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # The scaler is part of the estimator, so it is fitted on the training recordings only.
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    raise ValueError(cfg.model)


def features(mats: np.ndarray, n_mfcc: int) -> np.ndarray:
    """Flattened (n_mfcc x 300) MFCC matrix, as the paper's mtry=65 implies.
    2-D input (n_recordings x D frozen embeddings, baseline B1) is used as is."""
    if mats.ndim == 2:
        return mats
    return mats[:, :n_mfcc, :].reshape(len(mats), -1)


def balanced_sample_weight(y) -> np.ndarray:
    """Inverse-frequency weights from the TRAINING targets passed in (same formula as the unified model)."""
    vals, counts = np.unique(y, return_counts=True)
    w = {v: len(y) / (len(vals) * c) for v, c in zip(vals, counts)}
    return np.array([w[v] for v in y])


def fit_predict_proba(cfg, Xtr, ytr, Xte, classes, class_weight=None, n_jobs=-1) -> np.ndarray:
    """Train on (Xtr, ytr); return probabilities over the FULL declared class list.

    A class missing from this training set gets probability 0 (it can't be learned)."""
    present = [c for c in classes if c in set(ytr)]
    out = np.zeros((len(Xte), len(classes)))
    if len(present) == 1:
        out[:, classes.index(present[0])] = 1.0
        return out
    enc = {c: i for i, c in enumerate(present)}
    est = make_estimator(cfg, Xtr.shape[1], len(present), n_jobs)
    sw = balanced_sample_weight(np.asarray(ytr)) if class_weight == "balanced" else None
    if cfg.model == "logreg" and sw is not None:
        est.fit(Xtr, np.array([enc[y] for y in ytr]), logisticregression__sample_weight=sw)
    else:
        est.fit(Xtr, np.array([enc[y] for y in ytr]), sample_weight=sw)
    p = est.predict_proba(Xte)
    for i, c in enumerate(present):
        out[:, classes.index(c)] = p[:, i]
    return out


def fuse(spot_probs: pd.DataFrame, classes: list[str], task: str, rule: str = "primary") -> pd.Series:
    """Patient-level max-severity fusion.

    spot_probs: one row per (patient, recording) with columns patient_id + one prob column per class.
    Grading: max over spot argmax predictions in Normal < Soft < Loud order (paper rule).
    Nominal tasks, primary rule: Normal only if every recording predicts Normal; otherwise the murmur
    class with the highest mean probability among recordings that predicted a murmur.
    Nominal tasks, 'meanprob' rule (sensitivity analysis): argmax of the mean probability.
    """
    P = spot_probs[classes].to_numpy()
    spot_pred = np.array(classes)[P.argmax(1)]
    df = spot_probs[["patient_id"]].copy()
    df["pred"] = spot_pred
    out = {}
    for pid, idx in df.groupby("patient_id").indices.items():
        preds = spot_pred[idx]
        if task == "grading":
            out[pid] = max(preds, key=lambda c: GRADING_SEVERITY[c])
        elif rule == "meanprob":
            out[pid] = classes[int(P[idx].mean(0).argmax())]
        else:
            murmur_rows = idx[preds != NORMAL]
            if len(murmur_rows) == 0:
                out[pid] = NORMAL
            else:
                mp = P[murmur_rows].mean(0).copy()
                mp[classes.index(NORMAL)] = -np.inf
                out[pid] = classes[int(mp.argmax())]
    return pd.Series(out, name="pred")


def recording_labels(rec_meta: pd.DataFrame, labels: pd.Series, heard_at: pd.Series | None) -> np.ndarray:
    """Training target for each recording.

    Paper rule (heard_at=None): recording label = patient label.
    Variant 'heard_at_spot': a murmur patient's recording at a spot where the annotator did NOT hear
    the murmur (CirCor 'Murmur locations') is labelled Normal. This changes TRAINING targets only;
    evaluation is still on the patient label after fusion.
    """
    y = labels.reindex(rec_meta["patient_id"]).to_numpy(dtype=object)
    if heard_at is None:
        return y
    for i, (pid, loc) in enumerate(zip(rec_meta["patient_id"], rec_meta["location"])):
        if y[i] is not None and y[i] == y[i] and y[i] != NORMAL:
            spots = heard_at.get(pid)
            if isinstance(spots, str) and loc not in spots.split("+"):
                y[i] = NORMAL
    return y


def fit_and_predict(rec_meta: pd.DataFrame, mats: np.ndarray, labels: pd.Series, train_pids, test_pids,
                    classes, cfg: SpotModelConfig, heard_at: pd.Series | None = None,
                    class_weight: str | None = None, n_jobs: int = -1) -> pd.DataFrame:
    """Train one model per spot on training patients; return per-recording probabilities for test patients.

    labels: patient_id -> class (only eligible patients). Recording label = patient label (paper),
    unless `heard_at` is given (see recording_labels).
    """
    train_pids, test_pids = set(train_pids), set(test_pids)
    assert not (train_pids & test_pids), "train/test patient overlap"
    X = features(mats, cfg.n_mfcc)
    y_rec = recording_labels(rec_meta, labels, heard_at)
    rows = []
    for spot in SPOTS:
        at = (rec_meta["location"] == spot).to_numpy()
        tr = at & rec_meta["patient_id"].isin(train_pids).to_numpy() & rec_meta["patient_id"].isin(labels.index).to_numpy()
        te = at & rec_meta["patient_id"].isin(test_pids).to_numpy()
        if te.sum() == 0:
            continue
        ytr = y_rec[tr]
        if tr.sum() == 0:
            # No training data for this spot (only possible in tiny smoke tests).
            proba = np.full((te.sum(), len(classes)), 1.0 / len(classes))
        else:
            proba = fit_predict_proba(cfg, X[tr], ytr, X[te], classes, class_weight, n_jobs)
        part = rec_meta.loc[te, ["patient_id", "recording_id", "location"]].copy()
        part[classes] = proba
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _selection_score(y_true, y_pred, classes):
    """Inner-fold score: mean recall over classes present in this validation set (selection only)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rec = [np.mean(y_pred[y_true == c] == c) for c in classes if (y_true == c).any()]
    return float(np.mean(rec)) if rec else 0.0


def select_config(rec_meta, mats, labels, outer_train_pids, inner_folds: pd.DataFrame, classes, task, grid,
                  heard_at=None, class_weight=None, n_parallel: int = -1):
    """Choose (model, n_mfcc) by pooled inner-fold score, using outer-training patients only."""
    # inner_folds must hold the rows of ONE outer fold (inner_folds.csv lists every patient once per
    # outer fold). Guard against a caller passing the whole table (bug found in review 1).
    assert inner_folds["outer_fold"].nunique() <= 1, "pass inner folds of the current outer fold only"
    inner = inner_folds[inner_folds["patient_id"].isin(outer_train_pids)]
    assert inner["patient_id"].is_unique
    from joblib import Parallel, delayed

    # Every (config, inner fold) pair is independent: run them as parallel single-threaded jobs.
    # Identical results to the sequential loop (same seeds, same data), just faster.
    jobs = []
    for cfg in grid:
        for j in sorted(inner["inner_fold"].unique()):
            va = set(inner.loc[inner["inner_fold"] == j, "patient_id"]) & set(labels.index)
            tr = (set(outer_train_pids) - va) & set(labels.index)
            if va and tr:
                jobs.append((cfg, tr, va))
    outs = Parallel(n_jobs=n_parallel)(
        delayed(fit_and_predict)(rec_meta, mats, labels, tr, va, classes, cfg, heard_at, class_weight, 1)
        for cfg, tr, va in jobs)
    scores = {}
    for cfg in grid:
        preds, trues = [], []
        for (c, tr, va), sp in zip(jobs, outs):
            if c != cfg:
                continue
            fused = fuse(sp, classes, task)
            preds += list(fused.values)
            trues += list(labels.loc[fused.index].values)
        scores[cfg] = _selection_score(trues, preds, classes)
    best = max(scores, key=lambda c: scores[c])
    return best, {f"{c.model}_m{c.n_mfcc}": s for c, s in scores.items()}
