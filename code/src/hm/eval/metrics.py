"""Patient-level metrics: UMS, macro-F1, accuracy, confusion matrix, and bootstrap intervals.

UMS (unweighted mean sensitivity) = the plain average of per-class recall over a FIXED,
declared class list. We pass the class list explicitly so that a class that happens to be
absent from y_true makes the metric fail loudly instead of silently averaging over fewer classes
(which is how UMS quietly turns into a different number).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class MissingClassError(ValueError):
    """Raised when a declared class has no true examples, so its recall is undefined."""


def confusion(y_true, y_pred, classes) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t not in idx:
            raise ValueError(f"true label {t!r} not in declared classes {classes}")
        if p not in idx:
            raise ValueError(f"predicted label {p!r} not in declared classes {classes}")
        cm[idx[t], idx[p]] += 1
    return cm


def per_class_recall(y_true, y_pred, classes) -> dict:
    cm = confusion(y_true, y_pred, classes)
    support = cm.sum(axis=1)
    if (support == 0).any():
        missing = [c for c, s in zip(classes, support) if s == 0]
        raise MissingClassError(f"no true examples for classes {missing}; recall undefined")
    return {c: cm[i, i] / support[i] for i, c in enumerate(classes)}


def ums(y_true, y_pred, classes) -> float:
    return float(np.mean(list(per_class_recall(y_true, y_pred, classes).values())))


def macro_f1(y_true, y_pred, classes) -> float:
    cm = confusion(y_true, y_pred, classes)
    f1s = []
    for i in range(len(classes)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def all_metrics(y_true, y_pred, classes) -> dict:
    rec = per_class_recall(y_true, y_pred, classes)
    return {
        "n": int(len(y_true)),
        "class_counts": {c: int(np.sum(np.asarray(y_true) == c)) for c in classes},
        "per_class_recall": {c: float(v) for c, v in rec.items()},
        "ums": float(np.mean(list(rec.values()))),
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "accuracy": accuracy(y_true, y_pred),
        "confusion_matrix": confusion(y_true, y_pred, classes).tolist(),
        "classes": list(classes),
    }


@dataclass
class BootstrapResult:
    point: float
    lo: float
    hi: float
    n_boot: int
    n_failed: int  # resamples where a class vanished (only possible without stratification)

    def as_dict(self):
        return self.__dict__.copy()


class _GroupSampler:
    """Resample CHILDREN (groups) within strata defined by the label of each child's first record.

    The statistical unit is the child: two records of the same child (two campaigns) are drawn
    together, so they never count as independent evidence. The child -> rows lookup is built once
    and reused for every resample; the random draws are the same as building it each time.
    """

    def __init__(self, y, groups):
        groups = np.asarray(groups)
        uniq, first, inv = np.unique(groups, return_index=True, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        self.members = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]  # rows of each child, ascending
        y_first = np.asarray(y)[first]
        self.strata = [np.flatnonzero(y_first == c) for c in np.unique(y_first)]  # child positions per stratum

    def __call__(self, rng):
        out = []
        for pos in self.strata:
            pick = rng.choice(pos, size=len(pos), replace=True)
            out.extend(np.concatenate([self.members[g] for g in pick]))
        return np.asarray(out)


def _group_stratified_indices(y, groups, rng):
    """One child-level stratified resample (see _GroupSampler)."""
    return _GroupSampler(y, groups)(rng)


def _stratified_indices(y, rng):
    """Resample patients WITHIN each true class, so every class keeps its size.

    With 13-40 patients in a rare class, a plain bootstrap sometimes drops the class entirely and
    UMS becomes undefined; stratifying keeps the class composition fixed, which matches how the
    metric itself weights classes. This is uncertainty from a fixed set of out-of-fold predictions,
    NOT uncertainty from retraining on a new sample.
    """
    out = []
    for c in np.unique(y):
        members = np.flatnonzero(y == c)
        out.append(rng.choice(members, size=len(members), replace=True))
    return np.concatenate(out)


def bootstrap_metric(y_true, y_pred, classes, metric="ums", n_boot=2000, seed=0, stratified=True, alpha=0.05,
                     groups=None):
    y_true, y_pred = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    fn = {"ums": lambda t, p: ums(t, p, classes), "macro_f1": lambda t, p: macro_f1(t, p, classes),
          "accuracy": accuracy}[metric]
    rng = np.random.default_rng(seed)
    point = fn(y_true, y_pred)
    sampler = _GroupSampler(y_true, groups) if groups is not None else None
    vals, failed = [], 0
    for _ in range(n_boot):
        if sampler is not None:
            idx = sampler(rng)
        else:
            idx = _stratified_indices(y_true, rng) if stratified else rng.integers(0, len(y_true), len(y_true))
        try:
            vals.append(fn(y_true[idx], y_pred[idx]))
        except MissingClassError:
            failed += 1
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(point, float(lo), float(hi), n_boot, failed)


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, pv) in enumerate(items):
        running = max(running, min(1.0, (m - i) * pv))
        out[k] = running
    return out


def paired_bootstrap_macro(frames_a: dict, frames_b: dict, classes_by_task: dict, groups_of, n_boot=2000, seed=0):
    """Paired child-level bootstrap of [mean over tasks of UMS(A)] - [same for B].

    frames_*: task -> DataFrame(patient_id, y_true, y_pred) on identical patients for A and B.
    groups_of: patient_id -> child id. Children are resampled once per replicate and reused for every
    task, so the correlation between tasks is respected. Replicates where a class vanishes are skipped
    and counted.
    """
    tasks = sorted(frames_a)
    pids = sorted(set().union(*[set(frames_a[t]["patient_id"]) for t in tasks]))
    g = pd.Series({p: groups_of[p] for p in pids})
    children = g.unique()
    by_child = {c: g.index[g == c].to_numpy() for c in children}
    idx = {t: (frames_a[t].set_index("patient_id"), frames_b[t].set_index("patient_id")) for t in tasks}

    def macro(sel_pids, which):
        vals = []
        for t in tasks:
            fa, fb = idx[t]
            f = fa if which == 0 else fb
            rows = f.reindex(sel_pids).dropna(subset=["y_true"])  # duplicates = children drawn twice
            vals.append(ums(rows["y_true"].tolist(), rows["y_pred"].tolist(), classes_by_task[t]))
        return float(np.mean(vals))

    point = macro(pids, 0) - macro(pids, 1)
    rng = np.random.default_rng(seed)
    diffs, failed = [], 0
    for _ in range(n_boot):
        pick = rng.choice(children, size=len(children), replace=True)
        sel = np.concatenate([by_child[c] for c in pick])
        try:
            diffs.append(macro(sel, 0) - macro(sel, 1))
        except MissingClassError:
            failed += 1
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "n_boot": n_boot, "n_failed": failed,
            "p_two_sided_approx_bootstrap_sign": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))}


def paired_bootstrap_diff(y_true, pred_a, pred_b, classes, metric="ums", n_boot=2000, seed=0, alpha=0.05,
                          groups=None):
    """CI for metric(A) - metric(B) when both models predicted the SAME patients.

    The same resampled patient indices are applied to both models, so the patient-to-patient
    variation that affects both models equally cancels out.
    """
    y_true = np.asarray(y_true, dtype=object)
    pred_a, pred_b = np.asarray(pred_a, dtype=object), np.asarray(pred_b, dtype=object)
    fn = {"ums": lambda t, p: ums(t, p, classes), "macro_f1": lambda t, p: macro_f1(t, p, classes),
          "accuracy": accuracy}[metric]
    rng = np.random.default_rng(seed)
    point = fn(y_true, pred_a) - fn(y_true, pred_b)
    sampler = _GroupSampler(y_true, groups) if groups is not None else None
    diffs = []
    for _ in range(n_boot):
        idx = sampler(rng) if sampler is not None else _stratified_indices(y_true, rng)
        diffs.append(fn(y_true[idx], pred_a[idx]) - fn(y_true[idx], pred_b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi),
            "p_two_sided_approx_bootstrap_sign": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
            "n_boot": n_boot}
