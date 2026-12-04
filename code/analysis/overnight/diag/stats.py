"""Shared statistics for the overnight diagnostics. Every table uses these functions, so each
interval in the outputs is computed by exactly one piece of code.

- wilson(): Wilson score 95% interval for a proportion (Amendment A asks for Wilson on per-class recall).
- stratified_child_weights(): the protocol's stratified child bootstrap (docs/evaluation_protocol.md §5).
  It reproduces heart_murmur.support.evaluation.metrics._GroupSampler draw for draw (same rng calls in
  the same order, np.random.default_rng(0), 2,000 draws), but returns a (draws x rows) count matrix so
  any per-row statistic can be bootstrapped with one matrix product.
- child_weights(): the plain child bootstrap used for PAIRED comparisons over several tasks. It
  reproduces heart_murmur.support.evaluation.metrics.paired_bootstrap_macro draw for draw (children are
  resampled once per draw and reused for every task and both models).
- ums_from_weights(): UMS (mean per-class recall over the fixed class list) for every bootstrap draw.
- ece(): expected calibration error with 15 equal-width bins.
- kappa(): Cohen's kappa from two label vectors (unweighted or quadratic).
"""
import numpy as np
import pandas as pd

N_BOOT = 2000
SEED = 0
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes out of n. Returns (lo, hi); NaN when n == 0."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified_child_weights(y, groups, n_boot=N_BOOT, seed=SEED):
    """Count matrix W (n_boot x n_rows): W[b, i] = how many times row i is in bootstrap draw b.

    Children (groups) are resampled with replacement WITHIN the stratum given by the label of each
    child's first row; all rows of a drawn child come along. Identical random draws to
    metrics._GroupSampler, so CIs equal those of metrics.bootstrap_metric(..., groups=...).
    """
    y = np.asarray(y, dtype=object)
    groups = np.asarray(groups)
    uniq, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    y_first = y[first]
    strata = [np.flatnonzero(y_first == c) for c in np.unique(y_first)]
    rng = np.random.default_rng(seed)
    w_child = np.zeros((n_boot, len(uniq)))
    for b in range(n_boot):
        for pos in strata:
            pick = rng.choice(pos, size=len(pos), replace=True)
            w_child[b] += np.bincount(pick, minlength=len(uniq))
    return w_child[:, inv]


def child_weights(pids, group_of, n_boot=N_BOOT, seed=SEED):
    """Plain child bootstrap as in metrics.paired_bootstrap_macro.

    pids: patient ids (sorted, as paired_bootstrap_macro sorts them). Returns (W, pid_index) where
    W is (n_boot x n_pids) and W[b, j] = how often patient pids[j] is in draw b (its child's count).
    """
    pids = list(pids)
    g = pd.Series({p: group_of[p] for p in pids})
    children = g.unique()
    pos = {c: i for i, c in enumerate(children)}
    child_idx = np.array([pos[c] for c in g.values])
    rng = np.random.default_rng(seed)
    w_child = np.zeros((n_boot, len(children)))
    for b in range(n_boot):
        pick = rng.choice(len(children), size=len(children), replace=True)  # same draws as choice(children)
        w_child[b] = np.bincount(pick, minlength=len(children))
    return w_child[:, child_idx], {p: j for j, p in enumerate(pids)}


def ums_from_weights(W, y_idx, correct, n_classes):
    """UMS for each bootstrap draw. y_idx: class index per row; correct: bool per row.
    A draw in which a class has no rows gives NaN (counted as a failed draw by the caller)."""
    rec = []
    for c in range(n_classes):
        m = y_idx == c
        den = W[:, m].sum(axis=1)
        num = W[:, m & correct].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
    return np.mean(rec, axis=0)


def percentile_ci(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def ece(prob, hit, n_bins=15):
    """Expected calibration error: sum over bins of (bin share) x |mean prob - observed rate|.
    Bins are equal width on [0, 1]: bin i holds probabilities in [i/15, (i+1)/15), the last bin also 1.0.
    Returns (ece, table) where table has one row per non-empty bin (for reliability plots)."""
    prob = np.asarray(prob, dtype=float)
    hit = np.asarray(hit, dtype=float)
    idx = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    rows, total = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, acc = prob[m].mean(), hit[m].mean()
        total += m.mean() * abs(conf - acc)
        rows.append((b, int(m.sum()), conf, acc))
    return float(total), pd.DataFrame(rows, columns=["bin", "n", "mean_prob", "observed_rate"])


def kappa(a, b, labels, weights=None):
    """Cohen's kappa between label vectors a and b over the given label list (NaN if undefined)."""
    idx = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k))
    for x, y in zip(a, b):
        cm[idx[x], idx[y]] += 1
    n = cm.sum()
    if n == 0:
        return np.nan
    if weights is None:
        w = 1 - np.eye(k)
    else:  # quadratic
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        w = (i - j) ** 2 / max(1, (k - 1) ** 2)
    expected = np.outer(cm.sum(1), cm.sum(0)) / n
    den = (w * expected).sum()
    if den == 0:
        return np.nan
    return float(1 - (w * cm).sum() / den)
