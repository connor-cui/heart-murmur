"""(Claude, overnight run) Classifiers, reductions and spot aggregation for the D46 grid.

Every fitted step (scaler, ANOVA filter, PCA, PLS, LDA, audibility weights, resampling, bagging) is fitted inside
`Pipeline.fit` on the training rows it is given, and only applied to the rows passed to `predict_proba`. Nothing
is cached across folds.

Each classifier level has a small hyper-parameter grid, listed from MOST to LEAST regularised. Within a cell the
grid point with the best pooled inner out-of-fold UMS wins; ties go to the earlier (more regularised) point, and
the runner counts ties. Every classifier returns probabilities for all classes (a class missing from training
gets 0), so the Tier-2 levels (calibration, total tau, gates, votes) can be computed afterwards.

Imbalance: the default "cw" level is the project's balanced class weights (inverse frequency) or equal priors for
LDA / shrunken centroids, i.e. total tau = 1. Other values of tau are applied later to saved probabilities.
"""
import warnings

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, RidgeClassifier

FAMILY_RANK = ["nsc", "slda", "pcalda", "l2lr", "ridge", "plslr", "l1lr", "enet", "lgbm", "mil"]  # simplest first


def standardize(x_train, x_test):
    """Same arithmetic as model_c_probabilities.standardize (float64 mean/std, float32 data)."""
    mean = np.mean(x_train, axis=0, dtype="float64")
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1
    x_train = ((x_train - mean).astype("float32") / std).astype("float32")
    x_test = ((x_test - mean).astype("float32") / std).astype("float32")
    return x_train, x_test


def balanced_weights(y):
    w = np.zeros(len(y))
    present = np.unique(y)
    for c in present:
        w[y == c] = len(y) / (len(present) * np.sum(y == c))
    return w


# ---------------------------------------------------------------------------------------------- classifiers
class ConvergenceLog:
    """Collects convergence failures of saga / lbfgs fits so the runner can write failure rows."""

    def __init__(self):
        self.failed = 0

    def fit(self, model, *args, **kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(*args, **kw)
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            self.failed += 1
        return model


_SVD_CACHE = {}


def _lr_full_rank(x_tr, y, x_te, C, conv):
    """L2 logistic regression solved on the full-rank PCA scores of the (already standardised, centred) training
    rows: the penalty is rotation-invariant and the optimum lies in the row space, so this is the same model as
    fitting on all p features (Hastie et al., ESL 18.3.5), but much cheaper when n << p."""
    if x_tr.shape[1] > x_tr.shape[0]:
        key = (id(x_tr), x_tr.shape, id(x_te), x_te.shape)
        if _SVD_CACHE.get("key") != key:      # one entry: the same fold's arrays are reused across C values
            mu = x_tr.mean(0)
            u, s, vt = np.linalg.svd(x_tr - mu, full_matrices=False)
            keep = s > s[0] * 1e-6
            v = vt[keep].T
            _SVD_CACHE.clear()
            _SVD_CACHE.update(key=key, z=((x_tr - mu) @ v, (x_te - mu) @ v), ref=(x_tr, x_te))
        z_tr, z_te = _SVD_CACHE["z"]
    else:
        z_tr, z_te = x_tr, x_te
    m = conv.fit(LogisticRegression(C=C, max_iter=3000), z_tr, y, sample_weight=balanced_weights(y))
    return m.classes_, m.predict_proba(z_te)


class WoodburyLDA:
    """Linear discriminant analysis with a shrunk pooled covariance (1 - a) S + a (tr S / p) I, equal priors.
    a = 'oas' (Chen et al. 2010 oracle-approximating shrinkage) or a fixed number. Solved with the Woodbury
    identity in the n x n space, so a 3,340 x 3,340 covariance is never formed."""

    def __init__(self, shrinkage="oas"):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        X = X.astype("float64")
        means = np.stack([X[y == c].mean(0) for c in self.classes_])
        Xc = X - means[np.searchsorted(self.classes_, y)]
        n, p = Xc.shape
        G = Xc @ Xc.T / n                       # n x n; S = Xc^T Xc / n
        trS = np.trace(G)
        mu = trS / p
        if self.shrinkage == "oas":
            trS2 = np.sum(G * G)                # tr(S^2) = ||Xc Xc^T||_F^2 / n^2
            num = (1 - 2 / p) * trS2 + trS ** 2
            den = (n + 1 - 2 / p) * (trS2 - trS ** 2 / p)
            a = 1.0 if den <= 0 else min(1.0, num / den)
        else:
            a = float(self.shrinkage)
        self.alpha_ = a
        # Sigma = a mu I + (1 - a) Xc^T Xc / n ; Sigma^-1 M via Woodbury
        lam = a * mu
        c = (1 - a) / n

        def solve(M):
            if c == 0:
                return M / lam
            inner = np.eye(n) + (c / lam) * (Xc @ Xc.T)
            return M / lam - (c / lam ** 2) * Xc.T @ np.linalg.solve(inner, Xc @ M)
        W = solve(means.T)                      # p x K
        self.coef_ = W.T
        self.intercept_ = -0.5 * np.sum(means * self.coef_, axis=1)   # equal priors
        return self

    def predict_proba(self, X):
        return softmax(X.astype("float64") @ self.coef_.T + self.intercept_, axis=1)


class ShrunkenCentroids:
    """Nearest shrunken centroids (Tibshirani et al. 2002) with equal priors and a probability output
    softmax(-d/2), d = standardised squared distance to each shrunken centroid."""

    def __init__(self, delta):
        self.delta = delta

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        X = X.astype("float64")
        n, K = len(y), len(self.classes_)
        overall = X.mean(0)
        cents = np.stack([X[y == c].mean(0) for c in self.classes_])
        resid = X - cents[np.searchsorted(self.classes_, y)]
        s = np.sqrt(np.sum(resid ** 2, 0) / max(n - K, 1))
        s0 = np.median(s)
        nk = np.array([np.sum(y == c) for c in self.classes_])
        m = np.sqrt(1 / nk - 1 / n)
        d = (cents - overall) / (m[:, None] * (s + s0))
        d = np.sign(d) * np.maximum(np.abs(d) - self.delta, 0)
        self.cents_ = overall + m[:, None] * (s + s0) * d
        self.scale_ = (s + s0) ** 2
        self.n_used_ = int(np.sum(np.any(d != 0, axis=0)))
        return self

    def predict_proba(self, X):
        X = X.astype("float64")
        dist = np.stack([np.sum((X - c) ** 2 / self.scale_, 1) for c in self.cents_], 1)
        return softmax(-dist / 2, axis=1)


GRIDS = {   # most regularised first
    "l2lr": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1],   # 0.0001 added: grid edge (D46, Phase 1)
    "l1lr": [0.01, 0.03, 0.1, 0.3],
    "plslr": [1, 2, 4, 8],          # k = 1 added (edge k = 2 chosen 4/5 folds for pitch); 16 dropped (cost)
    "pcalda": [8, 16, 32, 64],      # k = 8 added: grid edge (D46, Phase 1)
    "slda": ["oas", 0.9, 0.6, 0.3],
    "nsc": [8.0, 4.0, 2.0, 1.0, 0.0],
    "enet": [0.01, 0.03, 0.1],
    "ridge": [10000.0, 1000.0, 100.0, 10.0],
    "lgbm": ["reg"],
    "mil": [(0.001, "top5"), (0.001, "lse"), (0.01, "top5"), (0.01, "lse"), (0.1, "top5"), (0.1, "lse")],
}
REDUCE_GRIDS = {"none": [None], "anova": [50, 200, 800], "spotpca": [5, 10, 20]}
# L2-LR on reduced inputs (50-800 features) needs less penalty: a coarser 4-point grid (cost; D46)
GRIDS_REDUCED = {"l2lr": [0.001, 0.01, 0.1, 1.0], "mil": [(0.003, "top5"), (0.003, "lse"), (0.03, "top5"), (0.03, "lse")]}


def fit_predict(clf, setting, x_tr, y, x_te, n_classes, conv, seed=0):
    """Standardised inputs in; (n_test, n_classes) probabilities out."""
    present = np.unique(y)
    proba = np.zeros((len(x_te), n_classes))
    if len(present) == 1:
        proba[:, present[0]] = 1
        return proba
    if clf == "l2lr":
        cls, p = _lr_full_rank(x_tr, y, x_te, setting, conv)
    elif clf == "l1lr":
        # One-vs-rest L1 logistic regression by liblinear coordinate descent (about 10x faster than saga here, and
        # converged; C-simple's own L1 family uses multinomial saga with tol 1e-2, which D37 found not converged).
        # Probabilities: each class's sigmoid, normalised over classes (as sklearn's one-vs-rest does).
        w = balanced_weights(y)
        cls = present
        scores = []
        for c in present:
            m = conv.fit(LogisticRegression(C=setting, l1_ratio=1.0, solver="liblinear", max_iter=1000,
                                            intercept_scaling=1e3),   # audit 0: do not penalise the intercept
                         x_tr, (y == c).astype(int), sample_weight=w)
            scores.append(m.predict_proba(x_te)[:, 1])
        p = np.stack(scores, 1)
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
    elif clf == "enet":
        m = conv.fit(LogisticRegression(C=setting, l1_ratio=0.5, solver="saga", max_iter=1000, tol=1e-2,
                                        random_state=0), x_tr, y, sample_weight=balanced_weights(y))
        cls, p = m.classes_, m.predict_proba(x_te)
    elif clf == "plslr":
        Y = (y[:, None] == present[None, :]).astype(float)
        k = min(setting, x_tr.shape[1], len(y) - 1)
        pls = PLSRegression(n_components=k, scale=False).fit(x_tr, Y)
        m = conv.fit(LogisticRegression(C=1.0, max_iter=3000), pls.transform(x_tr), y,
                     sample_weight=balanced_weights(y))
        cls, p = m.classes_, m.predict_proba(pls.transform(x_te))
    elif clf == "pcalda":
        k = min(setting, x_tr.shape[1], len(y) - 1)
        pca = PCA(n_components=k, random_state=0).fit(x_tr)
        m = LinearDiscriminantAnalysis(priors=np.ones(len(present)) / len(present)).fit(pca.transform(x_tr), y)
        cls, p = m.classes_, m.predict_proba(pca.transform(x_te))
    elif clf == "slda":
        m = WoodburyLDA(setting).fit(x_tr, y)
        cls, p = m.classes_, m.predict_proba(x_te)
    elif clf == "nsc":
        m = ShrunkenCentroids(setting).fit(x_tr, y)
        cls, p = m.classes_, m.predict_proba(x_te)
    elif clf == "ridge":
        m = RidgeClassifier(alpha=setting).fit(x_tr, y, sample_weight=balanced_weights(y))
        d = m.decision_function(x_te)
        d = np.stack([-d, d], 1) if d.ndim == 1 else d
        cls, p = m.classes_, softmax(d * 3.0, axis=1)   # raw scores; the Tier-2 calibration rescales them
    elif clf == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                               subsample=0.7, subsample_freq=1, colsample_bytree=0.3, reg_lambda=10.0,
                               class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)
        m.fit(x_tr, y)
        cls, p = m.classes_, m.predict_proba(x_te)
    else:
        raise ValueError(clf)
    proba[:, cls] = p
    return proba


# ---------------------------------------------------------------------------------------------- reductions
def reduce_fit_transform(kind, k, x_tr, y, x_te, spot_blocks):
    """Fitted on the training rows only. spot_blocks: list of column-index arrays, one per spot block."""
    if kind == "none" or k is None:
        return x_tr, x_te, x_tr.shape[1]
    if kind == "anova":
        F, _ = f_classif(x_tr, y)
        F = np.nan_to_num(F, nan=-1.0)
        keep = np.sort(np.argsort(-F, kind="stable")[: min(k, x_tr.shape[1])])
        return x_tr[:, keep], x_te[:, keep], len(keep)
    if kind == "spotpca":
        tr, te = [], []
        for cols in spot_blocks:
            kk = min(k, len(cols), len(y) - 1)
            pca = PCA(n_components=kk, random_state=0).fit(x_tr[:, cols])
            tr.append(pca.transform(x_tr[:, cols]))
            te.append(pca.transform(x_te[:, cols]))
        tr, te = np.hstack(tr), np.hstack(te)
        s = tr.std(0)
        s[s < 1e-12] = 1
        return (tr / s).astype("float32"), (te / s).astype("float32"), tr.shape[1]
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------- MIL
def mil_fit_predict(setting, beats_tr, child_tr, y_tr, beats_te, child_te, n_te, n_classes, conv):
    """Beat-level multiple-instance model: an L2 logistic regression scores every beat (beats carry their child's
    label, weighted so each child counts once), and a child's class score is the mean of its top-5 beat
    log-probabilities ("top5") or their log-sum-exp ("lse"); probabilities = softmax over classes."""
    C, pool = setting
    present = np.unique(y_tr)
    proba = np.zeros((n_te, n_classes))
    if len(present) == 1:
        proba[:, present[0]] = 1
        return proba
    yb = y_tr[child_tr]
    counts = np.bincount(child_tr)
    w = balanced_weights(y_tr)[child_tr] / counts[child_tr]
    w = w * len(w) / w.sum()
    m = conv.fit(LogisticRegression(C=C, max_iter=2000), beats_tr, yb, sample_weight=w)
    lp = np.full((len(beats_te), n_classes), -30.0)
    lp[:, m.classes_] = m.predict_log_proba(beats_te)
    score = np.full((n_te, n_classes), -30.0)
    for i in range(n_te):
        b = lp[child_te == i]
        if len(b) == 0:
            continue
        if pool == "top5":
            score[i] = np.sort(b, axis=0)[-5:].mean(0)
        else:
            score[i] = logsumexp(b, axis=0) - np.log(len(b))
    out = softmax(score, axis=1)
    out[:, [c for c in range(n_classes) if c not in m.classes_]] = 0
    return out / out.sum(1, keepdims=True)
