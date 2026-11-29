"""Course-methods model C (D34): introductory machine-learning pipelines on per-child feature vectors.

Every pipeline starts with a StandardScaler (zero mean, unit variance), so scaling is part of the
estimator and is fitted only on the patients the pipeline is trained on. Dimensionality reduction
(PCA, PLS, LDA) is also inside the pipeline, for the same reason. Nothing here ever sees test patients:
the runner (`heart_murmur.run.train_test_model_c`) passes training rows only to `fit`.

Families (the course topic each one demonstrates):
  lr_l2     logistic regression, L2 penalty (regularisation strength C)
  lr_l1     logistic regression, L1 penalty (sparse weights)
  pca_lr    PCA (unsupervised projection) -> logistic regression
  pls_lr    PLS-DA projection (supervised, maximises covariance with the one-hot labels) -> logistic regression
  lda       linear discriminant analysis (shrinkage, equal priors), alone or after PCA
  svm_lin   linear SVM (hinge loss, margin vs errors traded by C)
  svm_rbf   kernel SVM (RBF kernel)
  knn       PCA -> k-nearest neighbours (distance-weighted)
  nb        PCA -> Gaussian naive Bayes with equal priors (PCA scores are uncorrelated on the training set)
  tree      decision tree
  rf        random forest (bootstrap + random feature subsets)
  gb        PCA(64) -> gradient boosting (histogram trees, sequential)
  mlp       multilayer perceptron (one ReLU hidden layer, L2 penalty, Adam)

Implementation switch (D37, withdrawn): `impl="own"` was meant to swap in the student's own CS4320 code.
That attempt never produced a result, so its code is in `code/archive/` and `impl="own"` now stops with
an error. The default `impl="sklearn"` is the D34/D35 model, unchanged.

Class imbalance: every family that accepts class or sample weights is trained with inverse-frequency
("balanced") weights from its own training labels; LDA and naive Bayes use equal class priors instead.
KNN has neither, which is part of what the comparison shows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier


class PLSProjector(TransformerMixin, BaseEstimator):
    """PLS-DA projection: PLS regression of one-hot class labels on X; transform() returns the X scores.

    The supervised counterpart of PCA: components maximise covariance between X and the labels.
    """

    def __init__(self, n_components: int = 4):
        self.n_components = n_components

    def fit(self, X, y):
        classes = np.unique(y)
        # Turn labels into one-hot columns (Harsh becomes [0, 0, 1]) so PLS can aim at them.
        Y = (np.asarray(y)[:, None] == classes[None, :]).astype(float)
        k = int(min(self.n_components, X.shape[1], X.shape[0] - 1))
        # Find k directions in the 3,340 features that line up best with the labels.
        self.pls_ = PLSRegression(n_components=k, scale=False).fit(X, Y)
        return self

    def transform(self, X):
        # Shrink each child's 3,340 numbers to k numbers: their position along each direction.
        return self.pls_.transform(X)


def _ledoit_wolf_shrinkage(Z: np.ndarray) -> float:
    """Ledoit-Wolf shrinkage of centred data Z (n x d), the same formula as
    sklearn.covariance.ledoit_wolf_shrinkage, computed from n x n Gram matrices instead of d x d ones."""
    # Shrinkage: with ~400 children, a 3,340 x 3,340 covariance estimate is very noisy. This works out
    # how much (0 to 1) to blend it toward a simple "every feature independent" guess.
    n, d = Z.shape
    if d == 1:
        return 0.0
    Z2 = Z ** 2
    trace = Z2.sum() / n                       # trace of the empirical covariance
    mu = trace / d
    beta_ = float(np.sum(Z2.sum(1) ** 2))      # sum of all entries of Z2.T @ Z2
    G = Z @ Z.T
    delta_ = float(np.sum(G ** 2)) / n ** 2    # squared Frobenius norm of Z.T @ Z, / n^2
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * trace + d * mu ** 2) / d
    beta = min(beta, delta)
    return 0.0 if beta == 0 else beta / delta


class ShrinkageLDA(ClassifierMixin, BaseEstimator):
    """Linear discriminant analysis with Ledoit-Wolf shrinkage: the same model as
    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=...), solved without forming
    any d x d matrix.

    Per class g, scikit-learn standardises the class's rows, shrinks their covariance towards a scaled
    identity by the Ledoit-Wolf amount s_g, and rescales. The pooled covariance is therefore
    "diagonal + low rank":
        Sigma = sum_g p_g [ s_g mu_g D_g^2 + (1 - s_g)/n_g D_g Z_g^T Z_g D_g ]  = A + U^T U,
    with A diagonal and U of size n x d (n = training rows). Sigma^-1 times the class means comes from
    the Woodbury identity, which needs only an n x n solve. With 3,340 features and ~360 children this
    is about 50 times faster and uses about 1/100 of the memory, with the same decision rule.
    """

    def __init__(self, priors=None):
        self.priors = priors

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        counts = np.bincount(yi, minlength=K)
        p = np.asarray(self.priors, dtype=float) if self.priors is not None else counts / counts.sum()
        p = p / p.sum()
        d = X.shape[1]
        means = np.zeros((K, d))
        A = np.zeros(d)
        U = []
        # LDA idea: each class is a cloud of points with its own centre but the same shape (shared
        # covariance). Measure each class's centre and spread, then pool the spreads.
        for g in range(K):
            Xg = X[yi == g]
            m = Xg.mean(0)
            means[g] = m  # class centre
            sd = Xg.std(0)
            sd[sd < 10 * np.finfo(sd.dtype).eps] = 1.0  # as StandardScaler: constant features keep scale 1
            Z = (Xg - m) / sd
            Z -= Z.mean(0)
            s = _ledoit_wolf_shrinkage(Z)
            mu = float((Z ** 2).sum()) / (len(Z) * d)
            A += p[g] * s * mu * sd ** 2
            U.append(np.sqrt(p[g] * (1.0 - s) / len(Z)) * (Z * sd))
        U = np.vstack(U)                                   # n x d, Sigma = diag(A) + U^T U
        # Weights = (shared covariance)^-1 x class centres. Dividing by the covariance discounts
        # features that are noisy or that repeat each other. Woodbury trick: same answer, small matrices.
        Ainv = 1.0 / A
        AiB = Ainv[:, None] * means.T                      # A^-1 M^T          (d x K)
        AiUt = (U * Ainv).T                                # A^-1 U^T          (d x n)
        inner = np.eye(len(U)) + U @ AiUt                  # I + U A^-1 U^T    (n x n)
        coef = AiB - AiUt @ np.linalg.solve(inner, U @ AiB)  # Sigma^-1 M^T (d x K)
        self.coef_ = coef.T
        # Offset per class, so a child is scored by closeness to each centre (plus the class prior).
        self.intercept_ = -0.5 * np.sum(means * self.coef_, axis=1) + np.log(p)
        self.means_ = means
        return self

    def decision_function(self, X):
        # One score per class: weighted sum of the features plus the offset.
        return np.asarray(X, dtype=np.float64) @ self.coef_.T + self.intercept_

    def predict(self, X):
        # Pick the class with the highest score (the closest centre).
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def _pca(k, seed):
    # PCA: squash 3,340 features into the k directions where children differ the most. It ignores
    # the labels. Neighbouring bins move together, so a few directions keep most of the information.
    return PCA(n_components=k, svd_solver="randomized", random_state=seed)


@dataclass(frozen=True)
class CourseConfig:
    family: str
    params: tuple = field(default_factory=tuple)  # sorted (name, value) pairs, hashable

    @property
    def p(self) -> dict:
        return dict(self.params)

    @property
    def label(self) -> str:
        return self.family + ("[" + ",".join(f"{k}={v}" for k, v in self.params) + "]" if self.params else "")


def _cfg(family, **params):
    return CourseConfig(family, tuple(sorted(params.items())))


def menu() -> list[CourseConfig]:
    """The declared D34 grid. Order matters only for ties (an earlier entry wins)."""
    m = []
    m += [_cfg("lr_l2", C=c) for c in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)]
    m += [_cfg("lr_l1", C=c) for c in (0.01, 0.03, 0.1, 0.3)]
    m += [_cfg("pca_lr", k=k, C=c) for k in (8, 16, 32, 64) for c in (0.01, 0.1, 1.0)]
    m += [_cfg("pls_lr", k=k) for k in (2, 4, 8, 16)]
    m += [_cfg("lda", k=0)] + [_cfg("lda", k=k) for k in (16, 32, 64)]  # k=0: shrinkage LDA on all features
    m += [_cfg("svm_lin", C=c) for c in (0.0001, 0.001, 0.01, 0.1)]
    m += [_cfg("svm_rbf", C=c) for c in (0.3, 1.0, 3.0, 10.0)]
    m += [_cfg("knn", k=k, n=n) for k in (16, 32) for n in (5, 15, 31)]
    m += [_cfg("nb", k=k) for k in (8, 16, 32)]
    m += [_cfg("tree", depth=d) for d in (3, 5, 8)]
    m += [_cfg("rf", max_features=f, leaf=l) for f in ("sqrt", 0.05) for l in (1, 5)]
    m += [_cfg("gb", lr=r) for r in (0.05, 0.1)]
    m += [_cfg("mlp", alpha=a) for a in (0.01, 0.1, 1.0, 10.0)]
    return m


FAMILIES = ["lr_l2", "lr_l1", "pca_lr", "pls_lr", "lda", "svm_lin", "svm_rbf", "knn", "nb", "tree", "rf", "gb", "mlp"]
# Families whose `fit` takes balanced sample weights (the others use priors or nothing).
_WEIGHTED = {"mlp"}


def make_pipeline(cfg: CourseConfig, n_classes: int, seed: int = 0, n_jobs: int = 1, n_samples: int | None = None,
                  n_features: int | None = None, impl: str = "sklearn") -> Pipeline:
    if impl not in ("sklearn", "own"):
        raise ValueError(impl)
    f, p = cfg.family, dict(cfg.p)
    own = impl == "own"
    if own:  # D37 was withdrawn; the student's own code is kept in code/archive/ and not used
        raise ValueError("impl='own' is archived (D37 withdrawn): see code/archive/own_methods.py")
    if n_samples is not None:  # only binds on tiny smoke/test sets; real sets have >= 350 children, >= 768 features
        if "k" in p and p["k"]:
            p["k"] = min(p["k"], n_samples - 1, n_features or p["k"])
        if "n" in p:
            p["n"] = min(p["n"], n_samples)
    # Step 1 of every pipeline: rescale each feature to mean 0, spread 1 (learned from training rows),
    # so no feature dominates just because its numbers are bigger.
    steps = [("scale", ZMUV() if own else StandardScaler())]

    # Logistic regression: one weight per feature. The weighted sum goes through softmax,
    # which gives a probability for each class.
    # C sets the penalty on big weights: smaller C = stronger penalty = simpler model.
    # L2 shrinks all weights a bit; L1 pushes most weights to exactly 0 (keeps only useful features).
    # class_weight="balanced": mistakes on rare classes count more, so rare murmurs aren't ignored.
    def lr(C, l1=False):  # logistic regression: the student's gradient descent (own) or scikit-learn
        if own:
            return OwnLogisticRegression(C=C, penalty="l1" if l1 else "l2")
        if l1:
            return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2,
                                      class_weight="balanced", random_state=seed)
        return LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=3000, class_weight="balanced")

    if f == "lr_l2":
        clf = lr(p["C"])
    elif f == "lr_l1":
        clf = lr(p["C"], l1=True)
    elif f == "pca_lr":  # PCA down to k features, then logistic regression
        steps.append(("reduce", _pca(p["k"], seed)))
        clf = lr(p["C"])
    elif f == "pls_lr":  # PLS-DA down to k label-related features, then logistic regression
        steps.append(("reduce", PLSProjector(p["k"])))
        clf = lr(1.0)
    elif f == "lda":
        # Equal priors: every class counts the same, however rare (LDA's version of balanced weights).
        priors = np.full(n_classes, 1.0 / n_classes)
        if p["k"] == 0:
            clf = ShrinkageLDA(priors=priors)  # = sklearn lsqr + Ledoit-Wolf, without d x d matrices
        else:
            # PCA first, so LDA estimates a small k x k covariance instead of a huge noisy one.
            steps.append(("reduce", _pca(p["k"], seed)))
            clf = LinearDiscriminantAnalysis(solver="svd", priors=priors)
    elif f == "svm_lin":  # linear SVM: the dividing line with the widest gap between classes
        clf = LinearSVC(C=p["C"], loss="hinge", class_weight="balanced", max_iter=20000, random_state=seed)
    elif f == "svm_rbf":  # kernel SVM: same idea, but the dividing line can curve
        clf = SVC(C=p["C"], kernel="rbf", gamma="scale", class_weight="balanced")
    elif f == "knn":  # k-nearest neighbours: copy the label of the most similar training children
        steps.append(("reduce", _pca(p["k"], seed)))
        clf = KNeighborsClassifier(n_neighbors=p["n"], weights="distance")
    elif f == "nb":  # naive Bayes: treats every feature as independent given the class
        steps.append(("reduce", _pca(p["k"], seed)))
        clf = GaussianNB(priors=np.full(n_classes, 1.0 / n_classes))
    elif f == "tree":  # decision tree: a chain of yes/no questions about the features
        clf = DecisionTreeClassifier(max_depth=p["depth"], class_weight="balanced", random_state=seed)
    elif f == "rf":  # random forest: 300 trees on random samples, majority vote
        clf = RandomForestClassifier(n_estimators=300, max_features=p["max_features"], min_samples_leaf=p["leaf"],
                                     class_weight="balanced_subsample", n_jobs=n_jobs, random_state=seed)
    elif f == "gb":  # on 64 PCA components (D34 amendment: 3,340 raw features took ~5 min per fit)
        steps.append(("reduce", _pca(min(64, (n_samples or 10**9) - 1, n_features or 64), seed)))
        clf = HistGradientBoostingClassifier(learning_rate=p["lr"], max_iter=100, max_leaf_nodes=15,
                                             early_stopping=False, class_weight="balanced", random_state=seed)
    elif f == "mlp":  # small neural network: one hidden layer of 64 units
        clf = MLPClassifier(hidden_layer_sizes=(64,), alpha=p["alpha"], learning_rate_init=1e-3, batch_size=32,
                            max_iter=200, early_stopping=False, random_state=seed)
    else:
        raise ValueError(f)
    steps.append(("clf", clf))
    return Pipeline(steps)


def balanced_weights(y: np.ndarray) -> np.ndarray:
    # Weight each child by 1 / (how common their class is), so every class adds up to the same total.
    vals, counts = np.unique(y, return_counts=True)
    w = {v: len(y) / (len(vals) * c) for v, c in zip(vals, counts)}
    return np.array([w[v] for v in y])


def fit_predict(cfg: CourseConfig, Xtr, ytr, Xte_list, seed: int = 0, n_jobs: int = 1, impl: str = "sklearn"):
    """Fit on (Xtr, ytr) (integer labels) and return integer predictions for each array in Xte_list.

    A training set with a single class predicts that class everywhere."""
    ytr = np.asarray(ytr)
    present = np.unique(ytr)
    if len(present) == 1:
        return [np.full(len(X), present[0]) for X in Xte_list]
    pipe = make_pipeline(cfg, len(present), seed, n_jobs, n_samples=len(ytr), n_features=Xtr.shape[1], impl=impl)
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if cfg.family in _WEIGHTED:
            pipe.fit(Xtr, ytr, clf__sample_weight=balanced_weights(ytr))
        else:
            pipe.fit(Xtr, ytr)
    return [pipe.predict(X) for X in Xte_list]


def macro_recall(y_true, y_pred, n_classes: int) -> float:
    """Mean recall over the classes present in y_true (the inner-CV selection score; UMS when all are present)."""
    # Recall per class = share of that class's children predicted correctly; then average the classes.
    # Unlike accuracy, always guessing "Normal" scores only 1 / (number of classes).
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rec = [np.mean(y_pred[y_true == c] == c) for c in range(n_classes) if (y_true == c).any()]
    return float(np.mean(rec))


# ----------------------------------------------------------------------------- worker units (joblib)
# Kept here, not in heart_murmur.run.train_test_model_c, so worker processes import only scikit-learn (not PyTorch).
def inner_unit(Xf, y, tr_rows, va_rows, configs, seed, impl="sklearn"):
    """One inner fold: fit every config on tr_rows, predict va_rows. Returns per-config validation
    predictions, training macro recall (for the training-vs-validation view) and fit seconds."""
    import time

    out = []
    k = int(y[tr_rows].max()) + 1  # class count from the training rows only
    for ci, c in configs:
        t0 = time.time()
        p_va, p_tr = fit_predict(c, Xf[tr_rows], y[tr_rows], [Xf[va_rows], Xf[tr_rows]], seed=seed, impl=impl)
        out.append((ci, p_va, macro_recall(y[tr_rows], p_tr, k), time.time() - t0))
    return out


def refit_unit(Xf, y, tr_rows, te_rows, cfgs, seed, impl="sklearn"):
    """Refit each config on all outer-training rows; predict the outer-test rows once."""
    return {c.label: fit_predict(c, Xf[tr_rows], y[tr_rows], [Xf[te_rows]], seed=seed, impl=impl)[0] for c in cfgs}
