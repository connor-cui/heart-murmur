"""D37: the student's own implementations (hm.models.own_methods, adapted from P3) reproduce the
scikit-learn models they replace, and plug into model C without leaking test labels."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from hm.models.course_methods import fit_predict, menu
from hm.models.own_methods import ZMUV, OwnLogisticRegression, h
from hm.run_course import nested_select


def _data(n=240, d=60, k=3, seed=0, wide=False):
    rng = np.random.default_rng(seed)
    p = [0.7, 0.2, 0.1][:k] if k == 3 else [0.65, 0.35]
    p = np.array(p) / np.sum(p)
    y = rng.choice(k, n, p=p)
    d = 400 if wide else d
    X = rng.normal(size=(n, d))
    X[:, :6] += 1.2 * np.eye(k)[y] @ rng.normal(size=(k, 6))
    return StandardScaler().fit_transform(X), y, rng


def test_zmuv_matches_standard_scaler():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 5, size=(50, 7))
    X[:, 2] = 4.0  # constant column
    Xt = rng.normal(size=(9, 7))
    assert np.allclose(ZMUV().fit(X).transform(Xt), StandardScaler().fit(X).transform(Xt))


def test_h_is_sigmoid_for_two_classes_and_softmax_otherwise():
    x = np.array([[0.0, 1.0], [2.0, -1.0]])
    assert np.allclose(h(x, np.array([1.0, 0.5]), 0.2), 1 / (1 + np.exp(-(x @ [1.0, 0.5] + 0.2))))
    p = h(x, np.eye(2), np.zeros(2))
    assert np.allclose(p.sum(1), 1)


@pytest.mark.parametrize("k,wide", [(3, False), (3, True), (2, False), (2, True)])
@pytest.mark.parametrize("C", [0.0003, 0.01, 1.0])
def test_own_l2_logistic_regression_matches_sklearn(k, wide, C):
    X, y, rng = _data(k=k, wide=wide)
    own = OwnLogisticRegression(C=C).fit(X, y)
    sk = LogisticRegression(C=C, max_iter=10000, tol=1e-10, class_weight="balanced").fit(X, y)
    Xt = rng.normal(size=(300, X.shape[1]))
    assert np.mean(own.predict(Xt) == sk.predict(Xt)) >= 0.99
    assert np.allclose(own.predict_proba(Xt), sk.predict_proba(Xt), atol=2e-3)


def _l1_objective(X, y, C, W, b):
    """scikit-learn's L1 objective: C * sum_i s_i * log-loss_i + ||W||_1 (balanced weights s_i)."""
    from hm.models.own_methods import balanced_sample_weights

    P = h(X, W.T, b)
    return C * np.sum(balanced_sample_weights(y) * -np.log(P[np.arange(len(y)), y])) + np.abs(W).sum()


@pytest.mark.parametrize("C", [0.03, 0.3])
def test_own_l1_reaches_at_least_saga_optimum_and_is_sparse(C):
    """Proximal gradient descent reaches an objective no worse than a long saga run (in practice lower:
    saga stalls at C = 0.3), and it gives exact zeros, which P3's sign subgradient could not."""
    X, y, rng = _data(k=3)
    own = OwnLogisticRegression(C=C, penalty="l1").fit(X, y)
    sk = LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=50000, tol=1e-8,
                            class_weight="balanced", random_state=0).fit(X, y)
    assert _l1_objective(X, y, C, own.coef_, own.intercept_) <= _l1_objective(X, y, C, sk.coef_, sk.intercept_) + 1e-6
    assert np.mean(own.coef_ == 0) > 0.3
    if C == 0.03:  # here saga converges, so the two models agree
        Xt = rng.normal(size=(300, X.shape[1]))
        assert np.mean(own.predict(Xt) == sk.predict(Xt)) >= 0.99


@pytest.mark.parametrize("cfg", [c for c in menu() if c.family in ("lr_l2", "lr_l1", "pca_lr", "pls_lr")],
                         ids=lambda c: c.label)
def test_every_own_pipeline_fits_and_matches_sklearn_mostly(cfg):
    X, y, rng = _data(n=200, d=80, seed=3)
    Xt = rng.normal(size=(200, 80))
    (po,) = fit_predict(cfg, X, y, [Xt], impl="own")
    (ps,) = fit_predict(cfg, X, y, [Xt], impl="sklearn")
    assert set(np.unique(po)) <= set(np.unique(y))
    if cfg.family != "lr_l1":  # sklearn's L1 (saga, tol 1e-2) is loosely converged; see the objective test
        assert np.mean(po == ps) >= 0.97, np.mean(po == ps)


def test_own_impl_outer_test_labels_never_influence_outer_test_predictions():
    X, y, _ = _data(n=200, d=30, seed=1)
    pids = list(range(1000, 1200))
    folds = np.arange(200) % 5
    import pandas as pd

    rows = [{"outer_fold": k, "inner_fold": j % 4, "patient_id": p}
            for k in range(5) for j, p in enumerate([p for p, f in zip(pids, folds) if f != k])]
    inner = pd.DataFrame(rows)
    full_menu = list(enumerate([c for c in menu() if c.family == "lr_l2"][:2] +
                               [c for c in menu() if c.family == "lr_l1"][-1:]))
    menus = {"timing": full_menu}
    _, _, a = nested_select(X, {"timing": y}, folds, pids, inner, full_menu, menus, say=lambda *a: None, impl="own")
    y2 = y.copy()
    y2[folds == 2] = (y2[folds == 2] + 1) % 3
    _, _, b = nested_select(X, {"timing": y2}, folds, pids, inner, full_menu, menus, say=lambda *a: None, impl="own")
    for sel in ["overall", "lr_l2", "lr_l1"]:
        assert a[(sel, "timing", 2)][1] == b[(sel, "timing", 2)][1], sel


def _readout():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "analysis" / "own_presence_readout.py"
    spec = importlib.util.spec_from_file_location("own_presence_readout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_presence_readout_auc_and_threshold():
    from sklearn.metrics import roc_auc_score

    mod = _readout()
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(size=300)
    s[:20] = np.round(s[:20])  # some ties
    assert abs(mod.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    t = mod.threshold_for_recall(y, s, 0.9)
    rec = np.mean(s[y == 1] >= t)
    assert rec >= 0.9 and np.mean(s[y == 1] > t) < 0.9  # highest such threshold
    c = mod.confusion_at(y, s, t)
    assert c["false_negatives"] + int(np.sum((s >= t) & (y == 1))) == int(y.sum())
