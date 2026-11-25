"""Course-methods model C (D34): every pipeline runs, scaling is fitted on training rows only,
nested selection never lets outer-test labels influence outer-test predictions, and the pipelines
can learn a planted signal (a small positive control)."""
import numpy as np
import pandas as pd
import pytest

from hm.models.course_methods import FAMILIES, fit_predict, macro_recall, make_pipeline, menu
from hm.run_course import nested_select


def _toy(n=160, d=40, k=3, signal=2.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    X = rng.normal(size=(n, d))
    X[:, :3] += signal * np.eye(k)[y][:, :3] if k >= 3 else 0
    return X.astype("float32"), y


def test_menu_covers_every_family_once_ordered():
    fams = [c.family for c in menu()]
    assert set(fams) == set(FAMILIES)
    assert len({c.label for c in menu()}) == len(menu())  # labels are unique


@pytest.mark.parametrize("cfg", menu(), ids=lambda c: c.label)
def test_every_pipeline_fits_and_predicts_valid_labels(cfg):
    X, y = _toy()
    (p,) = fit_predict(cfg, X[:120], y[:120], [X[120:]])
    assert p.shape == (40,) and set(np.unique(p)) <= set(np.unique(y[:120]))


def test_scaler_is_fitted_on_training_rows_only():
    X, y = _toy()
    X[120:] += 100.0  # test rows shifted far away
    pipe = make_pipeline(menu()[0], 3)
    pipe.fit(X[:120], y[:120])
    assert np.allclose(pipe.named_steps["scale"].mean_, X[:120].mean(0), atol=1e-4)


def test_planted_signal_is_learned_by_linear_and_tree_families():
    X, y = _toy(n=300, signal=3.0)
    for fam in ["lr_l2", "lda", "svm_lin", "rf", "pca_lr"]:
        cfg = next(c for c in menu() if c.family == fam)
        (p,) = fit_predict(cfg, X[:200], y[:200], [X[200:]])
        assert macro_recall(y[200:], p, 3) > 0.7, fam


@pytest.mark.parametrize("k,d", [(2, 300), (3, 300), (4, 50)])
def test_shrinkage_lda_matches_sklearn_lsqr(k, d):
    """The low-memory ShrinkageLDA is the same model as sklearn's lsqr solver with Ledoit-Wolf shrinkage,
    including when features outnumber samples and one feature is constant within a class."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    from hm.models.course_methods import ShrinkageLDA

    rng = np.random.default_rng(k + d)
    y = rng.integers(0, k, 120)
    X = rng.normal(size=(120, d)) + 0.8 * np.eye(k)[y] @ rng.normal(size=(k, d))
    X[y == 0, 5] = 1.0  # constant within class 0
    pri = np.full(k, 1.0 / k)
    a = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=pri).fit(X, y)
    b = ShrinkageLDA(priors=pri).fit(X, y)
    Xt = rng.normal(size=(200, d))
    da = a.decision_function(Xt)
    db = b.decision_function(Xt)
    if k == 2:
        db = db[:, 1] - db[:, 0]
    assert np.allclose(da, db, rtol=1e-6, atol=1e-6)
    assert (a.predict(Xt) == b.predict(Xt)).all()


def _toy_folds(n=200, seed=1):
    X, y = _toy(n=n, seed=seed)
    pids = list(range(1000, 1000 + n))
    folds = np.arange(n) % 5
    rows = []
    for k in range(5):
        tr = [p for p, f in zip(pids, folds) if f != k]
        for j, p in enumerate(tr):
            rows.append({"outer_fold": k, "inner_fold": j % 4, "patient_id": p})
    return X, y, pids, folds, pd.DataFrame(rows)


def test_outer_test_labels_never_influence_outer_test_predictions():
    X, y, pids, folds, inner = _toy_folds()
    small = [c for c in menu() if c.family in ("lr_l2", "knn", "tree")]
    full_menu = list(enumerate(small))
    menus = {"timing": full_menu}
    _, _, pred_a = nested_select(X, {"timing": y}, folds, pids, inner, full_menu, menus, say=lambda *a: None)
    y2 = y.copy()
    rng = np.random.default_rng(5)
    y2[folds == 2] = rng.permutation(y2[folds == 2])  # scramble only fold-2 (test) labels
    y2[folds == 2] = (y2[folds == 2] + 1) % 3
    _, _, pred_b = nested_select(X, {"timing": y2}, folds, pids, inner, full_menu, menus, say=lambda *a: None)
    for sel in ["overall", "lr_l2", "knn", "tree"]:
        assert pred_a[(sel, "timing", 2)][1] == pred_b[(sel, "timing", 2)][1], sel


def test_learning_curve_subsample():
    """D36 learning curve: subsets stay inside the training rows, keep every class, are seeded and nested in size."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "analysis" / "course_learning_curve.py"
    spec = importlib.util.spec_from_file_location("course_learning_curve", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    y = np.array([0] * 80 + [1] * 12 + [2] * 3 + [-1] * 5)
    rows = np.arange(90)  # training rows only: excludes rows 90-99 (some labelled, some unlabelled)
    for frac in (0.25, 0.5, 0.75):
        s = mod.stratified_subsample(y, rows, frac, seed=1)
        assert set(s) <= set(rows) and len(np.unique(s)) == len(s)
        assert set(np.unique(y[s])) == set(np.unique(y[rows]))  # every class kept
        assert abs(len(s) - frac * len(rows)) <= 3
        assert np.array_equal(s, mod.stratified_subsample(y, rows, frac, seed=1))  # reproducible
    assert not np.array_equal(mod.stratified_subsample(y, rows, 0.5, 0), mod.stratified_subsample(y, rows, 0.5, 1))
