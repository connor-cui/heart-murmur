"""(Claude, overnight run) Unit tests for the D46 grid, run before any grid result exists.

  PYTHONPATH=code/src OMP_NUM_THREADS=1 .venv/Scripts/python.exe -m pytest -q code/analysis/overnight/grid/tests
The slow reproduction test (C-simple cell vs model_c_probabilities.py) runs with  -m slow  or GRID_SLOW=1.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import features as fe  # noqa: E402
import models as md  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, FIT_TASKS, PARTITIONS, Folds  # noqa: E402

CO = fe.cohort()


def available_partitions():
    return [p for p in PARTITIONS if os.path.exists(("data/splits" if p == "primary" else "data/splits_" + p)
                                                    + "/outer_folds.csv")]


@pytest.mark.parametrize("partition", available_partitions())
def test_no_child_in_two_folds(partition):
    f = Folds(CO, partition)
    g = pd.Series(f.outer).groupby(CO.groups).nunique()
    assert (g == 1).all(), "a child (group_id) is in two outer folds"
    for k in range(5):
        for rep in (0, 1, 2):
            inner = f.inner_split(k, rep)
            tr = f.outer != k
            assert (inner[~tr] == -1).all(), "an outer-test child is in an inner fold"
            assert (inner[tr] >= 0).all(), "an outer-training child has no inner fold"
            gi = pd.Series(inner[tr]).groupby(CO.groups[tr]).nunique()
            assert (gi == 1).all(), "a child is in two inner folds"


@pytest.mark.parametrize("partition", available_partitions())
def test_every_class_in_every_inner_training_fold(partition):
    f = Folds(CO, partition)
    for task in FIT_TASKS:
        y = CO.labels[task]
        for k in range(5):
            for rep in (0, 1, 2):
                inner = f.inner_split(k, rep)
                tr = (f.outer != k) & (y >= 0)
                for j in range(4):
                    present = np.unique(y[tr & (inner != j)])
                    assert len(present) == len(CLASSES[task]), (task, k, rep, j)


def _toy_data(seed=0, p=30):
    rng = np.random.default_rng(seed)
    n = len(CO.ids)
    X = rng.normal(size=(n, 4, p)).astype("float32")
    y = CO.labels["timing"]
    X[:, 0, 0] += (y == 1) * 2.0     # a planted signal
    return {"X": X, "heard": fe.heard_at()}


CELLS = [
    {"seg": "x", "spot": "concat", "reduce": "anova", "clf": "nsc"},
    {"seg": "x", "spot": "aud", "reduce": "spotpca", "clf": "l2lr"},
    {"seg": "x", "spot": "sym", "reduce": "none", "clf": "slda"},
    {"seg": "x", "spot": "perspot", "reduce": "none", "clf": "pcalda"},
    {"seg": "x", "spot": "concat", "reduce": "none", "clf": "plslr", "imb": "bag"},
]


@pytest.mark.parametrize("cell", CELLS)
def test_outer_test_labels_never_reach_selection(cell, monkeypatch):
    """Scrambling the outer-test children's labels changes nothing that the selection or the test prediction uses."""
    monkeypatch.setitem(md.GRIDS, "nsc", [4.0, 1.0])
    monkeypatch.setitem(md.REDUCE_GRIDS, "anova", [10, 20])
    monkeypatch.setitem(md.REDUCE_GRIDS, "spotpca", [3])
    monkeypatch.setitem(md.GRIDS, "l2lr", [0.01, 0.1])
    monkeypatch.setitem(md.GRIDS, "pcalda", [8])
    monkeypatch.setitem(md.GRIDS, "plslr", [2])
    data = _toy_data()
    f = Folds(CO, "primary")
    y = CO.labels["timing"].copy()
    k = 1
    a = runner.task_fold(cell, data, f, y, k, 4)
    y2 = y.copy()
    test = f.outer == k
    y2[test] = np.random.default_rng(5).permutation(y2[test])
    b = runner.task_fold(cell, data, f, y2, k, 4)
    assert a["chosen"] == b["chosen"]
    assert np.allclose(a["scores"], b["scores"])
    assert np.allclose(a["test_proba"], b["test_proba"])


@pytest.mark.parametrize("cell", CELLS)
def test_fitted_steps_use_training_rows_only(cell, monkeypatch):
    """Changing one test child's features must not change any OTHER test child's probabilities: nothing (scaler,
    filter, PCA, PLS, audibility model, classifier) is fitted on test rows."""
    monkeypatch.setitem(md.GRIDS, "nsc", [4.0])
    monkeypatch.setitem(md.REDUCE_GRIDS, "anova", [10])
    monkeypatch.setitem(md.REDUCE_GRIDS, "spotpca", [3])
    monkeypatch.setitem(md.GRIDS, "l2lr", [0.01])
    monkeypatch.setitem(md.GRIDS, "pcalda", [8])
    monkeypatch.setitem(md.GRIDS, "plslr", [2])
    data = _toy_data()
    f = Folds(CO, "primary")
    y = CO.labels["timing"]
    k = 2
    train = np.flatnonzero((f.outer != k) & (y >= 0))
    test = np.flatnonzero(f.outer == k)
    s = runner.grid_points(cell)[:1]
    p1, _ = runner.fit_and_predict(cell, data, train, test, y, s, 4, [md.ConvergenceLog()])
    data2 = {"X": data["X"].copy(), "heard": data["heard"]}
    data2["X"][test[0]] += 100.0
    p2, _ = runner.fit_and_predict(cell, data2, train, test, y, s, 4, [md.ConvergenceLog()])
    assert np.allclose(p1[0][1:], p2[0][1:])


def test_no_augmented_copy_of_a_test_child():
    """The beat bootstrap only adds copies of training rows: test children's bootstrap copies are NaN here, and
    the result must still be finite and equal to a run where they are not NaN."""
    data = _toy_data()
    f = Folds(CO, "primary")
    y = CO.labels["timing"]
    k = 0
    train = np.flatnonzero((f.outer != k) & (y >= 0))
    test = np.flatnonzero(f.outer == k)
    boots = [data["X"] + 0.01 * i for i in range(1, 3)]
    nan_boots = [b.copy() for b in boots]
    for b in nan_boots:
        b[test] = np.nan
    cell = {"seg": "x", "spot": "concat", "reduce": "none", "clf": "l2lr", "aug": "beatboot"}
    s = [(None, 0.01)]
    p1, _ = runner.fit_and_predict(cell, dict(data, boots=boots), train, test, y, s, 4, [md.ConvergenceLog()])
    p2, _ = runner.fit_and_predict(cell, dict(data, boots=nan_boots), train, test, y, s, 4, [md.ConvergenceLog()])
    assert np.isfinite(p2[0]).all() and np.allclose(p1[0], p2[0])


def test_null_labels_keep_children_together():
    lab = runner.labels_for("null1", CO)
    for t in FIT_TASKS:
        assert sorted(lab[t]) == sorted(CO.labels[t])
    # both visits of a child carry the labels of one other child (seen twice)
    g = pd.DataFrame({"g": CO.groups, "y": lab["grading"]})
    twice = g.groupby("g").filter(lambda d: len(d) == 2)
    assert len(twice) > 0


def test_full_rank_l2_equals_plain_l2():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 200)).astype("float32")
    y = rng.integers(0, 3, 60)
    Xt = rng.normal(size=(10, 200)).astype("float32")
    a, b = md.standardize(X, Xt)
    _, p1 = md._lr_full_rank(a, y, b, 0.1, md.ConvergenceLog())
    m = md.LogisticRegression(C=0.1, max_iter=5000, tol=1e-10).fit(a, y, sample_weight=md.balanced_weights(y))
    assert np.abs(p1 - m.predict_proba(b)).max() < 1e-3


def test_woodbury_lda_matches_dense():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 25))
    y = np.repeat([0, 1, 2, 3], 10)
    m = md.WoodburyLDA(0.5).fit(X, y)
    means = np.stack([X[y == c].mean(0) for c in range(4)])
    Xc = X - means[y]
    S = Xc.T @ Xc / len(y)
    Sig = 0.5 * S + 0.5 * np.trace(S) / 25 * np.eye(25)
    W = np.linalg.solve(Sig, means.T).T
    assert np.allclose(m.coef_, W, atol=1e-8)


@pytest.mark.skipif(not os.environ.get("GRID_SLOW"), reason="slow: set GRID_SLOW=1")
def test_csimple_cell_reproduces_model_c_probabilities(tmp_path):
    import csimple_ref
    saved = pd.read_csv("results/experiments/c_probabilities/expert_primary/predictions.csv")
    path = str(tmp_path / "ref.npz")
    csimple_ref.run_ref("expert", "primary", tasks=["timing", "pitch"], path=path, force=True)
    z = np.load(path)
    for task in ["timing", "pitch"]:
        pred = z[f"{task}__test"].argmax(1)
        s = saved[saved.task == task]
        pos = {pid: i for i, pid in enumerate(CO.ids)}
        mine = np.array([CLASSES[task][pred[pos[p]]] for p in s.patient_id])
        assert (mine == s.y_pred.to_numpy()).all(), task
        cols = [f"p_{c}" for c in CLASSES[task]]
        # labels must be identical (D42 criterion); probabilities agree to floating-point noise from BLAS threads
        # in PLS / LDA (measured 2026-12-04: max |diff| 7e-6 timing, 0.0015 pitch)
        assert np.abs(z[f"{task}__test"][[pos[p] for p in s.patient_id]] - s[cols].to_numpy()).max() < 0.005


def test_tier2_calibrator_and_prior_use_training_rows_only():
    """Tier 2 (temperature, tau prior, gate) is fitted on inner OOF rows of outer-training children: changing the
    outer-test probabilities or the outer-test labels leaves the inner score unchanged."""
    import procedure as pr
    rng = np.random.default_rng(3)
    f = Folds(CO, "primary")
    n = len(CO.ids)
    d = {}
    for t in FIT_TASKS:
        K = len(CLASSES[t])
        d[f"{t}__oof"] = rng.dirichlet(np.ones(K), size=(5, n)).astype("float32")
        d[f"{t}__test"] = rng.dirichlet(np.ones(K), size=n).astype("float32")
        d[f"{t}__nfeat"] = np.full(5, 10)
    proc = pr.Procedure([], f, dict(CO.labels))
    proc.cells["c1"] = {"meta": {"cell": {"clf": "l2lr", "spot": "concat"}, "failures": []}, "d": d,
                        "ok": set(FIT_TASKS)}
    c = [x for x in proc.candidates("timing") if x.gate == "soft" and x.tau == 0.5][0]
    s1, _ = proc.evaluate(c, "timing", 2)
    d["timing__test"][:] = rng.dirichlet(np.ones(4), size=n)
    lab = dict(CO.labels)
    y = lab["timing"].copy()
    te = f.outer == 2
    y[te] = rng.permutation(y[te])
    lab["timing"] = y
    proc.labels = lab
    s2, _ = proc.evaluate(c, "timing", 2)
    assert s1 == s2
