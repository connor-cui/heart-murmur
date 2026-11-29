"""Hand-checked examples for the metric code (no dataset needed)."""
import numpy as np
import pytest

from heart_murmur.support.evaluation import metrics as M

CLASSES = ["normal", "soft", "loud"]


def test_ums_hand_example():
    y = ["normal"] * 8 + ["soft"] * 2 + ["loud"] * 2
    p = ["normal"] * 7 + ["soft"] + ["soft", "normal"] + ["loud", "loud"]
    # recalls: normal 7/8, soft 1/2, loud 2/2
    assert M.ums(y, p, CLASSES) == pytest.approx((7 / 8 + 0.5 + 1.0) / 3)


def test_ums_is_not_accuracy():
    y = ["normal"] * 98 + ["soft", "loud"]
    p = ["normal"] * 100
    assert M.accuracy(y, p) == pytest.approx(0.98)
    assert M.ums(y, p, CLASSES) == pytest.approx(1 / 3)


def test_missing_class_raises():
    with pytest.raises(M.MissingClassError):
        M.ums(["normal", "soft"], ["normal", "soft"], CLASSES)


def test_unknown_prediction_raises():
    with pytest.raises(ValueError):
        M.ums(["normal", "soft", "loud"], ["normal", "soft", "banana"], CLASSES)


def test_macro_f1_perfect_and_confusion():
    y = ["normal", "soft", "loud", "loud"]
    assert M.macro_f1(y, y, CLASSES) == pytest.approx(1.0)
    cm = M.confusion(y, ["normal", "loud", "loud", "soft"], CLASSES)
    assert cm.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 1]]


def test_stratified_bootstrap_keeps_classes_and_brackets_point():
    rng = np.random.default_rng(0)
    y = np.array(["normal"] * 80 + ["soft"] * 5 + ["loud"] * 15, dtype=object)
    p = y.copy()
    flip = rng.choice(len(y), 20, replace=False)
    p[flip] = rng.choice(CLASSES, 20)
    r = M.bootstrap_metric(y, p, CLASSES, n_boot=300, seed=1)
    assert r.n_failed == 0
    assert r.lo <= r.point <= r.hi


def test_paired_diff_of_identical_models_is_zero():
    y = ["normal"] * 10 + ["soft"] * 3 + ["loud"] * 4
    p = ["normal"] * 9 + ["soft"] + ["soft"] * 2 + ["normal"] + ["loud"] * 4
    d = M.paired_bootstrap_diff(y, p, p, CLASSES, n_boot=200)
    assert d["diff"] == 0 and d["lo"] == 0 and d["hi"] == 0


def test_holm_adjustment():
    adj = M.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_paired_macro_bootstrap_identical_models_is_zero():
    import pandas as pd

    rows = pd.DataFrame({"patient_id": range(30), "y_true": ["normal", "soft", "loud"] * 10,
                         "y_pred": ["normal", "soft", "soft"] * 10})
    fa = {"t1": rows, "t2": rows}
    r = M.paired_bootstrap_macro(fa, fa, {"t1": CLASSES, "t2": CLASSES}, {p: p for p in range(30)}, n_boot=50)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0
