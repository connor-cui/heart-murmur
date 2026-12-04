"""(Claude, overnight run) The C-simple reference cell of the D46 grid.

The model functions below are copied verbatim from code/analysis/model_c_probabilities.py (which is itself the
C-simple model of code/model_c_simple/model_c_simple.py with probabilities kept): the same 17 setups, the same
standardisation, the same class weights, the same selection (pooled inner macro recall, ties to the earlier
setup in the menu). Its outer-test predictions must equal model_c_probabilities.py's (unit test).
The output has the same layout as runner.run_cell, so the grid's selection treats it like any other cell.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, FIT_TASKS, Folds, atomic_savez  # noqa: E402

setups = [
    ["L2 LR", 0.0003], ["L2 LR", 0.001], ["L2 LR", 0.003], ["L2 LR", 0.01], ["L2 LR", 0.03], ["L2 LR", 0.1],
    ["L1 LR", 0.01], ["L1 LR", 0.03], ["L1 LR", 0.1], ["L1 LR", 0.3],
    ["PLS-DA + LR", 2], ["PLS-DA + LR", 4], ["PLS-DA + LR", 8], ["PLS-DA + LR", 16],
    ["PCA + LDA", 16], ["PCA + LDA", 32], ["PCA + LDA", 64],
]


# ---- verbatim from model_c_probabilities.py ----
def standardize(x_train, x_test):
    mean = np.mean(x_train, axis=0, dtype="float64")
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1
    x_train = x_train - mean
    x_test = x_test - mean
    x_train = (x_train.astype("float32") / std).astype("float32")
    x_test = (x_test.astype("float32") / std).astype("float32")
    return x_train, x_test


def balanced_weights(y):
    weights = np.zeros(len(y))
    n_classes = len(np.unique(y))
    for c in np.unique(y):
        weights[y == c] = len(y) / (n_classes * np.sum(y == c))
    return weights


def logistic_regression(C, l1):
    if l1:
        return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2, random_state=0)
    return LogisticRegression(C=C, max_iter=3000)


def train_and_predict_proba(name, setting, x_train, y_train, x_test, n_classes):
    present = np.unique(y_train)
    proba = np.zeros((len(x_test), n_classes))
    if len(present) == 1:
        proba[:, present[0]] = 1
        return proba
    x_train, x_test = standardize(x_train, x_test)
    if name == "L2 LR":
        model = logistic_regression(setting, l1=False)
    if name == "L1 LR":
        model = logistic_regression(setting, l1=True)
    if name == "PLS-DA + LR":
        Y = np.zeros((len(y_train), len(present)))
        for c in range(len(present)):
            Y[:, c] = y_train == present[c]
        pls = PLSRegression(n_components=setting, scale=False)
        pls.fit(x_train, Y)
        x_train = pls.transform(x_train)
        x_test = pls.transform(x_test)
        model = logistic_regression(1.0, l1=False)
    if name == "PCA + LDA":
        pca = PCA(n_components=setting, random_state=0)
        x_train = pca.fit_transform(x_train)
        x_test = pca.transform(x_test)
        equal = np.zeros(len(present)) + 1 / len(present)
        model = LinearDiscriminantAnalysis(priors=equal)
        model.fit(x_train, y_train)
    else:
        model.fit(x_train, y_train, sample_weight=balanced_weights(y_train))
    proba[:, model.classes_] = model.predict_proba(x_test)
    return proba


def macro_recall(y_true, y_pred):
    recalls = []
    for c in np.unique(y_true):
        recalls.append(np.sum((y_pred == c) & (y_true == c)) / np.sum(y_true == c))
    return np.mean(recalls)
# ---- end of the verbatim copy ----


def ref_cell(seg):
    return {"seg": seg, "clean": "none", "layout": "b8_26", "agg": "mediqr", "family": "none", "spot": "concat",
            "reduce": "none", "clf": "csimple", "imb": "cw", "aug": "none", "ens": "none"}


def run_ref(seg, partition, label_mode="real", force=False, inner_repeat=0, tasks=FIT_TASKS, path=None):
    cell = ref_cell(seg)
    path = path or runner.cell_path(cell, partition, label_mode)
    if os.path.exists(path) and not force:
        return path, "done"
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    labels = runner.labels_for(label_mode, co)
    X = fe.child_tensor(cell, partition).reshape(len(co.ids), -1)
    arrays = {}
    for task in tasks:
        y = labels[task]
        n_classes = len(CLASSES[task])
        n = len(y)
        oof_all = np.full((5, n, n_classes), np.nan, dtype="float32")
        test_all = np.full((n, n_classes), np.nan, dtype="float32")
        scores = np.full((5, len(setups)), np.nan)
        chosen = np.full(5, -1)
        ties = np.zeros(5, dtype=int)
        train_ums = np.full(5, np.nan)
        for k in range(5):
            train = (folds.outer != k) & (y >= 0)
            test = folds.outer == k
            inner = folds.inner_split(k, inner_repeat)
            oof = [np.full((n, n_classes), np.nan) for _ in setups]
            for j in range(4):
                in_val = inner == j
                inner_train = train & ~in_val
                inner_val = train & in_val
                for i in range(len(setups)):
                    oof[i][inner_val] = train_and_predict_proba(setups[i][0], setups[i][1], X[inner_train],
                                                                y[inner_train], X[inner_val], n_classes)
            # same selection as model_c_simple.py / model_c_probabilities.py (b = 0), ties to the earlier setup
            best_score = -1
            for i in range(len(setups)):
                score = macro_recall(y[train], oof[i][train].argmax(1))
                scores[k, i] = score
                if score > best_score:
                    best_score = score
                    best = i
            ties[k] = int(np.sum(scores[k] == best_score)) - 1
            chosen[k] = best
            oof_all[k] = oof[best]
            proba = train_and_predict_proba(setups[best][0], setups[best][1], X[train], y[train],
                                            np.vstack([X[test], X[train]]), n_classes)
            test_all[test] = proba[: test.sum()]
            train_ums[k] = macro_recall(y[train], proba[test.sum():].argmax(1))
        arrays.update({f"{task}__oof": oof_all, f"{task}__test": test_all, f"{task}__scores": scores,
                       f"{task}__conv": np.zeros((5, len(setups)), dtype=int), f"{task}__chosen": chosen,
                       f"{task}__ties": ties, f"{task}__train_ums": train_ums,
                       f"{task}__nfeat": np.full(5, X.shape[1])})
    arrays["meta"] = np.array(json.dumps({"cell": cell, "partition": partition, "labels": label_mode,
                                          "code": runner.CODE_VERSION, "seconds": round(time.time() - t0, 1),
                                          "failures": [], "grid": [f"{a} {b}" for a, b in setups],
                                          "convergence": "not measured (C-simple as published; D37: its saga L1 is "
                                                         "not fully converged)"}))
    atomic_savez(path, **arrays)
    return path, "ok"


if __name__ == "__main__":
    print(run_ref(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "real"))


def ref_task_fold(seg, partition, labels, task, k, repeat):
    """Inner out-of-fold probabilities of C-simple's chosen setup for one task and outer fold, on inner repeat
    `repeat` (used only by the shortlist re-score). Same code path as run_ref."""
    cell = ref_cell(seg)
    co = fe.cohort()
    folds = Folds(co, partition)
    X = fe.child_tensor(cell, partition).reshape(len(co.ids), -1)
    y = labels[task]
    n_classes = len(CLASSES[task])
    n = len(y)
    train = (folds.outer != k) & (y >= 0)
    inner = folds.inner_split(k, repeat)
    oof = [np.full((n, n_classes), np.nan) for _ in setups]
    for j in range(4):
        in_val = inner == j
        for i in range(len(setups)):
            oof[i][train & in_val] = train_and_predict_proba(setups[i][0], setups[i][1], X[train & ~in_val],
                                                             y[train & ~in_val], X[train & in_val], n_classes)
    best_score, best = -1, 0
    for i in range(len(setups)):
        score = macro_recall(y[train], oof[i][train].argmax(1))
        if score > best_score:
            best_score, best = score, i
    return oof[best]
