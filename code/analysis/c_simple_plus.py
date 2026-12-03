#%%
# D44: C-simple plus two ideas from the published CirCor papers (agents/literature/reports/
# "CirCor papers gaps methods datasets.md", ranked experiments 2 and 4). model_c_simple.py is not changed.
#
# Idea 1, more children (Elola et al. 2023 and Nogueira et al. 2026 trained on larger cohorts; our learning
# curve, D36, was still rising): CirCor has 344 children who were not recorded at all four chest spots.
# They are never tested (the test children stay the 598 four-spot records), but they can be used for
# training. 59 of them have a murmur, which adds about half again as many murmur children to learn from.
# A missing spot is filled with the training children's average for that spot.
# The project's folds already group the two visits of one child, so a child is never in training and test.
#
# Idea 2, where in systole the murmur sits (McDonald et al. 2024, the CUED team that won the 2022 Challenge,
# fit separate heart-sound models for early, mid and holosystolic murmurs): from the typical beat at each
# spot, per pitch band, the share of systolic sound energy in the first, middle and last third of systole,
# where the energy is centred, and how flat it is (holosystolic murmurs are flat). 40 numbers per spot.
#
# Everything else is the same as C-simple: same 17 setups, same nested cross-validation and folds, same
# features from the experts' heartbeat marks. Inner validation and testing use four-spot records only.
#
# Run from the project root:   python code/analysis/c_simple_plus.py <plus|extra|timing> <partition>
#   plus   = both ideas (the D44 test), extra = idea 1 only, timing = idea 2 only (explanatory)
# Output: results/experiments/c_simple_plus/<variant>_<partition>/predictions.csv

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

os.chdir("D:/Connor's_Drive/heart-murmur")
variant = sys.argv[1] if len(sys.argv) > 1 else "plus"
partition = sys.argv[2] if len(sys.argv) > 2 else "primary"
use_extra = variant in ["plus", "extra"]
use_timing = variant in ["plus", "timing"]
dry_run = os.environ.get("DRY_RUN") == "1"  # code check only: tiny menu, one fold, scores not printed
out_folder = "results/experiments/c_simple_plus/" + variant + "_" + partition
start_time = time.time()

#%%
# 1. Load the files
all_patients = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
cohort = all_patients["has_all_four_spots"].to_numpy()
if not use_extra:
    all_patients = all_patients[cohort].reset_index(drop=True)
    cohort = np.ones(len(all_patients), dtype=bool)
patient_ids = all_patients["patient_id"].to_numpy()

recordings = pd.read_csv("data/processed/recordings.csv")
recordings = recordings[recordings["is_primary_spot"] & recordings["patient_id"].isin(patient_ids)]
recordings = recordings.reset_index(drop=True)

folder = "data/splits" if partition == "primary" else "data/splits_" + partition
outer_folds = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")["fold"]
inner_folds = pd.read_csv(folder + "/inner_folds.csv")

# The fold files already place all 942 children in folds, grouped by child (CirCor "Additional ID" joins
# the two visits of one child), so a partial-spot child is left out of training whenever its group is tested.
fold_ind = outer_folds.loc[patient_ids].to_numpy()
print("children:", len(patient_ids), "| four-spot records:", cohort.sum(), "| extra (training only):",
      (~cohort).sum(), flush=True)

#%%
# 2. Features: the saved heartbeat-cycle features from the experts' marks (835 numbers per recording)
saved = np.load("data/interim/cycle/cycle_fefd1bf6d6e44cff.npz")["X"]
meta = pd.read_csv("data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv")
row_of = dict(zip(meta["recording_id"], range(len(meta))))
features = np.zeros((len(recordings), 835), dtype="float32")
for r in range(len(recordings)):
    features[r] = saved[row_of[recordings.loc[r, "recording_id"]]]

SYSTOLE = slice(3, 15)  # bins 3..14 of the 26 are systole (S1 3, systole 12, S2 3, diastole 8)


def timing_shape(v):
    # From one spot's 835 numbers: the typical beat in the "relative to S1/S2" view is numbers 208..415,
    # laid out as 8 bands x 26 bins. Per band: energy share in each third of systole, energy centre, flatness.
    rel = v[208:416].reshape(8, 26)[:, SYSTOLE]
    power = 10 ** (rel / 10)
    total = power.sum(axis=1, keepdims=True)
    thirds = np.stack([power[:, 0:4].sum(1), power[:, 4:8].sum(1), power[:, 8:12].sum(1)], axis=1) / total
    centre = (power * np.arange(12)).sum(axis=1) / total[:, 0] / 11
    flatness = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)  # 1 = perfectly even across systole
    return np.concatenate([thirds, centre[:, None], flatness[:, None]], axis=1).ravel()  # 40 numbers


spots = ["AV", "PV", "TV", "MV"]
n_per_spot = 835 + (40 if use_timing else 0)
X = np.full((len(patient_ids), 4, n_per_spot), np.nan, dtype="float32")  # NaN = spot not recorded
for i in range(len(patient_ids)):
    for s in range(4):
        rows = np.where((recordings["patient_id"] == patient_ids[i]) & (recordings["location"] == spots[s]))[0]
        if len(rows) > 0:
            v = features[rows].mean(axis=0)
            X[i, s, :835] = v
            if use_timing:
                X[i, s, 835:] = timing_shape(v)
        elif cohort[i]:
            X[i, s] = 0  # as in C-simple (does not happen for four-spot records)
X = X.reshape(len(patient_ids), -1)

tasks = ["grading", "timing", "shape", "pitch", "quality"]
classes = {"grading": ["Normal", "Soft", "Loud"],
           "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
           "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}
labels = {}
for task in tasks:
    names = all_patients["y_" + task + "_A"].to_numpy()
    labels[task] = np.array([classes[task].index(n) if n in classes[task] else -1 for n in names])

#%%
# 3. The same 17 setups as C-simple; the only change is filling missing spots before scaling
setups = [
    ["L2 LR", 0.0003], ["L2 LR", 0.001], ["L2 LR", 0.003], ["L2 LR", 0.01], ["L2 LR", 0.03], ["L2 LR", 0.1],
    ["L1 LR", 0.01], ["L1 LR", 0.03], ["L1 LR", 0.1], ["L1 LR", 0.3],
    ["PLS-DA + LR", 2], ["PLS-DA + LR", 4], ["PLS-DA + LR", 8], ["PLS-DA + LR", 16],
    ["PCA + LDA", 16], ["PCA + LDA", 32], ["PCA + LDA", 64],
]
if dry_run:
    setups = [["L2 LR", 0.01], ["PCA + LDA", 16]]


def standardize(x_train, x_test):
    # Fill a missing spot with the training children's average for it, then scale as in C-simple.
    mean = np.nanmean(x_train, axis=0, dtype="float64")
    x_train = np.where(np.isnan(x_train), mean, x_train)
    x_test = np.where(np.isnan(x_test), mean, x_test)
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1
    x_train = ((x_train - mean).astype("float32") / std).astype("float32")
    x_test = ((x_test - mean).astype("float32") / std).astype("float32")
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
        model = LinearDiscriminantAnalysis(priors=np.zeros(len(present)) + 1 / len(present))
        model.fit(x_train, y_train)
    else:
        model.fit(x_train, y_train, sample_weight=balanced_weights(y_train))
    proba[:, model.classes_] = model.predict_proba(x_test)
    return proba


def macro_recall(y_true, y_pred):
    return np.mean([np.sum((y_pred == c) & (y_true == c)) / np.sum(y_true == c) for c in np.unique(y_true)])


#%%
# 4. Nested cross-validation. Test and inner-validation children are four-spot records only.
results = []
for task in tasks:
    y = labels[task]
    n_classes = len(classes[task])
    print("Task:", task, flush=True)
    for k in range(1 if dry_run else 5):
        train = (fold_ind != k) & (y >= 0)
        test = cohort & (fold_ind == k)
        inner = inner_folds[inner_folds["outer_fold"] == k].set_index("patient_id")["inner_fold"]
        inner_of = np.array([inner.get(pid, -1) for pid in patient_ids])
        inner_true = []
        inner_proba = [[] for _ in setups]
        for j in sorted(inner.unique()):
            inner_train = train & (inner_of != j)
            inner_val = train & cohort & (inner_of == j)
            inner_true.append(y[inner_val])
            for i in range(len(setups)):
                inner_proba[i].append(train_and_predict_proba(setups[i][0], setups[i][1], X[inner_train],
                                                              y[inner_train], X[inner_val], n_classes))
        inner_true = np.concatenate(inner_true)
        best_score = -1
        for i in range(len(setups)):
            score = macro_recall(inner_true, np.concatenate(inner_proba[i]).argmax(axis=1))
            if score > best_score:
                best_score, best = score, i
        proba = train_and_predict_proba(setups[best][0], setups[best][1], X[train], y[train], X[test], n_classes)
        pred = proba.argmax(axis=1)
        if not dry_run:
            print("  fold", k, "chose", setups[best][0], setups[best][1], "inner", round(best_score, 3),
                  "| training children", train.sum(), "of which extra", (train & ~cohort).sum(), flush=True)
        test_rows = np.where(test)[0]
        for r in range(len(test_rows)):
            row = test_rows[r]
            if y[row] >= 0:
                results.append([patient_ids[row], task, k, classes[task][y[row]], classes[task][pred[r]],
                                setups[best][0], setups[best][1], best_score] + list(proba[r])
                               + [np.nan] * (4 - n_classes))

columns = ["patient_id", "task", "fold", "y_true", "y_pred", "method", "setting", "inner_score",
           "p0", "p1", "p2", "p3"]
results = pd.DataFrame(results, columns=columns)
for task in tasks:
    pick = results["task"] == task
    for c in range(len(classes[task])):
        results.loc[pick, "p_" + classes[task][c]] = results.loc[pick, "p" + str(c)]
results = results.drop(columns=["p0", "p1", "p2", "p3"])
if dry_run:
    print("dry run OK:", len(results), "test rows,", X.shape[1], "features per child,",
          np.isnan(X[cohort]).sum(), "missing values among four-spot records")
    sys.exit()
os.makedirs(out_folder, exist_ok=True)
results.to_csv(out_folder + "/predictions.csv", index=False)

#%%
# 5. Scores
main_tasks = ["timing", "shape", "pitch", "quality"]
scores = {t: macro_recall(results[results.task == t]["y_true"].to_numpy(),
                          results[results.task == t]["y_pred"].to_numpy()) for t in tasks}
print({t: round(s, 3) for t, s in scores.items()}, "main score", round(np.mean([scores[t] for t in main_tasks]), 3))
print("minutes:", round((time.time() - start_time) / 60, 1))
