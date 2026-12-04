#%%
# C-simple again, but keeping each child's class probabilities, plus one possible fix: a tuned decision rule.
#
# Why: the saved C runs kept only the final label (e.g. "Harsh"), so ROC, AUC, PR curves and calibration
# could not be computed. This file reruns the same 17 setups with the same nested cross-validation and
# saves the probabilities. With the expert heartbeat features its labels must equal the saved C-simple
# predictions exactly (checked at the end).
#
# The fix tested here, "Normal offset" (Claude): the models are trained with class weights, which push
# them to call rare murmur types more often. Whether that push is too strong or too weak is a decision-rule
# question, not a features question. So after inner cross-validation picks the setup, the same inner folds
# pick one extra number b: the model's score for "Normal" is moved by b before taking the most likely class.
# b = 0 is the original rule. Only training children are used to choose b.
#
# Run from the project root:
#   python code/analysis/model_c_probabilities.py expert primary
#   python code/analysis/model_c_probabilities.py auto primary
# Output: results/experiments/c_probabilities/<features>_<partition>/predictions.csv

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
# "expert": the experts' heartbeat marks; "auto": the old rule-based finder;
# "trained": the finder trained on the experts' marks (trained_heartbeat_finder.py), made per partition
feature_kind = sys.argv[1] if len(sys.argv) > 1 else "expert"
partition = sys.argv[2] if len(sys.argv) > 2 else "primary"
cache = {"expert": "data/interim/cycle/cycle_fefd1bf6d6e44cff",
         "auto": "data/interim/cycle/cycle_f56ebc979d56a6f8",
         "trained": "data/interim/cycle/cycle_trained_" + partition}[feature_kind]
out_folder = "results/experiments/c_probabilities/" + feature_kind + "_" + partition
os.makedirs(out_folder, exist_ok=True)
start_time = time.time()

#%%
# 1. Load the files (same as model_c_simple.py)
patients = pd.read_csv("data/processed/patients.csv")
patients = patients[patients["has_all_four_spots"]]
patients = patients.sort_values("patient_id").reset_index(drop=True)
patient_ids = patients["patient_id"].to_numpy()

recordings = pd.read_csv("data/processed/recordings.csv")
recordings = recordings[recordings["is_primary_spot"] & recordings["patient_id"].isin(patient_ids)]
recordings = recordings.reset_index(drop=True)

folder = "data/splits" if partition == "primary" else "data/splits_" + partition
outer_folds = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")
fold_ind = outer_folds.loc[patient_ids, "fold"].to_numpy()
inner_folds = pd.read_csv(folder + "/inner_folds.csv")

#%%
# 2. Features: read the saved heartbeat-cycle features (835 numbers per recording) instead of remaking them
saved = np.load(cache + ".npz")["X"]
meta = pd.read_csv(cache + ".meta.csv")
row_of = dict(zip(meta["recording_id"], range(len(meta))))
features = np.zeros((len(recordings), 835), dtype="float32")
for r in range(len(recordings)):
    features[r] = saved[row_of[recordings.loc[r, "recording_id"]]]

spots = ["AV", "PV", "TV", "MV"]
X = np.zeros((len(patient_ids), 4, 835), dtype="float32")
for i in range(len(patient_ids)):
    for s in range(4):
        rows = np.where((recordings["patient_id"] == patient_ids[i]) & (recordings["location"] == spots[s]))[0]
        if len(rows) > 0:
            X[i, s] = features[rows].mean(axis=0)
X = X.reshape(len(patient_ids), -1)

tasks = ["grading", "timing", "shape", "pitch", "quality"]
classes = {"grading": ["Normal", "Soft", "Loud"],
           "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
           "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}
labels = {}
for task in tasks:
    y = np.zeros(len(patient_ids), dtype=int) - 1
    names = patients["y_" + task + "_A"].to_numpy()
    for i in range(len(names)):
        if names[i] in classes[task]:
            y[i] = classes[task].index(names[i])
    labels[task] = y

#%%
# 3. The same 17 setups as model_c_simple.py, but each returns probabilities for every class
setups = [
    ["L2 LR", 0.0003], ["L2 LR", 0.001], ["L2 LR", 0.003], ["L2 LR", 0.01], ["L2 LR", 0.03], ["L2 LR", 0.1],
    ["L1 LR", 0.01], ["L1 LR", 0.03], ["L1 LR", 0.1], ["L1 LR", 0.3],
    ["PLS-DA + LR", 2], ["PLS-DA + LR", 4], ["PLS-DA + LR", 8], ["PLS-DA + LR", 16],
    ["PCA + LDA", 16], ["PCA + LDA", 32], ["PCA + LDA", 64],
]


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
    # Returns a (test children x all classes) table of probabilities. A class missing from training gets 0.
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


def decide(proba, b):
    # Most likely class after moving the "Normal" score by b (in log units). b = 0 is the usual rule.
    score = np.log(np.clip(proba, 1e-12, 1))
    score[:, 0] = score[:, 0] + b
    return score.argmax(axis=1)


offsets = np.arange(-3, 3.01, 0.25)

#%%
# 4. Nested cross-validation, keeping probabilities
results = []
for task in tasks:
    y = labels[task]
    n_classes = len(classes[task])
    print("Task:", task, flush=True)
    for k in range(5):
        train = (fold_ind != k) & (y >= 0)
        test = fold_ind == k
        inner = inner_folds[inner_folds["outer_fold"] == k]
        inner_true = []
        inner_proba = [[] for _ in setups]
        for j in sorted(inner["inner_fold"].unique()):
            in_val = np.isin(patient_ids, inner[inner["inner_fold"] == j]["patient_id"])
            inner_train = train & ~in_val
            inner_val = train & in_val
            inner_true.append(y[inner_val])
            for i in range(len(setups)):
                inner_proba[i].append(train_and_predict_proba(setups[i][0], setups[i][1], X[inner_train],
                                                              y[inner_train], X[inner_val], n_classes))
        inner_true = np.concatenate(inner_true)

        # pick the setup exactly as model_c_simple.py does (b = 0), ties to the earlier setup
        best_score = -1
        for i in range(len(setups)):
            score = macro_recall(inner_true, decide(np.concatenate(inner_proba[i]), 0))
            if score > best_score:
                best_score = score
                best = i
        # then pick the Normal offset b on the same inner predictions; ties go to the b closest to 0
        best_proba = np.concatenate(inner_proba[best])
        b_scores = [macro_recall(inner_true, decide(best_proba, b)) for b in offsets]
        top = np.max(b_scores)
        b_best = min([b for b, s in zip(offsets, b_scores) if s >= top - 1e-12], key=abs)

        proba = train_and_predict_proba(setups[best][0], setups[best][1], X[train], y[train], X[test], n_classes)
        pred = decide(proba, 0)
        pred_tuned = decide(proba, b_best)
        print("  fold", k, "chose", setups[best][0], setups[best][1], "inner", round(best_score, 3),
              "| offset b =", b_best, "inner", round(top, 3), flush=True)

        test_rows = np.where(test)[0]
        for r in range(len(test_rows)):
            row = test_rows[r]
            if y[row] >= 0:
                record = [patient_ids[row], task, k, classes[task][y[row]], classes[task][pred[r]],
                          classes[task][pred_tuned[r]], setups[best][0], setups[best][1], b_best,
                          best_score, top]
                record = record + list(proba[r]) + [np.nan] * (4 - n_classes)
                results.append(record)

columns = ["patient_id", "task", "fold", "y_true", "y_pred", "y_pred_offset", "method", "setting", "offset_b",
           "inner_score", "inner_score_offset", "p0", "p1", "p2", "p3"]
results = pd.DataFrame(results, columns=columns)
# name the probability columns p_<class> like the B0 files
for task in tasks:
    pick = results["task"] == task
    for c in range(len(classes[task])):
        results.loc[pick, "p_" + classes[task][c]] = results.loc[pick, "p" + str(c)]
results = results.drop(columns=["p0", "p1", "p2", "p3"])
results.to_csv(out_folder + "/predictions.csv", index=False)

#%%
# 5. Checks and scores
main_tasks = ["timing", "shape", "pitch", "quality"]
for col in ["y_pred", "y_pred_offset"]:
    scores = {t: macro_recall(results[results.task == t]["y_true"].to_numpy(),
                              results[results.task == t][col].to_numpy()) for t in tasks}
    print(col, {t: round(s, 3) for t, s in scores.items()},
          "main score", round(np.mean([scores[t] for t in main_tasks]), 3))

# Overnight run (2026-12-04): skip the check when there are no saved C-simple labels for this partition
# (e.g. rep3), instead of stopping with an error after the output is saved. Nothing else changed.
if feature_kind == "expert" and not os.path.exists("results/experiments/simple_c/" + partition + "/predictions.csv"):
    print("No saved C-simple labels for", partition, "- check skipped")
elif feature_kind == "expert":
    saved_preds = pd.read_csv("results/experiments/simple_c/" + partition + "/predictions.csv")
    both = results.merge(saved_preds, on=["patient_id", "task"], suffixes=("", "_saved"))
    print("Same labels as the saved C-simple:", np.mean(both["y_pred"] == both["y_pred_saved"]), "of", len(both))
print("minutes:", round((time.time() - start_time) / 60, 1))
