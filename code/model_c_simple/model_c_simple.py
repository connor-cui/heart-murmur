#%%
# Connor Cui's heart murmur project: model C-simple, the whole model in one file (D39, D41)
#
# What it does, top to bottom:
#   1. Load the files: heart-sound recordings, the experts' heartbeat marks, labels and folds
#   2. Make the features: clean each recording, cut it into heartbeats, measure loudness per pitch band
#      and per part of the heartbeat (835 numbers per recording, 3,340 per child)
#   3. Nested cross validation over 4 methods, for each murmur task:
#      L2 logistic regression, L1 logistic regression, PLS-DA + logistic regression, PCA + LDA
#   4. Results: macro recall per task, the main score, and which method was picked
#
# Every main method is labelled:
#   (Connor's)  my method, or one from my CS4320 class (the file it came from is named)
#   (Claude)    added by Claude for this project, with the reason
#
# Run it with the project's Python, heart-murmur/.venv (about 30 minutes):
#   .venv/Scripts/python.exe code/model_c_simple/model_c_simple.py

# Import libraries
import os
import numpy as np
import pandas as pd
import soundfile as sf                               # reads the .wav sound files
from scipy.signal import butter, sosfiltfilt, stft  # the 20 Hz filter and the time-frequency transform
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

# Work from the project folder, so the data paths below are found wherever this file is run from
os.chdir(r"D:\Connor's_Drive\heart-murmur")

# The children were split into 5 folds in three different ways: "primary", "rep1" and "rep2"
partition = "primary"


#%%
# 1. Load the files

# One row per patient record, with the labels for every task. Keep children recorded at all four spots.
patients = pd.read_csv("data/processed/patients.csv")
patients = patients[patients["has_all_four_spots"]]
patients = patients.sort_values("patient_id").reset_index(drop=True)
patient_ids = patients["patient_id"].to_numpy()

# One row per recording: which patient, which chest spot, where the sound file and the marks file are
recordings = pd.read_csv("data/processed/recordings.csv")
recordings = recordings[recordings["is_primary_spot"] & recordings["patient_id"].isin(patient_ids)]
recordings = recordings.reset_index(drop=True)

# Which outer fold (0-4) each patient is in, and the inner folds inside each outer fold
if partition == "primary":
    folder = "data/splits"
else:
    folder = "data/splits_" + partition
outer_folds = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")
fold_ind = outer_folds.loc[patient_ids, "fold"].to_numpy()
inner_folds = pd.read_csv(folder + "/inner_folds.csv")

print("Patients:", len(patient_ids), " Recordings:", len(recordings))


#%%
# 2. Make the features
# (Claude) Every method in this section. It is signal processing, not machine learning: the class files
# start from a table of numbers (iris, mpg, breast cancer, MNIST), but here we start from sound. scipy does
# the filtering and the time-frequency transform, because scikit-learn has no tools for audio.

# 8 pitch bands (Hz), and how many time slices each part of the heartbeat is cut into (26 in total)
bands = [[25, 80], [80, 150], [150, 250], [250, 400], [400, 600], [600, 900], [900, 1400], [1400, 2000]]
phases = ["S1", "systole", "S2", "diastole"]
bins = {"S1": 3, "systole": 12, "S2": 3, "diastole": 8}


def band_loudness(x, fs):
    # (Claude) Frequency cleaner and loudness per pitch band.
    # Frequency cleaning: remove rumble below 20 Hz (body movement, stethoscope handling).
    # sosfiltfilt runs the filter forward and backward, so sounds are not shifted in time.
    x = sosfiltfilt(butter(4, 20.0, btype="high", fs=fs, output="sos"), x)

    # Scale so the loudest point is 1 (removes differences in how hard the stethoscope was pressed)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak

    # Cut the sound into 40 ms windows every 5 ms, and find how much of each frequency is in each window
    f, t, Z = stft(x, fs=fs, nperseg=160, noverlap=140, boundary=None, padded=False)
    power = np.abs(Z) ** 2

    # Add up the power inside each pitch band, then convert to decibels (how loudness is heard)
    E = np.zeros((len(bands), len(t)))
    for b in range(len(bands)):
        low = bands[b][0]
        high = bands[b][1]
        E[b] = power[(f >= low) & (f < high)].sum(axis=0)
    return t, 10 * np.log10(E + 1e-10)


def heartbeats(marks):
    # (Claude) Heartbeat finder. It does not listen for heartbeats: the dataset comes with a file per
    # recording where cardiologists marked where each S1, systole, S2 and diastole starts and ends.
    # This just groups those marks into whole heartbeats.
    # The experts' file marks each stretch of sound as S1, systole, S2 or diastole (1-4).
    # A full heartbeat is four marks in a row, in that order, with no gap between them.
    marks = marks[marks["label"].isin([1, 2, 3, 4])]
    start = marks["start"].to_numpy()
    end = marks["end"].to_numpy()
    label = marks["label"].to_numpy()

    beats = []
    for i in range(len(label) - 3):
        if list(label[i:i + 4]) != [1, 2, 3, 4]:
            continue
        if not np.allclose(start[i + 1:i + 4], end[i:i + 3], atol=0.03):
            continue  # a gap inside the beat
        beat = {}
        for p in range(4):
            beat[phases[p]] = (float(start[i + p]), float(end[i + p]))
        beats.append(beat)
    return beats


def plausible(beat):
    # (Claude) Beat checker.
    # Drop beats with impossible timings (likely a marking mistake)
    systole = beat["systole"][1] - beat["systole"][0]
    diastole = beat["diastole"][1] - beat["diastole"][0]
    return 0.05 <= systole <= 0.6 and 0.05 <= diastole <= 1.6


def slice_phase(t, E, start, end, n):
    # (Claude) Heartbeat slicer.
    # Split one part of the beat into n equal slices and average the loudness in each.
    # Slices stretch with the beat, so slice 6 of systole means "the middle of systole" at any heart rate.
    edges = np.linspace(start, end, n + 1)
    out = np.zeros((E.shape[0], n))
    for i in range(n):
        inside = (t >= edges[i]) & (t < edges[i + 1])
        if inside.any():
            out[:, i] = E[:, inside].mean(axis=1)
        else:  # slice shorter than one window: use the nearest window
            middle = 0.5 * (edges[i] + edges[i + 1])
            out[:, i] = E[:, np.argmin(np.abs(t - middle))]
    return out


def recording_features(x, fs, beats):
    # (Claude) Turns one recording into its 835 numbers: typical beat (median), how much beats vary (IQR),
    # and 3 extra numbers.
    t, E = band_loudness(x, fs)

    grids = []
    for beat in beats:
        if not plausible(beat) or beat["S1"][0] < t[0] or beat["diastole"][1] > t[-1]:
            continue
        # One beat becomes an 8 bands x 26 slices grid of loudness
        parts = []
        for p in phases:
            parts.append(slice_phase(t, E, beat[p][0], beat[p][1], bins[p]))
        absolute = np.concatenate(parts, axis=1)
        # Average loudness of the two heart sounds (S1 "lub" and S2 "dub") in each band
        heart_sounds = np.concatenate([parts[0], parts[2]], axis=1).mean(axis=1, keepdims=True)
        # Two views: absolute loudness, and loudness compared with this beat's heart sounds
        grids.append(np.stack([absolute, absolute - heart_sounds]))

    if len(grids) == 0:
        return np.zeros(835, dtype="float32")
    grids = np.array(grids)

    # Summarise all beats: the median is the typical beat, the IQR (75th - 25th percentile) is how much
    # the beats vary
    q25, median, q75 = np.percentile(grids, [25, 50, 75], axis=0)

    # Three extra numbers: how many beats, typical beat length, and what share of the beat is systole
    lengths = []
    systole_shares = []
    for b in beats:
        if plausible(b):
            length = b["diastole"][1] - b["S1"][0]
            lengths.append(length)
            systole_shares.append((b["systole"][1] - b["systole"][0]) / max(1e-6, length))
    extra = [np.log1p(len(grids)), float(np.median(lengths)), float(np.median(systole_shares))]

    return np.concatenate([median.ravel(), (q75 - q25).ravel(), extra]).astype("float32")


features = np.zeros((len(recordings), 835), dtype="float32")
for r in range(len(recordings)):
    x, fs = sf.read(recordings.loc[r, "wav_relpath"], dtype="float32")
    marks = pd.read_csv(recordings.loc[r, "tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
    features[r] = recording_features(x, fs, heartbeats(marks))
    if r % 500 == 0:
        print("  features made for", r, "of", len(recordings), "recordings")


#%%
# One row per child: the four chest spots side by side (4 x 835 = 3,340 numbers)
# (Claude) Joining the four spots into one row.

spots = ["AV", "PV", "TV", "MV"]
X = np.zeros((len(patient_ids), 4, 835), dtype="float32")

for i in range(len(patient_ids)):
    for s in range(4):
        # this patient's recordings at this spot (if a spot was recorded twice, average them)
        same_patient = recordings["patient_id"] == patient_ids[i]
        same_spot = recordings["location"] == spots[s]
        rows = np.where(same_patient & same_spot)[0]
        if len(rows) > 0:
            X[i, s] = features[rows].mean(axis=0)

X = X.reshape(len(patient_ids), -1)
print("Numbers per child:", X.shape[1])


#%%
# The labels. Each task's classes, in order; class 0 is always "Normal" (no murmur)

tasks = ["grading", "timing", "shape", "pitch", "quality"]
classes = {
    "grading": ["Normal", "Soft", "Loud"],
    "timing": ["Normal", "Early", "Mid", "Holo"],
    "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
    "pitch": ["Normal", "Low", "Medium", "High"],
    "quality": ["Normal", "Blowing", "Harsh"],
}

# Turn each label into a number (0, 1, 2, ...). -1 means "no label" (left out for that task)
labels = {}
for task in tasks:
    y = np.zeros(len(patient_ids), dtype=int) - 1
    names = patients["y_" + task + "_A"].to_numpy()
    for i in range(len(names)):
        if names[i] in classes[task]:
            y[i] = classes[task].index(names[i])
    labels[task] = y


#%%
# 3. The methods and settings to choose from
# Name, setting (C for logistic regression, number of components for PLS-DA and PCA)
# Same order as model C's menu: when two score exactly the same, the earlier one wins.

setups = [
    ["L2 LR", 0.0003], ["L2 LR", 0.001], ["L2 LR", 0.003], ["L2 LR", 0.01], ["L2 LR", 0.03], ["L2 LR", 0.1],
    ["L1 LR", 0.01], ["L1 LR", 0.03], ["L1 LR", 0.1], ["L1 LR", 0.3],
    ["PLS-DA + LR", 2], ["PLS-DA + LR", 4], ["PLS-DA + LR", 8], ["PLS-DA + LR", 16],
    ["PCA + LDA", 16], ["PCA + LDA", 32], ["PCA + LDA", 64],
]


def standardize(x_train, x_test):
    # (Connor's) ZMUV, the same steps as my P3: (x - mean) / std, using the training children only
    mean = np.mean(x_train, axis=0, dtype="float64")
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1  # a feature that never changes is left as it is

    x_train = x_train - mean
    x_test = x_test - mean
    # the features are stored as float32 (smaller numbers), so round back to float32 after each step
    x_train = (x_train.astype("float32") / std).astype("float32")
    x_test = (x_test.astype("float32") / std).astype("float32")
    return x_train, x_test


def balanced_weights(y):
    # (Claude) Class weights: each child's mistakes count 1 / (how common its class is).
    # "Normal" has 465 children and some murmur types about 13, so without this the model could ignore the
    # rare types. With it, every class adds up to the same total weight.
    weights = np.zeros(len(y))
    n_classes = len(np.unique(y))
    for c in np.unique(y):
        weights[y == c] = len(y) / (n_classes * np.sum(y == c))
    return weights


def logistic_regression(C, l1):
    # (Connor's) Logistic regression with an L1 or L2 penalty, from my P3 (h() and gradient_descent()).
    # (Claude) Running it with scikit-learn's plain LogisticRegression instead of my gradient descent: my
    #         version only separates 2 classes, and these tasks have 3 or 4.
    # Smaller C = stronger penalty on big weights. L1 sets most weights to exactly 0.
    if l1:
        # L1 needs a different solver ("saga"); tol and max_iter make it stop in a reasonable time
        return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2, random_state=0)
    return LogisticRegression(C=C, max_iter=3000)


def train_and_predict(name, setting, x_train, y_train, x_test):
    # A training set with only one class can only predict that class
    present = np.unique(y_train)
    if len(present) == 1:
        return np.zeros(len(x_test), dtype=int) + present[0]

    x_train, x_test = standardize(x_train, x_test)

    if name == "L2 LR":
        model = logistic_regression(setting, l1=False)

    if name == "L1 LR":
        model = logistic_regression(setting, l1=True)

    if name == "PLS-DA + LR":
        # (Connor's, lightly) PLS-DA: PLSRegression is imported in my LDA + Gradient Descent lab, but none of
        # my files actually use it. scikit-learn's version, in its simplest form.
        # One-hot labels (Harsh becomes [0, 0, 1]), then the directions that line up best with them
        Y = np.zeros((len(y_train), len(present)))
        for c in range(len(present)):
            Y[:, c] = y_train == present[c]
        pls = PLSRegression(n_components=setting, scale=False)
        pls.fit(x_train, Y)
        x_train = pls.transform(x_train)
        x_test = pls.transform(x_test)
        model = logistic_regression(1.0, l1=False)

    if name == "PCA + LDA":
        # (Connor's) PCA and LDA, both scikit-learn, as in my P3 ("PCA 10 + LDA").
        # In P3, LDA squashed the data and logistic regression decided; here LDA decides itself.
        # (Claude) random_state=0: with this much data PCA uses a fast method that starts from random
        #         numbers, so fixing the seed makes every run give the same answer.
        pca = PCA(n_components=setting, random_state=0)
        x_train = pca.fit_transform(x_train)
        x_test = pca.transform(x_test)
        # (Claude) Equal class chances: by default LDA assumes each class is as likely as it was in
        #         training (80% "Normal"), so it leans toward "Normal". Equal chances is LDA's version of
        #         the class weights above.
        equal = np.zeros(len(present)) + 1 / len(present)
        model = LinearDiscriminantAnalysis(priors=equal)
        model.fit(x_train, y_train)
        return model.predict(x_test)

    model.fit(x_train, y_train, sample_weight=balanced_weights(y_train))
    return model.predict(x_test)


def macro_recall(y_true, y_pred):
    # (Connor's) Average recall (macro recall): recall = tp / (tp + fn) for each class, as in my P3, then the
    # average over the classes, so a model that always says "Normal" scores badly.
    recalls = []
    for c in np.unique(y_true):
        tp = np.sum((y_pred == c) & (y_true == c))
        fn = np.sum((y_pred != c) & (y_true == c))
        recalls.append(tp / (tp + fn))
    return np.mean(recalls)


#%%
# Nested cross validation
# (Connor's) k-fold cross validation, from my P1 and P3 (train = fold_ind != i, test = fold_ind == i).
# (Claude) the inner folds (nested cross validation). P3 picked the best model on the same folds it
#         reported, and my P3 report says that "can make the winning score optimistic" and that "nested
#         cross-validation is needed". This is that: the outer test fold is never used to choose.

results = []

for task in tasks:
    y = labels[task]
    print()
    print("Task:", task)

    for k in range(5):
        # Outer training children: everyone not in fold k who has a label for this task
        train = (fold_ind != k) & (y >= 0)
        test = fold_ind == k

        # Inner folds: try every setup on the training children only
        inner = inner_folds[inner_folds["outer_fold"] == k]
        y_true_inner = []
        y_pred_inner = []
        for i in range(len(setups)):
            y_true_inner.append([])
            y_pred_inner.append([])

        for j in sorted(inner["inner_fold"].unique()):
            val_ids = inner[inner["inner_fold"] == j]["patient_id"]
            in_val = np.isin(patient_ids, val_ids)
            inner_train = train & ~in_val
            inner_val = train & in_val

            for i in range(len(setups)):
                name = setups[i][0]
                setting = setups[i][1]
                pred = train_and_predict(name, setting, X[inner_train], y[inner_train], X[inner_val])
                y_true_inner[i].append(y[inner_val])
                y_pred_inner[i].append(pred)

        # Score each setup on all 4 inner folds together, and keep the best
        best_score = -1
        for i in range(len(setups)):
            score = macro_recall(np.concatenate(y_true_inner[i]), np.concatenate(y_pred_inner[i]))
            if score > best_score:
                best_score = score
                best = i

        # Retrain the best setup on all training children, then predict the test fold once
        name = setups[best][0]
        setting = setups[best][1]
        pred = train_and_predict(name, setting, X[train], y[train], X[test])
        print("  fold", k, "chose", name, setting, " inner score", round(best_score, 3))

        test_rows = np.where(test)[0]
        for r in range(len(test_rows)):
            row = test_rows[r]
            if y[row] >= 0:  # only children who have a label for this task
                results.append([patient_ids[row], task, k, classes[task][y[row]], classes[task][pred[r]],
                                name, setting])

results = pd.DataFrame(results, columns=["patient_id", "task", "fold", "y_true", "y_pred", "method", "setting"])
results.to_csv("results/experiments/simple_c/" + partition + "/predictions_one_file.csv", index=False)


#%%
# 4. Results
# Main score: the average macro recall over timing, shape, pitch and quality (grading is reported separately)

main_tasks = ["pitch", "quality", "shape", "timing"]
scores = []
print()
for task in tasks:
    r = results[results["task"] == task]
    y_true = np.array([classes[task].index(v) for v in r["y_true"]])
    y_pred = np.array([classes[task].index(v) for v in r["y_pred"]])
    score = macro_recall(y_true, y_pred)
    print(task, "macro recall:", round(score, 3))
    if task in main_tasks:
        scores.append(score)
print()
print("Main score (average macro recall of the 4 tasks):", round(np.mean(scores), 3))

# Which method nested cross validation picked, per task (5 outer folds each)
print()
print("Methods chosen:")
for task in tasks:
    picks = results[results["task"] == task].groupby("fold")["method"].first()
    print(" ", task, picks.value_counts().to_dict())
