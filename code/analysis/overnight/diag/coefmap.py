"""Table 9: where C-simple (experts' marks, primary partition) puts its weight.

For each task, the setup chosen most often over the 5 outer folds in simple_c/primary/choices.csv (ties:
higher mean inner score) is refitted ONCE on all labelled four-spot children, with the same preprocessing
as code/analysis/model_c_probabilities.py (features averaged per spot, standardised on the fitting
children, balanced sample weights; PCA + LDA with equal priors). The functions below are copied from that
script (it runs on import, so it is not imported). This is a description of the fitted model, not a
test result: no child is held out.

Weight per input feature (on the standardised scale):
- L2 / L1 logistic regression: coef_ (classes x 3,340).
- PLS-DA + LR: x_rotations_ (3,340 x k) @ LR coef_.T (k x classes)  (back-projection to the inputs).
- PCA + LDA: components_.T (3,340 x k) @ LDA coef_.T (k x classes).
Importance of a feature = sum over classes of |w|. The 3,340 inputs are 4 spots (AV, PV, TV, MV) x 835;
each 835-vector is [median (2 views x 8 bands x 26 bins), IQR (same), 3 scalars], C order, views
(abs, rel), phase bins 0-2 S1, 3-14 systole, 15-17 S2, 18-25 diastole.
Outputs (primary/coefficient_maps/): coef_weights_long.csv (every feature), coef_shares.csv (share of
total |w| per spot, view, stat, band, phase), coef_<task>.png heatmaps (band x phase bin per spot,
summed over view and stat).
"""
import os

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

from registry import CLASSES, EXP, ROOT, TASKS

SPOTS = ["AV", "PV", "TV", "MV"]
VIEWS = ["abs", "rel"]
STATS = ["median", "IQR"]
PHASE = ["S1"] * 3 + ["systole"] * 12 + ["S2"] * 3 + ["diastole"] * 8


def feature_layout():
    rows = []
    for s in SPOTS:
        for st in STATS:
            for v in VIEWS:
                for b in range(8):
                    for k in range(26):
                        rows.append((s, st, v, b, k, PHASE[k]))
        for j in range(3):
            rows.append((s, "scalar", f"scalar{j}", -1, -1, "scalar"))
    return pd.DataFrame(rows, columns=["spot", "stat", "view", "band", "bin", "phase"])


# ---- copied from code/analysis/model_c_probabilities.py (expert features, primary) ----
def load_features():
    patients = pd.read_csv(f"{ROOT}/data/processed/patients.csv")
    patients = patients[patients["has_all_four_spots"]].sort_values("patient_id").reset_index(drop=True)
    patient_ids = patients["patient_id"].to_numpy()
    recordings = pd.read_csv(f"{ROOT}/data/processed/recordings.csv")
    recordings = recordings[recordings["is_primary_spot"] & recordings["patient_id"].isin(patient_ids)]
    recordings = recordings.reset_index(drop=True)
    cache = f"{ROOT}/data/interim/cycle/cycle_fefd1bf6d6e44cff"
    saved = np.load(cache + ".npz")["X"]
    meta = pd.read_csv(cache + ".meta.csv")
    row_of = dict(zip(meta["recording_id"], range(len(meta))))
    features = np.zeros((len(recordings), 835), dtype="float32")
    for r in range(len(recordings)):
        features[r] = saved[row_of[recordings.loc[r, "recording_id"]]]
    del saved
    X = np.zeros((len(patient_ids), 4, 835), dtype="float32")
    for i in range(len(patient_ids)):
        for s in range(4):
            rows = np.where((recordings["patient_id"] == patient_ids[i]) & (recordings["location"] == SPOTS[s]))[0]
            if len(rows) > 0:
                X[i, s] = features[rows].mean(axis=0)
    return patients, X.reshape(len(patient_ids), -1)


def standardize(x_train):
    mean = np.mean(x_train, axis=0, dtype="float64")
    std = np.std(x_train, axis=0, dtype="float64")
    std[std < 1e-12] = 1
    return ((x_train - mean).astype("float32") / std).astype("float32")


def balanced_weights(y):
    weights = np.zeros(len(y))
    n_classes = len(np.unique(y))
    for c in np.unique(y):
        weights[y == c] = len(y) / (n_classes * np.sum(y == c))
    return weights


def fit_weights(family, setting, x, y):
    """Fit one setup on (x, y) and return the (3,340 x classes) input-space weights."""
    x = standardize(x)
    if family in ("lr_l2", "lr_l1"):
        if family == "lr_l1":
            model = LogisticRegression(C=setting, l1_ratio=1.0, solver="saga", max_iter=1000, tol=1e-2, random_state=0)
        else:
            model = LogisticRegression(C=setting, max_iter=3000)
        model.fit(x, y, sample_weight=balanced_weights(y))
        return model.coef_.T
    if family == "pls_lr":
        present = np.unique(y)
        Y = np.stack([y == c for c in present], axis=1).astype(float)
        pls = PLSRegression(n_components=int(setting), scale=False).fit(x, Y)
        t = pls.transform(x)
        lr = LogisticRegression(C=1.0, max_iter=3000).fit(t, y, sample_weight=balanced_weights(y))
        return pls.x_rotations_ @ lr.coef_.T
    if family == "lda":
        pca = PCA(n_components=int(setting), random_state=0)
        t = pca.fit_transform(x)
        present = np.unique(y)
        lda = LinearDiscriminantAnalysis(priors=np.zeros(len(present)) + 1 / len(present)).fit(t, y)
        return pca.components_.T @ lda.coef_.T
    raise ValueError(family)


def run(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    choices = pd.read_csv(f"{EXP}/simple_c/primary/choices.csv")
    patients, X = load_features()
    layout = feature_layout()
    long_rows, share_rows = [], []
    for task in TASKS:
        ch = choices[choices["task"] == task]
        stats = ch.groupby("config").agg(n=("config", "size"), inner=("inner_val_score", "mean"))
        cfg = stats.sort_values(["n", "inner"], ascending=False).index[0]
        fam = cfg.split("[")[0]
        setting = float(cfg.split("=")[1].rstrip("]"))
        names = patients[f"y_{task}_A"].to_numpy()
        keep = np.isin(names, CLASSES[task])
        y = np.array([CLASSES[task].index(n) for n in names[keep]])
        w = fit_weights(fam, setting, X[keep], y)
        imp = np.abs(w).sum(axis=1)
        d = layout.copy()
        d["importance"] = imp
        d["task"] = task
        d["config"] = cfg
        d["folds_chosen"] = int(stats.loc[cfg, "n"])
        long_rows.append(d)
        total = imp.sum()
        for col in ["spot", "view", "stat", "band", "phase"]:
            for lev, v in d.groupby(col)["importance"].sum().items():
                share_rows.append({"task": task, "config": cfg, "grouping": col, "level": lev, "share": v / total})
        # heatmap: per spot, band x phase bin, summed over views and stats (scalars left out)
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
        grid = d[d["stat"] != "scalar"].groupby(["spot", "band", "bin"])["importance"].sum()
        vmax = grid.max()
        for a, s in enumerate(SPOTS):
            m = grid.loc[s].unstack("bin").reindex(index=range(8), columns=range(26)).to_numpy()
            im = axes[a].imshow(m, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=vmax)
            axes[a].set_title(f"{s}  ({d.loc[d.spot == s, 'importance'].sum() / total:.0%} of |w|)", fontsize=9)
            for x in [2.5, 14.5, 17.5]:
                axes[a].axvline(x, color="white", lw=0.8)
            axes[a].set_xticks([1, 8.5, 16, 21.5])
            axes[a].set_xticklabels(["S1", "systole", "S2", "diastole"], fontsize=7)
            axes[a].set_xlabel("phase bin", fontsize=7)
        axes[0].set_ylabel("band (0 = lowest)", fontsize=8)
        fig.colorbar(im, ax=axes, shrink=0.8, label="sum |w| (abs+rel, median+IQR)")
        fig.suptitle(f"C-simple, experts' marks, primary: {task}, {cfg} refitted on all labelled children", fontsize=9)
        fig.savefig(f"{out_dir}/coef_{task}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(f"  coefficient map {task}: {cfg} (chosen in {int(stats.loc[cfg, 'n'])} of 5 folds)", flush=True)
    pd.concat(long_rows).to_csv(f"{out_dir}/coef_weights_long.csv", index=False)
    pd.DataFrame(share_rows).to_csv(f"{out_dir}/coef_shares.csv", index=False)
