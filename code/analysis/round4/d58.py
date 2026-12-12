"""D58: more data and cleaner labels for the existing designs.

  MR   multi-task residual network on all 942 children. Spot-pooled features (D54's 1,671 numbers), the top 256 by
       presence F-score on the training children. For each of six tasks (timing, shape, pitch, quality, grading,
       presence) a frozen class-weighted L2 logistic regression (C = 0.01) gives base scores; one shared 64-unit
       layer (dropout 0.3) feeds per-task output layers that start at zero and are added to the base scores. A child
       adds loss only for the tasks it has a label for (missing labels are skipped, not guessed). 10 random starts,
       Adam 0.003, 300 epochs, class-weighted cross-entropy per task. Menu: weight decay {0.03, 0.1}, picked per
       outer fold by mean inner macro recall over the four main tasks. Inner folds, blocking and test children as D54.
  MRo  MR plus outside recordings on one extra head (normal vs abnormal, weight 0.2). Each recording is z-scored
       within its dataset, put on the scale of the training children's single-spot vectors, and entered as a
       one-spot child (mean = max = that vector, spot count 1). Only recordings with a 0/1 label and CirCor-likeness
       at or above the median (outside_audit2.py) are used.
  CL   C-simple with confident-learning cleaning. In each outer training set, 5-fold out-of-fold probabilities from
       a class-weighted L2 logistic regression (C = 0.01) flag a child when the most likely confident class is not
       its label (Northcutt et al. 2021 thresholds: the mean probability of each class among children labelled
       with it). Flagged children are left out of training only when their class has at least 40 training children;
       they stay in inner validation with their given label. Then C-simple's 17-setup menu and selection, unchanged.
Usage: python d58.py <partition>   writes results/experiments/round4/<partition>/d58_<arm>_<task>.npz (598 rows)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
from common import CLASSES, Folds, split_folder  # noqa: E402

torch.set_num_threads(2)
MAIN = ["timing", "shape", "pitch", "quality"]
ALL = MAIN + ["grading", "presence"]
SEEDS = 10
WDS = [0.03, 0.1]
K_OF = {t: len(CLASSES[t]) for t in ALL}
OUT_W = 0.2


def top_f(x, y, k):
    f, _ = f_classif(x, y)
    return np.argsort(-np.nan_to_num(f))[:k]


def base_scores(x_tr, y_tr, x_all, K):
    """Class-weighted L2 LR decision scores for every row; classes absent from training get -30."""
    out = np.full((len(x_all), K), -30.0)
    present = np.unique(y_tr)
    if len(present) == 1:
        out[:, present[0]] = 0
        return out
    lr = LogisticRegression(C=0.01, max_iter=3000).fit(x_tr, y_tr, sample_weight=cref.balanced_weights(y_tr))
    d = lr.decision_function(x_all)
    out[:, lr.classes_] = d if d.ndim == 2 else np.c_[-d, d] / 2
    return out


class MTNet(torch.nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.w1 = torch.nn.Parameter(torch.randn(SEEDS, d, 64) * (2 / d) ** 0.5)
        self.b1 = torch.nn.Parameter(torch.zeros(SEEDS, 1, 64))
        self.w = torch.nn.ParameterDict({t: torch.nn.Parameter(torch.zeros(SEEDS, 64, K)) for t, K in heads.items()})
        self.b = torch.nn.ParameterDict({t: torch.nn.Parameter(torch.zeros(SEEDS, 1, K)) for t, K in heads.items()})
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x):
        h = self.drop(torch.relu(x.unsqueeze(0) @ self.w1 + self.b1))
        return {t: h @ self.w[t] + self.b[t] for t in self.w}


def fit_mt(x_tr, labels_tr, x_te, wd, extra=None):
    """labels_tr: {task: labels with -1 = missing}. extra: (x_out, y_out) outside rows for the 'outside' head.
    Returns {task: averaged test probabilities} for the six CirCor tasks."""
    n = len(x_tr)
    xs = x_tr if extra is None else np.vstack([x_tr, extra[0]])
    base = {}
    for t in ALL:
        y = labels_tr[t]
        has = y >= 0
        b = base_scores(x_tr[has], y[has], np.vstack([xs, x_te]), K_OF[t])
        base[t] = torch.tensor(b, dtype=torch.float32)
    heads = dict(K_OF)
    if extra is not None:
        heads["outside"] = 2
    torch.manual_seed(0)
    net = MTNet(xs.shape[1], heads)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    xt = torch.tensor(xs, dtype=torch.float32)
    targets = []
    for t in ALL:
        y = np.r_[labels_tr[t], np.full(len(xs) - n, -1)]
        rows = np.flatnonzero(y >= 0)
        targets.append((t, torch.tensor(rows), torch.tensor(y[rows]), torch.tensor(cref.balanced_weights(y[rows]),
                                                                                  dtype=torch.float32), 1.0))
    if extra is not None:
        rows = np.arange(n, len(xs))
        targets.append(("outside", torch.tensor(rows), torch.tensor(extra[1]),
                        torch.tensor(cref.balanced_weights(extra[1]), dtype=torch.float32), OUT_W))
    m = len(xs)
    for _ in range(300):
        net.train()
        opt.zero_grad()
        out = net(xt)
        loss = 0
        for t, rows, y, w, lam in targets:
            logits = out[t][:, rows]
            if t in base:
                logits = logits + base[t][:m][rows].unsqueeze(0)
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.repeat(SEEDS),
                                                   reduction="none")
            loss = loss + lam * (ce * w.repeat(SEEDS)).sum() / (w.sum() * SEEDS)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(x_te, dtype=torch.float32))
        return {t: torch.softmax(out[t] + base[t][m:].unsqueeze(0), 2).mean(0).numpy() for t in ALL}


def labels_all(p):
    lab = {}
    for t in MAIN + ["grading"]:
        y = np.full(len(p), -1)
        for i, v in enumerate(p["y_" + t + "_A"]):
            if v in CLASSES[t]:
                y[i] = CLASSES[t].index(v)
        lab[t] = y
    lab["presence"] = np.where(lab["grading"] >= 0, (lab["grading"] > 0).astype(int), -1)
    return lab


def outside_rows():
    z = np.load("data/external/datasets/outside_features.npz")
    like = np.load("data/external/datasets/circor_likeness.npz")["likeness"]
    keep = (z["n_beats"] > 0) & (z["label"] >= 0) & np.isfinite(like)
    keep &= like >= np.median(like[np.isfinite(like)])
    X, ds, y = z["X"][keep].astype("float64"), z["dataset"][keep], z["label"][keep].astype(int)
    for d in set(ds):
        r = ds == d
        s = X[r].std(0)
        s[s < 1e-9] = 1
        X[r] = (X[r] - X[r].mean(0)) / s
    return X, y


def run_mt(partition, arm, Xp, lab, cohort, groups, outer, inner_all, spot_vecs, out_data):
    paths = {t: f"results/experiments/round4/{partition}/d58_{arm}_{t}.npz" for t in MAIN}
    if all(os.path.exists(f) for f in paths.values()):
        return
    t0 = time.time()
    n = len(cohort)
    test = {t: np.full((n, K_OF[t]), np.nan, dtype="float32") for t in ALL}
    scores = np.full((5, len(WDS)), np.nan)
    chosen = np.zeros(5, dtype=int)
    any_label = np.zeros(n, dtype=bool)
    for t in ALL:
        any_label |= lab[t] >= 0

    def fit(tr, te, wd, k):
        keep = top_f(Xp[tr & (lab["presence"] >= 0)], lab["presence"][tr & (lab["presence"] >= 0)], 256)
        x_tr, x_te = cref.standardize(Xp[tr][:, keep], Xp[te][:, keep])
        extra = None
        if out_data is not None:
            ref = spot_vecs[np.isin(np.flatnonzero(cohort), np.flatnonzero(tr))].reshape(-1, 835)
            ref = ref[np.isfinite(ref).all(1)]
            v = out_data[0] * ref.std(0) + ref.mean(0)
            pooled = np.c_[v, v, np.ones(len(v))]
            mu, sd = Xp[tr][:, keep].mean(0), Xp[tr][:, keep].std(0)
            sd[sd < 1e-12] = 1
            extra = ((pooled[:, keep] - mu) / sd, out_data[1])
        return fit_mt(x_tr, {t: lab[t][tr] for t in ALL}, x_te, wd, extra)

    for k in range(5):
        train = (outer != k) & any_label
        te = (outer == k) & cohort
        inner = inner_all[k]
        for i, wd in enumerate(WDS):
            pred = {t: np.full((n, K_OF[t]), np.nan) for t in MAIN}
            for j in range(4):
                va = train & cohort & (inner == j)
                blocked = np.isin(groups, groups[va])
                tr = train & ~va & ~(blocked & ~cohort)
                p = fit(tr, va, wd, k)
                for t in MAIN:
                    pred[t][va] = p[t]
            val = train & cohort
            scores[k, i] = np.mean([cref.macro_recall(lab[t][val & (lab[t] >= 0)],
                                                      pred[t][val & (lab[t] >= 0)].argmax(1)) for t in MAIN])
        chosen[k] = int(np.argmax(scores[k]))
        p = fit(train, te, WDS[chosen[k]], k)
        for t in ALL:
            test[t][te] = p[t]
        print(partition, arm, "fold", k, "chose wd", WDS[chosen[k]], "inner", round(float(scores[k, chosen[k]]), 3),
              "train", int(train.sum()), round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.dirname(paths[MAIN[0]]), exist_ok=True)
    meta = {"partition": partition, "arm": arm, "menu": WDS, "seconds": round(time.time() - t0, 1)}
    for t in MAIN:
        np.savez(paths[t], test=test[t][cohort], scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))


def flags(x, y, rows):
    """Confident-learning flags among `rows` (boolean), from 5-fold out-of-fold class-weighted L2 LR."""
    idx = np.flatnonzero(rows)
    yy = y[idx]
    K = int(y.max()) + 1
    prob = np.zeros((len(idx), K))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for a, b in cv.split(idx, yy):
        prob[b] = cref.train_and_predict_proba("L2 LR", 0.01, x[idx[a]], yy[a], x[idx[b]], K)
    present = np.unique(yy)
    thr = np.full(K, np.inf)
    for c in present:
        thr[c] = prob[yy == c, c].mean()
    conf = np.where(prob >= thr, prob, -1)
    best = conf.argmax(1)
    flag = (conf.max(1) >= 0) & (best != yy)
    counts = np.bincount(yy, minlength=K)
    flag &= counts[yy] >= 40
    out = np.zeros(len(y), dtype=bool)
    out[idx[flag]] = True
    return out


def run_cl(partition, task, X, co, folds):
    path = f"results/experiments/round4/{partition}/d58_CL_{task}.npz"
    if os.path.exists(path):
        return
    t0 = time.time()
    K = len(CLASSES[task])
    y = co.labels[task]
    test = np.full((len(y), K), np.nan, dtype="float32")
    scores = np.full((5, len(cref.setups)), np.nan)
    chosen = np.zeros(5, dtype=int)
    flagged = np.zeros((5, len(y)), dtype=bool)
    for k in range(5):
        train = (folds.outer != k) & (y >= 0)
        te = folds.outer == k
        flagged[k] = flags(X, y, train)
        keep = train & ~flagged[k]
        inner = folds.inner_split(k, 0)
        oof = [np.full((len(y), K), np.nan) for _ in cref.setups]
        for j in range(4):
            va = train & (inner == j)
            tr = keep & ~va
            for i, (nm, st) in enumerate(cref.setups):
                oof[i][va] = cref.train_and_predict_proba(nm, st, X[tr], y[tr], X[va], K)
        for i in range(len(cref.setups)):
            scores[k, i] = cref.macro_recall(y[train], oof[i][train].argmax(1))
        chosen[k] = int(np.argmax(scores[k]))
        nm, st = cref.setups[chosen[k]]
        test[te] = cref.train_and_predict_proba(nm, st, X[keep], y[keep], X[te], K)
        print(partition, "CL", task, "fold", k, "flagged", int(flagged[k].sum()), "of", int(train.sum()), "chose", nm, st,
              round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"partition": partition, "arm": "CL", "task": task, "seconds": round(time.time() - t0, 1)}
    np.savez(path, test=test, scores=scores, chosen=chosen, flagged=flagged, meta=np.array(json.dumps(meta)))


def main(partition):
    p = pd.read_csv("data/processed/patients.csv").sort_values("patient_id").reset_index(drop=True)
    z = np.load("results/experiments/round4/pooled_features.npz")
    assert (z["ids"] == p["patient_id"].to_numpy()).all()
    Xp = z["X"].astype("float64")
    cohort = p["has_all_four_spots"].to_numpy(dtype=bool)
    groups = p["group_id"].astype(str).to_numpy()
    outer = pd.read_csv(split_folder(partition) + "/outer_folds.csv").set_index("patient_id").loc[
        p["patient_id"], "fold"].to_numpy()
    co = fe.cohort()
    folds = Folds(co, partition)
    assert (folds.outer == outer[cohort]).all()
    lab = labels_all(p)
    for t in MAIN:
        assert (lab[t][cohort] == co.labels[t]).all()
    inner_all = []
    for k in range(5):
        inner = np.full(len(p), -1)
        inner[cohort] = folds.inner_split(k, 0)
        inner_all.append(inner)
    spot = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), 4, 835)
    run_mt(partition, "MR", Xp, lab, cohort, groups, outer, inner_all, spot, None)
    run_mt(partition, "MRo", Xp, lab, cohort, groups, outer, inner_all, spot, outside_rows())
    X = spot.reshape(len(co.ids), -1)
    for t in MAIN:
        run_cl(partition, t, X, co, folds)


if __name__ == "__main__":
    main(sys.argv[1])
