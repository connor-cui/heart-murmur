"""D57: three designs from the research report "Feature reduction networks and missing labels".

  R    residual on a linear model: the top-k ANOVA F-score features (fitted on the training children), a frozen
       class-weighted L2 logistic regression (C = 0.01) on them, plus a one-hidden-layer network (32 units,
       dropout 0.3) whose output starts at zero and is added to the logistic regression's scores. So training starts
       exactly at the linear answer and moves only as far as weight decay allows. 10 random starts averaged.
       Menu: k in {128, 256} x weight decay {0.03, 0.1}. Class-weighted cross-entropy, Adam 0.003, 300 epochs.
  T    TabICL (defaults, random_state 0, CPU; installed 2026-12-06) on every child (Normal included), fed the top 100
       F-score features fitted on the training children. Trained without class weights, so its probabilities are
       divided by the training class shares (logit adjustment, tau = 1) and renormalised. No menu, no inner loop.
  P1c  D56's P1 with the per-spot PCA fitted on the training children's spot vectors instead of the outside
       recordings: the control that separates "outside data" from "per-spot PCA design" in P1 - N1.
R and P1c are chosen per outer fold by pooled inner macro recall (ties to the earlier setup), exactly as C-simple;
their inner out-of-fold probabilities for the chosen setup are saved (key oof) for later blends.
Usage: python d57.py <partition>   writes results/experiments/round4/<partition>/d57_<arm>_<task>.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression

ROOT = "D:/Connor's_Drive/heart-murmur"
sys.path.insert(0, f"{ROOT}/code/analysis/round4")
import d55  # noqa: E402  (working directory, torch threads, shared pieces)

cref, fe, CLASSES, Folds = d55.cref, d55.fe, d55.CLASSES, d55.Folds
TASKS = d55.TASKS
RSEEDS = 10
MENUS = {"R": [(k, wd) for k in [128, 256] for wd in [0.03, 0.1]],
         "P1c": [(k, wd) for k in [8, 16] for wd in [1e-3, 1e-2]],
         "T": [(100, None)]}


def top_f(x_tr, y_tr, k):
    f, _ = f_classif(x_tr, y_tr)
    return np.argsort(-np.nan_to_num(f))[:k]


def train(net, inputs, y, K, wd, epochs, S, params=None):
    w = torch.tensor(cref.balanced_weights(y), dtype=torch.float32)
    yt = torch.tensor(y)
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        logits = net(*inputs)
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, K), yt.repeat(S), reduction="none")
        ((ce * w.repeat(S)).sum() / w.sum()).backward()
        opt.step()


def fit_predict(arm, setup, x_tr, y_tr, x_te, K):
    present = np.unique(y_tr)
    if len(present) == 1:
        p = np.zeros((len(x_te), K))
        p[:, present[0]] = 1
        return p
    x_tr, x_te = cref.standardize(x_tr, x_te)
    k, wd = setup
    if arm == "T":
        from tabicl import TabICLClassifier
        keep = top_f(x_tr, y_tr, k)
        clf = TabICLClassifier(random_state=0, device="cpu").fit(x_tr[:, keep], y_tr)
        p = np.zeros((len(x_te), K))
        p[:, np.asarray(clf.classes_, dtype=int)] = clf.predict_proba(x_te[:, keep])
        prior = np.bincount(y_tr, minlength=K) / len(y_tr)
        p = np.where(prior > 0, p / np.maximum(prior, 1e-12), 0)
        return p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    if arm == "P1c":
        spots_tr = x_tr.reshape(-1, 835)
        pca = PCA(n_components=k, random_state=0).fit(spots_tr)
        proj = lambda a: pca.transform(a.reshape(-1, 835)).reshape(len(a), -1)  # noqa: E731
        z_tr, z_te = proj(x_tr), proj(x_te)
        s = z_tr.std(0)
        s[s < 1e-12] = 1
        z_tr, z_te = torch.tensor(z_tr / s, dtype=torch.float32), torch.tensor(z_te / s, dtype=torch.float32)
        torch.manual_seed(0)
        net = d55.MLP(z_tr.shape[1], K)
        train(net, [z_tr], y_tr, K, wd, d55.EPOCHS["N1"], d55.SEEDS)
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(z_te), 2).mean(0).numpy()
    # R: frozen linear scores + zero-initialised residual network
    keep = top_f(x_tr, y_tr, k)
    a_tr, a_te = x_tr[:, keep], x_te[:, keep]
    lr = LogisticRegression(C=0.01, max_iter=3000)
    lr.fit(a_tr, y_tr, sample_weight=cref.balanced_weights(y_tr))
    base = np.full((len(a_tr), K), -30.0), np.full((len(a_te), K), -30.0)
    cls = np.asarray(lr.classes_, dtype=int)
    for b, a in zip(base, (a_tr, a_te)):
        b[:, cls] = lr.decision_function(a) if len(cls) > 2 else np.c_[-lr.decision_function(a), lr.decision_function(a)] / 2
    torch.manual_seed(0)
    mlp = d55.MLP(len(keep), K, S=RSEEDS)
    with torch.no_grad():
        mlp.w2.zero_()
        mlp.b2.zero_()

    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = mlp

        def forward(self, x, b):
            return b.unsqueeze(0) + self.mlp(x)

    net = Residual()
    t_tr = [torch.tensor(a_tr, dtype=torch.float32), torch.tensor(base[0], dtype=torch.float32)]
    t_te = [torch.tensor(a_te, dtype=torch.float32), torch.tensor(base[1], dtype=torch.float32)]
    train(net, t_tr, y_tr, K, wd, 300, RSEEDS)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(*t_te), 2).mean(0).numpy()


def run(partition, arm, task, X, co, folds):
    path = f"results/experiments/round4/{partition}/d57_{arm}_{task}.npz"
    if os.path.exists(path):
        return
    t0 = time.time()
    K = len(CLASSES[task])
    y = co.labels[task]
    menu = MENUS[arm]
    test = np.full((len(y), K), np.nan, dtype="float32")
    oof_chosen = np.full((5, len(y), K), np.nan, dtype="float32")
    scores = np.full((5, len(menu)), np.nan)
    chosen = np.zeros(5, dtype=int)
    for k in range(5):
        train_rows = (folds.outer != k) & (y >= 0)
        te = folds.outer == k
        if len(menu) > 1:
            inner = folds.inner_split(k, 0)
            oof = [np.full((len(y), K), np.nan) for _ in menu]
            for j in range(4):
                va = train_rows & (inner == j)
                tr = train_rows & ~va
                for i, st in enumerate(menu):
                    oof[i][va] = fit_predict(arm, st, X[tr], y[tr], X[va], K)
            for i in range(len(menu)):
                scores[k, i] = cref.macro_recall(y[train_rows], oof[i][train_rows].argmax(1))
            chosen[k] = int(np.argmax(scores[k]))
            oof_chosen[k] = oof[chosen[k]]
        test[te] = fit_predict(arm, menu[chosen[k]], X[train_rows], y[train_rows], X[te], K)
        print(partition, arm, task, "fold", k, "chose", menu[chosen[k]], "inner", round(float(scores[k, chosen[k]]), 3),
              round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"partition": partition, "arm": arm, "task": task, "menu": menu, "seconds": round(time.time() - t0, 1)}
    np.savez(path, test=test, oof=oof_chosen, scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))


def main(partition):
    co = fe.cohort()
    X = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), -1)
    folds = Folds(co, partition)
    for arm in ["T", "R", "P1c"]:
        for task in TASKS:
            run(partition, arm, task, X, co, folds)


if __name__ == "__main__":
    main(sys.argv[1])
