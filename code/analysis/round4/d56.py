"""D56: the D55 networks with a head start from about 6,800 outside recordings (no CirCor labels used to pretrain).

Outside data: data/external/datasets/outside_features.npz (outside_features.py): C-simple's 835 numbers per recording
for PhysioNet 2016, ZCHSound, PASCAL, Yaseen and BMD-HS. Recordings with no heartbeat found are left out. Each
dataset is z-scored on its own (different stethoscopes and sample rates).
  P2  N2's 1-D CNN, but its two convolution layers start from weights pretrained on the outside recordings: one
      binary head per outside dataset (abnormal / murmur vs normal; recordings without a label are skipped),
      class-weighted within each dataset, 150 full-batch epochs, Adam 0.003, weight decay 0.001, 5 random starts
      (one pretrained encoder per start). Fine-tuning on each CirCor task is then exactly N2 (same menu, epochs,
      learning rate and selection); only the starting weights differ.
  P1  N1's small network on a PCA reduction learned from the outside recordings: one PCA per spot vector (835
      numbers), fitted once on the z-scored outside recordings, k components per spot, the 4 spots side by side.
      Menu: k in {8, 16} x weight decay {0.001, 0.01}. The CirCor spot vectors are z-scored on the training
      children before projection; the rest is N1 (32 hidden units, dropout 0.3, 300 epochs, 5 starts).
Usage: python d56.py pretrain | <partition>   (writes results/experiments/round4/<partition>/d56_<arm>_<task>.npz)
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.decomposition import PCA

ROOT = "D:/Connor's_Drive/heart-murmur"
sys.path.insert(0, f"{ROOT}/code/analysis/round4")
import d55  # noqa: E402  (sets the working directory, torch threads and the shared pieces)

cref, fe, CLASSES, Folds, SEEDS = d55.cref, d55.fe, d55.CLASSES, d55.Folds, d55.SEEDS
TASKS = d55.TASKS
OUT = f"{ROOT}/data/external/datasets"
ENC = f"{OUT}/d56_encoder.pt"
PCA_FILE = f"{OUT}/d56_pca.npz"
MENUS = {"P1": [(k, wd) for k in [8, 16] for wd in [1e-3, 1e-2]], "P2": d55.MENUS["N2"]}


def outside():
    z = np.load(f"{OUT}/outside_features.npz")
    keep = z["n_beats"] > 0
    X, ds, lab = z["X"][keep].astype("float64"), z["dataset"][keep], z["label"][keep]
    for d in np.unique(ds):
        r = ds == d
        sd = X[r].std(0)
        sd[sd < 1e-12] = 1
        X[r] = (X[r] - X[r].mean(0)) / sd
    return X.astype("float32"), ds, lab


def recording_image(v):
    """(n, 835) -> (n, 32, 26) band rows and (n, 3) extras, the same layout as d55.to_image."""
    img = np.concatenate([v[:, :416].reshape(len(v), 2, 8, 26), v[:, 416:832].reshape(len(v), 2, 8, 26)], axis=1)
    return img.reshape(len(v), 32, 26), v[:, 832:]


def pretrain():
    X, ds, lab = outside()
    names = sorted(np.unique(ds))
    D = len(names)
    di = np.array([names.index(d) for d in ds])
    use = lab >= 0
    w = np.zeros(len(lab))
    for d in range(D):                     # class-weighted within each dataset, each dataset weighs the same
        for c in (0, 1):
            r = use & (di == d) & (lab == c)
            w[r] = 1.0 / (2 * D * max(1, r.sum()))
    img, extra = (torch.tensor(a, dtype=torch.float32) for a in recording_image(X[use]))
    y, dsel, wt = torch.tensor(lab[use], dtype=torch.float32), torch.tensor(di[use]), torch.tensor(w[use], dtype=torch.float32)
    torch.manual_seed(0)
    net = d55.SpotCNN(8, 2)                # only .conv is kept; heads below
    c = net.c
    head_w = torch.nn.Parameter(torch.randn(SEEDS, c * 6 + 3, D) / (c * 6 + 3) ** 0.5)
    head_b = torch.nn.Parameter(torch.zeros(SEEDS, 1, D))
    opt = torch.optim.Adam(list(net.conv.parameters()) + [head_w, head_b], lr=3e-3, weight_decay=1e-3)
    n = len(y)
    t0 = time.time()
    for ep in range(150):
        opt.zero_grad()
        z = net.conv(img.repeat(1, SEEDS, 1)).reshape(n, SEEDS, c * 6).permute(1, 0, 2)
        z = torch.cat([z, extra.unsqueeze(0).expand(SEEDS, n, 3)], 2)
        logit = torch.baddbmm(head_b, net.drop(z), head_w).gather(2, dsel.view(1, n, 1).expand(SEEDS, n, 1))[..., 0]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y.expand(SEEDS, n), reduction="none")
        loss = (bce * wt).sum() / SEEDS
        loss.backward()
        opt.step()
        if ep % 50 == 0 or ep == 149:
            print("pretrain epoch", ep, "loss", round(loss.item(), 4), round(time.time() - t0), "s", flush=True)
    torch.save(net.conv.state_dict(), ENC)
    # P1's reduction: one PCA over all outside recordings (labels not used)
    pca = PCA(n_components=16, random_state=0).fit(X)
    np.savez(PCA_FILE, components=pca.components_, mean=pca.mean_, var=pca.explained_variance_)
    print("saved encoder and PCA;", n, "labelled recordings,", len(X), "for PCA; datasets", names, flush=True)


def fit_predict(arm, setup, x_tr, y_tr, x_te, K):
    present = np.unique(y_tr)
    if len(present) == 1:
        p = np.zeros((len(x_te), K))
        p[:, present[0]] = 1
        return p
    x_tr, x_te = cref.standardize(x_tr, x_te)
    k, wd = setup
    if arm == "P1":
        P = np.load(PCA_FILE)
        comp = P["components"][:k]
        proj = lambda a: (a.reshape(len(a), 4, 835) - P["mean"]) @ comp.T  # noqa: E731
        x_tr, x_te = proj(x_tr).reshape(len(x_tr), -1), proj(x_te).reshape(len(x_te), -1)
        s = x_tr.std(0)
        s[s < 1e-12] = 1
        x_tr, x_te = x_tr / s, x_te / s
        inputs_tr, inputs_te = [torch.tensor(x_tr, dtype=torch.float32)], [torch.tensor(x_te, dtype=torch.float32)]
    else:
        inputs_tr = [torch.tensor(a, dtype=torch.float32) for a in d55.to_image(x_tr)]
        inputs_te = [torch.tensor(a, dtype=torch.float32) for a in d55.to_image(x_te)]
    w = torch.tensor(cref.balanced_weights(y_tr), dtype=torch.float32)
    yt = torch.tensor(y_tr)
    torch.manual_seed(0)
    if arm == "P1":
        net, epochs = d55.MLP(x_tr.shape[1], K), d55.EPOCHS["N1"]
    else:
        net, epochs = d55.SpotCNN(k, K), d55.EPOCHS["N2"]
        net.conv.load_state_dict(torch.load(ENC))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        logits = net(*inputs_tr)
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, K), yt.repeat(SEEDS), reduction="none")
        loss = (ce * w.repeat(SEEDS)).sum() / w.sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(*inputs_te), 2).mean(0).numpy()


def run(partition, arm, task, X, co, folds):
    path = f"results/experiments/round4/{partition}/d56_{arm}_{task}.npz"
    if os.path.exists(path):
        return
    t0 = time.time()
    K = len(CLASSES[task])
    y = co.labels[task]
    menu = MENUS[arm]
    test = np.full((len(y), K), np.nan, dtype="float32")
    scores = np.full((5, len(menu)), np.nan)
    chosen = np.full(5, -1)
    for k in range(5):
        train = (folds.outer != k) & (y >= 0)
        te = folds.outer == k
        inner = folds.inner_split(k, 0)
        oof = [np.full((len(y), K), np.nan) for _ in menu]
        for j in range(4):
            va = train & (inner == j)
            tr = train & ~va
            for i, st in enumerate(menu):
                oof[i][va] = fit_predict(arm, st, X[tr], y[tr], X[va], K)
        for i in range(len(menu)):
            scores[k, i] = cref.macro_recall(y[train], oof[i][train].argmax(1))
        chosen[k] = int(np.argmax(scores[k]))
        test[te] = fit_predict(arm, menu[chosen[k]], X[train], y[train], X[te], K)
        print(partition, arm, task, "fold", k, "chose", menu[chosen[k]], "inner", round(scores[k, chosen[k]], 3),
              round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"partition": partition, "arm": arm, "task": task, "menu": menu, "seconds": round(time.time() - t0, 1)}
    np.savez(path, test=test, scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))


def main(partition):
    co = fe.cohort()
    X = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), -1)
    folds = Folds(co, partition)
    for arm in ["P1", "P2"]:
        for task in TASKS:
            run(partition, arm, task, X, co, folds)


if __name__ == "__main__":
    pretrain() if sys.argv[1] == "pretrain" else main(sys.argv[1])
