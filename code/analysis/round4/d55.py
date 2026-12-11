"""D55: small neural networks on reduced inputs, with the same nested selection as C-simple.

Input: C-simple's features (expert marks), 4 spots x 835 = 3,340 numbers per child.
Per spot, the 835 numbers are a 4-channel 8-band x 26-slice image (median and IQR of the absolute and the
heart-sound-relative band energy) plus 3 extras.
  N1  feature reduction, then a one-hidden-layer network (32 units, dropout 0.3).
      Menu: reduction in {PCA 16, PCA 32, PCA 64, top-64 F-score, top-256 F-score} x weight decay {0.001, 0.01}.
      PCA and the F-score ranking are fitted on the training children only.
  N2  a small 1-D CNN over the 26 time slices (bands and channels as inputs), the same weights for all four
      spots, spot outputs side by side.
      Menu: 8 channels x weight decay {0.001, 0.01} (16 channels was too slow: about 60 s per fit).
Both: z-scored inputs (training children), class-weighted cross-entropy, Adam, full batch, fixed epochs (no
early stopping), probabilities averaged over 5 random starts (trained side by side in one module; 2 threads). Setup chosen per outer fold by pooled inner macro
recall, ties to the earlier setup, exactly as C-simple.
Usage: python d55.py <partition> [arm] [task]   writes results/experiments/round4/<partition>/d55_<arm>_<task>.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
from common import CLASSES, Folds  # noqa: E402

torch.set_num_threads(2)
TASKS = ["timing", "shape", "pitch", "quality"]
SEEDS = 5
MENUS = {
    "N1": [(r, wd) for r in ["pca16", "pca32", "pca64", "f64", "f256"] for wd in [1e-3, 1e-2]],
    "N2": [(8, wd) for wd in [1e-3, 1e-2]],
}
EPOCHS = {"N1": 300, "N2": 200}


class SpotCNN(torch.nn.Module):
    """SEEDS independent 1-D CNNs over the 26 time slices (the 4 x 8 band rows are the input channels), the same
    weights for all four spots, in one module (grouped convolutions) so the random starts train in one pass."""
    def __init__(self, c, n_classes, S=SEEDS):
        super().__init__()
        self.S, self.c = S, c
        self.conv = torch.nn.Sequential(
            torch.nn.Conv1d(32 * S, c * S, 3, padding=1, groups=S), torch.nn.ReLU(), torch.nn.MaxPool1d(2),
            torch.nn.Conv1d(c * S, c * S, 3, padding=1, groups=S), torch.nn.ReLU(), torch.nn.MaxPool1d(2))
        self.drop = torch.nn.Dropout(0.3)
        d = 4 * c * 6 + 12
        self.w = torch.nn.Parameter(torch.randn(S, d, n_classes) / d ** 0.5)
        self.b = torch.nn.Parameter(torch.zeros(S, 1, n_classes))

    def forward(self, img, extra):            # img (n, 4 spots, 4, 8, 26), extra (n, 12) -> logits (S, n, K)
        n = img.shape[0]
        z = self.conv(img.reshape(n * 4, 32, 26).repeat(1, self.S, 1))             # (n*4, S*c, 6)
        z = z.reshape(n, 4, self.S, self.c * 6).permute(2, 0, 1, 3).reshape(self.S, n, -1)
        z = torch.cat([z, extra.unsqueeze(0).expand(self.S, n, 12)], 2)
        return torch.baddbmm(self.b, self.drop(z), self.w)


class MLP(torch.nn.Module):
    """SEEDS independent one-hidden-layer networks (32 units) trained in one pass."""
    def __init__(self, d, n_classes, S=SEEDS):
        super().__init__()
        self.S = S
        self.w1 = torch.nn.Parameter(torch.randn(S, d, 32) * (2 / d) ** 0.5)
        self.b1 = torch.nn.Parameter(torch.zeros(S, 1, 32))
        self.w2 = torch.nn.Parameter(torch.randn(S, 32, n_classes) / 32 ** 0.5)
        self.b2 = torch.nn.Parameter(torch.zeros(S, 1, n_classes))
        self.drop = torch.nn.Dropout(0.3)

    def forward(self, x):
        h = torch.relu(torch.baddbmm(self.b1, x.unsqueeze(0).expand(self.S, -1, -1), self.w1))
        return torch.baddbmm(self.b2, self.drop(h), self.w2)


def to_image(x):
    """(n, 3340) z-scored -> image (n, 4, 4, 8, 26) and extras (n, 12)."""
    s = x.reshape(len(x), 4, 835)
    img = np.concatenate([s[:, :, :416].reshape(len(x), 4, 2, 8, 26), s[:, :, 416:832].reshape(len(x), 4, 2, 8, 26)],
                         axis=2)
    return img, s[:, :, 832:].reshape(len(x), 12)


def fit_predict(arm, setup, x_tr, y_tr, x_te, K):
    present = np.unique(y_tr)
    if len(present) == 1:
        p = np.zeros((len(x_te), K))
        p[:, present[0]] = 1
        return p
    x_tr, x_te = cref.standardize(x_tr, x_te)
    red, wd = setup
    if arm == "N1":
        if red.startswith("pca"):
            pca = PCA(n_components=int(red[3:]), random_state=0).fit(x_tr)
            x_tr, x_te = pca.transform(x_tr), pca.transform(x_te)
            s = x_tr.std(0)
            x_tr, x_te = x_tr / s, x_te / s
        else:
            f, _ = f_classif(x_tr, y_tr)
            keep = np.argsort(-np.nan_to_num(f))[:int(red[1:])]
            x_tr, x_te = x_tr[:, keep], x_te[:, keep]
        inputs_tr, inputs_te = [torch.tensor(x_tr, dtype=torch.float32)], [torch.tensor(x_te, dtype=torch.float32)]
    else:
        inputs_tr = [torch.tensor(a, dtype=torch.float32) for a in to_image(x_tr)]
        inputs_te = [torch.tensor(a, dtype=torch.float32) for a in to_image(x_te)]
    w = torch.tensor(cref.balanced_weights(y_tr), dtype=torch.float32)
    yt = torch.tensor(y_tr)
    torch.manual_seed(0)
    net = MLP(x_tr.shape[1], K) if arm == "N1" else SpotCNN(red, K)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(EPOCHS[arm]):
        net.train()
        opt.zero_grad()
        logits = net(*inputs_tr)                                   # (S, n, K); seeds share nothing but the batch
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, K), yt.repeat(SEEDS), reduction="none")
        loss = (ce * w.repeat(SEEDS)).sum() / w.sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(*inputs_te), 2).mean(0).numpy()


def run(partition, arm, task, X, co, folds):
    path = f"results/experiments/round4/{partition}/d55_{arm}_{task}.npz"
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


def main(partition, arms=("N1", "N2"), tasks=TASKS):
    co = fe.cohort()
    X = fe.child_tensor(cref.ref_cell("expert"), partition).reshape(len(co.ids), -1)
    folds = Folds(co, partition)
    for arm in arms:
        for task in tasks:
            run(partition, arm, task, X, co, folds)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], (a[1],) if len(a) > 1 else ("N1", "N2"), (a[2],) if len(a) > 2 else TASKS)
