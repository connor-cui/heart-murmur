"""(Claude, overnight run) Fit one Tier-1 grid cell with nested cross-validation and save everything Tier 2 needs.

A cell = front end (segmenter, clean-up, band layout, phase bins, beat aggregation, added family) x spot
aggregation x reduction x classifier x imbalance x augmentation x ensembling. For every fitted task (the five
attributes plus murmur presence, which the presence gates use) and every outer fold k:
  1. for every grid point (reduction size x classifier setting): pooled inner out-of-fold probabilities over the
     4 inner folds of the outer-training children (inner folds from the partition's inner_folds.csv);
  2. the grid point with the best pooled inner UMS over the fixed class list wins (ties: earlier = more
     regularised / fewer features; a grid point with any non-converged fit is excluded, by rule);
  3. it is refitted on all outer-training children and predicts the outer test fold once.
Outer-test labels are never passed to anything in steps 1-2 (the selection code only receives inner arrays).

Saved per cell (atomic .npz): inner OOF probabilities of the chosen grid point (per outer fold), outer-test
probabilities, the inner score of every grid point, chosen index, tie counts, convergence failures, training-set
UMS of the refit, number of features used. Failed (task, fold) pairs are saved as failure rows, never dropped.
"""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fe  # noqa: E402
import models as md  # noqa: E402
from common import CLASSES, FIT_TASKS, GRID_OUT, Folds, atomic_savez, macro_recall_fixed, stable_hash  # noqa: E402

CODE_VERSION = "grid-v1"


def job_id(cell, partition, label_mode):
    key = {"cell": cell, "partition": partition, "labels": label_mode, "code": CODE_VERSION}
    fixes = method_fixes(cell)
    if fixes:                       # only cells whose method changed after audit 0 get new ids (D46 log)
        key["fixes"] = fixes
    return stable_hash(key)


def method_fixes(cell):
    """Bug fixes from the pre-run audit (audit 0, 2026-12-04) that change a cell's numbers."""
    f = []
    if cell.get("clf") == "l1lr":
        f.append("l1-intercept-unpenalised")
    if cell.get("spot") == "aud":
        f.append("audibility-crossfit-grouped")
    return f


def cell_path(cell, partition, label_mode):
    return f"{GRID_OUT}/{partition}_{label_mode}/cells/{job_id(cell, partition, label_mode)}.npz"


def grid_points(cell):
    red = cell.get("reduce", "none")
    ks = md.REDUCE_GRIDS[red]
    hp = md.GRIDS[cell["clf"]]
    if cell["clf"] == "mil" or (cell["clf"] == "l2lr" and red != "none"):
        hp = md.GRIDS_REDUCED[cell["clf"]]
    if cell.get("imb") == "bag" or cell.get("ens") == "bag":   # bagged cells: 2-point grids (30 fits per point)
        hp = hp[1:3] if len(hp) > 2 else hp
        ks = ks[1:2] if len(ks) > 1 else ks
    # most regularised classifier setting first, then fewest features (pre-registered tie order)
    return [(k, s) for s in hp for k in ks]


# ----------------------------------------------------------------------------------- spot aggregation
def spot_aggregate(kind, X_tr, X_te, heard_tr, conv, groups_tr=None):
    """X_*: (n, 4, p). Returns 2-D arrays and the column blocks (one per spot-like block, for spot PCA)."""
    n_tr, _, p = X_tr.shape
    if kind == "concat":
        blocks = [np.arange(s * p, (s + 1) * p) for s in range(4)]
        return X_tr.reshape(n_tr, -1), X_te.reshape(len(X_te), -1), blocks
    if kind == "sym":
        f = lambda X: np.concatenate([X.mean(1), X.max(1)], axis=1)  # noqa: E731
        return f(X_tr), f(X_te), [np.arange(0, p), np.arange(p, 2 * p)]
    if kind == "concatmean":
        f = lambda X: np.concatenate([X.reshape(len(X), -1), X.mean(1)], axis=1)  # noqa: E731
        return f(X_tr), f(X_te), [np.arange(s * p, (s + 1) * p) for s in range(5)]
    if kind == "aud":
        w_tr, w_te = audibility_weights(X_tr, X_te, heard_tr, conv, groups_tr)
        f = lambda X, w: np.concatenate([X.reshape(len(X), -1), np.einsum("nsp,ns->np", X, w)], axis=1)  # noqa: E731
        return f(X_tr, w_tr), f(X_te, w_te), [np.arange(s * p, (s + 1) * p) for s in range(5)]
    raise ValueError(kind)


def audibility_weights(X_tr, X_te, heard_tr, conv, groups_tr=None):
    """Cross-fitted spot weights: an L2 logistic regression (C = 0.01) predicts 'murmur heard at this spot' from
    the spot's own vector, trained on the training children's spots only. Training children get weights from a
    4-fold cross-fit inside the training rows (so their weights never come from a model that saw them); test
    children from the model fitted on all training rows. Weight = P(heard) normalised over the 4 spots."""
    n, _, p = X_tr.shape

    def fit_pred(Xa, ha, Xb):
        A = Xa.reshape(-1, p)
        B = Xb.reshape(-1, p)
        A, B = md.standardize(A, B)
        ya = ha.reshape(-1)
        if len(np.unique(ya)) < 2:
            return np.full((len(Xb), 4), 0.25)
        m = conv.fit(md.LogisticRegression(C=0.01, max_iter=2000), A, ya)
        q = m.predict_proba(B)[:, 1].reshape(len(Xb), 4) + 1e-3
        return q / q.sum(1, keepdims=True)

    w_tr = np.zeros((n, 4))
    if groups_tr is None:
        part = np.arange(n) % 4
    else:                            # audit 0: by child, so both visits of a child are in the same part
        uniq, inv = np.unique(np.asarray(groups_tr), return_inverse=True)
        part = (np.arange(len(uniq)) % 4)[inv]
    for j in range(4):
        w_tr[part == j] = fit_pred(X_tr[part != j], heard_tr[part != j], X_tr[part == j])
    return w_tr, fit_pred(X_tr, heard_tr, X_te)


# ----------------------------------------------------------------------------------- one fit
def fit_and_predict(cell, data, tr_idx, te_idx, y, settings, n_classes, convs):
    """Fit every grid point on tr_idx, predict te_idx. Returns {setting_index: probs} and n_features per point.
    Every fitted step sees only tr_idx rows."""
    out, nfeat = {}, {}
    ytr = y[tr_idx]
    if cell.get("agg") == "mil":
        beats, child = data["beats"]
        btr = np.isin(child, tr_idx)
        bte = np.isin(child, te_idx)
        remap_tr = {c: i for i, c in enumerate(tr_idx)}
        remap_te = {c: i for i, c in enumerate(te_idx)}
        ctr = np.array([remap_tr[c] for c in child[btr]])
        cte = np.array([remap_te[c] for c in child[bte]])
        a, b = md.standardize(beats[btr], beats[bte])
        for i, (_, s) in enumerate(settings):
            out[i] = md.mil_fit_predict(s, a, ctr, ytr, b, cte, len(te_idx), n_classes, convs[i])
            nfeat[i] = beats.shape[1]
        return out, nfeat
    X = data["X"]
    Xtr, Xte = X[tr_idx], X[te_idx]
    weight_rows = None
    if cell.get("aug") == "beatboot":
        boots = data["boots"]
        Xtr = np.concatenate([Xtr] + [B[tr_idx] for B in boots])
        ytr = np.tile(ytr, len(boots) + 1)
        weight_rows = len(boots) + 1
    spot = cell.get("spot", "concat")
    if spot == "perspot":
        groups = [(Xtr[:, s], Xte[:, s]) for s in range(4)]
    else:
        heard = data["heard"][tr_idx]
        groups = data["groups"][tr_idx] if "groups" in data else None
        if weight_rows:
            heard = np.tile(heard, (weight_rows, 1))
            groups = np.tile(groups, weight_rows) if groups is not None else None
        shared = md.ConvergenceLog()
        a, b, blocks = spot_aggregate(spot, Xtr, Xte, heard, shared, groups)
        for c in convs:              # audit 0: a non-converged audibility model counts against every grid point
            c.failed += shared.failed
        groups = [(a, b, blocks)]
    per_group = []
    for g in groups:
        a, b = md.standardize(g[0], g[1])
        blocks = g[2] if len(g) > 2 else [np.arange(a.shape[1])]
        reduced = {}
        res = {}
        for i, (k, s) in enumerate(settings):
            if k not in reduced:
                reduced[k] = md.reduce_fit_transform(cell.get("reduce", "none"), k, a, ytr, b, blocks)
            ra, rb, nf = reduced[k]
            res[i] = (fit_with_imbalance(cell, s, ra, ytr, rb, n_classes, convs[i], weight_rows), nf)
        per_group.append(res)
    for i in range(len(settings)):
        if spot == "perspot":
            out[i] = np.stack([pg[i][0] for pg in per_group], axis=1)        # (n_te, 4 spots, K)
            nfeat[i] = sum(pg[i][1] for pg in per_group)
        else:
            out[i], nfeat[i] = per_group[0][i]
    return out, nfeat


def fit_with_imbalance(cell, s, a, y, b, n_classes, conv, weight_rows):
    clf = cell["clf"]
    imb = cell.get("imb", "cw")
    ens = cell.get("ens", "none")
    if weight_rows and clf in ("l2lr", "l1lr", "enet", "plslr", "ridge"):
        # copies share one child's weight, so the penalty means the same as without augmentation
        s = s / weight_rows if clf in ("l2lr", "l1lr", "enet") else s
    if imb == "cw" and ens == "none":
        return md.fit_predict(clf, s, a, y, b, n_classes, conv)
    if imb == "smote":
        from imblearn.over_sampling import SMOTE
        cnt = np.bincount(y)
        kn = max(1, min(5, cnt[cnt > 0].min() - 1))
        a2, y2 = SMOTE(k_neighbors=kn, random_state=0).fit_resample(a, y)
        return md.fit_predict(clf, s, a2, y2, b, n_classes, conv)
    probs = []
    for seed in (0, 1, 2):             # common random numbers: the same seeds for every cell
        for j in range(10):          # 10 bags x 3 seeds (cost: D46 pilot timing)
            rng = np.random.default_rng([seed, j])
            if imb == "bag":           # balanced bagging: undersample every class to the rarest class's size
                present = np.unique(y)
                m = min(np.sum(y == c) for c in present)
                idx = np.concatenate([rng.choice(np.flatnonzero(y == c), m, replace=False) for c in present])
                cols = np.arange(a.shape[1])
            else:                      # bagged winner: bootstrap rows, 40% of the features
                idx = rng.integers(0, len(y), len(y))
                while len(np.unique(y[idx])) < len(np.unique(y)):
                    idx = rng.integers(0, len(y), len(y))
                cols = np.sort(rng.choice(a.shape[1], max(1, int(0.4 * a.shape[1])), replace=False))
            probs.append(md.fit_predict(clf, s, a[idx][:, cols], y[idx], b[:, cols], n_classes, conv))
    return np.mean(probs, axis=0)


def fused(p):
    """Decision-level spot fusion used for the per-spot cells' own grid choice: mean of the 4 spots' probabilities."""
    return p.mean(1) if p.ndim == 3 else p


# ----------------------------------------------------------------------------------- one task x outer fold
def task_fold(cell, data, folds, y, k, n_classes, repeat=0, refit=True):
    settings = grid_points(cell)
    outer = folds.outer
    train = np.flatnonzero((outer != k) & (y >= 0))
    test = np.flatnonzero(outer == k)
    inner = folds.inner_split(k, repeat)
    n = len(y)
    shape = (n, 4, n_classes) if cell.get("spot") == "perspot" else (n, n_classes)
    oof = {i: np.full(shape, np.nan) for i in range(len(settings))}
    conv_fail = np.zeros(len(settings), dtype=int)
    nfeat = {}
    for j in range(4):
        va = train[inner[train] == j]
        tr = train[inner[train] != j]
        if len(np.unique(y[tr])) < n_classes:
            raise RuntimeError(f"class missing from inner training fold (k={k}, j={j})")
        convs = [md.ConvergenceLog() for _ in settings]   # one log per grid point
        p, nf = fit_and_predict(cell, data, tr, va, y, settings, n_classes, convs)
        for i in range(len(settings)):
            oof[i][va] = p[i]
            nfeat[i] = nf[i]
            conv_fail[i] += convs[i].failed
    scores = np.array([macro_recall_fixed(y[train], fused(oof[i][train]).argmax(1), n_classes)
                       for i in range(len(settings))])
    valid = conv_fail == 0
    all_failed = not valid.any()
    cand = scores if all_failed else np.where(valid, scores, -np.inf)
    best = int(np.argmax(cand))                       # first maximum = most regularised / fewest features
    ties = int(np.sum(np.isclose(cand, cand[best], rtol=0, atol=1e-12))) - 1
    res = {"scores": scores, "conv_fail": conv_fail, "chosen": best, "ties": ties, "all_failed": all_failed,
           "oof": oof[best], "nfeat": nfeat[best]}
    if refit:
        conv = md.ConvergenceLog()
        p, _ = fit_and_predict(cell, data, train, np.concatenate([test, train]), y, [settings[best]], n_classes, [conv])
        p = p[0]
        res["test_proba"] = p[: len(test)]
        res["train_ums"] = macro_recall_fixed(y[train], fused(p[len(test):]).argmax(1), n_classes)
        res["refit_conv_fail"] = conv.failed
        res["test_idx"] = test
    return res


def load_data(cell, partition, need_boot=True):
    data = {"heard": fe.heard_at(), "groups": fe.cohort().groups}
    if cell.get("agg") == "mil":
        data["beats"] = fe.child_beats(cell, partition)
    else:
        data["X"] = fe.child_tensor(cell, partition)
        if cell.get("aug") == "beatboot" and need_boot:
            data["boots"] = fe.bootstrap_tensors(cell, partition, K=5, seed=0)
    return data


def labels_for(label_mode, cohort):
    """'real' or 'null<seed>': a grouped permutation of whole children (all task labels move together; children
    seen twice are permuted among children seen twice, keeping their two visits together)."""
    if label_mode == "real":
        return cohort.labels
    seed = int(label_mode.replace("null", ""))
    rng = np.random.default_rng(seed)
    groups = cohort.groups
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    members = {g: np.flatnonzero(inv == g) for g in range(len(uniq))}
    mapping = np.arange(len(groups))
    for size in np.unique(counts):
        gs = np.flatnonzero(counts == size)
        perm = rng.permutation(gs)
        for src, dst in zip(gs, perm):
            for a, b in zip(members[src], members[dst]):
                mapping[a] = b
    return {t: y[mapping] for t, y in cohort.labels.items()}


def run_cell(cell, partition, label_mode="real", force=False):
    path = cell_path(cell, partition, label_mode)
    if os.path.exists(path) and not force:
        return path, "done"
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    labels = labels_for(label_mode, co)
    data = load_data(cell, partition)
    arrays = {}
    failures = []
    for task in FIT_TASKS:
        y = labels[task]
        K = len(CLASSES[task])
        n = len(y)
        perspot = cell.get("spot") == "perspot"
        oof = np.full((5, n, 4, K) if perspot else (5, n, K), np.nan, dtype="float32")
        test = np.full((n, 4, K) if perspot else (n, K), np.nan, dtype="float32")
        n_set = len(grid_points(cell))
        scores = np.full((5, n_set), np.nan)
        conv = np.zeros((5, n_set), dtype=int)
        chosen = np.full(5, -1)
        ties = np.zeros(5, dtype=int)
        train_ums = np.full(5, np.nan)
        nfeat = np.zeros(5, dtype=int)
        for k in range(5):
            try:
                r = task_fold(cell, data, folds, y, k, K)
                oof[k] = r["oof"]
                test[r["test_idx"]] = r["test_proba"]
                scores[k] = r["scores"]
                conv[k] = r["conv_fail"]
                chosen[k] = r["chosen"]
                ties[k] = r["ties"]
                train_ums[k] = r["train_ums"]
                nfeat[k] = r["nfeat"]
                if r["all_failed"]:
                    failures.append({"task": task, "fold": k, "error": "all grid points failed to converge; first max chosen"})
                if r["refit_conv_fail"]:
                    failures.append({"task": task, "fold": k, "error": f"refit non-converged ({r['refit_conv_fail']})"})
            except Exception as e:  # failure row, never a silent gap
                failures.append({"task": task, "fold": k, "error": repr(e), "trace": traceback.format_exc()[-800:]})
        arrays.update({f"{task}__oof": oof, f"{task}__test": test, f"{task}__scores": scores,
                       f"{task}__conv": conv, f"{task}__chosen": chosen, f"{task}__ties": ties,
                       f"{task}__train_ums": train_ums, f"{task}__nfeat": nfeat})
    mem = [f for f in failures if "MemoryError" in f.get("error", "") or "ArrayMemoryError" in f.get("error", "")]
    if mem:   # out of memory is the machine, not the method: no result file, so the runner retries the cell
        raise MemoryError(f"{len(mem)} task-fold fits ran out of memory; cell not saved (will be retried)")
    arrays["meta"] = np.array(json.dumps({"cell": cell, "partition": partition, "labels": label_mode,
                                          "code": CODE_VERSION, "seconds": round(time.time() - t0, 1),
                                          "failures": failures, "grid": [list(map(str, g)) for g in grid_points(cell)]}))
    atomic_savez(path, **arrays)
    return path, "failed" if any("trace" in f for f in failures) else "ok"


if __name__ == "__main__":
    cell = json.loads(sys.argv[1])
    print(run_cell(cell, sys.argv[2] if len(sys.argv) > 2 else "primary",
                   sys.argv[3] if len(sys.argv) > 3 else "real"))
