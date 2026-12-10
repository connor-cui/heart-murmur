"""Round 3 of decision D51 (docs/decisions.md): a fixed chain of three steps on C-simple.

Plain-language summary
----------------------
* Step A changes only how the final answer is picked from C-simple's own probabilities. A child is Normal if
  C-simple's presence model says P(murmur) < 0.5. Otherwise the child gets a murmur class, after a prior shift
  (tau = 1.5) that gives rare classes a fairer chance, and timing and shape are picked together as a pair, using
  how often each pair occurs in the training children (lambda, chosen on inner folds only).
* Step B refits C-simple's 17-setup menu on ALL training children (Normal included) with the 155 "physics"
  descriptors of D50 added to the 3,340 phase-band numbers, then uses Step A's decision step.
* Step C replaces only Step B's timing model with TabICL (a pretrained tabular model), trained on all children.

Each step is compared with the one before it (A vs C-simple on the main score; B vs A and C vs B on the
murmur-only score, because they call exactly the same children Normal). Five fold partitions: primary, rep1,
rep2, rep3 (already seen, so post hoc) and rep4 (made after D51 was committed).

model_c_simple.py is never imported; the frozen copy csimple_ref.py is used.

Run:  .venv/Scripts/python.exe code/analysis/overnight/round3/chain.py <partition|all> [b|c|check|score]
Out:  results/experiments/round3/<partition>/{B,C}_<task>.npz; results/tables/overnight/round3/*.json|csv
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grid"))
sys.path.insert(0, os.path.join(HERE, "..", "round2"))
import cells  # noqa: E402  (round 2: physics block, prior shift, scores, Bayesian t-test)
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, MAIN, PARTITIONS, Folds, atomic_savez, atomic_write_json  # noqa: E402
from procedure import StratifiedChildBootstrap, load_cell  # noqa: E402

PARTS = PARTITIONS + ["rep4"]
OUT = "results/experiments/round3"
TABLES = "results/tables/overnight/round3"
LAMBDAS = [0.0, 0.5, 1.0]
N_PCA = 64
SEED = 0


# ------------------------------------------------------------------------------------------- refitted heads
def head_path(partition, step, task):
    return f"{OUT}/{partition}/{step}_{task}.npz"


def step_b_task(partition, task, X):
    """C-simple's menu on all outer-training children, X = 3,340 + 155 physics. Same loop as csimple_ref.run_ref."""
    path = head_path(partition, "B", task)
    if os.path.exists(path):
        return path
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    y = co.labels[task]
    K = len(CLASSES[task])
    n = len(y)
    oof_all = np.full((5, n, K), np.nan, dtype="float32")
    test_all = np.full((n, K), np.nan, dtype="float32")
    scores = np.full((5, len(cref.setups)), np.nan)
    chosen = np.full(5, -1)
    for k in range(5):
        train = (folds.outer != k) & (y >= 0)
        test = folds.outer == k
        inner = folds.inner_split(k, 0)
        oof = [np.full((n, K), np.nan) for _ in cref.setups]
        for j in range(4):
            tr, va = train & (inner != j), train & (inner == j)
            for i, (nm, st) in enumerate(cref.setups):
                oof[i][va] = cref.train_and_predict_proba(nm, st, X[tr], y[tr], X[va], K)
        best_score, best = -1.0, 0
        for i in range(len(cref.setups)):
            s = cref.macro_recall(y[train], oof[i][train].argmax(1))
            scores[k, i] = s
            if s > best_score:                       # ties go to the earlier setup, as in C-simple
                best_score, best = s, i
        chosen[k] = best
        oof_all[k] = oof[best]
        nm, st = cref.setups[best]
        test_all[test] = cref.train_and_predict_proba(nm, st, X[train], y[train], X[test], K)
    meta = {"step": "B", "task": task, "partition": partition, "n_features": int(X.shape[1]),
            "seconds": round(time.time() - t0, 1)}
    atomic_savez(path, oof=oof_all, test=test_all, scores=scores, chosen=chosen, meta=np.array(json.dumps(meta)))
    return path


def tabicl_proba(Xtr, ytr, Xte, K):
    from tabicl import TabICLClassifier
    clf = TabICLClassifier(random_state=SEED, device="cpu")
    clf.fit(Xtr, ytr)
    out = np.zeros((len(Xte), K))
    out[:, np.asarray(clf.classes_, dtype=int)] = clf.predict_proba(Xte)
    return out


def pca_features(X, phys_loud, fit_rows):
    sc = StandardScaler().fit(X[fit_rows])
    pca = PCA(n_components=N_PCA, random_state=SEED).fit(sc.transform(X[fit_rows]))
    return np.hstack([pca.transform(sc.transform(X)), phys_loud])


def step_c_timing(partition, X, phys_loud):
    """TabICL timing head on all children; scaler + PCA refitted on each (inner) training set, label-free."""
    path = head_path(partition, "C", "timing")
    if os.path.exists(path):
        return path
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    y = co.labels["timing"]
    K = len(CLASSES["timing"])
    n = len(y)
    oof_all = np.full((5, n, K), np.nan, dtype="float32")
    test_all = np.full((n, K), np.nan, dtype="float32")
    for k in range(5):
        outer_train = folds.outer != k
        train = outer_train & (y >= 0)
        test = folds.outer == k
        inner = folds.inner_split(k, 0)
        for j in range(4):
            fit_rows = outer_train & (inner != j)
            tr, va = train & (inner != j), train & (inner == j)
            Z = pca_features(X, phys_loud, fit_rows)
            oof_all[k][va] = tabicl_proba(Z[tr], y[tr], Z[va], K)
        Z = pca_features(X, phys_loud, outer_train)
        test_all[test] = tabicl_proba(Z[train], y[train], Z[test], K)
        print(partition, "C timing fold", k, round(time.time() - t0), "s", flush=True)
    meta = {"step": "C", "task": "timing", "partition": partition, "n_features": N_PCA + phys_loud.shape[1],
            "tabicl": "2.2.1 defaults, random_state=0, cpu", "seconds": round(time.time() - t0, 1)}
    atomic_savez(path, oof=oof_all, test=test_all, meta=np.array(json.dumps(meta)))
    return path


def features_b(partition):
    co = fe.cohort()
    X = fe.child_tensor(cref.ref_cell("plain"), partition).reshape(len(co.ids), -1)
    phys = cells.physics_child(partition)
    return X, phys


# ------------------------------------------------------------------------------------------- decision step
def pmi_table(yt, ys):
    """log P(t,s) / (P(t) P(s)) over the 3 x 3 murmur classes, add-one smoothed; yt, ys in 0..2."""
    C = np.ones((3, 3))
    for a, b in zip(yt, ys):
        C[a, b] += 1
    P = C / C.sum()
    return np.log(P / np.outer(P.sum(1), P.sum(0)))


def joint(pt, ps, pmi, lam):
    S = np.log(np.clip(pt, 1e-12, 1))[:, :, None] + np.log(np.clip(ps, 1e-12, 1))[:, None, :] + lam * pmi[None]
    flat = S.reshape(len(S), -1).argmax(1)
    return flat // 3, flat % 3


def mo_recall0(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(3) if np.any(y == c)]))


def decide(partition, heads):
    """heads[task] = {"test": (n, K), "oof": (5, n, K)} all-class probabilities. Returns predictions per task
    (0 = Normal) and the lambda chosen per outer fold."""
    co = fe.cohort()
    folds = Folds(co, partition)
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    gate = ref["presence__test"][:, 1] >= 0.5
    preds = {t: np.zeros(len(co.ids), dtype=int) for t in MAIN}
    lams = []
    yt, ys = co.labels["timing"], co.labels["shape"]
    for k in range(5):
        te = folds.outer == k
        shifted = {}
        for task in MAIN:
            y = co.labels[task]
            K = len(CLASSES[task])
            tra = (folds.outer != k) & (y >= 0)
            prior = (np.bincount(y[tra], minlength=K) / tra.sum())[1:]
            shifted[task] = lambda p, prior=prior: softmax(cells.shifted_murmur_scores(p[:, 1:], prior), axis=1)
            if task in ("pitch", "quality"):
                s = shifted[task](heads[task]["test"][te])
                preds[task][te] = np.where(gate[te], 1 + s.argmax(1), 0)
        tr = (folds.outer != k) & (yt > 0) & (ys > 0)
        pmi = pmi_table(yt[tr] - 1, ys[tr] - 1)
        pt_in = shifted["timing"](heads["timing"]["oof"][k][tr])
        ps_in = shifted["shape"](heads["shape"]["oof"][k][tr])
        best, best_lam = -1.0, 0.0
        for lam in LAMBDAS:                          # first maximum = smallest lambda
            a, b = joint(pt_in, ps_in, pmi, lam)
            sc = (mo_recall0(yt[tr] - 1, a) + mo_recall0(ys[tr] - 1, b)) / 2
            if sc > best + 1e-12:
                best, best_lam = sc, lam
        lams.append(best_lam)
        a, b = joint(shifted["timing"](heads["timing"]["test"][te]), shifted["shape"](heads["shape"]["test"][te]),
                     pmi, best_lam)
        preds["timing"][te] = np.where(gate[te], a + 1, 0)
        preds["shape"][te] = np.where(gate[te], b + 1, 0)
    return preds, lams


def load_heads(partition, step):
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    heads = {t: {"test": ref[f"{t}__test"], "oof": ref[f"{t}__oof"]} for t in MAIN}
    if step in ("B", "C"):
        for t in MAIN:
            f = np.load(head_path(partition, "B", t))
            heads[t] = {"test": f["test"], "oof": f["oof"]}
    if step == "C":
        f = np.load(head_path(partition, "C", "timing"))
        heads["timing"] = {"test": f["test"], "oof": f["oof"]}
    return heads


def all_predictions(partition):
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    out = {"C-simple": {t: ref[f"{t}__test"].argmax(1) for t in MAIN}}
    lams = {}
    for step in ["A", "B", "C"]:
        try:
            out[step], lams[step] = decide(partition, load_heads(partition, step))
        except FileNotFoundError:
            pass
    return out, lams


def check_step_a():
    """Step A must equal D50's R0 for pitch/quality and D50's cell T (R0 source) for timing/shape."""
    sys.path.insert(0, os.path.join(HERE, "..", "round2"))
    import joint_decoding as jd
    for p in PARTITIONS:
        preds, _ = all_predictions(p)
        r0 = cells.predictions(p)["R0"]
        t = jd.run_partition(p)["R0"]["pred"]
        same = [np.array_equal(preds["A"]["pitch"], r0["pitch"]), np.array_equal(preds["A"]["quality"], r0["quality"]),
                np.array_equal(preds["A"]["timing"], t[0]), np.array_equal(preds["A"]["shape"], t[1])]
        print(p, "Step A == D50 R0 (pitch, quality) and T (timing, shape):", same, flush=True)


# ------------------------------------------------------------------------------------------- scoring
def task_score(scale, y, pred, K):
    return cells.main_ums(y, pred, K) if scale == "main" else cells.murmur_only(y, pred, K)


def contrast(partition, a, b, preds, boot, scale):
    co = fe.cohort()
    folds = Folds(co, partition)
    res = {"contrast": f"{a} - {b}", "partition": partition, "scale": scale, "per_task": {}}
    d = np.zeros(boot.n_boot)
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task])
        pa, pb = preds[a][task], preds[b][task]
        dt = np.zeros(boot.n_boot)
        for i, rows in enumerate(boot.rows[task]):
            dt[i] = task_score(scale, y[rows], pa[rows], K) - task_score(scale, y[rows], pb[rows], K)
        d += dt / len(MAIN)
        res["per_task"][task] = {"diff": task_score(scale, y, pa, K) - task_score(scale, y, pb, K),
                                 "ci95": [float(np.percentile(dt, 2.5)), float(np.percentile(dt, 97.5))],
                                 "a": task_score(scale, y, pa, K), "b": task_score(scale, y, pb, K),
                                 "a_main": cells.main_ums(y, pa, K), "b_main": cells.main_ums(y, pb, K),
                                 "a_mo": cells.murmur_only(y, pa, K), "b_mo": cells.murmur_only(y, pb, K)}
    res["diff"] = float(np.mean([res["per_task"][t]["diff"] for t in MAIN]))
    res["ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    res["ci90"] = [float(np.percentile(d, 5)), float(np.percentile(d, 95))]
    res["main_diff"] = float(np.mean([res["per_task"][t]["a_main"] - res["per_task"][t]["b_main"] for t in MAIN]))
    res["mo_diff"] = float(np.mean([res["per_task"][t]["a_mo"] - res["per_task"][t]["b_mo"] for t in MAIN]))
    fd = []
    for k in range(5):
        te = folds.outer == k
        dk = []
        for task in MAIN:
            y = co.labels[task]
            K = len(CLASSES[task])
            m = te & ((y >= 0) if scale == "main" else (y > 0))
            present = [c for c in range(0 if scale == "main" else 1, K) if np.any(y[m] == c)]
            ra = np.mean([np.mean(preds[a][task][m & (y == c)] == c) for c in present])
            rb = np.mean([np.mean(preds[b][task][m & (y == c)] == c) for c in present])
            dk.append(ra - rb)
        fd.append(float(np.mean(dk)))
    res["fold_diffs"] = fd
    return res


CONTRASTS = [("A - C-simple", "A", "C-simple", "main", 0.03),
             ("B - A", "B", "A", "mo", 0.04),
             ("C - B", "C", "B", "mo", 0.04)]


def verdict(rs, margin):
    better = all(r["ci95"][0] > 0 for r in rs)
    equiv = all(-margin <= r["ci90"][0] and r["ci90"][1] <= margin for r in rs)
    harm = [t for t in MAIN if sum(r["per_task"][t]["ci95"][1] < 0 for r in rs) >= 2]
    return {"verdict": "Better" if better else ("Equivalent" if equiv else "Inconclusive"),
            "lower95_above_0": int(sum(r["ci95"][0] > 0 for r in rs)), "harm_flag_tasks": harm,
            "bayes": cells.bayes_correlated_ttest(sum((r["fold_diffs"] for r in rs), []), rho=0.2, rope=margin)}


def score():
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    out = {name: [] for name, *_ in CONTRASTS}
    rows, lam_log, abs_rows = [], {}, []
    parts_done = []
    for p in PARTS:
        try:
            preds, lams = all_predictions(p)
        except FileNotFoundError:
            continue
        parts_done.append(p)
        lam_log[p] = lams
        for model, pr in preds.items():
            abs_rows.append({"partition": p, "model": model,
                             "main": round(float(np.mean([cells.main_ums(co.labels[t], pr[t], len(CLASSES[t]))
                                                          for t in MAIN])), 4),
                             "murmur_only": round(float(np.mean([cells.murmur_only(co.labels[t], pr[t], len(CLASSES[t]))
                                                                 for t in MAIN])), 4),
                             **{f"{t}_main": round(cells.main_ums(co.labels[t], pr[t], len(CLASSES[t])), 4) for t in MAIN}})
        for name, a, b, scale, _ in CONTRASTS:
            if a not in preds or b not in preds:
                continue
            r = contrast(p, a, b, preds, boot, scale)
            out[name].append(r)
            rows.append({"contrast": name, "partition": p, "scale": scale, "diff": round(r["diff"], 4),
                         "ci95_lo": round(r["ci95"][0], 4), "ci95_hi": round(r["ci95"][1], 4),
                         "ci90_lo": round(r["ci90"][0], 4), "ci90_hi": round(r["ci90"][1], 4),
                         "main_diff": round(r["main_diff"], 4), "mo_diff": round(r["mo_diff"], 4),
                         **{f"{t}_diff": round(r["per_task"][t]["diff"], 4) for t in MAIN}})
            print(rows[-1], flush=True)
    complete = all(len(out[name]) == len(PARTS) for name, *_ in CONTRASTS)
    verdicts, passed = {}, True
    for name, a, b, scale, margin in CONTRASTS:
        if not out[name]:
            continue
        v = verdict(out[name], margin)
        v["partitions"] = [r["partition"] for r in out[name]]
        v["status"] = ("final" if len(out[name]) == len(PARTS) else "partial (not all five partitions yet)")
        v["confirmatory"] = passed           # fixed sequence: tested only if every earlier step was Better
        passed = passed and v["verdict"] == "Better"
        verdicts[name] = v
        print(name, v["verdict"], v["status"], "confirmatory" if v["confirmatory"] else "exploratory",
              "lower95>0 on", v["lower95_above_0"], "harm", v["harm_flag_tasks"],
              {k: round(x, 3) for k, x in v["bayes"].items() if k.startswith("p_")}, flush=True)
    named = "C-simple"
    for name, a, *_ in CONTRASTS:
        if complete and verdicts.get(name, {}).get("confirmatory") and verdicts[name]["verdict"] == "Better":
            named = a
    os.makedirs(TABLES, exist_ok=True)
    atomic_write_json(f"{TABLES}/chain_contrasts.json", {"partitions_scored": parts_done, "complete": complete,
                                                         "verdicts": verdicts, "named_model_by_D51_rule":
                                                         named if complete else "pending", "lambdas": lam_log,
                                                         "contrasts": out})
    for fname, rws in [("chain_contrasts.csv", rows), ("chain_scores.csv", abs_rows)]:
        with open(f"{TABLES}/{fname}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0]))
            w.writeheader()
            w.writerows(rws)
    print("named model by D51 rule:", named if complete else "pending (not all five partitions scored)")


if __name__ == "__main__":
    parts = PARTS if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    what = sys.argv[2] if len(sys.argv) > 2 else "b"
    if what == "b":
        for p in parts:
            X, phys = features_b(p)
            Xb = np.hstack([X, phys]).astype("float32")
            for t in MAIN:
                print(p, "B", t, step_b_task(p, t, Xb), flush=True)
    elif what == "c":
        for p in parts:
            X, phys = features_b(p)
            print(p, "C", step_c_timing(p, X.astype("float64"), phys[:, -31:].astype("float64")), flush=True)
    elif what == "check":
        check_step_a()
    elif what == "score":
        score()
