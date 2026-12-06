"""(Claude, Round 2) Descriptive analyses declared in D50, run on the SAVED D46 grid predictions.

    .venv/Scripts/python.exe code/analysis/overnight/round2/oof_analyses.py      (PYTHONPATH=code/src, OMP_NUM_THREADS=1)

Everything here is DESCRIPTIVE ONLY. Nothing in this file is used to choose a model (D50).
Nothing is refitted: the script only reads saved probabilities and predictions.

Inputs (read-only):
  * C-simple reference cell (plain = D42 finder) per partition:
    results/experiments/overnight_grid/<partition>_real/cells/<id>.npz
    f"{task}__test" = outer-test probabilities (598 x K), f"{task}__oof" = inner out-of-fold probabilities
    (5 outer folds x 598 x K, filled only on that fold's outer-training rows).
    C-simple's prediction = argmax of the outer-test probabilities (exactly as in analyze.py's contrast).
  * nested deployable D46 search predictions: results/tables/overnight/<partition>_real/nested_deployable.csv
    (hard class predictions only, no probabilities, no presence task). So calibration, conformal sets and
    risk-coverage are C-simple only; the search appears where hard predictions are enough.

Outputs: results/tables/overnight/round2/descriptive/ (one file group per analysis, plus SUMMARY.md).

Words used below:
  * record    = one row of the 598-row cohort (a child's visit with all four spots). 30 children have 2 records.
  * murmur classes = classes 1..K-1 of a task (class 0 is Normal).
  * main score (UMS) = mean over timing, shape, pitch, quality of macro recall over the fixed class list.
  * murmur-only score = per task, mean recall over the murmur classes, counted only on records whose true label
    is a murmur class (a murmur record predicted "Normal" counts as a miss), then averaged over the 4 tasks.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import softmax  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "grid"))
import common  # noqa: E402  (importing common changes the working folder to the project root)
import csimple_ref  # noqa: E402
import procedure as pr  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, MAIN, PARTITIONS, TASKS  # noqa: E402

OUT = "results/tables/overnight/round2/descriptive"
N_BOOT = 2000
SEED = 0
MODELS = ["csimple", "search"]
MODEL_NAMES = {"csimple": "C-simple (plain finder, argmax of outer-test probabilities)",
               "search": "nested deployable D46 search"}


# ------------------------------------------------------------------------------------------------ loading
def load_partition(co, partition):
    """Everything one partition needs: outer folds, C-simple probabilities and predictions, search predictions.

    Search predictions are stored as class indices, -1 where the record is unlabelled for that task."""
    folds = common.Folds(co, partition)
    path = runner.cell_path(csimple_ref.ref_cell("plain"), partition, "real")
    _, d = pr.load_cell(path)
    probs = {t: d[f"{t}__test"].astype(float) for t in TASKS + ["presence"]}
    oof = {t: d[f"{t}__oof"].astype(float) for t in TASKS + ["presence"]}
    cs_pred = {t: probs[t].argmax(1) for t in probs}
    chosen = {t: d[f"{t}__chosen"] for t in probs}
    nd = pd.read_csv(f"{common.TABLES}/{partition}_real/nested_deployable.csv")
    pos = {pid: i for i, pid in enumerate(co.ids)}
    search = {}
    for t in TASKS:
        a = np.full(len(co.ids), -1)
        sub = nd[nd.task == t]
        for pid, yt, yp in zip(sub.patient_id, sub.y_true, sub.y_pred):
            i = pos[pid]
            assert CLASSES[t].index(yt) == co.labels[t][i], "label mismatch with the cohort"
            a[i] = CLASSES[t].index(yp)
        assert np.all((a >= 0) == (co.labels[t] >= 0)), "search predictions must cover exactly the labelled rows"
        search[t] = a
    return {"folds": folds, "outer": folds.outer, "probs": probs, "oof": oof, "cell_path": path, "chosen": chosen,
            "pred": {"csimple": cs_pred, "search": search}}


# ------------------------------------------------------------------------------------------------ small helpers
def wilson(k, n, z=1.959963984540054):
    """Wilson score interval for a proportion k/n (better than 'p +/- 1.96 SE' when n is small or p is near 0/1)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def macro_recall_fixed(y, pred, K):
    """Mean recall over the fixed class list 0..K-1 (the protocol's per-task score)."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(K)]))


def murmur_only(y, pred, K):
    """Mean recall over murmur classes 1..K-1, on records whose true label is a murmur class."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(1, K)]))


def main_score(y_by_task, pred_by_task, rows=None):
    vals = []
    for t in MAIN:
        y, p = y_by_task[t], pred_by_task[t]
        m = y >= 0 if rows is None else rows & (y >= 0)
        vals.append(macro_recall_fixed(y[m], p[m], len(CLASSES[t])))
    return float(np.mean(vals))


def kappa(a, b, K):
    """Cohen's kappa: (observed agreement - agreement expected by chance) / (1 - chance agreement).
    Chance agreement uses each rater's own class frequencies. NaN if chance agreement is 1."""
    po = np.mean(a == b)
    pa = np.bincount(a, minlength=K) / len(a)
    pb = np.bincount(b, minlength=K) / len(b)
    pe = float(np.sum(pa * pb))
    if pe >= 1 - 1e-12:
        return float("nan")
    return float((po - pe) / (1 - pe))


def write_csv(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/{name}", index=False)
    return f"{OUT}/{name}"


def write_json(obj, name):
    common.atomic_write_json(f"{OUT}/{name}", obj)
    return f"{OUT}/{name}"


# ------------------------------------------------------------------------------------------------ analysis 1
def detection_split(co, data):
    """1. Murmur-only / detection split.

    Idea: the main score mixes two jobs. (a) Detection: is there a murmur at all (Normal vs murmur)?
    (b) Typing: given a murmur, which type is it? We score them separately.
      * Detection recall of Normal = share of truly Normal records predicted Normal; of murmur = share of
        murmur records predicted as any murmur class. For C-simple it is read from its presence head
        (P(murmur) >= 0.5) and also from every task head (prediction != Normal). The search has no presence
        head, so only the task-head versions exist for it.
      * Murmur-only score per task (see module docstring), with the split of the murmur records' errors into
        'missed' (predicted Normal) and 'wrong type' (predicted another murmur class).
      * Main score, for reference.
    Then a paired bootstrap of search - C-simple on the murmur-only scale: D46's stratified child bootstrap
    (2,000 draws, seed 0, one resample matrix per task), each draw restricted to its murmur records.
    Predictions are held fixed: the interval shows test-set sampling only, not training or search variance."""
    det_rows, task_rows, boot_out = [], [], {}
    for part in PARTITIONS:
        D = data[part]
        for model in MODELS:
            pred = D["pred"][model]
            sources = (["presence"] if model == "csimple" else []) + TASKS
            for src in sources:
                y = co.labels[src]
                m = y >= 0
                truth = (y[m] > 0).astype(int)
                said = (pred[src][m] > 0).astype(int)
                det_rows.append({"partition": part, "model": model, "detection_from": src + " head",
                                 "n_normal": int(np.sum(truth == 0)), "n_murmur": int(np.sum(truth == 1)),
                                 "recall_normal": float(np.mean(said[truth == 0] == 0)),
                                 "recall_murmur": float(np.mean(said[truth == 1] == 1))})
            mo = []
            for t in MAIN:
                y, p, K = co.labels[t], pred[t], len(CLASSES[t])
                mm = y > 0
                mo.append(murmur_only(y, p, K))
                lab = y >= 0
                task_rows.append({"partition": part, "model": model, "task": t, "n_murmur_records": int(mm.sum()),
                                  "murmur_only_recall": mo[-1],
                                  "share_murmur_predicted_normal": float(np.mean(p[mm] == 0)),
                                  "share_murmur_wrong_type": float(np.mean((p[mm] > 0) & (p[mm] != y[mm]))),
                                  "normal_recall": float(np.mean(p[y == 0] == 0)),
                                  "macro_recall_fixed": macro_recall_fixed(y[lab], p[lab], K)})
            task_rows.append({"partition": part, "model": model, "task": "mean of 4 (timing, shape, pitch, quality)",
                              "n_murmur_records": np.nan, "murmur_only_recall": float(np.mean(mo)),
                              "share_murmur_predicted_normal": np.nan, "share_murmur_wrong_type": np.nan,
                              "normal_recall": np.nan, "macro_recall_fixed": main_score(co.labels, pred)})
        # paired bootstrap, murmur-only scale
        boot = pr.StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN, n_boot=N_BOOT, seed=SEED)
        diffs = np.zeros(N_BOOT)
        per_task = {}
        for t in MAIN:
            y, K = co.labels[t], len(CLASSES[t])
            a, b = D["pred"]["search"][t], D["pred"]["csimple"][t]
            dt = np.zeros(N_BOOT)
            for i, rows in enumerate(boot.rows[t]):
                r = rows[y[rows] > 0]
                dt[i] = murmur_only(y[r], a[r], K) - murmur_only(y[r], b[r], K)
            diffs += dt / len(MAIN)
            per_task[t] = {"diff": murmur_only(y, a, K) - murmur_only(y, b, K),
                           "ci95": np.quantile(dt, [0.025, 0.975]).tolist()}
        point = np.mean([murmur_only(co.labels[t], D["pred"]["search"][t], len(CLASSES[t])) for t in MAIN]) - \
            np.mean([murmur_only(co.labels[t], D["pred"]["csimple"][t], len(CLASSES[t])) for t in MAIN])
        # check: the same bootstrap on the main score must reproduce the saved D46 contrast
        chk = boot.diff(D["pred"]["search"], D["pred"]["csimple"], co.labels)
        saved = json.load(open(f"{common.TABLES}/{part}_real/contrast_deployable.json"))
        boot_out[part] = {"murmur_only_search_minus_csimple": float(point),
                          "ci95": np.quantile(diffs, [0.025, 0.975]).tolist(),
                          "ci90": np.quantile(diffs, [0.05, 0.95]).tolist(),
                          "per_task": per_task, "n_boot": N_BOOT, "seed": SEED,
                          "check_main_score_diff_recomputed": chk["diff"], "check_main_score_ci95_recomputed": chk["ci95"],
                          "check_main_score_diff_saved_contrast": saved["diff"],
                          "check_main_score_ci95_saved_contrast": saved["ci95"]}
        assert abs(chk["diff"] - saved["diff"]) < 1e-9 and np.allclose(chk["ci95"], saved["ci95"]), "contrast mismatch"
    boot_out["note"] = ("D46 stratified child bootstrap (2,000 draws, seed 0, one resample matrix per task), each draw "
                        "restricted to records whose true label is a murmur class; predictions held fixed.")
    return (write_csv(pd.DataFrame(det_rows), "detection_recall.csv"),
            write_csv(pd.DataFrame(task_rows), "murmur_only_scores.csv"),
            write_json(boot_out, "murmur_only_bootstrap.json"))


# ------------------------------------------------------------------------------------------------ analysis 2
def per_class_wilson(co, data):
    """2. Per-class recall with Wilson 95% intervals.

    Idea: an average hides which classes fail. For every task and class we count n (true records of that class)
    and how many were predicted correctly, and give a Wilson interval, which stays sensible for tiny n
    (e.g. timing 'Mid' has 12 records). Records are counted as independent here (30 children appear twice)."""
    rows = []
    for part in PARTITIONS:
        for model in MODELS:
            pred = data[part]["pred"][model]
            for t in TASKS + (["presence"] if model == "csimple" else []):
                y = co.labels[t]
                for c, name in enumerate(CLASSES[t]):
                    m = y == c
                    k, n = int(np.sum(pred[t][m] == c)), int(m.sum())
                    lo, hi = wilson(k, n)
                    rows.append({"partition": part, "model": model, "task": t, "class_index": c, "class": name,
                                 "n": n, "n_correct": k, "recall": k / n, "wilson95_lo": lo, "wilson95_hi": hi})
    return write_csv(pd.DataFrame(rows), "per_class_recall_wilson.csv")


# ------------------------------------------------------------------------------------------------ analysis 3
def correlated_ttest(diffs, rho, rope):
    """Bayesian correlated t-test (Benavoli, Corani, Demsar and Zaffalon 2017, JMLR 18(77)).

    Idea: the 20 fold differences (4 repeats x 5 folds) are not independent, because training sets overlap.
    Nadeau and Bengio's correction inflates the variance by rho/(1-rho), with rho = test share = 1/5 = 0.2.
    With a flat prior, the mean difference then has a Student-t posterior:
        df = n - 1,  centre = mean of the differences,  scale = sqrt((1/n + rho/(1-rho)) * sample variance).
    We read off the posterior probability that the true mean difference is below -rope (left: search worse),
    inside [-rope, +rope] (practically equivalent), or above +rope (right: search better)."""
    d = np.asarray(diffs, float)
    n = len(d)
    mean, var = float(d.mean()), float(d.var(ddof=1))
    scale = math.sqrt((1 / n + rho / (1 - rho)) * var)
    post = stats.t(df=n - 1, loc=mean, scale=scale)
    left = float(post.cdf(-rope))
    right = float(post.sf(rope))
    return {"n_differences": n, "mean_difference": mean, "sd_difference": math.sqrt(var), "rho": rho, "rope": rope,
            "posterior_df": n - 1, "posterior_scale": scale, "P_left_of_rope": left,
            "P_in_rope": float(1 - left - right), "P_right_of_rope": right}


def bayes_ttest(co, data):
    """3. Bayesian correlated t-test on the per-fold D46 contrast (search - C-simple).

    Per partition and outer fold we compute the main score of each model on that fold's test records only,
    giving 20 paired differences. Run with rho = 0.2 and ROPE +/- 0.03 on the main score (as asked). Two extra
    descriptive lines: ROPE +/- 0.04 (the value D50 states for Round 2), and the murmur-only scale."""
    rows = []
    for part in PARTITIONS:
        D = data[part]
        for k in range(5):
            fold = D["outer"] == k
            ms = {m: main_score(co.labels, D["pred"][m], fold) for m in MODELS}
            mo = {}
            for m in MODELS:
                vals = []
                for t in MAIN:
                    y = co.labels[t]
                    r = fold & (y > 0)
                    vals.append(murmur_only(y[r], D["pred"][m][t][r], len(CLASSES[t])))
                mo[m] = float(np.mean(vals))
            rows.append({"partition": part, "outer_fold": k, "main_csimple": ms["csimple"], "main_search": ms["search"],
                         "main_diff": ms["search"] - ms["csimple"], "murmur_only_csimple": mo["csimple"],
                         "murmur_only_search": mo["search"], "murmur_only_diff": mo["search"] - mo["csimple"]})
    df = pd.DataFrame(rows)
    out = {"main_score_rope_0.03": correlated_ttest(df.main_diff, 0.2, 0.03),
           "main_score_rope_0.04_sensitivity": correlated_ttest(df.main_diff, 0.2, 0.04),
           "murmur_only_rope_0.04_extra": correlated_ttest(df.murmur_only_diff, 0.2, 0.04),
           "note": ("Differences are search - C-simple per partition x outer fold (20). Every class of every task "
                    "has at least 2 test records in every fold, so the fixed class list is used per fold. "
                    "Descriptive only.")}
    return write_csv(df, "fold_differences.csv"), write_json(out, "bayes_correlated_ttest.json")


# ------------------------------------------------------------------------------------------------ analysis 4
def ece(p_pos, y, n_bins=15):
    """Expected calibration error for P(murmur): split [0, 1] into 15 equal-width bins; in each bin compare the
    mean predicted P(murmur) with the observed share of murmur records; weight the gaps by bin size."""
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(p_pos, edges[1:-1]), 0, n_bins - 1)
    tot, table = 0.0, []
    for i in range(n_bins):
        m = b == i
        n = int(m.sum())
        mp = float(p_pos[m].mean()) if n else float("nan")
        ob = float(y[m].mean()) if n else float("nan")
        if n:
            tot += n / len(y) * abs(mp - ob)
        table.append({"bin": i, "bin_lo": edges[i], "bin_hi": edges[i + 1], "n": n, "mean_predicted_p_murmur": mp,
                      "observed_murmur_share": ob})
    return tot, table


def top_label_ece(p, y, n_bins=15):
    """Same idea, but with the confidence of the predicted class (max probability) vs. whether it was right."""
    conf, right = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    return float(sum(np.sum(b == i) / len(y) * abs(conf[b == i].mean() - right[b == i].mean())
                     for i in range(n_bins) if np.any(b == i)))


def prior_correct(p, prior):
    """Undo class weighting. C-simple is trained with balanced class weights (or equal LDA priors), so its
    probabilities behave as if both classes were equally common. Multiplying by the real training class
    frequencies and renormalising (Bayes' rule) puts the real prior back."""
    q = p * prior[None, :]
    return q / q.sum(1, keepdims=True)


def fit_temperature_nll(p, y):
    """One temperature T > 0 that minimises the ordinary (unweighted) log loss of softmax(log p / T).
    T > 1 softens over-confident probabilities, T < 1 sharpens them. Searched over log T in [log 0.05, log 20]."""
    lp = np.log(np.clip(p, 1e-12, 1))

    def loss(logT):
        q = softmax(lp / math.exp(logT), axis=1)
        return -np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)))
    r = minimize_scalar(loss, bounds=(math.log(0.05), math.log(20)), method="bounded", options={"xatol": 1e-6})
    return math.exp(r.x)


def calibration(co, data):
    """4. Calibration of C-simple's presence probabilities (Normal vs murmur).

    Three versions of each record's outer-test probability, all built per outer fold k from fold k's own training
    information only:
      raw              : as saved;
      prior-corrected  : prior_correct() with the presence class frequencies of fold k's outer-training records;
      + temperature    : the prior-corrected probability softened/sharpened by one temperature fitted (plain log
                         loss) on fold k's inner out-of-fold probabilities, after the same prior correction.
    Scores, pooled over the labelled records of each partition: ECE on P(murmur) (15 bins), top-label ECE,
    Brier score (mean squared error of P(murmur)), log loss, and the recall of each class when we call 'murmur'
    at P(murmur) >= 0.5 (to show what each version would do as a hard decision)."""
    rows, rel, temps = [], [], []
    y_all = co.labels["presence"]
    for part in PARTITIONS:
        D = data[part]
        P, OOF, outer = D["probs"]["presence"], D["oof"]["presence"], D["outer"]
        versions = {v: np.full_like(P, np.nan) for v in ["raw", "prior_corrected", "prior_corrected_temperature"]}
        for k in range(5):
            tr = (outer != k) & (y_all >= 0)
            te = outer == k
            prior = np.bincount(y_all[tr], minlength=2) / tr.sum()
            inner_p = OOF[k][tr]
            assert not np.isnan(inner_p).any()
            T = fit_temperature_nll(prior_correct(inner_p, prior), y_all[tr])
            temps.append({"partition": part, "outer_fold": k, "train_prior_normal": prior[0],
                          "train_prior_murmur": prior[1], "temperature": T})
            pc = prior_correct(P[te], prior)
            versions["raw"][te] = P[te]
            versions["prior_corrected"][te] = pc
            versions["prior_corrected_temperature"][te] = softmax(np.log(np.clip(pc, 1e-12, 1)) / T, axis=1)
        m = y_all >= 0
        y = y_all[m]
        for v, Q in versions.items():
            q = Q[m]
            e, table = ece(q[:, 1], y)
            said = (q[:, 1] >= 0.5).astype(int)
            rows.append({"partition": part, "version": v, "n": int(m.sum()), "n_murmur": int(y.sum()),
                         "ece15_p_murmur": e, "ece15_top_label": top_label_ece(q, y),
                         "brier": float(np.mean((q[:, 1] - y) ** 2)),
                         "log_loss": float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)))),
                         "mean_p_murmur": float(q[:, 1].mean()), "observed_murmur_share": float(y.mean()),
                         "recall_normal_at_0.5": float(np.mean(said[y == 0] == 0)),
                         "recall_murmur_at_0.5": float(np.mean(said[y == 1] == 1))})
            for r in table:
                rel.append({"partition": part, "version": v, **r})
    return (write_csv(pd.DataFrame(rows), "calibration_presence.csv"),
            write_csv(pd.DataFrame(rel), "calibration_reliability_table.csv"),
            write_csv(pd.DataFrame(temps), "calibration_temperatures.csv"))


# ------------------------------------------------------------------------------------------------ analysis 5
def conformal_quantile(scores, alpha):
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest calibration score (infinite if that rank
    is above n, which means 'include every class')."""
    n = len(scores)
    r = math.ceil((n + 1) * (1 - alpha))
    if r > n:
        return float("inf")
    return float(np.sort(scores)[r - 1])


def conformal(co, data):
    """5. Conformal prediction sets from C-simple's probabilities.

    Idea: instead of one guessed class, give a SET of classes that contains the true class for about 1 - alpha of
    records. A nonconformity score says how 'strange' a label is for a record:
      standard       : 1 - p(true class)
      prior-adjusted : -p(y|x) / pi(y), pi = class shares among the calibration records (lets rare classes in
                       more easily).
    The threshold q is the conformal quantile of the calibration records' scores; a test record's set is every
    class whose score is <= q. The guarantee is marginal (over all records) and needs the calibration and test
    scores to be exchangeable (come from the same kind of model in the same way).
    Two calibration sources, both giving sets for fold k's outer-test records:
      other_folds_outer_test (as asked, cross-conformal by outer fold): calibration = the labelled records of the
          other four folds, with THEIR outer-test probabilities. Caveat: those come from the other folds' models,
          and C-simple picks its setup (e.g. L2 LR vs PCA + LDA) separately in each fold, so the probability
          scales can differ between folds. Per-fold coverage is reported to show this.
      own_fold_inner_oof (extra): calibration = fold k's own outer-training records with their inner out-of-fold
          probabilities from the same chosen setup (models fitted on 3/4 of the outer training set).
    A class-conditional guarantee needs at least 1/alpha - 1 calibration records of that class; classes below
    this in any fold are flagged."""
    summ, percls = [], []
    for part in PARTITIONS:
        D = data[part]
        for t in TASKS:
            y, P, OOF, K = co.labels[t], D["probs"][t], D["oof"][t], len(CLASSES[t])
            for source in ("other_folds_outer_test", "own_fold_inner_oof"):
                for alpha in (0.1, 0.2):
                    for kind in ("standard", "prior_adjusted"):
                        sets = np.zeros((len(y), K), dtype=bool)
                        ncal_min = np.full(K, 10 ** 9)
                        fold_cov = []
                        for k in range(5):
                            cal = (D["outer"] != k) & (y >= 0)
                            te = (D["outer"] == k) & (y >= 0)
                            Pc = P[cal] if source == "other_folds_outer_test" else OOF[k][cal]
                            assert not np.isnan(Pc).any()
                            yc = y[cal]
                            ncal_min = np.minimum(ncal_min, np.bincount(yc, minlength=K))
                            if kind == "standard":
                                s_cal = 1 - Pc[np.arange(len(yc)), yc]
                                s_te = 1 - P[te]
                            else:
                                pi = np.bincount(yc, minlength=K) / len(yc)
                                s_cal = -Pc[np.arange(len(yc)), yc] / pi[yc]
                                s_te = -P[te] / pi[None, :]
                            q = conformal_quantile(s_cal, alpha)
                            sets[te] = s_te <= q
                            fold_cov.append(float(np.mean(sets[np.flatnonzero(te), y[te]])))
                        m = y >= 0
                        cov = sets[np.flatnonzero(m), y[m]]
                        size = sets[m].sum(1)
                        summ.append({"partition": part, "task": t, "calibration": source, "alpha": alpha, "score": kind,
                                     "n": int(m.sum()), "marginal_coverage": float(cov.mean()),
                                     "target_coverage": 1 - alpha, "min_fold_coverage": min(fold_cov),
                                     "max_fold_coverage": max(fold_cov),
                                     "mean_set_size": float(size.mean()), "share_empty_sets": float(np.mean(size == 0)),
                                     "share_singletons": float(np.mean(size == 1)),
                                     "share_full_sets": float(np.mean(size == K))})
                        for c in range(K):
                            mc = y == c
                            percls.append({"partition": part, "task": t, "calibration": source, "alpha": alpha,
                                           "score": kind, "class": CLASSES[t][c], "n": int(mc.sum()),
                                           "n_calibration_min_over_folds": int(ncal_min[c]),
                                           "coverage": float(sets[np.flatnonzero(mc), c].mean()),
                                           "mean_set_size": float(sets[mc].sum(1).mean()),
                                           "class_conditional_guarantee_impossible": bool(ncal_min[c] < 1 / alpha - 1)})
    return write_csv(pd.DataFrame(summ), "conformal_summary.csv"), write_csv(pd.DataFrame(percls), "conformal_per_class.csv")


def chosen_setups(co, data):
    """C-simple's chosen setup (out of its 17) per partition, task and outer fold, read from the cell file.
    Context for the conformal caveat: different folds can use different model families."""
    rows = []
    for part in PARTITIONS:
        for t in TASKS + ["presence"]:
            for k, i in enumerate(data[part]["chosen"][t]):
                rows.append({"partition": part, "task": t, "outer_fold": k, "setup_index": int(i),
                             "setup": f"{csimple_ref.setups[i][0]} {csimple_ref.setups[i][1]}"})
    return write_csv(pd.DataFrame(rows), "csimple_chosen_setups.csv")


# ------------------------------------------------------------------------------------------------ analysis 6
def selective(co, data):
    """6. Selective classification (the model may abstain on its least confident records).

    Confidence = C-simple's largest class probability. Sort records from most to least confident. Keeping the top
    m records gives coverage m/N.
      risk(m)             = errors among the kept m / m        (selective risk; the risk-coverage curve)
      generalised risk(m) = errors among the kept m / N        (Traub et al. 2024: counts only accepted errors)
      AURC  = mean of risk(m)             over m = 1..N   (lower = better)
      AUGRC = mean of generalised risk(m) over m = 1..N   (lower = better)
    'Error' here is a plain wrong class (accuracy-based), as in the AURC/AUGRC definitions. At coverage 0.9, 0.8,
    0.7 (and 1.0 for reference) we also give the macro recall of the kept records (over classes that still have
    kept records) and, per class, the share of that class's records that are kept: if rare classes are dropped
    first, their share falls fastest. Probabilities of all five outer folds are pooled per partition; ties in
    confidence keep cohort order."""
    curve, summ, covrows = [], [], []
    for part in PARTITIONS:
        D = data[part]
        for t in TASKS:
            y, P, K = co.labels[t], D["probs"][t], len(CLASSES[t])
            m = np.flatnonzero(y >= 0)
            conf, pred, yy = P[m].max(1), P[m].argmax(1), y[m]
            order = np.argsort(-conf, kind="mergesort")
            err = (pred[order] != yy[order]).astype(float)
            N = len(m)
            cum = np.cumsum(err)
            kept = np.arange(1, N + 1)
            risk, grisk = cum / kept, cum / N
            for i in range(N):
                curve.append({"partition": part, "task": t, "kept": i + 1, "coverage": (i + 1) / N,
                              "confidence_threshold": conf[order[i]], "selective_risk": risk[i],
                              "generalised_risk": grisk[i]})
            summ.append({"partition": part, "task": t, "n": N, "error_rate_full_coverage": float(err.mean()),
                         "AURC": float(risk.mean()), "AUGRC": float(grisk.mean())})
            for c_ in (1.0, 0.9, 0.8, 0.7):
                nk = math.ceil(c_ * N)
                keep = order[:nk]
                yk, pk = yy[keep], pred[keep]
                present = [c for c in range(K) if np.any(yk == c)]
                row = {"partition": part, "task": t, "coverage": c_, "n_kept": nk,
                       "macro_recall_kept": float(np.mean([np.mean(pk[yk == c] == c) for c in present])),
                       "n_classes_with_kept_records": len(present), "selective_risk": float(np.mean(pk != yk))}
                for c in range(K):
                    row[f"share_kept_class{c}_{CLASSES[t][c]}"] = float(np.sum(yk == c) / np.sum(yy == c))
                covrows.append(row)
    return (write_csv(pd.DataFrame(summ), "selective_aurc_augrc.csv"),
            write_csv(pd.DataFrame(covrows), "selective_at_coverage.csv"),
            write_csv(pd.DataFrame(curve), "selective_risk_coverage_curves.csv"))


# ------------------------------------------------------------------------------------------------ analysis 7
def label_ceiling(co, data):
    """7. Label ceiling on children recorded twice.

    Idea: 30 children have two records in the cohort (two visits, each labelled separately). If the two labels of
    the same child agree only moderately, no model can be expected to agree with 'the' label much better.
    Per task (pairs where both records are labelled), Cohen's kappa between:
      label A vs label B                  (how repeatable the labels themselves are; same in every partition)
      prediction A vs label B, and prediction B vs label A (a model predicting the other visit)
      prediction A vs prediction B        (how repeatable the model is across visits)
    A = the record with the smaller patient_id. Both records of a child are always in the same outer fold.
    95% intervals: bootstrap over children (pairs), 2,000 draws, seed 0, percentile; draws where kappa is undefined
    (only one class present) are left out and counted. Raw agreement (share identical) is given beside kappa."""
    g = pd.Series(co.groups)
    counts = g.value_counts()
    assert counts.max() <= 2
    pairs = []
    for grp in counts[counts == 2].index:
        idx = np.flatnonzero(co.groups == grp)
        idx = idx[np.argsort(co.ids[idx])]
        pairs.append(idx)
    pairs = np.array(pairs)
    rows = []

    def add(part, model, t, comp, a, b, K, draws_t):
        point = kappa(a, b, K)
        bs = np.array([kappa(a[d], b[d], K) for d in draws_t])
        ok = ~np.isnan(bs)
        lo, hi = (np.quantile(bs[ok], [0.025, 0.975]) if ok.any() else (np.nan, np.nan))
        rows.append({"partition": part, "model": model, "task": t, "comparison": comp, "n_pairs": len(a),
                     "kappa": point, "kappa_ci95_lo": float(lo), "kappa_ci95_hi": float(hi),
                     "n_boot_undefined": int((~ok).sum()), "raw_agreement": float(np.mean(a == b))})

    for t in TASKS + ["presence"]:
        y, K = co.labels[t], len(CLASSES[t])
        ok_pairs = pairs[(y[pairs[:, 0]] >= 0) & (y[pairs[:, 1]] >= 0)]
        A, B = ok_pairs[:, 0], ok_pairs[:, 1]
        # resample children: draw indices into the pairs that are labelled for this task (same seed every task)
        rng = np.random.default_rng(SEED)
        draws_t = [rng.integers(0, len(ok_pairs), len(ok_pairs)) for _ in range(N_BOOT)]
        add("all", "labels", t, "label A vs label B", y[A], y[B], K, draws_t)
        for part in PARTITIONS:
            for model in MODELS:
                if t not in data[part]["pred"][model]:
                    continue
                p = data[part]["pred"][model][t]
                add(part, model, t, "prediction A vs label B", p[A], y[B], K, draws_t)
                add(part, model, t, "prediction B vs label A", p[B], y[A], K, draws_t)
                add(part, model, t, "prediction A vs prediction B", p[A], p[B], K, draws_t)
    return write_csv(pd.DataFrame(rows), "label_ceiling_kappa.csv"), len(pairs)


# ------------------------------------------------------------------------------------------------ summary
def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(lo, hi):
    return f"[{f3(lo)}, {f3(hi)}]"


def write_summary(n_pairs):
    """SUMMARY.md: every headline number, read back from the files written above, with its file name."""
    L = []
    w = L.append
    rd = lambda n: pd.read_csv(f"{OUT}/{n}")  # noqa: E731
    w("# Round 2 descriptive analyses on saved D46 predictions (D50)\n")
    w("Descriptive only: none of these numbers is used to choose a model. Written by "
      "`code/analysis/overnight/round2/oof_analyses.py`; every number below is copied from the file named beside it "
      "(all in `results/tables/overnight/round2/descriptive/`). 'C-simple' = the grid's C-simple reference cell with "
      "the D42 finder (argmax of its outer-test probabilities); 'search' = the nested deployable D46 search. "
      "Records: 598 (568 children). Nothing was refitted.\n")

    w("## 1. Murmur-only / detection split\n")
    ms = rd("murmur_only_scores.csv")
    det = rd("detection_recall.csv")
    w("Source: `murmur_only_scores.csv`, `detection_recall.csv`, `murmur_only_bootstrap.json`.\n")
    w("| partition | model | main score | murmur-only (mean of 4) | detection recall Normal / murmur (presence head) "
      "| detection recall Normal / murmur (grading head) |")
    w("|---|---|---|---|---|---|")
    for part in PARTITIONS:
        for model in MODELS:
            r = ms[(ms.partition == part) & (ms.model == model) & ms.task.str.startswith("mean")].iloc[0]
            dp = det[(det.partition == part) & (det.model == model) & (det.detection_from == "presence head")]
            dg = det[(det.partition == part) & (det.model == model) & (det.detection_from == "grading head")].iloc[0]
            pres = f"{f3(dp.iloc[0].recall_normal)} / {f3(dp.iloc[0].recall_murmur)}" if len(dp) else "no presence head"
            w(f"| {part} | {model} | {f3(r.macro_recall_fixed)} | {f3(r.murmur_only_recall)} | {pres} | "
              f"{f3(dg.recall_normal)} / {f3(dg.recall_murmur)} |")
    n0 = det.iloc[0]
    w(f"\nDetection counts (presence labels): n Normal = {int(n0.n_normal)}, n murmur = {int(n0.n_murmur)}. "
      "Per-task murmur-only recall, the share of murmur records predicted Normal ('missed') and the share given the "
      "wrong murmur type are in `murmur_only_scores.csv`; detection from each task head is in `detection_recall.csv`.\n")
    w("Errors on murmur records, mean over the 4 tasks and 4 partitions (`murmur_only_scores.csv`):\n")
    t4 = ms[~ms.task.str.startswith("mean")]
    for model in MODELS:
        s = t4[t4.model == model]
        w(f"- {model}: share predicted Normal {f3(s.share_murmur_predicted_normal.mean())}, share wrong murmur type "
          f"{f3(s.share_murmur_wrong_type.mean())}.")
    bj = json.load(open(f"{OUT}/murmur_only_bootstrap.json"))
    w("\nPaired bootstrap, search − C-simple, murmur-only scale (`murmur_only_bootstrap.json`):\n")
    w("| partition | difference | 95% interval | 90% interval |")
    w("|---|---|---|---|")
    for part in PARTITIONS:
        b = bj[part]
        w(f"| {part} | {f3(b['murmur_only_search_minus_csimple'])} | {ci(*b['ci95'])} | {ci(*b['ci90'])} |")
    w("\nCheck: the same bootstrap code reproduces each partition's saved D46 main-score contrast "
      "(`check_*` fields in the JSON).\n")

    w("## 2. Per-class recall with Wilson 95% intervals\n")
    pc = rd("per_class_recall_wilson.csv")
    w("Source: `per_class_recall_wilson.csv` (all tasks, both models, every partition). Primary partition shown:\n")
    w("| task | class | n | C-simple recall [Wilson 95%] | search recall [Wilson 95%] |")
    w("|---|---|---|---|---|")
    p0 = pc[pc.partition == "primary"]
    for t in TASKS + ["presence"]:
        for c in CLASSES[t]:
            a = p0[(p0.model == "csimple") & (p0.task == t) & (p0["class"] == c)].iloc[0]
            b = p0[(p0.model == "search") & (p0.task == t) & (p0["class"] == c)]
            sb = f"{f3(b.iloc[0].recall)} {ci(b.iloc[0].wilson95_lo, b.iloc[0].wilson95_hi)}" if len(b) else "n/a"
            w(f"| {t} | {c} | {int(a.n)} | {f3(a.recall)} {ci(a.wilson95_lo, a.wilson95_hi)} | {sb} |")

    w("\n## 3. Bayesian correlated t-test (search − C-simple, 20 fold differences)\n")
    bt = json.load(open(f"{OUT}/bayes_correlated_ttest.json"))
    w("Source: `bayes_correlated_ttest.json` (per-fold scores in `fold_differences.csv`). rho = 0.2.\n")
    w("| scale | ROPE | mean difference | SD | P(left: search worse) | P(in ROPE) | P(right: search better) |")
    w("|---|---|---|---|---|---|---|")
    for key, lab in [("main_score_rope_0.03", "main score (as asked)"),
                     ("main_score_rope_0.04_sensitivity", "main score (D50 ROPE, sensitivity)"),
                     ("murmur_only_rope_0.04_extra", "murmur-only (extra)")]:
        r = bt[key]
        w(f"| {lab} | ±{r['rope']} | {f3(r['mean_difference'])} | {f3(r['sd_difference'])} | {f3(r['P_left_of_rope'])} | "
          f"{f3(r['P_in_rope'])} | {f3(r['P_right_of_rope'])} |")

    w("\n## 4. Calibration of C-simple's presence probabilities\n")
    cal = rd("calibration_presence.csv")
    tp = rd("calibration_temperatures.csv")
    w("Source: `calibration_presence.csv` (reliability bins in `calibration_reliability_table.csv`, fitted "
      "temperatures in `calibration_temperatures.csv`).\n")
    w("| partition | version | ECE (15 bins, P(murmur)) | top-label ECE | Brier | log loss | mean P(murmur) | "
      "observed murmur share | recall Normal / murmur at 0.5 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in cal.iterrows():
        w(f"| {r.partition} | {r.version} | {f3(r.ece15_p_murmur)} | {f3(r.ece15_top_label)} | {f3(r.brier)} | "
          f"{f3(r.log_loss)} | {f3(r.mean_p_murmur)} | {f3(r.observed_murmur_share)} | "
          f"{f3(r['recall_normal_at_0.5'])} / {f3(r['recall_murmur_at_0.5'])} |")
    w(f"\nFitted temperatures (20 folds): min {f3(tp.temperature.min())}, median {f3(tp.temperature.median())}, "
      f"max {f3(tp.temperature.max())} (`calibration_temperatures.csv`).\n")

    w("## 5. Conformal prediction sets (C-simple)\n")
    cs = rd("conformal_summary.csv")
    cp = rd("conformal_per_class.csv")
    ch = rd("csimple_chosen_setups.csv")
    w("Source: `conformal_summary.csv`, `conformal_per_class.csv`. Calibration 'other folds' = cross-conformal by "
      "outer fold as asked (other four folds' outer-test probabilities); 'own inner OOF' = extra variant, fold k's "
      "own inner out-of-fold probabilities. Mean over the 4 partitions; per-fold coverage range = min and max over "
      "the 20 partition x fold cells:\n")
    w("| task | calibration | alpha | score | marginal coverage | per-fold coverage range | mean set size | "
      "share empty | share full |")
    w("|---|---|---|---|---|---|---|---|---|")
    g = cs.groupby(["task", "calibration", "alpha", "score"], sort=False).agg(
        cov_mean=("marginal_coverage", "mean"), fmin=("min_fold_coverage", "min"), fmax=("max_fold_coverage", "max"),
        size_mean=("mean_set_size", "mean"), empty_mean=("share_empty_sets", "mean"),
        full_mean=("share_full_sets", "mean")).reset_index()
    for _, r in g.iterrows():
        cal = "other folds" if r.calibration == "other_folds_outer_test" else "own inner OOF"
        w(f"| {r.task} | {cal} | {r.alpha} | {r.score} | {f3(r.cov_mean)} | {ci(r.fmin, r.fmax)} | "
          f"{f3(r.size_mean)} | {f3(r.empty_mean)} | {f3(r.full_mean)} |")
    nset = ch[ch.task.isin(TASKS)].groupby(["partition", "task"]).setup.nunique()
    w(f"\nC-simple used more than one distinct setup across the 5 outer folds in {int((nset > 1).sum())} of "
      f"{len(nset)} partition x task cells (`csimple_chosen_setups.csv`).\n")
    w("Per-class coverage, calibration 'other folds' (as asked), mean over the 4 partitions "
      "(`conformal_per_class.csv`); 'flag' = fewer calibration records than 1/alpha − 1 in at least one fold "
      "(no class-conditional guarantee possible):\n")
    w("| task | class | n | alpha | coverage (standard) | coverage (prior-adjusted) | flag |")
    w("|---|---|---|---|---|---|---|")
    gp = cp[cp.calibration == "other_folds_outer_test"].groupby(["task", "class", "alpha", "score"], sort=False).agg(
        n=("n", "first"), cov_mean=("coverage", "mean"), flag=("class_conditional_guarantee_impossible", "any")).reset_index()
    for t in TASKS:
        for c in CLASSES[t]:
            for alpha in (0.1, 0.2):
                s = gp[(gp.task == t) & (gp["class"] == c) & (gp.alpha == alpha)]
                a = s[s.score == "standard"].iloc[0]
                b = s[s.score == "prior_adjusted"].iloc[0]
                w(f"| {t} | {c} | {int(a.n)} | {alpha} | {f3(a.cov_mean)} | {f3(b.cov_mean)} | {'yes' if a.flag else 'no'} |")
    fl = cp[cp.class_conditional_guarantee_impossible]
    w(f"\nFlagged rows in `conformal_per_class.csv` (both calibration sources): {len(fl)}. Smallest calibration count "
      f"of any class in any fold: {int(cp.n_calibration_min_over_folds.min())} "
      f"(threshold 1/alpha − 1 = 9 at alpha 0.1, 4 at alpha 0.2).\n")

    w("\n## 6. Selective classification (C-simple, confidence = max probability)\n")
    sa = rd("selective_aurc_augrc.csv")
    sc = rd("selective_at_coverage.csv")
    w("Source: `selective_aurc_augrc.csv`, `selective_at_coverage.csv` (full curves in "
      "`selective_risk_coverage_curves.csv`). Mean over the 4 partitions:\n")
    w("| task | error rate at full coverage | AURC | AUGRC |")
    w("|---|---|---|---|")
    for t, s in sa.groupby("task", sort=False):
        w(f"| {t} | {f3(s.error_rate_full_coverage.mean())} | {f3(s.AURC.mean())} | {f3(s.AUGRC.mean())} |")
    w("\nMacro recall of kept records and share of each class's records kept, mean over the 4 partitions "
      "(`selective_at_coverage.csv`):\n")
    for t in TASKS:
        s = sc[sc.task == t]
        cols = [f"share_kept_class{c}_{n}" for c, n in enumerate(CLASSES[t])]
        w(f"| {t}: coverage | macro recall of kept | " + " | ".join(f"share of {n} kept" for n in CLASSES[t]) + " |")
        w("|---" * (2 + len(cols)) + "|")
        for cv, x in s.groupby("coverage", sort=False):
            w(f"| {cv} | {f3(x.macro_recall_kept.mean())} | " + " | ".join(f3(x[c].mean()) for c in cols) + " |")
        w("")

    w("\n## 7. Label ceiling on children recorded twice\n")
    lc = rd("label_ceiling_kappa.csv")
    w(f"Source: `label_ceiling_kappa.csv`. Children with two records in the cohort: {n_pairs}. n pairs per task = "
      "pairs where both records are labelled. Kappa with child-level bootstrap 95% interval; prediction rows are the "
      "mean of the 4 partitions' point kappas (per-partition values and intervals in the CSV).\n")
    w("| task | n pairs | label A vs B | C-simple pred vs other label (A→B / B→A) | C-simple pred A vs pred B | "
      "search pred vs other label (A→B / B→A) | search pred A vs pred B |")
    w("|---|---|---|---|---|---|---|")
    for t in TASKS + ["presence"]:
        s = lc[lc.task == t]
        lab = s[s.comparison == "label A vs label B"].iloc[0]

        def mk(model, comp):
            x = s[(s.model == model) & (s.comparison == comp)]
            return f3(x.kappa.mean()) if len(x) else "n/a"
        w(f"| {t} | {int(lab.n_pairs)} | {f3(lab.kappa)} {ci(lab.kappa_ci95_lo, lab.kappa_ci95_hi)} | "
          f"{mk('csimple', 'prediction A vs label B')} / {mk('csimple', 'prediction B vs label A')} | "
          f"{mk('csimple', 'prediction A vs prediction B')} | "
          f"{mk('search', 'prediction A vs label B')} / {mk('search', 'prediction B vs label A')} | "
          f"{mk('search', 'prediction A vs prediction B')} |")
    w("\nRaw agreement and the number of bootstrap draws where kappa was undefined are in the CSV.\n")
    with open(f"{OUT}/SUMMARY.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    co = common.Cohort()
    data = {p: load_partition(co, p) for p in PARTITIONS}
    write_json({"inputs": {p: {"csimple_cell": data[p]["cell_path"],
                               "search_predictions": f"{common.TABLES}/{p}_real/nested_deployable.csv"}
                           for p in PARTITIONS},
                "n_records": int(len(co.ids)), "n_children": int(len(np.unique(co.groups))),
                "n_boot": N_BOOT, "seed": SEED, "descriptive_only": True}, "inputs.json")
    print("1", detection_split(co, data), flush=True)
    print("2", per_class_wilson(co, data), flush=True)
    print("3", bayes_ttest(co, data), flush=True)
    print("4", calibration(co, data), flush=True)
    print("5", conformal(co, data), chosen_setups(co, data), flush=True)
    print("6", selective(co, data), flush=True)
    path, n_pairs = label_ceiling(co, data)
    print("7", path, n_pairs, flush=True)
    write_summary(n_pairs)
    print("SUMMARY.md written", flush=True)


if __name__ == "__main__":
    main()
