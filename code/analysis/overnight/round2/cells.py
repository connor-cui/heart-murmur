"""Round 2 cells of decision D50 (docs/decisions.md): R0, R1, R2 and their two confirmatory contrasts.

Plain-language summary
----------------------
* R0 (reference) = C-simple's saved D46 cell. Each attribute gets a prior shift (tau = 1.5), then a "hard gate":
  if C-simple's own presence model says P(murmur) < 0.5 the child is Normal, otherwise the child gets the most
  likely MURMUR class. Nothing is refitted.
* R1 = the same presence model and gate, but the attribute heads (C-simple's 17-setup menu, same selection rule)
  are trained ONLY on children who have a murmur. The question: do heads that never see the ~80% Normal children
  tell murmur types apart better?
* R2 = R1 plus a "physics" block of 155 hand-made descriptors (when the murmur starts and stops inside systole,
  where it peaks, whether it rises or falls, how high its energy reaches in frequency, how flat its spectrum is).
  The question: do named acoustic descriptors add anything to the 3,340 phase-band numbers?

Because R0, R1 and R2 share one presence model and one gate, they call exactly the same children Normal, so the
contrasts measure only how well murmur TYPES are named. The primary score is murmur-only macro recall.

Run:  .venv/Scripts/python.exe code/analysis/overnight/round2/cells.py <partition|all> [r1|r2|score|all]
Out:  results/experiments/round2/<partition>/<cell>.npz and results/tables/overnight/round2/cells/*.json|csv
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grid"))
import csimple_ref as cref  # noqa: E402  (frozen copy of C-simple; model_c_simple.py is never imported)
import features as fe  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, MAIN, PARTITIONS, Folds, atomic_savez, atomic_write_json  # noqa: E402
from procedure import StratifiedChildBootstrap, load_cell, safe_log  # noqa: E402
from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig  # noqa: E402

OUT = "results/experiments/round2"
TABLES = "results/tables/overnight/round2/cells"
TAU = 1.5
THR_DB = 6.0
SYS_BINS, DIA_BINS = slice(3, 15), slice(18, 26)          # 26 bins = S1 3 | systole 12 | S2 3 | diastole 8
BAND_CENTRES = np.array([np.sqrt(lo * hi) for lo, hi in CycleConfig().bands])


# ------------------------------------------------------------------------------------------- physics block
def physics_recording(env_sys, env_dia, vec835):
    """31 label-free descriptors for one recording (fixed thresholds, nothing fitted).

    Envelope part (bands 25-150, 150-400, 400-800 Hz; 9 numbers each): the systolic envelope minus that band's
    diastolic noise floor = 'excess' e(t). From e(t): mean, max, where the peak is, what fraction of systole is
    > 6 dB above the floor (murmur duration), first and last time it is > 6 dB (onset, offset), early-third minus
    late-third (decrescendo > 0, crescendo < 0), and the linear and quadratic terms of a parabola fitted to e(t)
    (a diamond murmur bulges in the middle, so its quadratic term is negative).
    Spectral part (4 numbers) from the 8-band x 26-bin absolute-dB median beat: systolic excess per band, then the
    excess-weighted centre frequency, the highest band still >= 6 dB above diastole (high-frequency limit, as in
    Noponen et al. 2007), spectral flatness (noise-like vs peaked) and spectral spread.
    """
    es, ed = env_sys.reshape(4, 32), env_dia.reshape(4, 32)
    t = np.linspace(0, 1, 28)
    out = []
    for b in range(3):
        floor = np.median(ed[b, 8:24])
        e = es[b, 2:30] - floor
        above = np.flatnonzero(e > THR_DB)
        quad, lin, _ = np.polyfit(t, e, 2)
        out += [e.mean(), e.max(), e.argmax() / 27.0, len(above) / 28.0,
                above[0] / 27.0 if len(above) else 1.0, above[-1] / 27.0 if len(above) else 0.0,
                e[:9].mean() - e[-9:].mean(), lin, quad]
    absm = vec835[:208].reshape(8, 26)
    exc = absm[:, SYS_BINS].mean(1) - absm[:, DIA_BINS].mean(1)
    w = np.clip(exc, 0, None)
    if w.sum() > 0:
        centroid = float((w * BAND_CENTRES).sum() / w.sum())
        spread = float(np.sqrt((w * (BAND_CENTRES - centroid) ** 2).sum() / w.sum()))
    else:
        centroid, spread = 0.0, 0.0
    hi = np.flatnonzero(exc >= THR_DB)
    lin6 = 10 ** (exc[:6] / 10.0)
    flat = float(np.exp(np.mean(np.log(lin6))) / np.mean(lin6))
    out += [centroid, float(BAND_CENTRES[hi[-1]]) if len(hi) else 0.0, flat, spread]
    return np.array(out, dtype="float64")


def physics_child(partition):
    """(598, 155): 31 descriptors x 4 spots, plus a copy of the spot with the largest 150-400 Hz mean excess."""
    src = f"plain_{partition}__none"
    path = f"data/interim/overnight/frontend/{src}.physics.npy"
    if os.path.exists(path):
        R = np.load(path)
    else:
        f = np.load(f"data/interim/overnight/frontend/{src}.npz")
        R = np.array([physics_recording(a, b, c) for a, b, c in zip(f["env_sys"], f["env_dia"], f["b8_26_mediqr"])])
        R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
        np.save(path + ".tmp.npy", R)
        os.replace(path + ".tmp.npy", path)
    rec_ids = np.load(f"data/interim/overnight/frontend/{src}.npz")["recording_id"]
    co = fe.cohort()
    pos = {r: i for i, r in enumerate(rec_ids)}
    R = R[[pos[r] for r in co.recordings.recording_id]]
    X = np.zeros((len(co.ids), 4, R.shape[1]), dtype="float32")
    for i, spots in enumerate(co.spot_rows()):
        for s in range(4):
            if len(spots[s]):
                X[i, s] = R[spots[s]].mean(axis=0)
    loud = X[:, :, 9].argmax(1)                          # index 9 = mean excess of the 150-400 Hz band
    return np.hstack([X.reshape(len(X), -1), X[np.arange(len(X)), loud]])


# ------------------------------------------------------------------------------------------- murmur-only heads
def murmur_head_cell(partition, with_physics):
    """C-simple's 17-setup menu fitted on murmur children only, nested exactly like C-simple (D50 R1 / R2)."""
    name = "R2" if with_physics else "R1"
    path = f"{OUT}/{partition}/{name}.npz"
    if os.path.exists(path):
        return path
    t0 = time.time()
    co = fe.cohort()
    folds = Folds(co, partition)
    X = fe.child_tensor(cref.ref_cell("plain"), partition).reshape(len(co.ids), -1)
    if with_physics:
        X = np.hstack([X, physics_child(partition)]).astype("float32")
    arrays, log = {}, []
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task]) - 1                        # murmur classes only; class c here = c + 1 overall
        n = len(y)
        test_all = np.full((n, K), np.nan, dtype="float32")
        oof_all = np.full((5, n, K), np.nan, dtype="float32")
        scores = np.full((5, len(cref.setups)), np.nan)
        chosen = np.full(5, -1)
        for k in range(5):
            train = (folds.outer != k) & (y > 0)
            test = folds.outer == k
            inner = folds.inner_split(k, 0)
            ym = y - 1
            oof = [np.full((n, K), np.nan) for _ in cref.setups]
            ok = np.ones(len(cref.setups), dtype=bool)
            for j in range(4):
                tr, va = train & (inner != j), train & (inner == j)
                for i, (nm, st) in enumerate(cref.setups):
                    try:
                        oof[i][va] = cref.train_and_predict_proba(nm, st, X[tr], ym[tr], X[va], K)
                    except ValueError as e:      # e.g. PCA asks for more components than training children
                        ok[i] = False
                        log.append(f"{task} k={k} j={j} setup {i} ({nm} {st}) excluded: {e}")
            best_score, best = -1.0, 0
            for i in range(len(cref.setups)):
                s = cref.macro_recall(ym[train], oof[i][train].argmax(1)) if ok[i] else -1.0
                scores[k, i] = s
                if s > best_score:                       # ties go to the earlier setup, as in C-simple
                    best_score, best = s, i
            chosen[k] = best
            oof_all[k] = oof[best]
            nm, st = cref.setups[best]
            test_all[test] = cref.train_and_predict_proba(nm, st, X[train], ym[train], X[test], K)
        arrays.update({f"{task}__test": test_all, f"{task}__oof": oof_all, f"{task}__scores": scores,
                       f"{task}__chosen": chosen})
    arrays["meta"] = np.array(json.dumps({"cell": name, "partition": partition, "n_features": int(X.shape[1]),
                                          "seconds": round(time.time() - t0, 1), "log": log}))
    atomic_savez(path, **arrays)
    return path


# ------------------------------------------------------------------------------------------- decisions
def shifted_murmur_scores(p_murmur_classes, prior_murmur):
    """log p + (1 - tau) log prior over the murmur classes only (argmax picks the murmur type)."""
    return safe_log(p_murmur_classes) + (1.0 - TAU) * safe_log(prior_murmur)


def predictions(partition):
    """Predicted class per task (overall class index, 0 = Normal) for R0, R1, R2; and the gate."""
    co = fe.cohort()
    folds = Folds(co, partition)
    _, ref = load_cell(runner.cell_path(cref.ref_cell("plain"), partition, "real"))
    gate = ref["presence__test"][:, 1] >= 0.5             # raw presence probability, as declared
    heads = {"R1": np.load(f"{OUT}/{partition}/R1.npz"), "R2": np.load(f"{OUT}/{partition}/R2.npz")}
    preds = {c: {} for c in ["R0", "R1", "R2", "C-simple"]}
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task])
        out = {c: np.zeros(len(y), dtype=int) for c in ["R0", "R1", "R2"]}
        for k in range(5):
            te = folds.outer == k
            tr = (folds.outer != k) & (y >= 0)
            prior_all = np.bincount(y[tr], minlength=K) / tr.sum()
            trm = (folds.outer != k) & (y > 0)
            prior_m = np.bincount(y[trm] - 1, minlength=K - 1) / trm.sum()
            p0 = ref[f"{task}__test"][te]
            s0 = shifted_murmur_scores(p0[:, 1:], prior_all[1:])      # same argmax as procedure.transform
            out["R0"][te] = np.where(gate[te], 1 + s0.argmax(1), 0)
            for c in ["R1", "R2"]:
                s = shifted_murmur_scores(heads[c][f"{task}__test"][te], prior_m)
                out[c][te] = np.where(gate[te], 1 + s.argmax(1), 0)
        preds["C-simple"][task] = ref[f"{task}__test"].argmax(1)
        for c in out:
            preds[c][task] = out[c]
    return preds


def per_class_recall(y, pred, classes):
    return [float(np.mean(pred[y == c] == c)) for c in classes]


def murmur_only(y, pred, K):
    m = y > 0
    return float(np.mean(per_class_recall(y[m], pred[m], range(1, K))))


def main_ums(y, pred, K):
    m = y >= 0
    return float(np.mean(per_class_recall(y[m], pred[m], range(K))))


def contrast(partition, a, b, preds, boot):
    """a - b on the murmur-only scale (primary) and the main score, with 97.5% and 90% intervals, plus per-task
    murmur-only differences (97.5% interval, for the harm flag) and the 5 per-fold differences."""
    co = fe.cohort()
    folds = Folds(co, partition)
    res = {"contrast": f"{a} - {b}", "partition": partition, "per_task": {}}
    d_m = np.zeros(boot.n_boot)
    d_main = np.zeros(boot.n_boot)
    pt = {}
    for task in MAIN:
        y = co.labels[task]
        K = len(CLASSES[task])
        pa, pb = preds[a][task], preds[b][task]
        dm = np.zeros(boot.n_boot)
        for i, rows in enumerate(boot.rows[task]):
            yr = y[rows]
            mr = rows[yr > 0]
            dm[i] = murmur_only(y[mr], pa[mr], K) - murmur_only(y[mr], pb[mr], K)
            d_main[i] += (main_ums(yr, pa[rows], K) - main_ums(yr, pb[rows], K)) / len(MAIN)
        d_m += dm / len(MAIN)
        point = murmur_only(y, pa, K) - murmur_only(y, pb, K)
        pt[task] = point
        res["per_task"][task] = {"murmur_only_diff": point,
                                 "ci975": [float(np.percentile(dm, 1.25)), float(np.percentile(dm, 98.75))],
                                 "a_murmur_only": murmur_only(y, pa, K), "b_murmur_only": murmur_only(y, pb, K),
                                 "a_main": main_ums(y, pa, K), "b_main": main_ums(y, pb, K)}
    res["murmur_only_diff"] = float(np.mean(list(pt.values())))
    res["murmur_only_ci975"] = [float(np.percentile(d_m, 1.25)), float(np.percentile(d_m, 98.75))]
    res["murmur_only_ci90"] = [float(np.percentile(d_m, 5)), float(np.percentile(d_m, 95))]
    res["main_diff"] = float(np.mean([res["per_task"][t]["a_main"] - res["per_task"][t]["b_main"] for t in MAIN]))
    res["main_ci95"] = [float(np.percentile(d_main, 2.5)), float(np.percentile(d_main, 97.5))]
    folds_d = []
    for k in range(5):
        te = folds.outer == k
        dk = []
        for task in MAIN:
            y = co.labels[task]
            K = len(CLASSES[task])
            m = te & (y > 0)
            present = [c for c in range(1, K) if np.any(y[m] == c)]
            ra = np.mean([np.mean(preds[a][task][m & (y == c)] == c) for c in present])
            rb = np.mean([np.mean(preds[b][task][m & (y == c)] == c) for c in present])
            dk.append(ra - rb)
        folds_d.append(float(np.mean(dk)))
    res["fold_murmur_only_diffs"] = folds_d
    return res


def bayes_correlated_ttest(diffs, rho=0.2, rope=0.04):
    """Benavoli et al. (2017) correlated t-test: Student-t posterior for the mean difference with the
    Nadeau-Bengio variance correction (1/n + rho/(1-rho)). Returns P(left of ROPE), P(in ROPE), P(right)."""
    from scipy.stats import t as student_t
    x = np.asarray(diffs, float)
    n = len(x)
    mean, var = x.mean(), x.var(ddof=1)
    scale = np.sqrt((1.0 / n + rho / (1.0 - rho)) * var) if var > 0 else 1e-12
    left = student_t.cdf(-rope, n - 1, mean, scale)
    right = 1 - student_t.cdf(rope, n - 1, mean, scale)
    return {"mean": float(mean), "p_left": float(left), "p_rope": float(1 - left - right), "p_right": float(right),
            "rho": rho, "rope": rope, "n": n}


def score_all():
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    rows, out = [], {"C1": [], "C2": [], "R2_minus_R0 (exploratory)": [], "R0_minus_Csimple (descriptive)": []}
    pairs = {"C1": ("R1", "R0"), "C2": ("R2", "R1"), "R2_minus_R0 (exploratory)": ("R2", "R0"),
             "R0_minus_Csimple (descriptive)": ("R0", "C-simple")}
    for p in PARTITIONS:
        preds = predictions(p)
        for name, (a, b) in pairs.items():
            r = contrast(p, a, b, preds, boot)
            out[name].append(r)
            rows.append({"contrast": name, "partition": p, "murmur_only_diff": round(r["murmur_only_diff"], 4),
                         "mo_ci975_lo": round(r["murmur_only_ci975"][0], 4), "mo_ci975_hi": round(r["murmur_only_ci975"][1], 4),
                         "mo_ci90_lo": round(r["murmur_only_ci90"][0], 4), "mo_ci90_hi": round(r["murmur_only_ci90"][1], 4),
                         "main_diff": round(r["main_diff"], 4), "main_ci95_lo": round(r["main_ci95"][0], 4),
                         "main_ci95_hi": round(r["main_ci95"][1], 4)})
    verdicts = {}
    for name in ["C1", "C2"]:
        rs = out[name]
        better = all(r["murmur_only_ci975"][0] > 0 for r in rs)
        equiv = all(-0.04 <= r["murmur_only_ci90"][0] and r["murmur_only_ci90"][1] <= 0.04 for r in rs)
        harm_tasks = [t for t in MAIN if sum(r["per_task"][t]["ci975"][1] < 0 for r in rs) >= 2]
        verdicts[name] = {"verdict": "Better" if better else ("Equivalent" if equiv else "Inconclusive"),
                          "harm_flag_tasks": harm_tasks,
                          "lower975_above_0": int(sum(r["murmur_only_ci975"][0] > 0 for r in rs)),
                          "bayes": bayes_correlated_ttest(sum((r["fold_murmur_only_diffs"] for r in rs), []))}
    named = "R2" if verdicts["C2"]["verdict"] == "Better" else ("R1" if verdicts["C1"]["verdict"] == "Better" else "C-simple")
    os.makedirs(TABLES, exist_ok=True)
    atomic_write_json(f"{TABLES}/round2_contrasts.json", {"verdicts": verdicts, "named_model_by_D50_rule": named,
                                                          "contrasts": out})
    import csv
    with open(f"{TABLES}/round2_contrasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name, v in verdicts.items():
        print(name, v["verdict"], "lower97.5>0 on", v["lower975_above_0"], "of 4; harm:", v["harm_flag_tasks"],
              "bayes", {k: round(x, 3) for k, x in v["bayes"].items() if k.startswith("p_")})
    print("named model by D50 rule:", named)


if __name__ == "__main__":
    parts = PARTITIONS if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    for p in parts:
        if what in ("r1", "all"):
            print(p, "R1", murmur_head_cell(p, False), flush=True)
        if what in ("r2", "all"):
            print(p, "R2", murmur_head_cell(p, True), flush=True)
    if what in ("score", "all") and len(parts) == len(PARTITIONS):
        score_all()
