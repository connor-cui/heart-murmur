"""D60 (descriptive): label ceiling, detection vs description, and intervals that include refit variance.

  label ceiling    two-visit children in the cohort: Cohen's kappa label vs label (visit 1 vs visit 2) beside model vs
                   label (C-simple's outer-test prediction vs the label at the same visit, both visits pooled), on the
                   same children; bootstrap over children (2,000, seed 0) for model kappa - label kappa (primary).
  detect/describe  per task and partition: murmur sensitivity, false-alarm rate, description score (macro recall over
                   murmur classes among true-murmur children called a murmur), quality accuracy among detected murmurs.
                   Child-group bootstrap intervals on primary.
  pooled           C-simple's main score and every read confirmatory contrast (D46, D50, D51, D52): mean over
                   partitions and mean +- 1.96 * sqrt(mean within SE^2 + between-partition variance).
Writes results/tables/round4/d60_label_ceiling.csv, d60_detect_describe.csv, d60_pooled_contrasts.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402
import features as fe  # noqa: E402
import runner  # noqa: E402

PARTS = ["primary", "rep1", "rep2", "rep3", "rep4"]
TASKS = ["grading", "timing", "shape", "pitch", "quality"]
MAIN = ["timing", "shape", "pitch", "quality"]
N_BOOT = 2000
OUT = "results/tables/round4"
co = fe.cohort()
_, gidx = np.unique(co.groups, return_inverse=True)
rows_of = [np.where(gidx == g)[0] for g in range(gidx.max() + 1)]


def kappa(a, b, k):
    cm = np.zeros((k, k))
    np.add.at(cm, (a, b), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def macro_recall(y, p, classes=None):
    keep = y >= 0
    y, p = y[keep], p[keep]
    cs = np.unique(y) if classes is None else [c for c in classes if (y == c).any()]
    return np.mean([np.mean(p[y == c] == c) for c in cs]) if len(cs) else np.nan


def preds(part):
    ref = np.load(runner.cell_path(cref.ref_cell("expert"), part, "real"))
    return {t: ref[f"{t}__test"].argmax(1) for t in TASKS}


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)


def label_ceiling(P):
    pairs = [r for r in rows_of if len(r) == 2]
    pairs = [r[np.argsort(co.patients.Campaign.to_numpy()[r])] for r in pairs]
    rng = np.random.default_rng(0)
    out = []
    for t in TASKS:
        y = co.labels[t]
        k = int(y.max()) + 1
        pr = [r for r in pairs if (y[r] >= 0).all()]
        a, b = np.array([r[0] for r in pr]), np.array([r[1] for r in pr])

        def both(ia, ib, part):
            p = P[part][t]
            lab = kappa(y[ia], y[ib], k)
            mod = kappa(np.r_[p[ia], p[ib]], np.r_[y[ia], y[ib]], k)
            return lab, mod

        lab, mod = both(a, b, "primary")
        boot = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(a), len(a))
            la, mo = both(a[i], b[i], "primary")
            boot.append(mo - la)
        lo, hi = ci(boot)
        mods = [both(a, b, part)[1] for part in PARTS]
        ok = y >= 0
        out.append({"task": t, "n_children": len(a), "kappa_label_vs_label": lab, "kappa_model_vs_label_primary": mod,
                    "diff_model_minus_label": mod - lab, "diff_lo95": lo, "diff_hi95": hi,
                    "kappa_model_vs_label_5part_mean": float(np.mean(mods)),
                    "kappa_model_vs_label_5part_min": float(np.min(mods)),
                    "kappa_model_vs_label_5part_max": float(np.max(mods)),
                    "kappa_model_vs_label_whole_cohort_primary": kappa(P["primary"][t][ok], y[ok], k)})
    return pd.DataFrame(out)


def dd_scores(y, p, idx):
    y, p = y[idx], p[idx]
    keep = y >= 0
    y, p = y[keep], p[keep]
    mur, norm = y > 0, y == 0
    det = mur & (p > 0)
    k = int(max(y.max(), p.max())) + 1
    return {"sensitivity": np.mean(p[mur] > 0), "false_alarm": np.mean(p[norm] > 0),
            "describe": macro_recall(y[det], p[det], classes=range(1, k)),
            "accuracy_given_detected": np.mean(p[det] == y[det]), "n_murmur": int(mur.sum()), "n_detected": int(det.sum())}


def detect_describe(P):
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rows_of[g] for g in rng.integers(0, len(rows_of), len(rows_of))]) for _ in range(N_BOOT)]
    full = np.arange(len(co.ids))
    out = []
    for t in TASKS:
        y = co.labels[t]
        n_mclass = int(y.max())
        per = {part: dd_scores(y, P[part][t], full) for part in PARTS}
        boot = [dd_scores(y, P["primary"][t], d) for d in draws]
        row = {"task": t, "n_murmur_classes": n_mclass, "chance_describe": 1 / n_mclass,
               "n_murmur": per["primary"]["n_murmur"], "n_detected_primary": per["primary"]["n_detected"]}
        for m in ["sensitivity", "false_alarm", "describe", "accuracy_given_detected"]:
            lo, hi = ci([b[m] for b in boot])
            vals = [per[p][m] for p in PARTS]
            row.update({f"{m}_primary": per["primary"][m], f"{m}_lo95": lo, f"{m}_hi95": hi,
                        f"{m}_5part_min": min(vals), f"{m}_5part_max": max(vals)})
        out.append(row)
    return pd.DataFrame(out)


def pool(name, d, lo, hi, z=1.96):
    d, lo, hi = map(np.asarray, (d, lo, hi))
    se = (hi - lo) / (2 * z)
    within = np.mean(se ** 2)
    between = np.var(d, ddof=1)
    tot = np.sqrt(within + between)
    m = d.mean()
    return {"contrast": name, "n_partitions": len(d), "mean": m, "min": d.min(), "max": d.max(),
            "within_se": np.sqrt(within), "between_sd": np.sqrt(between), "total_se": tot,
            "single_partition_halfwidth": 1.96 * np.sqrt(within), "pooled_lo95": m - 1.96 * tot,
            "pooled_hi95": m + 1.96 * tot, "widening": tot / np.sqrt(within)}


def pooled(P):
    rows = []
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rows_of[g] for g in rng.integers(0, len(rows_of), len(rows_of))]) for _ in range(N_BOOT)]
    d, lo, hi = [], [], []
    for part in PARTS:
        def main(idx):
            return np.mean([macro_recall(co.labels[t][idx], P[part][t][idx]) for t in MAIN])
        b = [main(x) for x in draws]
        d.append(main(np.arange(len(co.ids))))
        lo.append(np.quantile(b, 0.025))
        hi.append(np.quantile(b, 0.975))
    rows.append(pool("C-simple main score (level, not a contrast)", d, lo, hi))
    v = pd.read_csv("results/tables/overnight/d46_verdict.csv")
    for proc, g in v.groupby("procedure"):
        rows.append(pool(f"D46 {proc} search - C-simple (main)", g["diff"], g.ci95_lo, g.ci95_hi))
    v = pd.read_csv("results/tables/overnight/round2/cells/round2_contrasts.csv")
    for c in ["C1", "C2"]:
        g = v[v.contrast == c]
        rows.append(pool(f"D50 {c} (murmur-only, 97.5% stored)", g.murmur_only_diff, g.mo_ci975_lo, g.mo_ci975_hi,
                         z=2.2414))
    v = pd.read_csv("results/tables/overnight/round3/chain_contrasts.csv")
    for c, g in v.groupby("contrast", sort=False):
        rows.append(pool(f"D51 {c} ({g.scale.iloc[0]})", g["diff"], g.ci95_lo, g.ci95_hi))
    v = pd.read_csv("results/tables/round4/d52_contrasts.csv")
    for arm in ["A", "B"]:
        g = v[(v.arm == arm) & (v.scope == "MAIN")]
        rows.append(pool(f"D52 {arm} - C-simple (main)", g["diff"], g.lo95, g.hi95))
    return pd.DataFrame(rows)


def main():
    P = {part: preds(part) for part in PARTS}
    pd.set_option("display.width", 250)
    for name, fn in [("label_ceiling", label_ceiling), ("detect_describe", detect_describe), ("pooled_contrasts", pooled)]:
        t = fn(P)
        t.to_csv(f"{OUT}/d60_{name}.csv", index=False)
        print(name, "\n", t.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
