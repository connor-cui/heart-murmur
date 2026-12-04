"""Table 7 (error breakdowns by child / recording variables) and table 8 (between-model views).

Child variables (one value per four-spot visit, i.e. per patient_id):
- age group, sex, campaign: data/processed/patients.csv as is ('missing' if blank).
- height / weight tertile: tertiles of Height / Weight over the 598 four-spot visits.
- recording length tertile: total duration_s of the visit's primary-spot recordings (recordings.csv,
  is_primary_spot, the same recordings C-simple averages).
- quality: mean rms and max clip_frac over those recordings, tertiles.
- usable beats (expert marks): sum of n_beats over those recordings in
  data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv (read only); tertiles.
- usable beats (trained finder): same from data/interim/cycle/cycle_trained_<partition>.meta.csv.
- segmentation agreement: mean S1 F1 of the trained finder vs the experts over the visit's recordings,
  results/tables/diagnostics/<partition>/trained_finder_agreement.csv; tertiles.
- murmur spots: number of the four primary spots in 'Murmur locations' (0 = no murmur annotated).
Tertile labels show the value range ('T1 [a, b]').
"""
import itertools

import numpy as np
import pandas as pd

from registry import CLASSES, MAIN_TASKS, ROOT, TASKS
from stats import wilson

SPOTS = ["AV", "PV", "TV", "MV"]


def tertile(s):
    s = s.astype(float)
    try:
        cats = pd.qcut(s, 3, duplicates="drop")
    except ValueError:
        return pd.Series("missing", index=s.index)
    labels = {iv: f"T{i + 1} [{iv.left:.3g}, {iv.right:.3g}]" for i, iv in enumerate(cats.cat.categories)}
    return cats.map(labels).astype(object).where(s.notna(), "missing")


def child_variables(pat, partition):
    c = pat[pat["has_all_four_spots"]].set_index("patient_id")
    v = pd.DataFrame(index=c.index)
    v["age_group"] = c["Age"].fillna("missing")
    v["sex"] = c["Sex"].fillna("missing")
    v["campaign"] = c["Campaign"].fillna("missing")
    v["height_tertile"] = tertile(c["Height"])
    v["weight_tertile"] = tertile(c["Weight"])
    rec = pd.read_csv(f"{ROOT}/data/processed/recordings.csv",
                      usecols=["patient_id", "recording_id", "is_primary_spot", "duration_s", "rms", "clip_frac"])
    rec = rec[rec["is_primary_spot"] & rec["patient_id"].isin(c.index)]
    agg = rec.groupby("patient_id").agg(length=("duration_s", "sum"), rms=("rms", "mean"), clip=("clip_frac", "max"))
    v["recording_length_tertile"] = tertile(agg["length"].reindex(v.index))
    v["rms_tertile"] = tertile(agg["rms"].reindex(v.index))
    v["clip_frac_tertile"] = tertile(agg["clip"].reindex(v.index))
    for label, f in [("beats_expert_tertile", f"{ROOT}/data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv"),
                     ("beats_trained_tertile", f"{ROOT}/data/interim/cycle/cycle_trained_{partition}.meta.csv")]:
        try:
            meta = pd.read_csv(f, usecols=["recording_id", "n_beats"])
            beats = rec.merge(meta, on="recording_id", how="left").groupby("patient_id")["n_beats"].sum(min_count=1)
            v[label] = tertile(beats.reindex(v.index))
        except FileNotFoundError:
            pass
    try:
        agr = pd.read_csv(f"{ROOT}/results/tables/diagnostics/{partition}/trained_finder_agreement.csv")
        agr["patient_id"] = agr["recording_id"].str.split("_").str[0].astype(int)
        agr = agr[agr["recording_id"].isin(rec["recording_id"])]
        v["segmentation_agreement_tertile"] = tertile(agr.groupby("patient_id")["f1"].mean().reindex(v.index))
    except FileNotFoundError:
        pass
    n = c["Murmur locations"].apply(lambda s: sum(x in SPOTS for x in s.split("+")) if isinstance(s, str) else 0)
    v["murmur_spots"] = n.astype(int).astype(str)
    return v


def error_breakdown(name, preds, variables):
    """error_breakdowns.csv: per model x task x variable x level: n, n_wrong, error rate (Wilson CI),
    and the same for true-murmur children only (n_murmur, murmur_wrong)."""
    d = preds.join(variables, on="patient_id")
    d["wrong"] = d["y_true"] != d["y_pred"]
    d["mur"] = d["y_true"] != "Normal"
    d["mur_wrong"] = d["wrong"] & d["mur"]
    rows = []
    for var in variables.columns:
        g = d.groupby(["task", var]).agg(n=("wrong", "size"), n_wrong=("wrong", "sum"),
                                         n_murmur=("mur", "sum"), murmur_wrong=("mur_wrong", "sum"))
        for (t, lev), r in g.iterrows():
            lo, hi = wilson(r["n_wrong"], r["n"])
            rows.append({"model": name, "task": t, "variable": var, "level": lev, "n": int(r["n"]),
                         "n_wrong": int(r["n_wrong"]), "error_rate": r["n_wrong"] / r["n"], "error_lo": lo,
                         "error_hi": hi, "n_murmur": int(r["n_murmur"]), "murmur_wrong": int(r["murmur_wrong"]),
                         "murmur_error_rate": r["murmur_wrong"] / r["n_murmur"] if r["n_murmur"] else np.nan})
    return rows


# ------------------------------------------------------------------ table 8
def correctness_matrix(all_preds):
    """(patient_id, task) x model: 1 correct, 0 wrong, NaN not predicted; plus predicted labels."""
    cor, lab = {}, {}
    for name, p in all_preds.items():
        idx = pd.MultiIndex.from_arrays([p["patient_id"], p["task"]])
        cor[name] = pd.Series((p["y_true"] == p["y_pred"]).astype(float).to_numpy(), index=idx)
        lab[name] = pd.Series(p["y_pred"].to_numpy(), index=idx)
    return pd.DataFrame(cor), pd.DataFrame(lab)


def pairwise(cor, lab, models, tasks_label="all 5 tasks"):
    """pairwise_overlap.csv: over (child, task) pairs both models predicted. agreement = same predicted
    label; jaccard_wrong = |both wrong| / |either wrong|."""
    rows = []
    for a, b in itertools.combinations(models, 2):
        m = cor[a].notna() & cor[b].notna()
        if m.sum() == 0:
            continue
        wa, wb = cor.loc[m, a] == 0, cor.loc[m, b] == 0
        union = int((wa | wb).sum())
        rows.append({"model_a": a, "model_b": b, "tasks": tasks_label, "n_pairs": int(m.sum()),
                     "agreement": float((lab.loc[m, a] == lab.loc[m, b]).mean()),
                     "wrong_a": int(wa.sum()), "wrong_b": int(wb.sum()), "both_wrong": int((wa & wb).sum()),
                     "jaccard_wrong": (wa & wb).sum() / union if union else np.nan})
    return rows


def oracle(cor, truth, models, set_name):
    """oracle_ceiling.csv: a (child, task) counts as correct if ANY model in the set got it right, over the
    pairs every model in the set predicted. Reports per-task UMS/accuracy of that oracle and the main
    endpoint (mean oracle UMS over timing, shape, pitch, quality)."""
    sub = cor[models].dropna()
    hit = sub.max(axis=1)
    y = truth.reindex(sub.index)
    rows, ums = [], {}
    for t in TASKS:
        m = sub.index.get_level_values(1) == t
        if m.sum() == 0:
            continue
        yt, ht = y[m].to_numpy(), hit[m].to_numpy()
        rec = {c: float(ht[yt == c].mean()) for c in CLASSES[t] if (yt == c).any()}
        ums[t] = float(np.mean(list(rec.values())))
        best_single = max(float(np.mean([sub.loc[m, mm].to_numpy()[yt == c].mean() for c in rec])) for mm in models)
        rows.append({"set": set_name, "n_models": len(models), "task": t, "n": int(m.sum()), "oracle_ums": ums[t],
                     "oracle_accuracy": float(ht.mean()), "best_single_model_ums": best_single,
                     **{f"oracle_recall_{c}": v for c, v in rec.items()}})
    if all(t in ums for t in MAIN_TASKS):
        rows.append({"set": set_name, "n_models": len(models), "task": "main endpoint",
                     "oracle_ums": float(np.mean([ums[t] for t in MAIN_TASKS]))})
    return rows


def suspected_label_errors(cor, lab, truth, core, all_models, pat):
    """suspected_label_errors.csv: (child, task) pairs that EVERY core model available on this partition got
    wrong, with the child's labels, each core model's prediction, and how many of all models got it wrong."""
    core = [m for m in core if m in cor.columns]
    sub = cor[core].dropna()
    allwrong = sub.index[(sub == 0).all(axis=1)]
    if len(allwrong) == 0:
        return pd.DataFrame(), pd.DataFrame()
    allm = cor.loc[allwrong, all_models]
    out = pd.DataFrame({"patient_id": allwrong.get_level_values(0), "task": allwrong.get_level_values(1),
                        "y_true": truth.reindex(allwrong).to_numpy(),
                        "n_models_wrong": (allm == 0).sum(axis=1).to_numpy(),
                        "n_models_predicted": allm.notna().sum(axis=1).to_numpy()})
    for m in core:
        out[f"pred | {m}"] = lab.loc[allwrong, m].to_numpy()
    pcols = ["patient_id", "group_id", "Age", "Sex", "Campaign", "Murmur", "Murmur locations",
             "Most audible location"] + [f"y_{t}_A" for t in TASKS]
    out = out.merge(pat[pcols], on="patient_id", how="left")
    counts = out.groupby(["task", "y_true"]).size().rename("n_all_core_wrong").reset_index()
    tot = truth.groupby([truth.index.get_level_values(1), truth.values]).size()
    counts["n_in_class"] = [tot.get((t, c), np.nan) for t, c in zip(counts["task"], counts["y_true"])]
    counts["share_of_class"] = counts["n_all_core_wrong"] / counts["n_in_class"]
    return out, counts
