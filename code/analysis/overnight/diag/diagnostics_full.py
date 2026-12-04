"""Full diagnostics of every saved model on one fold partition (overnight, 2026-12-04).

Usage (from the project root):
  PYTHONPATH=code/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/Scripts/python.exe code/analysis/overnight/diag/diagnostics_full.py primary|rep1|rep2|common [--no-coef]

Reads saved out-of-fold predictions only (see registry.py for every source). The only model fits are the
five coefficient-map refits (coefmap.py; primary only, skip with --no-coef). Writes to
results/tables/diagnostics/overnight/<partition>/ ('common' writes the partition-independent tables to
.../overnight/common/). Every table is described in results/tables/diagnostics/overnight/README.md.
Deterministic: all bootstraps use np.random.default_rng(0) and 2,000 draws.
Models whose predictions do not exist yet (e.g. c_probabilities/expert_rep1 while it is being produced)
are listed as pending in run_info.json and are picked up automatically on a rerun.
"""
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import breakdowns as bd  # noqa: E402
import metrics_tables as mt  # noqa: E402
import selection_overfit as so  # noqa: E402
from registry import (CLASSES, CORE, EXP, ORACLE_SMALL, ROOT, TASKS, is_class_weighted, load_common,  # noqa: E402
                      load_model, model_list, prob_matrix)

OUT_ROOT = f"{ROOT}/results/tables/diagnostics/overnight"


def slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()


def run_partition(partition, do_coef=True):
    t0 = time.time()
    out = f"{OUT_ROOT}/{partition}"
    os.makedirs(f"{out}/reliability", exist_ok=True)
    pat, folds = load_common(partition)
    group_of = pat.set_index("patient_id")["group_id"].to_dict()
    from heart_murmur.support.evaluation.grade_spread import grade_spread_table, spread
    spread_of = spread(pat).to_dict()
    gp = pat.set_index("patient_id")["y_grading_A"]
    grade_of = gp.where(gp.notna(), None).to_dict()

    models, pending = model_list(partition)
    info = {"partition": partition, "models": [], "pending": [{"model": m, "missing": f} for m, f in pending],
            "skipped": []}
    all_preds = {}
    for m in models:
        note = {}
        try:
            p = load_model(m, partition, note)
        except FileNotFoundError as e:
            info["skipped"].append({"model": m["name"], "reason": f"file not found: {e}"})
            continue
        all_preds[m["name"]] = p
        has_p = any(prob_matrix(p[p["task"] == t], t) is not None for t in TASKS if (p["task"] == t).any())
        info["models"].append({**m, "n_rows": len(p), "tasks": sorted(p["task"].unique()),
                               "has_probabilities": bool(has_p),
                               "class_weighted": is_class_weighted(m) if has_p else "n/a (no probabilities)",
                               **note})
    print(f"[{partition}] loaded {len(all_preds)} models ({time.time() - t0:.0f}s)", flush=True)
    model_by_name = {m["name"]: m for m in models}

    # ---------------- tables 1, 2, 5, 6, 7
    t1, cms, folds_rows, prob_rows_all, mv_rows, gs_rows, g4_rows, loc_rows, ph_rows, err_rows = ([] for _ in range(10))
    variables = bd.child_variables(pat, partition)
    for name, preds in all_preds.items():
        m = model_by_name[name]
        weighted = is_class_weighted(m)
        curves = {}
        for task in TASKS:
            sub = preds[preds["task"] == task].reset_index(drop=True)
            sub = sub[sub["y_true"].isin(CLASSES[task])].reset_index(drop=True)
            if len(sub) == 0:
                continue
            row, cm = mt.table1_row(sub, task, group_of)
            t1.append({"model": name, "group": m["group"], **row})
            for i, a in enumerate(CLASSES[task]):
                for j, b in enumerate(CLASSES[task]):
                    cms.append({"model": name, "task": task, "true": a, "pred": b, "n": int(cm[i, j])})
            for r in mt.per_fold(sub, task):
                folds_rows.append({"model": name, **r})
            mv_rows.append({"model": name, **mt.murmur_view_row(sub, task, grade_of, group_of)})
            if task == "grading":
                g = mt.grade_all_four(sub, spread_of, group_of)
                if g:
                    g4_rows.append({"model": name, **g})
                gst = grade_spread_table(sub.assign(task="grading"), pat)
                gs_rows += [{"model": name, **r} for r in gst.to_dict("records")]
            P = prob_matrix(sub, task)
            if P is not None and "offset" not in name.lower():
                y, _ = mt.encode(sub, task)
                prob_rows_all.append({"model": name, **mt.prob_rows(sub, task, P, "raw")})
                curves[(task, "raw")] = (P, y)
                if weighted:
                    Pc = mt.prior_correct(P, sub, pat, folds, task)
                    prob_rows_all.append({"model": name, **mt.prob_rows(sub, task, Pc, "prior-corrected")})
                    curves[(task, "prior-corrected")] = (Pc, y)
        if curves:
            mt.reliability_plot(f"{out}/reliability/{slug(name)}.png", curves,
                                f"{name} ({partition}): top-label reliability, 15 bins")
        mv_rows.append({"model": name, **mt.presence_any_task(preds, pat)})
        if m["kind"] == "run":
            folder = f"{EXP}/{m['source']}"
            for r in mt.location_rows(folder):
                loc_rows.append({"model": name, **r})
            ph = mt.presence_head_row(folder)
            if ph:
                ph_rows.append({"model": name, **ph})
        err_rows += bd.error_breakdown(name, preds[preds["task"].isin(TASKS)], variables)
    print(f"[{partition}] tables 1,2,5,6,7 done ({time.time() - t0:.0f}s)", flush=True)

    pd.DataFrame(t1).to_csv(f"{out}/recall_precision.csv", index=False)
    pd.DataFrame(cms).to_csv(f"{out}/confusion_long.csv", index=False)
    pf = pd.DataFrame(folds_rows)
    pf.to_csv(f"{out}/per_fold_ums.csv", index=False)
    pf.groupby(["model", "task"], sort=False)["ums"].agg(["mean", "std", "min", "max", "count"]).reset_index().rename(
        columns={"count": "n_folds"}).to_csv(f"{out}/per_fold_spread.csv", index=False)
    if prob_rows_all:
        pd.DataFrame(prob_rows_all).to_csv(f"{out}/probability_metrics.csv", index=False)
    pd.DataFrame(mv_rows).to_csv(f"{out}/murmur_views.csv", index=False)
    pd.DataFrame(gs_rows).to_csv(f"{out}/grade_spread.csv", index=False)
    pd.DataFrame(g4_rows).to_csv(f"{out}/grade_all_four_test.csv", index=False)
    if loc_rows:
        pd.DataFrame(loc_rows).to_csv(f"{out}/location_accuracy.csv", index=False)
    if ph_rows:
        pd.DataFrame(ph_rows).to_csv(f"{out}/presence_head.csv", index=False)
    pd.DataFrame(err_rows).to_csv(f"{out}/error_breakdowns.csv", index=False)
    variables.reset_index().to_csv(f"{out}/child_variables.csv", index=False)

    # ---------------- main endpoint with paired differences
    refs = [r for r in ["C-simple (expert marks)", "M (AST attention)", "B0-cw"] if r in all_preds]
    me = mt.main_endpoint_table(all_preds, group_of, refs)
    me.to_csv(f"{out}/main_endpoint.csv", index=False)
    print(f"[{partition}] main endpoint done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- tables 3, 4
    ch_rows, gap_rows, fam_rows = [], [], []
    for name, preds in all_preds.items():
        c, g, f = so.selection_and_gap(name, model_by_name[name], preds)
        ch_rows += c
        gap_rows += g
        fam_rows += f
    if ch_rows:
        ch = pd.DataFrame(ch_rows)
        ch.to_csv(f"{out}/selection_choices.csv", index=False)
        so.stability_summary(ch).to_csv(f"{out}/selection_stability.csv", index=False)
    if gap_rows:
        gap = pd.DataFrame(gap_rows)
        gap.to_csv(f"{out}/overfitting_gap.csv", index=False)
        s = gap.groupby(["model", "task"], sort=False)[["train_score", "inner_val_score", "outer_test_score"]].mean()
        s["train_minus_inner"] = s["train_score"] - s["inner_val_score"]
        s["inner_minus_outer"] = s["inner_val_score"] - s["outer_test_score"]
        s.reset_index().to_csv(f"{out}/overfitting_summary.csv", index=False)
    if fam_rows:
        fam = pd.DataFrame(fam_rows)
        fam.to_csv(f"{out}/overfitting_by_family_fold.csv", index=False)
        fs = fam.groupby(["model", "family", "task"], sort=False)[
            ["train_score", "inner_val_score", "outer_test_score"]].mean()
        fs["n_grid_edge"] = fam.groupby(["model", "family", "task"], sort=False)["grid_edge"].apply(lambda x: int((x != "").sum()))
        fs.reset_index().to_csv(f"{out}/overfitting_by_family.csv", index=False)
    if partition == "primary":
        os.makedirs(f"{out}/learning_curve_d36", exist_ok=True)
        for f in ["results/tables/course_arms/learning_curve.csv", "results/tables/course_arms/learning_curve_summary.json",
                  "results/figures/course_arms/learning_curve.png"]:
            if os.path.exists(f"{ROOT}/{f}"):
                shutil.copy(f"{ROOT}/{f}", f"{out}/learning_curve_d36/{os.path.basename(f)}")
    print(f"[{partition}] tables 3,4 done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- table 8
    cor, lab = bd.correctness_matrix(all_preds)
    truth = pd.concat([pd.Series(p["y_true"].to_numpy(), index=pd.MultiIndex.from_arrays([p["patient_id"], p["task"]]))
                       for p in all_preds.values()])
    truth = truth[~truth.index.duplicated()]
    names = list(all_preds)
    core = [c for c in CORE if c in names]
    pw = bd.pairwise(cor, lab, names)
    for t in TASKS:
        m = cor.index.get_level_values(1) == t
        pw += bd.pairwise(cor[m], lab[m], core, tasks_label=t)
    pd.DataFrame(pw).to_csv(f"{out}/pairwise_overlap.csv", index=False)
    full5 = [n for n in names if set(all_preds[n]["task"]) >= set(TASKS)]
    orc = bd.oracle(cor, truth, full5, "all models with all 5 tasks")
    orc += bd.oracle(cor, truth, [c for c in ORACLE_SMALL if c in names], "C-simple, C, M, B0-cw")
    orc += bd.oracle(cor, truth, core, "core models")
    pd.DataFrame(orc).to_csv(f"{out}/oracle_ceiling.csv", index=False)
    sle, sle_counts = bd.suspected_label_errors(cor, lab, truth, core, names, pat)
    sle.to_csv(f"{out}/suspected_label_errors.csv", index=False)
    sle_counts.to_csv(f"{out}/suspected_label_errors_counts.csv", index=False)
    print(f"[{partition}] table 8 done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- table 9 (primary only)
    if partition == "primary" and do_coef:
        import coefmap
        coefmap.run(f"{out}/coefficient_maps")
        print(f"[{partition}] table 9 done ({time.time() - t0:.0f}s)", flush=True)

    info["core_models_present"] = core
    info["seconds"] = round(time.time() - t0, 1)
    with open(f"{out}/run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, default=str)
    print(f"[{partition}] done in {time.time() - t0:.0f}s -> {out}", flush=True)


def run_common():
    import common_tables
    out = f"{OUT_ROOT}/common"
    os.makedirs(out, exist_ok=True)
    common_tables.label_stability(out)
    common_tables.synthetic_controls(out)
    print("common tables done ->", out)


if __name__ == "__main__":
    os.chdir(ROOT)
    arg = sys.argv[1] if len(sys.argv) > 1 else "primary"
    if arg == "common":
        run_common()
    else:
        run_partition(arg, do_coef="--no-coef" not in sys.argv)
