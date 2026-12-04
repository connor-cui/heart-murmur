"""(Claude, overnight run) Score the D46 grid on one partition and label mode.

  python code/analysis/overnight/grid/analyze.py --partition primary --labels real --workers 4

Outputs in results/tables/overnight/<partition>_<labels>/:
  nested_<proc>.csv          nested procedure predictions (proc = deployable | oracle), with each fold's winner
  selection_<proc>.csv       per task x fold: winner, inner score, ties, number of candidates
  contrast_<proc>.json       the D46 contrast: nested procedure - C-simple (finder | expert marks), 95% and 90% CIs
  candidates_outer.csv       every candidate as a fixed configuration: outer UMS per task and main score (descriptive)
  winners_curse.json         nested estimate, best non-nested configuration, gap, effective number of configurations
The shortlist re-score (2 extra inner repeats) refits member cells on new inner splits; those fits are cached in
results/experiments/overnight_grid/<partition>_<labels>/repeats/.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # audit 0: before numpy
    os.environ[_v] = "1"
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import procedure as pr  # noqa: E402
import runner  # noqa: E402
from common import CLASSES, GRID_OUT, MAIN, TABLES, TASKS, Cohort, Folds, atomic_savez, atomic_write_json  # noqa: E402
from grid_run import load_cells  # noqa: E402


def repeat_path(partition, labels, cid, task, k, r):
    return f"{GRID_OUT}/{partition}_{labels}/repeats/{cid}__{task}__k{k}__r{r}.npz"


def _repeat_job(args):
    """All repeat refits of ONE member cell (its front end is loaded once)."""
    spec, partition, labels_mode, cid, items = args
    todo = [(t, k, r) for t, k, r in items if not os.path.exists(repeat_path(partition, labels_mode, cid, t, k, r))]
    if not todo:
        return cid
    import features as fe
    co = fe.cohort()
    labels = runner.labels_for(labels_mode, co)
    folds = Folds(co, partition)
    data = None if spec["clf"] == "csimple" else runner.load_data(spec, partition)
    for task, k, r in todo:
        if spec["clf"] == "csimple":
            import csimple_ref
            oof = csimple_ref.ref_task_fold(spec["seg"], partition, labels, task, k, r)
        else:
            res = runner.task_fold(spec, data, folds, labels[task], k, len(CLASSES[task]), repeat=r, refit=False)
            oof = res["oof"]
        atomic_savez(repeat_path(partition, labels_mode, cid, task, k, r), oof=oof.astype("float32"))
    return cid


def run_procedure(proc, name, partition, labels_mode, workers, restrict=None):
    """Two passes: (1) shortlists from the first inner run; (2) re-score shortlisted members on repeats 1-2."""
    shortlists = {}
    jobs = set()
    for task in TASKS:
        cands = [c for c in proc.candidates(task) if restrict is None or all(restrict(m) for m in c.members)]
        for k in range(5):
            scored = sorted(((proc.evaluate(c, task, k, want_test=False)[0], c) for c in cands),
                            key=lambda t: (-t[0], t[1].key()))[:20]
            shortlists[(task, k)] = (scored, len(cands))
            for _, c in scored:
                for m in c.members:
                    for r in (1, 2):
                        jobs.add((m, task, k, r))
                        if c.gate != "none":
                            jobs.add((m, "presence", k, r))
    spec_of = {cid: proc.cells[cid]["meta"]["cell"] for cid in proc.cells}
    by_cell = {}
    for (m, t, k, r) in sorted(jobs):
        by_cell.setdefault(m, []).append((t, k, r))
    todo = [(spec_of[m], partition, labels_mode, m, items) for m, items in by_cell.items()]
    todo.sort(key=lambda x: -len(x[4]))
    print(f"[{name}] shortlist re-score: {len(jobs)} inner refits in {len(todo)} member cells", flush=True)
    with ProcessPoolExecutor(workers) as pool:   # no max_tasks_per_child (hangs in 3.12; see cell_cli.py)
        list(pool.map(_repeat_job, todo, chunksize=1))
    preds, rows = {}, []
    for task in TASKS:
        y = proc.labels[task]
        pred = np.full(len(y), -1)
        winners = np.full(len(y), "", dtype=object)
        for k in range(5):
            scored, n_cands = shortlists[(task, k)]
            final = {}
            for s0, c in scored:
                reps = []
                for r in (1, 2):
                    ov = {}
                    for m in c.members:
                        ov[(m, task, k)] = (np.load(repeat_path(partition, labels_mode, m, task, k, r))["oof"], None)
                        if c.gate != "none":
                            ov[(m, "presence", k)] = (np.load(repeat_path(partition, labels_mode, m, "presence", k, r))["oof"], None)
                    reps.append(proc.evaluate(c, task, k, inner_override=ov, want_test=False, repeat=r)[0])
                final[c.name] = (np.mean([s0] + reps), c, s0, reps)
            best = max(v[0] for v in final.values())
            tied = [v[1] for v in final.values() if np.isclose(v[0], best, rtol=0, atol=1e-12)]
            win = min(tied, key=lambda c: c.key())
            _, (te, p) = proc.evaluate(win, task, k)
            pred[te] = p
            winners[te] = win.name
            rows.append({"task": task, "fold": k, "winner": win.name, "inner_mean_3_runs": final[win.name][0],
                         "inner_first_run": final[win.name][2], "inner_repeats": final[win.name][3],
                         "ties": len(tied) - 1, "n_candidates": n_cands,
                         "winner_members": [json.dumps(spec_of[m], sort_keys=True) for m in win.members]})
        preds[task] = (pred, winners)
    return preds, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="primary")
    ap.add_argument("--labels", default="real")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = f"{TABLES}/{a.partition}_{a.labels}"
    os.makedirs(out, exist_ok=True)
    co = Cohort()
    folds = Folds(co, a.partition)
    labels = runner.labels_for(a.labels, co)
    cells = load_cells()
    paths = [runner.cell_path(c["spec"], a.partition, a.labels) for c in cells]
    paths = [p for p in paths if os.path.exists(p)]
    print(f"{len(paths)} of {len(cells)} cells finished", flush=True)
    proc = pr.Procedure(paths, folds, labels)
    ref = {}
    for seg in ["plain", "expert"]:
        import csimple_ref
        cid = runner.job_id(csimple_ref.ref_cell(seg), a.partition, a.labels)
        if cid not in proc.cells:
            print(f"WARNING: reference cell C-simple ({seg}) not finished; its contrast is skipped", flush=True)
            continue
        d = proc.cells[cid]["d"]
        ref[seg] = {t: d[f"{t}__test"].argmax(1) for t in TASKS}
    boot = pr.StratifiedChildBootstrap(labels, co.groups)
    boot_shared = pr.StratifiedChildBootstrap.shared(labels, co.groups)
    summary = {"partition": a.partition, "labels": a.labels, "n_cells": len(paths)}
    oracle = lambda cid: proc.cells[cid]["meta"]["cell"]["seg"] != "expert"  # noqa: E731
    for name, restrict, ref_seg in [("deployable", oracle, "plain"), ("oracle", None, "expert")]:
        if ref_seg not in ref:
            summary[name] = {"nested_main": float("nan"), "skipped": "reference missing"}
            continue
        preds, sel = run_procedure(proc, name, a.partition, a.labels, a.workers, restrict)
        sel.to_csv(f"{out}/selection_{name}.csv", index=False)
        rows = []
        for t in TASKS:
            p, w = preds[t]
            for i in np.flatnonzero(labels[t] >= 0):
                rows.append({"patient_id": co.ids[i], "task": t, "fold": folds.outer[i],
                             "y_true": CLASSES[t][labels[t][i]], "y_pred": CLASSES[t][p[i]], "winner": w[i]})
        pd.DataFrame(rows).to_csv(f"{out}/nested_{name}.csv", index=False)
        nested = {t: preds[t][0] for t in TASKS}
        ms, per = pr.main_score(nested, labels)
        rs, rper = pr.main_score(ref[ref_seg], labels)
        con = boot.diff(nested, ref[ref_seg], labels)
        sh = boot_shared.diff(nested, ref[ref_seg], labels)
        con["sensitivity_shared_child_draw"] = {"ci95": sh["ci95"], "ci90": sh["ci90"]}
        con.update({"procedure": name, "reference": f"C-simple ({'D42 finder' if ref_seg == 'plain' else 'expert marks'})",
                    "nested_main": ms, "nested_per_task": per, "reference_main": rs, "reference_per_task": rper,
                    "nested_grading": pr.main_score(nested, labels, ["grading"])[0],
                    "reference_grading": pr.main_score(ref[ref_seg], labels, ["grading"])[0],
                    "note": "bootstrap holds predictions fixed: no training or search variance"})
        atomic_write_json(f"{out}/contrast_{name}.json", con)
        summary[name] = con
        print(name, json.dumps({k: con[k] for k in ["diff", "ci95", "ci90", "nested_main", "reference_main"]}), flush=True)
    # every candidate as a fixed configuration (descriptive; never used for selection)
    outer = pr.all_candidate_outer(proc)
    rows = {}
    for (t, name), p in outer.items():
        y = labels[t]
        m = y >= 0
        rows.setdefault(name, {})[t] = pr.ums_fixed(y[m], p[m], len(CLASSES[t]))
    cand = pd.DataFrame.from_dict(rows, orient="index")
    cand["main"] = cand[MAIN].mean(axis=1)
    cand.index.name = "candidate"
    specs = {}
    for name in cand.index:
        mids = name.split("|")[0]
        mids = mids[5:-1].split(",") if mids.startswith("vote[") else [mids]
        specs[name] = json.dumps([proc.cells[m]["meta"]["cell"] for m in mids], sort_keys=True)
    cand["members"] = pd.Series(specs)
    cand.sort_values("main", ascending=False).to_csv(f"{out}/candidates_outer.csv")
    full = cand.dropna(subset=MAIN)
    best = full["main"].idxmax()
    # effective number of independent configurations (correctness of every child x main task)
    corr_rows = []
    for name in full.index:
        v = []
        for t in MAIN:
            y = labels[t]
            m = y >= 0
            v.append(outer[(t, name)][m] == y[m])
        corr_rows.append(np.concatenate(v))
    eff = pr.effective_number(np.array(corr_rows))
    wc = {"nested_deployable": summary["deployable"]["nested_main"], "nested_oracle": summary["oracle"]["nested_main"],
          "best_fixed_configuration": best, "best_fixed_main": float(full.loc[best, "main"]),
          "gap_best_minus_nested_oracle": float(full.loc[best, "main"]) - summary["oracle"]["nested_main"],
          "best_per_task_max": {t: float(cand[t].max()) for t in TASKS},
          "n_candidates_scored": int(len(full)), "effective_number": eff}
    atomic_write_json(f"{out}/winners_curse.json", wc)
    atomic_write_json(f"{out}/summary.json", summary)
    print(json.dumps(wc, indent=1), flush=True)


if __name__ == "__main__":
    main()
