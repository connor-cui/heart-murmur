"""Course-methods model C (D34): introductory ML pipelines, nested CV, same children/folds/metric as M.

Per child, the four spots' feature vectors are concatenated in AV/PV/TV/MV order ("early fusion"), so a
linear model can learn that a feature matters at one spot and not another. For every task and outer
fold, each pipeline in `heart_murmur.methods.models.model_c_course_methods.menu()` is scored by 4-fold inner CV on that outer
fold's TRAINING children only (pooled inner out-of-fold macro recall). The best pipeline is refitted on
all outer-training children and predicts the outer test fold once. The best pipeline *within each family*
is refitted and saved too, so every family gets an honestly nested result from the same run.

PREPARATION MODE (default): <= 20 patients, smoke test, no metrics.
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_model_c --config code/configs/model_c/c_cycle.yaml
FULL MODE (class project, user-authorised): add --full-mode --user-authorized
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from heart_murmur.support.data.labels import CLASSES_A, LOCATION_CLASSES, TASKS
from heart_murmur.support.evaluation.report import evaluate_predictions
from heart_murmur.methods.features.mfcc_features import select_recordings
from heart_murmur.methods.models.model_c_course_methods import FAMILIES, inner_unit, macro_recall, menu, refit_unit
from heart_murmur.support.paths_and_helpers import (DATASET_NAME, EXPERIMENTS, IS_SYNTHETIC, PROCESSED, SPLIT_TAG, SPLITS, SPOTS,
                      assert_synthetic_workspace, code_hash, git_commit, git_dirty)

LOCATION_MENU_FAMILY = "lr_l2"  # most-audible location: L2 logistic regression only (declared, D34)


def load_features(cfg, rec, say):
    """Per-recording feature matrix and its metadata. Features have no fitted parts (D29 cycle
    features are deterministic signal processing; AST is frozen), so building them on all recordings
    does not leak; everything fitted lives inside the pipelines."""
    feats = cfg.get("features", "cycle")
    from heart_murmur.methods.features.audio_cleaning import AudioConfig

    if feats == "cycle":
        from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, load_or_build as load_cycle

        meta, X, key = load_cycle(rec, CycleConfig(segmentation=cfg.get("cycle_segmentation", "expert")),
                                  workers=cfg.get("cycle_workers", 2))
        say(f"cycle features: dim={X.shape[1]} recordings_without_beats={int((meta['n_beats'] == 0).sum())}")
        return meta, X, key
    if feats == "ast":
        from heart_murmur.methods.features.ast_embeddings import EmbConfig, load_or_build as load_emb, recording_embeddings

        meta, emb, counts, key = load_emb(rec, acfg=AudioConfig(alignment=cfg.get("alignment", "s1")),
                                          cfg=EmbConfig(), threads=cfg.get("threads", 4))
        return meta, recording_embeddings(meta, emb, counts), key
    raise SystemExit(f"unknown features: {feats}")


def nested_select(Xf, targets_all, folds, pids, inner, full_menu, menus, seed=0, workers=1, say=print,
                  impl="sklearn"):
    """Nested model selection for every task. Returns (inner scores, choices, test predictions).

    For outer fold k only rows with folds != k are ever passed to a fit (inner training, inner
    validation and the refit); fold-k rows are only predicted. tests/test_model_c_course_methods.py checks
    that changing fold-k labels leaves fold-k predictions unchanged."""
    classes = CLASSES_A
    pid_arr = np.array(pids)
    # Nested cross-validation, in plain terms: children are split into 5 outer folds. Each outer fold
    # takes a turn as the test set. Within the other 4/5, an inner 4-fold split tries every pipeline
    # and picks the best one; only then is the test fold predicted, once. Test children never help choose.
    # ---------------------------------------------------------------- stage 1: inner CV (training children only)
    units = []
    for t, y in targets_all.items():
        for k in sorted(set(folds)):
            # Training children for outer fold k: everyone not in fold k (and with a label for task t).
            tr_all = np.flatnonzero((folds != k) & (y >= 0))
            inner_k = inner[inner["outer_fold"] == k]
            for j in sorted(inner_k["inner_fold"].unique()):
                va_mask = np.isin(pid_arr[tr_all], inner_k.loc[inner_k["inner_fold"] == j, "patient_id"].to_numpy())
                tr_rows, va_rows = tr_all[~va_mask], tr_all[va_mask]
                if len(va_rows) and len(tr_rows):
                    units.append((t, int(k), int(j), tr_rows, va_rows))
    say(f"stage 1: {len(units)} inner folds x up to {len(full_menu)} pipelines")
    t0 = time.time()
    res = Parallel(n_jobs=workers, verbose=0)(
        delayed(inner_unit)(Xf, targets_all[t], tr, va, menus[t], seed, impl) for t, k, j, tr, va in units)
    say(f"stage 1 done in {(time.time() - t0) / 60:.1f} min")

    pooled = defaultdict(lambda: {"yt": [], "yp": [], "tr": [], "sec": []})
    for (t, k, j, tr, va), unit_out in zip(units, res):
        for ci, p_va, tr_score, sec in unit_out:
            d = pooled[(t, k, ci)]
            d["yt"].append(targets_all[t][va]); d["yp"].append(p_va); d["tr"].append(tr_score); d["sec"].append(sec)
    rows = []
    # Score each pipeline on its inner validation predictions (macro recall), pooled over the 4 inner folds.
    for (t, k, ci), d in pooled.items():
        yt, yp = np.concatenate(d["yt"]), np.concatenate(d["yp"])
        n_cls = len(LOCATION_CLASSES) if t == "location" else len(classes[t])
        score = float(np.mean(yt == yp)) if t == "location" else macro_recall(yt, yp, n_cls)
        c = full_menu[ci][1]
        rows.append({"task": t, "outer_fold": k, "config_index": ci, "family": c.family, "config": c.label,
                     "inner_val_score": score, "inner_train_score": float(np.mean(d["tr"])),
                     "fit_seconds_mean": float(np.mean(d["sec"]))})
    scores = pd.DataFrame(rows).sort_values(["task", "outer_fold", "config_index"])

    # ---------------------------------------------------------------- stage 2: choose, refit on outer-training, predict test
    def best(df):  # highest inner score; ties -> earlier menu entry (declared)
        return df.sort_values(["inner_val_score", "config_index"], ascending=[False, True]).iloc[0]

    choices, refit_units = [], []
    for (t, k), df in scores.groupby(["task", "outer_fold"]):
        pick = {"overall": best(df)}
        for fam, dff in df.groupby("family"):
            pick[fam] = best(dff)
        for who, r in pick.items():
            choices.append({"task": t, "outer_fold": k, "selection": who, "config": r["config"],
                            "inner_val_score": r["inner_val_score"]})
        cfgs = list({full_menu[int(r["config_index"])][1] for r in pick.values()})
        # Refit the overall winner (and each family's best, for the family comparison) on all training
        # children of this outer fold, then predict the test fold.
        y = targets_all[t]
        tr_rows = np.flatnonzero((folds != k) & (y >= 0))
        te_rows = np.flatnonzero(folds == k)
        refit_units.append((t, k, tr_rows, te_rows, cfgs))
    choices = pd.DataFrame(choices)
    t0 = time.time()
    refits = Parallel(n_jobs=workers)(delayed(refit_unit)(Xf, targets_all[t], tr, te, cf, seed, impl)
                                      for t, k, tr, te, cf in refit_units)
    say(f"stage 2 (refit + test prediction) done in {(time.time() - t0) / 60:.1f} min")

    test_pred = {}  # (selection, task, fold) -> (te_rows, labels)
    for (t, k, tr, te, cf), preds in zip(refit_units, refits):
        names = LOCATION_CLASSES if t == "location" else classes[t]
        for _, ch in choices[(choices.task == t) & (choices.outer_fold == k)].iterrows():
            test_pred[(ch["selection"], t, k)] = (te, [names[int(v)] for v in preds[ch["config"]]])
    return scores, choices, test_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--user-authorized", action="store_true",
                    help="class project: real-data runs authorised by the user (docs/compliance_review.md)")
    ap.add_argument("--workers", type=int, default=None, help="joblib processes (default: config 'workers')")
    args = ap.parse_args()
    from heart_murmur.run.train_test_model_m import SMOKE_MAX_PATIENTS, patient_tensors, targets  # imports torch; main process only

    cfg = yaml.safe_load(Path(args.config).read_text())
    full = args.full_mode and args.user_authorized
    if args.full_mode and not full:
        raise SystemExit("FULL MODE needs --user-authorized (docs/compliance_review.md).")
    mode = "full" if full else "prep-smoke"
    assert_synthetic_workspace()
    if IS_SYNTHETIC:
        full, mode = True, "synthetic"
    workers = args.workers or cfg.get("workers", 4)
    seed = cfg.get("seed", 0)
    impl = cfg.get("implementation", "sklearn")  # D37: "own" = the student's P3 code (archive.own_methods)

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{cfg['name']}_{mode}" + (f"_split-{SPLIT_TAG}" if SPLIT_TAG else "")
    out_dir = EXPERIMENTS / run_id
    out_dir.mkdir(parents=True)
    logf = open(out_dir / "log.txt", "w")

    def say(*a):
        s = " ".join(map(str, a))
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    pat = pd.read_csv(PROCESSED / "patients.csv")
    pat = pat[pat["has_all_four_spots"]]
    if not full:
        pat = pat[pat["patient_id"].isin(sorted(pat["patient_id"])[:SMOKE_MAX_PATIENTS])]
    pat = pat.sort_values("patient_id").reset_index(drop=True)
    pids = pat["patient_id"].tolist()
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id").loc[pids, "fold"].to_numpy()
    inner = pd.read_csv(SPLITS / "inner_folds.csv")

    rec = select_recordings(0)
    if not full:
        rec = rec[rec["patient_id"].isin(pids)]
    meta, R, key = load_features(cfg, rec, say)
    keep = meta["patient_id"].isin(pids).to_numpy()
    meta, R = meta[keep].reset_index(drop=True), R[keep]
    X, Mk = patient_tensors(meta, R.astype("float32"), pids)
    Xf = X.reshape(len(pids), -1)  # early fusion: [AV | PV | TV | MV]
    T = targets(pat, "A")
    tasks = cfg.get("tasks", TASKS)
    classes = CLASSES_A
    say(f"mode={mode} patients={len(pids)} features={key} X={Xf.shape} missing_spots={int((~Mk).sum())} "
        f"workers={workers} tasks={tasks}+location impl={impl}")

    full_menu = list(enumerate(menu()))
    loc_menu = [(i, c) for i, c in full_menu if c.family == LOCATION_MENU_FAMILY]
    targets_all = {t: T[t] for t in tasks}
    targets_all["location"] = T["location"]
    menus = {t: (loc_menu if t == "location" else full_menu) for t in targets_all}

    scores, choices, test_pred = nested_select(Xf, targets_all, folds, pids, inner, full_menu, menus,
                                               seed=seed, workers=workers, say=say, impl=impl)
    scores.to_csv(out_dir / "inner_scores.csv", index=False)
    choices.to_csv(out_dir / "selected.csv", index=False)

    def write_run(folder: Path, name: str, selection: str):
        folder.mkdir(parents=True, exist_ok=True)
        wide = pd.DataFrame({"patient_id": pids, "fold": folds})
        for t in list(tasks) + ["location"]:
            col = np.full(len(pids), None, dtype=object)
            for k in sorted(set(folds)):
                if (selection, t, k) in test_pred:
                    te, lab = test_pred[(selection, t, k)]
                    col[te] = lab
            wide[f"{t}_pred"] = col
        wide.to_csv(folder / "predictions_wide.csv", index=False)
        long = []
        for t in tasks:
            lab = pat.set_index("patient_id")[f"y_{t}_A"]
            w = wide[wide["patient_id"].map(lab).notna()]
            long.append(pd.DataFrame({"patient_id": w["patient_id"], "task": t, "fold": w["fold"],
                                      "y_true": w["patient_id"].map(lab), "y_pred": w[f"{t}_pred"]}))
        preds = pd.concat(long, ignore_index=True)
        preds.to_csv(folder / "predictions.csv", index=False)
        (folder / "config.yaml").write_text(yaml.safe_dump({**cfg, "name": name, "selection": selection,
                                                            "formulation": "A", "mode": mode}))
        if full:
            m = evaluate_predictions(preds, classes)
            (folder / "metrics.json").write_text(json.dumps(m, indent=2))
            return {t: v.get("ums") for t, v in m.items()}
        (folder / "metrics.json").write_text(json.dumps({"mode": "prep-smoke", "note": "no metrics in prep mode"}))
        return None

    summary = {"overall": write_run(out_dir, cfg["name"], "overall")}
    for fam in FAMILIES:
        if any(s == fam for s, _, _ in test_pred):
            summary[fam] = write_run(out_dir / "families" / fam, f"{cfg['name']}__{fam}", fam)
    (out_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_id, "mode": mode, "authorization": "user-authorized (class project)" if args.user_authorized else "none",
        "dataset": DATASET_NAME, "split_tag": SPLIT_TAG or "primary", "git_commit": git_commit(),
        "src_dirty": git_dirty(), "code_hash": code_hash(), "feature_cache": key, "n_patients": len(pids),
        "n_pipelines": len(full_menu), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    if full:
        prim = {s: (np.mean([v[t] for t in ["timing", "shape", "pitch", "quality"]]) if v else None)
                for s, v in summary.items()}
        say(json.dumps({"ums": summary, "primary_macro": prim}, indent=1))
    else:
        say(f"smoke test OK: {len(pids)} patients; no metrics computed (prep mode)")
    logf.close()


if __name__ == "__main__":
    main()
