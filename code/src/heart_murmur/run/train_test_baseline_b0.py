"""Run the late-fusion baseline (B0) under the pre-declared nested CV protocol.

PREPARATION MODE (default): at most 20 patients, smoke test only. No research metrics are written.
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_late_fusion.yaml

FULL MODE (only after ISEF Forms 1, 1A, research plan and 1B are signed; see docs/compliance_review.md):
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_baseline_b0 --config code/configs/baselines/b0_late_fusion.yaml --full-mode --i-confirm-isef-forms-signed
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from heart_murmur.support.data.labels import CLASSES_A, TASKS
from heart_murmur.support.evaluation.report import evaluate_predictions
from heart_murmur.methods.features.mfcc_features import load_or_build, select_recordings
from heart_murmur.methods.models.baseline_b0_random_forest import SpotModelConfig, fit_and_predict, fuse, select_config
from heart_murmur.support.paths_and_helpers import DATASET_NAME, SPLIT_TAG, EXPERIMENTS, IS_SYNTHETIC, PROCESSED, SPLITS, assert_synthetic_workspace, code_hash, git_commit, git_dirty, set_seed

SMOKE_MAX_PATIENTS = 20


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--i-confirm-isef-forms-signed", action="store_true")
    ap.add_argument("--user-authorized", action="store_true",
                    help="class project: real-data runs authorised by the user (docs/compliance_review.md)")
    ap.add_argument("--tasks", nargs="*", default=None)
    return ap.parse_args()


def main():
    args = parse()
    cfg = yaml.safe_load(Path(args.config).read_text())
    full = args.full_mode and (args.i_confirm_isef_forms_signed or args.user_authorized)
    if args.full_mode and not full:
        raise SystemExit("FULL MODE needs --user-authorized or --i-confirm-isef-forms-signed (docs/compliance_review.md).")
    mode = "full" if full else "prep-smoke"
    assert_synthetic_workspace()
    if IS_SYNTHETIC:
        # Synthetic data (no patients): run the complete path, metrics included, as a positive control.
        full, mode = True, "synthetic"
    set_seed(cfg.get("seed", 0))
    tasks = args.tasks or cfg.get("tasks", TASKS)

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{cfg['name']}_{mode}" + (f"_split-{SPLIT_TAG}" if SPLIT_TAG else "")
    out = EXPERIMENTS / run_id
    out.mkdir(parents=True)
    log = open(out / "log.txt", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        log.write(msg + "\n")
        log.flush()

    pat = pd.read_csv(PROCESSED / "patients.csv")
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    cohort = pat[pat["has_all_four_spots"]] if cfg["cohort"] == "four_spot" else pat
    max_p = 0 if full else SMOKE_MAX_PATIENTS
    # FULL: one cache over all 942 patients' primary-spot recordings (shared by every run), then
    # keep only the cohort's rows. SMOKE: only the <=20 smoke patients are ever read.
    rec = select_recordings(0)
    if max_p:
        # Smoke subset: the first patients by ID that are in the cohort (no label-based choice).
        keep = sorted(cohort["patient_id"])[:max_p]
        rec = rec[rec["patient_id"].isin(keep)]
        cohort = cohort[cohort["patient_id"].isin(keep)]
    from heart_murmur.methods.features.audio_cleaning import AudioConfig

    acfg = AudioConfig(alignment=cfg.get("alignment", "s1"))
    if cfg.get("features", "mfcc") == "ast":
        # Baseline B1: the SAME frozen AST recording embeddings as model M, per-spot linear probes.
        from heart_murmur.methods.features.ast_embeddings import load_or_build as load_emb, recording_embeddings

        meta, emb, counts, key = load_emb(rec, acfg=acfg, threads=cfg.get("threads", 8))
        mats = recording_embeddings(meta, emb, counts)
    else:
        meta, mats, key = load_or_build(rec, acfg=acfg, workers=cfg.get("workers", 8))
    in_cohort = meta["patient_id"].isin(cohort["patient_id"]).to_numpy()
    meta, mats = meta[in_cohort].reset_index(drop=True), mats[in_cohort]
    say(f"mode={mode} cohort={cfg['cohort']} patients={cohort['patient_id'].nunique()} recordings={len(meta)} feature_cache={key}")

    heard_at = (cohort.set_index("patient_id")["Murmur locations"]
                if cfg.get("recording_labels", "patient") == "heard_at_spot" else None)
    grid = [SpotModelConfig(m, n, cfg.get("seed", 0)) for m in cfg["models"] for n in cfg["n_mfcc_grid"]]
    all_preds = []
    for task in tasks:
        classes = CLASSES_A[task]
        lab = cohort.set_index("patient_id")[f"y_{task}_A"].dropna()
        for k in sorted(folds.unique()):
            test = [p for p in lab.index if folds[p] == k]
            train = [p for p in lab.index if folds[p] != k]
            if not test or not train:
                continue
            t0 = time.time()
            best, scores = select_config(meta, mats, lab, train, inner[inner["outer_fold"] == k], classes, task,
                                         grid, heard_at, class_weight=cfg.get("class_weight"))
            sp = fit_and_predict(meta, mats, lab, train, test, classes, best, heard_at, cfg.get("class_weight"))
            fused = fuse(sp, classes, task)
            alt = fuse(sp, classes, task, rule="meanprob")
            meanp = sp.groupby("patient_id")[classes].mean()
            df = pd.DataFrame({"patient_id": fused.index, "task": task, "fold": k,
                               "y_true": lab.loc[fused.index].values, "y_pred": fused.values,
                               "y_pred_meanprob_rule": alt.loc[fused.index].values,
                               "chosen_model": best.model, "chosen_n_mfcc": best.n_mfcc})
            for c in classes:
                df[f"p_{c}"] = meanp.loc[fused.index, c].values
            all_preds.append(df)
            say(f"task={task} fold={k} n_train={len(train)} n_test={len(test)} chosen={best} "
                + (f"inner_scores={json.dumps(scores)} " if full else "") + f"sec={time.time() - t0:.1f}")
    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_csv(out / "predictions.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "mode": mode, "tasks": tasks}))
    manifest = {"run_id": run_id, "mode": mode, "authorization": ("user-authorized (class project)" if args.user_authorized else "isef-forms-signed" if args.i_confirm_isef_forms_signed else "none"), "dataset": DATASET_NAME, "split_tag": SPLIT_TAG or "primary", "git_commit": git_commit(), "src_dirty": git_dirty(), "code_hash": code_hash(), "feature_cache": key,
                "n_patients": int(cohort["patient_id"].nunique()), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "splits_meta": json.loads((SPLITS / "splits_meta.json").read_text())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if full:
        metrics = evaluate_predictions(preds, CLASSES_A)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        say(json.dumps({t: m.get("ums") for t, m in metrics.items()}))
    else:
        (out / "metrics.json").write_text(json.dumps({
            "mode": "prep-smoke",
            "note": "Preparation mode: smoke test on <=20 patients to verify the code runs. "
                    "No research metrics are computed or reported."}, indent=2))
        say(f"smoke test OK: {len(preds)} patient-task predictions written; no metrics computed (prep mode)")
    log.close()


if __name__ == "__main__":
    main()
