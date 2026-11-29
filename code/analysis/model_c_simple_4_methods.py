"""D39: a smaller model C that keeps only 4 method families, each with a clear reason to be there.

Built from what each C run already saved, so nothing is refitted:
  - inner_scores.csv: every pipeline's inner-CV score, per task and outer fold
  - families/<family>/predictions.csv: each family's own test predictions (C refits every family's best)
C-simple makes the same choice C makes, but only among the 4 kept families, and then uses that family's
saved test predictions. Compared with C-cycle by the paired child bootstrap (`heart_murmur.run.compare_models`) on all
three partitions, and the D39 rule is applied.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/model_c_simple_4_methods.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results" / "experiments"
OUT_RUNS = E / "simple_c"
T = ROOT / "results" / "tables" / "simple_c"
PARTS = {"primary": "", "rep1": "_split-rep1", "rep2": "_split-rep2"}
DELTA = 0.03  # the protocol's non-inferiority margin

# The 4 kept families (reasons in docs/decisions.md, D39).
KEEP = ["lr_l2", "lr_l1", "pls_lr", "lda"]
ALL = ["lr_l2", "lr_l1", "pca_lr", "pls_lr", "lda", "svm_lin", "svm_rbf", "knn", "nb", "tree", "rf", "gb", "mlp"]


def c_run(suffix):
    # The finished C-cycle run for this partition (failed runs are skipped).
    runs = sorted(p for p in E.glob(f"*_c_cycle_full{suffix}") if "_failed" not in p.name)
    return runs[-1]


def build(C, families):
    """Pick, per task and outer fold, the best of the allowed families by inner-CV score (ties go to the
    earlier menu entry, as in C), and return that family's saved test predictions plus the choices."""
    scores = pd.read_csv(C / "inner_scores.csv")
    # Murmur tasks only; C's location model is separate and not part of this test.
    scores = scores[scores["family"].isin(families) & (scores["task"] != "location")]
    fam_preds = {f: pd.read_csv(C / "families" / f / "predictions.csv") for f in families}
    preds, choices = [], []
    for (task, fold), df in scores.groupby(["task", "outer_fold"]):
        # Same rule as C: highest inner score wins; a tie goes to the lower config_index.
        best = df.sort_values(["inner_val_score", "config_index"], ascending=[False, True]).iloc[0]
        p = fam_preds[best["family"]]
        preds.append(p[(p["task"] == task) & (p["fold"] == fold)])
        choices.append({"task": task, "outer_fold": int(fold), "family": best["family"], "config": best["config"],
                        "inner_val_score": float(best["inner_val_score"])})
    return pd.concat(preds, ignore_index=True), pd.DataFrame(choices)


def same_predictions(a, b):
    # True if two prediction tables give the same label for every child and task.
    key = ["patient_id", "task"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"), how="outer")
    return len(a) == len(b) == len(m) and bool((m["y_pred_a"] == m["y_pred_b"]).all())


out = {"rule": "per partition: (a) primary C-simple - C-cycle lower bound > -0.03; (b) no task upper bound < 0",
       "families": KEEP, "partitions": {}}
for part, suffix in PARTS.items():
    C = c_run(suffix)
    c_pred = pd.read_csv(C / "predictions.csv")

    # Check first: with all 13 families, this code must give back C's own predictions exactly.
    full, _ = build(C, ALL)
    if not same_predictions(full, c_pred):
        sys.exit(f"{part}: rebuilding C from saved results does not match C's predictions; stopping")

    # Build C-simple and save it like a run, so the comparison tool can read it.
    simple, choices = build(C, KEEP)
    run_dir = OUT_RUNS / part
    run_dir.mkdir(parents=True, exist_ok=True)
    simple.to_csv(run_dir / "predictions.csv", index=False)
    choices.to_csv(run_dir / "choices.csv", index=False)
    # Same config as C, with a new name and the kept families, so it is read as a full-data run.
    cfg = yaml.safe_load((C / "config.yaml").read_text())
    cfg.update({"name": "c_simple", "selection": "overall among " + ", ".join(KEEP), "built_from": C.name})
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # Paired child bootstrap against C (same children, same folds).
    dest = T / part / "vs_c"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "code" / "src"))
    env.pop("HM_SPLIT_TAG", None)
    if part != "primary":
        env["HM_SPLIT_TAG"] = part
    subprocess.run([sys.executable, "-W", "ignore", "-m", "heart_murmur.run.compare_models", "--reference", str(C), "--runs",
                    str(run_dir), "--out", str(dest)], check=True, env=env, cwd=ROOT)

    # Apply the D39 rule.
    ep = json.loads((dest / "endpoints.json").read_text())
    run = next(iter(ep))
    prim = ep[run][next(k for k in ep[run] if k.startswith("primary_macro_ums_4tasks"))]
    cmp_ = pd.read_csv(dest / "comparison.csv")
    cmp_ = cmp_[(cmp_["run"] == run) & cmp_["diff_lo"].notna()].set_index("task")
    dcol = [c for c in cmp_.columns if c.startswith("diff_vs_")][0]
    tasks = {t: {"diff": float(r[dcol]), "lo": float(r["diff_lo"]), "hi": float(r["diff_hi"])} for t, r in cmp_.iterrows()}
    a = prim["lo"] > -DELTA
    b = all(v["hi"] >= 0 for v in tasks.values())
    agree = c_pred.merge(simple, on=["patient_id", "task"], suffixes=("_c", "_s"))
    out["partitions"][part] = {
        "c_cycle_run": C.name, "rebuild_check": "C reproduced exactly from saved results",
        "primary_endpoint": {k: prim[k] for k in ("diff", "lo", "hi")}, "tasks": tasks,
        "a_noninferior": bool(a), "b_no_task_clearly_worse": bool(b), "passes": bool(a and b),
        "prediction_agreement": float((agree["y_pred_c"] == agree["y_pred_s"]).mean()),
        "family_choices": choices.groupby("task")["family"].value_counts().unstack(fill_value=0).to_dict("index")}
out["passes_all_three"] = all(p["passes"] for p in out["partitions"].values())
T.mkdir(parents=True, exist_ok=True)
(T / "rule.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
