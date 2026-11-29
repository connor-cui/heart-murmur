"""Matched comparison tables and figures from saved FULL-mode run folders.

Every number written here is recomputed from `predictions.csv` files; nothing is typed in by hand.
Runs made in preparation mode are refused (they contain smoke-test predictions only).

    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.compare_models --reference results/experiments/<B0_RUN> \
        --runs results/experiments/<B0CW_RUN> results/experiments/<M_RUN> ... --out results/tables/main_comparison
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from heart_murmur.support.data.labels import CLASSES_A
from heart_murmur.support.evaluation.report import compare, evaluate_predictions
from heart_murmur.support.paths_and_helpers import EXPERIMENTS, IS_SYNTHETIC, RESULTS, ROOT, WORKSPACE, assert_synthetic_workspace


def load_run(path: Path, allow_smoke: bool = False) -> tuple[str, pd.DataFrame]:
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    real_experiments = (ROOT / "results" / "experiments").resolve()
    if IS_SYNTHETIC:
        # Synthetic mode: only synthetic runs from inside the synthetic workspace.
        if cfg.get("mode") != "synthetic" or WORKSPACE not in path.resolve().parents:
            raise SystemExit(f"{path}: synthetic mode compares only synthetic runs inside {WORKSPACE}.")
    elif cfg.get("mode") != "full":
        # --allow-smoke exists for unit tests on throw-away folders only; never for real smoke runs.
        if not allow_smoke or real_experiments in path.resolve().parents:
            raise SystemExit(f"{path} is a {cfg.get('mode')} run; comparisons need FULL-mode runs.")
    if cfg.get("formulation") == "B":
        # Formulation B is compared in the A label space via the declared B->A mapping.
        return cfg["name"] + "_BtoA", pd.read_csv(path / "predictions_BtoA.csv")
    return cfg["name"], pd.read_csv(path / "predictions.csv")


def confusion_figure(metrics: dict, name: str, out: Path):
    tasks = [t for t in metrics if "confusion_matrix" in metrics[t]]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.2))
    for ax, t in zip(np.atleast_1d(axes), tasks):
        cm = np.array(metrics[t]["confusion_matrix"])
        rec = cm / cm.sum(1, keepdims=True)
        ax.imshow(rec, vmin=0, vmax=1, cmap="Blues")
        cls = metrics[t]["classes"]
        ax.set_xticks(range(len(cls)), cls, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(cls)), cls, fontsize=7)
        for i in range(len(cls)):
            for j in range(len(cls)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if rec[i, j] > 0.5 else "black")
        ax.set_title(f"{t}\nUMS {metrics[t]['ums']:.3f}", fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
    fig.suptitle(f"{name}: pooled out-of-fold confusion (row-normalised colour, counts shown)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(RESULTS / "tables" / "comparison"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-smoke", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    assert_synthetic_workspace()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_name, ref = load_run(Path(a.reference), a.allow_smoke)
    rows, all_metrics = [], {}
    for path in [a.reference] + a.runs:
        name, preds = load_run(Path(path), a.allow_smoke)
        m = evaluate_predictions(preds, CLASSES_A, n_boot=a.n_boot)
        all_metrics[name] = m
        confusion_figure(m, name, out / f"confusion_{name}.png")
        diff = compare(preds, ref, CLASSES_A, n_boot=a.n_boot) if name != ref_name else {}
        for t, r in m.items():
            if "ums" not in r:
                continue
            rows.append({"run": name, "task": t, "n": r["n"], "ums": r["ums"],
                         "ums_lo": r["ums_ci95"]["lo"], "ums_hi": r["ums_ci95"]["hi"],
                         "macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                         **{f"recall_{c}": v for c, v in r["per_class_recall"].items()},
                         f"diff_vs_{ref_name}": diff.get(t, {}).get("diff"),
                         "diff_lo": diff.get(t, {}).get("lo"), "diff_hi": diff.get(t, {}).get("hi")})
        # Declared sensitivity analyses (evaluation_protocol.md), when the columns/files exist.
        if "y_pred_meanprob_rule" in preds:
            alt = evaluate_predictions(preds, CLASSES_A, pred_col="y_pred_meanprob_rule", n_boot=a.n_boot)
            all_metrics[name + "__meanprob_rule"] = alt
        seed_file = Path(path) / "predictions_per_seed.csv"
        if seed_file.exists():
            ps = pd.read_csv(seed_file)
            truth = preds.set_index(["patient_id", "task"])["y_true"]
            ps = ps.join(truth, on=["patient_id", "task"], how="inner")
            per_seed = {}
            for (t, sd), d in ps.groupby(["task", "seed"]):
                from heart_murmur.support.evaluation.metrics import ums as _ums
                per_seed.setdefault(t, []).append(_ums(d["y_true"].tolist(), d["y_pred"].tolist(), CLASSES_A[t]))
            all_metrics[name + "__seed_ums"] = {t: {"values": v, "mean": float(np.mean(v)),
                                                    "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
                                                for t, v in per_seed.items()}
        if (preds["task"] == "grading").any():  # declared grade-vs-spread analysis
            from heart_murmur.support.evaluation.grade_spread import grade_spread_table

            grade_spread_table(preds).to_csv(out / f"grade_spread_{name}.csv", index=False)
    table = pd.DataFrame(rows)
    # Protocol v2 §1: primary endpoint + Holm-corrected per-task family, for every run vs the reference.
    from heart_murmur.support.evaluation.metrics import holm, paired_bootstrap_macro
    from heart_murmur.support.evaluation.report import _groups_for

    primary_tasks = ["timing", "shape", "pitch", "quality"]
    _, ref_preds = load_run(Path(a.reference), a.allow_smoke)
    endpoints = {}
    for path in a.runs:
        name, preds = load_run(Path(path), a.allow_smoke)
        tasks = [t for t in primary_tasks if (preds["task"] == t).any() and (ref_preds["task"] == t).any()]
        if len(tasks) == len(primary_tasks):
            fa = {t: preds[preds.task == t][["patient_id", "y_true", "y_pred"]] for t in tasks}
            fb = {t: ref_preds[ref_preds.task == t][["patient_id", "y_true", "y_pred"]] for t in tasks}
            allp = sorted(set().union(*[set(f["patient_id"]) for f in fa.values()]))
            groups = dict(zip(allp, _groups_for(allp)))
            prim = paired_bootstrap_macro(fa, fb, CLASSES_A, groups, n_boot=a.n_boot)
            prim["verdict_delta3"] = ("superior" if prim["lo"] > 0 else "non-inferior (delta=3 UMS pts)"
                                      if prim["lo"] > -0.03 else "not shown")
        else:
            prim = {"skipped": f"needs all of {primary_tasks}"}
        per_task_p = {r["task"]: None for r in rows if r["run"] == name}
        diffs = compare(preds, ref_preds, CLASSES_A, n_boot=a.n_boot)
        pv = {t: d["p_two_sided_approx_bootstrap_sign"] for t, d in diffs.items() if "p_two_sided_approx_bootstrap_sign" in d}
        endpoints[name] = {"primary_macro_ums_4tasks_vs_" + ref_name: prim, "per_task_p": pv,
                           "per_task_p_holm": holm(pv) if pv else {}}
    (out / "endpoints.json").write_text(json.dumps(endpoints, indent=1))
    table.to_csv(out / "comparison.csv", index=False)
    (out / "metrics_all.json").write_text(json.dumps(all_metrics, indent=1))
    print(table[["run", "task", "n", "ums", "ums_lo", "ums_hi", f"diff_vs_{ref_name}"]].to_string(index=False))


if __name__ == "__main__":
    main()
