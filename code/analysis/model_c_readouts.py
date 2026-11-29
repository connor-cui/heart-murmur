"""D34 readouts for the course-methods model C. Reads saved outputs only; writes results/tables/course_arms/
and results/figures/course_arms/. Outside the hashed package.

1. decision.json      the declared adoption rule (a)-(c) applied to C-cycle vs M and vs B0-cw, 3 partitions
2. families.csv       every family's nested result (primary partition): per-task UMS, primary macro, diff vs M
3. selection.csv      how often each family was chosen per task (all partitions)
4. curves.csv + figs  inner-CV validation vs training macro recall along each family's hyperparameter
5. cost.csv           mean fit seconds per family (one inner fit)
6. location.json      most-audible location: C (L2 logistic regression) vs M's location head
7. grade_stratum.json D25 rule-3 readout for C (Soft vs Loud among all-four-spot murmurs)
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results" / "experiments"
T = ROOT / "results" / "tables" / "course_arms"
F = ROOT / "results" / "figures" / "course_arms"
F.mkdir(parents=True, exist_ok=True)
PRIMARY = ["timing", "shape", "pitch", "quality"]
TASKS = ["grading"] + PRIMARY
DELTA = 0.03
PARTS = {"primary": "", "rep1": "_split-rep1", "rep2": "_split-rep2"}


def run_dir(name, suffix):
    d = sorted(p for p in E.glob(f"*_{name}_full{suffix}") if p.name.endswith(f"_full{suffix}"))
    return d[-1] if d else None


def endpoint(folder, run, ref):
    p = T / folder / "endpoints.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())[run][f"primary_macro_ums_4tasks_vs_{ref}"]


def per_task(folder, run):
    p = T / folder / "comparison.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    c = c[c["run"] == run].set_index("task")
    dcol = [x for x in c.columns if x.startswith("diff_vs_")][0]
    return {t: {"diff": float(c.loc[t, dcol]), "lo": float(c.loc[t, "diff_lo"]), "hi": float(c.loc[t, "diff_hi"])} for t in TASKS}


# ---------------------------------------------------------------- 1. decision
dec = {"rule": "D34: adopt C-cycle as the main model only if (a) C-M primary lower bound > -0.03 in all three "
               "partitions, (b) C-B0cw primary lower bound > 0 in all three, and (c) no task has C-M upper bound < 0 "
               "in two or more partitions (unadjusted 95% CIs).", "partitions": {}}
a_ok, b_ok, sacrificed = True, True, {t: 0 for t in TASKS}
complete = True
for part in PARTS:
    vm, vb = endpoint(f"{part}/vs_m", "c_cycle", "m_attention_mtl"), endpoint(f"{part}/vs_b0cw", "c_cycle", "b0_class_weighted")
    pt = per_task(f"{part}/vs_m", "c_cycle")
    if vm is None or vb is None or pt is None:
        complete = False
        dec["partitions"][part] = None
        continue
    a_ok &= vm["lo"] > -DELTA
    b_ok &= vb["lo"] > 0
    for t, d in pt.items():
        sacrificed[t] += int(d["hi"] < 0)
    dec["partitions"][part] = {"C-M": {k: vm[k] for k in ("diff", "lo", "hi")}, "C-B0cw": {k: vb[k] for k in ("diff", "lo", "hi")},
                               "per_task_C-M": pt}
c_ok = all(v < 2 for v in sacrificed.values())
dec["a_noninferior_to_M_all3"] = bool(a_ok) if complete else None
dec["b_superior_to_B0cw_all3"] = bool(b_ok) if complete else None
dec["c_tasks_with_upper_bound_below_0_in_2plus_partitions"] = [t for t, v in sacrificed.items() if v >= 2] if complete else None
dec["verdict"] = ("incomplete" if not complete else "ADOPT C-cycle as the main model" if (a_ok and b_ok and c_ok)
                  else "NOT adopted: M stays the main model; C is reported as the course-methods comparison")
(T / "decision.json").write_text(json.dumps(dec, indent=1))
print("decision:", dec["verdict"])

# ---------------------------------------------------------------- 2. families (primary partition)
C = run_dir("c_cycle", "")
rows = []
fam_ep = T / "primary" / "families_vs_m" / "endpoints.json"
fam_ep = json.loads(fam_ep.read_text()) if fam_ep.exists() else {}
for d in sorted((C / "families").iterdir()) if C else []:
    m = json.loads((d / "metrics.json").read_text())
    r = {"family": d.name, **{t: m[t]["ums"] for t in TASKS}}
    r["primary_macro"] = float(np.mean([m[t]["ums"] for t in PRIMARY]))
    ep = fam_ep.get(f"c_cycle__{d.name}", {}).get("primary_macro_ums_4tasks_vs_m_attention_mtl")
    if ep:
        r.update({"diff_vs_M": ep["diff"], "diff_lo": ep["lo"], "diff_hi": ep["hi"]})
    rows.append(r)
if C:
    m = json.loads((C / "metrics.json").read_text())
    rows.append({"family": "SELECTED (C)", **{t: m[t]["ums"] for t in TASKS},
                 "primary_macro": float(np.mean([m[t]["ums"] for t in PRIMARY]))})
fam = pd.DataFrame(rows)
fam.to_csv(T / "families.csv", index=False)
print(fam.round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. selection counts
sel = []
for part, suf in PARTS.items():
    d = run_dir("c_cycle", suf)
    if d is None:
        continue
    s = pd.read_csv(d / "selected.csv")
    s = s[s.selection == "overall"].assign(partition=part)
    s["family"] = s["config"].str.replace(r"\[.*", "", regex=True)
    sel.append(s)
if sel:
    sel = pd.concat(sel)
    sel.to_csv(T / "selection.csv", index=False)
    print(sel.groupby(["task", "family"]).size().unstack(fill_value=0).to_string())

# ---------------------------------------------------------------- 4/5. hyperparameter curves and cost (primary partition)
if C:
    sc = pd.read_csv(C / "inner_scores.csv")
    sc_p = sc[sc.task.isin(PRIMARY)]
    curves = (sc_p.groupby(["family", "config", "config_index"])[["inner_val_score", "inner_train_score"]].mean()
              .reset_index().sort_values("config_index"))
    curves.to_csv(T / "curves.csv", index=False)
    cost = sc[sc.task != "location"].groupby("family")["fit_seconds_mean"].mean().sort_values()
    cost.to_csv(T / "cost.csv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def param(label, name):
        m = re.search(rf"{name}=([^,\]]+)", label)
        return m.group(1) if m else None

    panels = [("lr_l2", "C", True, "L2 logistic regression: penalty strength"),
              ("lr_l1", "C", True, "L1 logistic regression"),
              ("svm_lin", "C", True, "Linear SVM: C"),
              ("svm_rbf", "C", True, "RBF SVM: C"),
              ("mlp", "alpha", True, "MLP: L2 penalty alpha"),
              ("tree", "depth", False, "Decision tree: max depth"),
              ("pls_lr", "k", False, "PLS-DA components -> LR"),
              ("nb", "k", False, "PCA components -> naive Bayes")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, (f, pname, logx, title) in zip(axes.ravel(), panels):
        d = curves[curves.family == f].copy()
        d["x"] = d["config"].map(lambda s: float(param(s, pname)))
        d = d.sort_values("x")
        ax.plot(d["x"], d["inner_train_score"], "o-", color="#888888", label="training")
        ax.plot(d["x"], d["inner_val_score"], "o-", color="#1f5fa8", label="inner validation")
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(pname)
        ax.set_ylim(0.2, 1.02)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("macro recall (4 primary tasks)")
    axes[1, 0].set_ylabel("macro recall (4 primary tasks)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Course-methods model C (cycle features, primary partition): training vs inner-validation macro recall")
    fig.tight_layout()
    fig.savefig(F / "hyperparameter_curves.png", dpi=150)
    # PCA k for the three PCA-based families
    fig, ax = plt.subplots(figsize=(6, 4))
    for f, colour in [("pca_lr", "#1f5fa8"), ("knn", "#c0392b"), ("lda", "#27ae60")]:
        d = curves[curves.family == f].copy()
        d["k"] = d["config"].map(lambda s: int(param(s, "k")))
        d = d[d.k > 0].groupby("k")["inner_val_score"].max()
        ax.plot(d.index, d.values, "o-", color=colour, label=f"PCA -> {f.replace('pca_', '').upper()}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("PCA components k")
    ax.set_ylabel("best inner-validation macro recall")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(F / "pca_components.png", dpi=150)
    # family comparison bar chart
    fam_sorted = fam.sort_values("primary_macro")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(fam_sorted["family"], fam_sorted["primary_macro"], color="#1f5fa8")
    for ref, col, lab in [(0.590, "#c0392b", "M (AST + attention) 0.590"), (0.456, "#7f8c8d", "B0-cw (paper baseline) 0.456")]:
        ax.axvline(ref, color=col, ls="--", label=lab)
    ax.set_xlabel("primary endpoint: macro UMS over timing, shape, pitch, quality (outer test folds)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(F / "families.png", dpi=150)

# ---------------------------------------------------------------- 6. location
if C and (C / "location_metrics.json").exists():
    lc = json.loads((C / "location_metrics.json").read_text())
    lm = json.loads((E / "20261117-215827_m_attention_mtl_full" / "location_metrics.json").read_text())
    loc = {"n": lc["n"], "C_lr_l2": lc["location_pred"]["accuracy_ci95"], "M_location_head": lm["location_pred"]["accuracy_ci95"],
           "majority": lc["majority_pred"]["accuracy"], "rms_energy": lc["energy_pred"]["accuracy"]}
    (T / "location.json").write_text(json.dumps(loc, indent=1))
    print("location:", json.dumps(loc))

# ---------------------------------------------------------------- 7. grade stratum (D25 rule 3) for C
if C:
    subprocess.run([sys.executable, str(ROOT / "code" / "analysis" / "grade_stratum_test.py"), str(C),
                    "--out", str(T / "grade_stratum.json")], check=True)
