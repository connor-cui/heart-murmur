"""D38 simplification check: is one method (the LDA family, i.e. PCA -> LDA chosen by inner CV) as good as
the full 13-family model C? Reads only saved predictions (the `families/lda` result inside each C-cycle run),
compares it with C-cycle by the paired child bootstrap (`heart_murmur.run.compare_models`) on all three partitions, and
applies the D38 rule. Writes results/tables/simplified_lda/<partition>/vs_c/ and results/tables/simplified_lda/rule.json.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe code/analysis/model_c_lda_only.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "results" / "experiments"
T = ROOT / "results" / "tables" / "simplified_lda"
PARTS = {"primary": "", "rep1": "_split-rep1", "rep2": "_split-rep2"}
DELTA = 0.03


def c_run(suffix):
    runs = sorted(p for p in E.glob(f"*_c_cycle_full{suffix}") if "_failed" not in p.name)
    return runs[-1]


out = {"rule": "per partition: (a) primary C-lda - C-cycle lower bound > -0.03; (b) no task upper bound < 0",
       "partitions": {}}
for part, suffix in PARTS.items():
    C = c_run(suffix)
    L = C / "families" / "lda"
    dest = T / part / "vs_c"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "code" / "src"))
    env.pop("HM_SPLIT_TAG", None)
    if part != "primary":
        env["HM_SPLIT_TAG"] = part
    subprocess.run([sys.executable, "-W", "ignore", "-m", "heart_murmur.run.compare_models", "--reference", str(C), "--runs", str(L),
                    "--out", str(dest)], check=True, env=env, cwd=ROOT)
    ep = json.loads((dest / "endpoints.json").read_text())
    run = next(iter(ep))
    prim = ep[run][next(k for k in ep[run] if k.startswith("primary_macro_ums_4tasks"))]
    cmp_ = pd.read_csv(dest / "comparison.csv")
    cmp_ = cmp_[(cmp_["run"] == run) & cmp_["diff_lo"].notna()].set_index("task")
    dcol = [c for c in cmp_.columns if c.startswith("diff_vs_")][0]
    tasks = {t: {"diff": float(r[dcol]), "lo": float(r["diff_lo"]), "hi": float(r["diff_hi"])} for t, r in cmp_.iterrows()}
    a = prim["lo"] > -DELTA
    b = all(v["hi"] >= 0 for v in tasks.values())
    pc = pd.read_csv(C / "predictions.csv").set_index(["patient_id", "task"])["y_pred"]
    pl = pd.read_csv(L / "predictions.csv").set_index(["patient_id", "task"])["y_pred"]
    out["partitions"][part] = {"c_cycle_run": C.name, "primary_endpoint": {k: prim[k] for k in ("diff", "lo", "hi")},
                               "tasks": tasks, "a_noninferior": bool(a), "b_no_task_clearly_worse": bool(b),
                               "passes": bool(a and b),
                               "prediction_agreement": float((pc == pl.reindex(pc.index)).mean())}
out["passes_all_three"] = all(p["passes"] for p in out["partitions"].values())
T.mkdir(parents=True, exist_ok=True)
(T / "rule.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
