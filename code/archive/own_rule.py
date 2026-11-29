"""D37 rule for C-own vs C-cycle on one partition: (a) primary-endpoint lower bound > -0.03 and (b) no task
with upper bound < 0. Also reports how often the two agree. Writes results/tables/own_methods/<part>/rule.json."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
part = sys.argv[1]
T = ROOT / "results" / "tables" / "own_methods" / part / "vs_c"
ep = json.loads((T / "endpoints.json").read_text())
run = next(iter(ep))
prim = ep[run][next(k for k in ep[run] if k.startswith("primary_macro_ums_4tasks"))]
cmp_ = pd.read_csv(T / "comparison.csv")
cmp_ = cmp_[(cmp_["run"] == run) & cmp_["diff_lo"].notna()].set_index("task")
tasks = {t: {"diff": float(r[[c for c in cmp_.columns if c.startswith("diff_vs_")][0]]),
             "lo": float(r["diff_lo"]), "hi": float(r["diff_hi"])} for t, r in cmp_.iterrows()}
a = prim["lo"] > -0.03
b = all(v["hi"] >= 0 for v in tasks.values())
E = ROOT / "results" / "experiments"
suffix = "" if part == "primary" else f"_split-{part}"
cdir = sorted(p for p in E.glob(f"*_c_cycle_full{suffix}") if p.name.endswith(f"_full{suffix}"))[-1]
odir = sorted(p for p in E.glob(f"*_c_own_full{suffix}") if p.name.endswith(f"_full{suffix}"))[-1]
pc = pd.read_csv(cdir / "predictions.csv").set_index(["patient_id", "task"])["y_pred"]
po = pd.read_csv(odir / "predictions.csv").set_index(["patient_id", "task"])["y_pred"]
sc = pd.read_csv(cdir / "selected.csv"); so = pd.read_csv(odir / "selected.csv")
sc, so = sc[sc.selection == "overall"], so[so.selection == "overall"]
same_sel = (sc.set_index(["task", "outer_fold"])["config"] == so.set_index(["task", "outer_fold"])["config"]).mean()
out = {"partition": part, "c_cycle_run": cdir.name, "c_own_run": odir.name,
       "primary_endpoint": {k: prim[k] for k in ("diff", "lo", "hi")}, "tasks": tasks,
       "a_noninferior": bool(a), "b_no_task_clearly_worse": bool(b), "passes": bool(a and b),
       "prediction_agreement": float((pc == po.reindex(pc.index)).mean()),
       "same_selected_config_share": float(same_sel)}
(T.parent / "rule.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
