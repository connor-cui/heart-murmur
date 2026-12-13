"""D61: one fresh, declared confirmation of D51 Step A on the new partition rep5.

Step A (D51, unchanged code imported from code/analysis/overnight/round3/chain.py): C-simple's presence gate
(Normal if P(murmur) < 0.5), prior shift tau 1.5 among murmur classes, joint timing x shape decoding with lambda
chosen on inner folds. Reference: C-simple with the D42 trained finder ("plain"), as in D51.
Confirmatory: A - C-simple on the main score, rep5 only, stratified child bootstrap (2,000, seed 0).
Descriptive: per-task differences; the same contrast pooled over all six partitions as in D60.
Writes results/tables/round4/d61_contrast.json and d61_pooled.csv.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/round3")
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import chain  # noqa: E402
import features as fe  # noqa: E402
from common import MAIN  # noqa: E402
from procedure import StratifiedChildBootstrap  # noqa: E402

OUT = "results/tables/round4"


def run(partition, boot):
    preds, lams = chain.all_predictions(partition)
    r = chain.contrast(partition, "A", "C-simple", preds, boot, "main")
    r["lambdas"] = lams.get("A")
    return r


def main():
    co = fe.cohort()
    boot = StratifiedChildBootstrap(co.labels, co.groups, tasks=MAIN)
    r = run("rep5", boot)
    r["verdict"] = "Better" if r["ci95"][0] > 0 else "Not confirmed"
    json.dump(r, open(f"{OUT}/d61_contrast.json", "w"), indent=2)
    print(json.dumps({k: r[k] for k in ["diff", "ci95", "ci90", "verdict", "lambdas"]}), flush=True)
    rows = []
    for p in chain.PARTS + ["rep5"]:
        q = r if p == "rep5" else run(p, boot)
        rows.append({"partition": p, "diff": q["diff"], "lo95": q["ci95"][0], "hi95": q["ci95"][1],
                     **{f"{t}_diff": q["per_task"][t]["diff"] for t in MAIN}})
    df = pd.DataFrame(rows)
    se = (df.hi95 - df.lo95) / (2 * 1.96)
    tot = np.sqrt(np.mean(se ** 2) + df["diff"].var(ddof=1))
    m = df["diff"].mean()
    df.loc[len(df)] = {"partition": "pooled_6", "diff": m, "lo95": m - 1.96 * tot, "hi95": m + 1.96 * tot}
    df.to_csv(f"{OUT}/d61_pooled.csv", index=False)
    print(df.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
