"""(Claude, overnight run) Phase 2 step 1: time Tier-1 levels on ONE inner fold, before D46. Prints and saves times
and peak memory only; no score of any kind is computed or printed (the selection scores are discarded).

Run: python code/analysis/overnight/grid/pilot_timing.py <source or 'cache'> [levels...]
Out: results/tables/overnight/pilot_timing.csv (appended)
"""
import os
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as fe  # noqa: E402
import models as md  # noqa: E402
import runner  # noqa: E402
from common import TABLES, Folds  # noqa: E402

LEVELS = {
    "l2lr/none": {"clf": "l2lr", "reduce": "none"}, "l1lr/none": {"clf": "l1lr", "reduce": "none"},
    "plslr/none": {"clf": "plslr", "reduce": "none"}, "pcalda/none": {"clf": "pcalda", "reduce": "none"},
    "slda/none": {"clf": "slda", "reduce": "none"}, "nsc/none": {"clf": "nsc", "reduce": "none"},
    "enet/none": {"clf": "enet", "reduce": "none"}, "ridge/none": {"clf": "ridge", "reduce": "none"},
    "lgbm/none": {"clf": "lgbm", "reduce": "none"},
    "l2lr/anova": {"clf": "l2lr", "reduce": "anova"}, "l1lr/anova": {"clf": "l1lr", "reduce": "anova"},
    "plslr/anova": {"clf": "plslr", "reduce": "anova"}, "pcalda/anova": {"clf": "pcalda", "reduce": "anova"},
    "slda/anova": {"clf": "slda", "reduce": "anova"}, "nsc/anova": {"clf": "nsc", "reduce": "anova"},
    "l2lr/spotpca": {"clf": "l2lr", "reduce": "spotpca"}, "l1lr/spotpca": {"clf": "l1lr", "reduce": "spotpca"},
    "slda/spotpca": {"clf": "slda", "reduce": "spotpca"}, "nsc/spotpca": {"clf": "nsc", "reduce": "spotpca"},
    "l2lr/anova/bag": {"clf": "l2lr", "reduce": "anova", "imb": "bag"},
    "pcalda/anova/bag": {"clf": "pcalda", "reduce": "anova", "imb": "bag"},
    "l2lr/anova/ensbag": {"clf": "l2lr", "reduce": "anova", "ens": "bag"},
    "l2lr/anova/smote": {"clf": "l2lr", "reduce": "anova", "imb": "smote"},
    "l2lr/aud": {"clf": "l2lr", "reduce": "none", "spot": "aud"},
    "l2lr/perspot": {"clf": "l2lr", "reduce": "none", "spot": "perspot"},
    "l2lr/beatboot": {"clf": "l2lr", "reduce": "none", "aug": "beatboot"},
    "mil": {"clf": "l2lr", "agg": "mil"},
}


def main():
    source = sys.argv[1]
    names = sys.argv[2:] or list(LEVELS)
    co = fe.cohort()
    folds = Folds(co, "primary")
    y = co.labels["timing"]
    rows = []
    for name in names:
        spec = {"seg": "expert", "clean": "none", "layout": "b8_26", "agg": "mediqr", "family": "none",
                "spot": "concat", "imb": "cw", "aug": "none", "ens": "none"}
        spec.update(LEVELS[name])
        if source == "cache" and (spec.get("agg") == "mil" or spec.get("aug") == "beatboot"):
            continue
        tracemalloc.start()
        t0 = time.time()
        if source == "cache":
            meta = pd.read_csv("data/interim/cycle/cycle_fefd1bf6d6e44cff.meta.csv")
            Xr = np.load("data/interim/cycle/cycle_fefd1bf6d6e44cff.npz")["X"]
            pos = dict(zip(meta.recording_id, range(len(meta))))
            X = np.zeros((len(co.ids), 4, 835), dtype="float32")
            for i, spots in enumerate(co.spot_rows()):
                for s in range(4):
                    if len(spots[s]):
                        X[i, s] = Xr[[pos[r] for r in co.recordings.recording_id.iloc[spots[s]]]].mean(0)
            data = {"X": X, "heard": fe.heard_at()}
        else:
            data = runner.load_data(spec, "primary")
        t_load = time.time() - t0
        # one inner fold (j = 0) of outer fold 0, all grid points: the unit of work
        settings = runner.grid_points(spec)
        train = np.flatnonzero((folds.outer != 0) & (y >= 0))
        inner = folds.inner_split(0, 0)
        va, tr = train[inner[train] == 0], train[inner[train] != 0]
        t1 = time.time()
        convs = [md.ConvergenceLog() for _ in settings]
        runner.fit_and_predict(spec, data, tr, va, y, settings, 4, convs)
        t_fit = time.time() - t1
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        # full cell estimate: 6 tasks x 5 outer folds x (4 inner + 1 refit at one grid point)
        est_min = (6 * 5 * (4 * t_fit + t_fit / len(settings))) / 60
        rows.append({"level": name, "source": source, "grid_points": len(settings), "load_s": round(t_load, 1),
                     "one_inner_fold_s": round(t_fit, 2), "est_cell_min": round(est_min, 1),
                     "peak_traced_mb": round(peak, 0), "conv_fail": int(sum(c.failed for c in convs))})
        print(rows[-1], flush=True)
    os.makedirs(TABLES, exist_ok=True)
    out = f"{TABLES}/pilot_timing.csv"
    pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)


if __name__ == "__main__":
    main()
