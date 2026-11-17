"""Turn a predictions table into the per-task result package (pooled OOF metrics + bootstrap CIs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hm.eval import metrics as M
from hm.utils import PROCESSED


def _groups_for(pids) -> np.ndarray:
    """Child id (group_id) for each patient record, so the bootstrap resamples children."""
    g = pd.read_csv(PROCESSED / "patients.csv").set_index("patient_id")["group_id"]
    return g.reindex(pids).to_numpy()


def evaluate_predictions(preds: pd.DataFrame, classes_by_task: dict, pred_col: str = "y_pred",
                         n_boot: int = 2000, seed: int = 0) -> dict:
    out = {}
    for task, df in preds.groupby("task"):
        classes = classes_by_task[task]
        y, p = df["y_true"].tolist(), df[pred_col].tolist()
        try:
            res = M.all_metrics(y, p, classes)
        except M.MissingClassError as e:
            out[task] = {"n": len(df), "non_estimable": str(e)}
            continue
        for metric in ["ums", "macro_f1", "accuracy"]:
            res[f"{metric}_ci95"] = M.bootstrap_metric(y, p, classes, metric, n_boot=n_boot, seed=seed,
                                                        groups=_groups_for(df["patient_id"])).as_dict()
        # Secondary view: per-fold UMS (may be non-estimable in folds lacking a class).
        per_fold = {}
        for k, d in df.groupby("fold"):
            try:
                per_fold[int(k)] = M.ums(d["y_true"].tolist(), d[pred_col].tolist(), classes)
            except M.MissingClassError:
                per_fold[int(k)] = None
        vals = [v for v in per_fold.values() if v is not None]
        res["per_fold_ums"] = per_fold
        res["per_fold_ums_mean_sd"] = [float(np.mean(vals)), float(np.std(vals, ddof=1))] if len(vals) > 1 else None
        res["rare_classes_lt15"] = [c for c, n in res["class_counts"].items() if n < 15]
        # Characterisation, not detection (protocol v2 §3): recall of each MURMUR class on true-murmur
        # patients only; predicting "Normal" for a murmur patient counts as a miss.
        murmur_classes = [c for c in classes if c != "Normal"]
        if "Normal" in classes and murmur_classes:
            yt, yp = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
            rec = {c: float(np.mean(yp[yt == c] == c)) for c in murmur_classes if (yt == c).any()}
            res["murmur_class_recall"] = rec
            res["murmur_class_ums"] = float(np.mean(list(rec.values()))) if len(rec) == len(murmur_classes) else None
        out[task] = res
    return out


def compare(preds_a: pd.DataFrame, preds_b: pd.DataFrame, classes_by_task: dict, n_boot=2000, seed=0) -> dict:
    """Paired comparison A - B on the patients both models predicted, per task."""
    out = {}
    for task in sorted(set(preds_a["task"]) & set(preds_b["task"])):
        a = preds_a[preds_a.task == task].set_index("patient_id")
        b = preds_b[preds_b.task == task].set_index("patient_id")
        common = a.index.intersection(b.index)
        if len(common) != len(a) or len(common) != len(b):
            raise ValueError(f"{task}: populations differ: A={len(a)} B={len(b)} common={len(common)}")
        if "fold" in a and "fold" in b and not (a.loc[common, "fold"] == b.loc[common, "fold"]).all():
            raise ValueError(f"{task}: fold assignments differ between runs")
        y = a.loc[common, "y_true"]
        assert (y == b.loc[common, "y_true"]).all(), "labels differ between runs"
        out.setdefault(task, {}).update(M.paired_bootstrap_diff(y.tolist(), a.loc[common, "y_pred"].tolist(),
                                                                b.loc[common, "y_pred"].tolist(),
                                                                classes_by_task[task], n_boot=n_boot, seed=seed,
                                                                groups=_groups_for(list(common))))
    return out
