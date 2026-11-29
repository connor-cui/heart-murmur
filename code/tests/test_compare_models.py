"""run_compare on synthetic FULL-mode-shaped runs (no real data needed)."""
import numpy as np
import pandas as pd
import pytest
import yaml

from heart_murmur.run import compare_models as run_compare
from heart_murmur.support.data.labels import CLASSES_A


def _run(tmp, name, preds, mode="full"):
    d = tmp / name
    d.mkdir()
    (d / "config.yaml").write_text(yaml.safe_dump({"name": name, "mode": mode}))
    preds.to_csv(d / "predictions.csv", index=False)
    return d


def _preds(seed, acc):
    rng = np.random.default_rng(seed)
    rows = []
    pid = 100000  # synthetic ids not in patients.csv -> each its own group
    for t in ["grading", "quality"]:
        cls = CLASSES_A[t]
        for i in range(60):
            y = cls[i % len(cls)]
            p = y if rng.random() < acc else rng.choice(cls)
            rows.append({"patient_id": pid + i, "task": t, "fold": i % 5, "y_true": y, "y_pred": p})
    return pd.DataFrame(rows)


def test_compare_writes_table_and_refuses_smoke(tmp_path, monkeypatch):
    import heart_murmur.support.evaluation.report as R

    monkeypatch.setattr(R, "_groups_for", lambda pids: np.asarray(list(pids)))
    a = _run(tmp_path, "ref", _preds(0, 0.6))
    b = _run(tmp_path, "new", _preds(0, 0.6))
    run_compare.main(["--reference", str(a), "--runs", str(b), "--out", str(tmp_path / "o"), "--n-boot", "50"])
    t = pd.read_csv(tmp_path / "o" / "comparison.csv")
    assert set(t["run"]) == {"ref", "new"} and (t.loc[t.run == "new", "diff_vs_ref"] == 0).all()
    s = _run(tmp_path, "smk", _preds(1, 0.5), mode="prep-smoke")
    with pytest.raises(SystemExit):
        run_compare.main(["--reference", str(s), "--runs", str(b), "--out", str(tmp_path / "o2")])
