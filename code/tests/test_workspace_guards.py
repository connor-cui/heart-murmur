"""Review 3: synthetic mode must never escape the project, touch real data, or score real runs."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _run(code, **env):
    e = {**os.environ, "PYTHONPATH": str(ROOT / "code" / "src"), **env}
    for k in ("HM_WORKSPACE", "HM_DATASET_VERSION"):
        if k not in env:
            e.pop(k, None)
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, cwd=ROOT)


def test_posix_style_workspace_is_refused():
    if os.name != "nt":
        pytest.skip("Windows-specific path translation")
    r = _run("import heart_murmur.support.paths_and_helpers", HM_WORKSPACE="/d/somewhere", HM_DATASET_VERSION="synthetic-v1")
    assert r.returncode != 0 and "POSIX path" in r.stderr


def test_synthetic_workspace_must_live_under_data_interim(tmp_path):
    r = _run("import heart_murmur.support.paths_and_helpers", HM_WORKSPACE=str(tmp_path), HM_DATASET_VERSION="synthetic-v1")
    assert r.returncode != 0 and "inside" in r.stderr


def test_synthetic_at_project_root_is_refused():
    r = _run("import heart_murmur.support.paths_and_helpers", HM_WORKSPACE=str(ROOT), HM_DATASET_VERSION="synthetic-v1")
    assert r.returncode != 0


def test_workspace_without_marker_is_refused():
    ws = ROOT / "data" / "interim" / "_guardtest_nomarker"
    ws.mkdir(parents=True, exist_ok=True)
    try:
        r = _run("from heart_murmur.support.paths_and_helpers import assert_synthetic_workspace as a; a()",
                 HM_WORKSPACE=str(ws), HM_DATASET_VERSION="synthetic-v1")
        assert r.returncode != 0 and "marker" in r.stderr.lower() or "SYNTHETIC_DATA_README" in r.stderr
    finally:
        ws.rmdir()


def test_generator_refuses_project_root_and_real_data_folders():
    from heart_murmur.support.data.synthetic import _check_out

    for bad in [ROOT, ROOT / "data", ROOT / "data" / "raw", ROOT / "results" / "experiments"]:
        with pytest.raises(RuntimeError):
            _check_out(bad)


def test_env_without_synthetic_flag_cannot_redirect_workspace(tmp_path):
    r = _run("import heart_murmur.support.paths_and_helpers", HM_WORKSPACE=str(tmp_path))
    assert r.returncode != 0 and "real dataset other than the project root" in r.stderr


def test_registry_selects_datasets_and_rejects_unknown_names():
    r = _run("import heart_murmur.support.paths_and_helpers as u; print(u.DATASET_NAME, u.IS_SYNTHETIC, u.WORKSPACE.name)", HM_DATASET="synthetic_null")
    assert r.returncode == 0 and r.stdout.split() == ["synthetic_null", "True", "synthetic_null"]
    r = _run("import heart_murmur.support.paths_and_helpers as u; print(u.IS_SYNTHETIC, u.WORKSPACE == u.ROOT)")
    assert r.stdout.split() == ["False", "True"]  # default is the real CirCor dataset at the project root
    assert _run("import heart_murmur.support.paths_and_helpers", HM_DATASET="no_such_dataset").returncode != 0


def test_every_registry_entry_is_well_formed():
    import yaml

    reg = yaml.safe_load((ROOT / "code" / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    versions = [v["version"] for v in reg.values()]
    assert len(versions) == len(set(versions)), "dataset versions must be unique (they key the caches)"
    for name, v in reg.items():
        assert v["kind"] in ("real", "synthetic")
        if v["kind"] == "synthetic":
            assert v["workspace"].startswith("data/interim/"), name


def test_split_tag_selects_alternative_partition_and_rejects_paths():
    ok = _run("import heart_murmur.support.paths_and_helpers as u; print(u.SPLITS.name)", HM_SPLIT_TAG="rep1")
    assert ok.returncode == 0 and ok.stdout.strip() == "splits_rep1"
    default = _run("import heart_murmur.support.paths_and_helpers as u; print(u.SPLITS.name)", HM_SPLIT_TAG="")
    assert default.stdout.strip() == "splits"
    bad = _run("import heart_murmur.support.paths_and_helpers", HM_SPLIT_TAG="../x")
    assert bad.returncode != 0 and "alphanumeric" in bad.stderr
