"""Shared paths, constants and small helpers.

Every other module imports paths from here so the project can be moved
without editing code in many places.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # code/src/hm/utils.py -> project root
CODE = ROOT / "code"  # everything that is run or edited: src/, configs/, scripts/, analysis/, tests/
# WORKSPACE holds data/ and results/ (results/experiments = one folder per run). It defaults to the
# project root (real CirCor). The dataset (and so the workspace) is chosen by name from
# code/configs/datasets.yaml via HM_DATASET;
# synthetic datasets let the code be tested without touching real patient data.
SYNTHETIC_ROOT = ROOT / "data" / "interim"  # the only place a synthetic workspace may live
SYNTHETIC_MARKER = "SYNTHETIC_DATA_README.txt"
REAL_TRAINING_CSV_SHA256 = "ed10e63a2079639d475f72473d0ca1cee49fa82ea7c23fff9c6c6e8b0621d205"  # official CirCor 1.0.3
DATASET_REGISTRY = CODE / "configs" / "datasets.yaml"


def load_registry() -> dict:
    import yaml

    return yaml.safe_load(DATASET_REGISTRY.read_text(encoding="utf-8"))


# Dataset selection. Preferred: HM_DATASET=<name from code/configs/datasets.yaml> (default "circor").
# Legacy: HM_WORKSPACE + HM_DATASET_VERSION (kept so older commands still work).
_ws = os.environ.get("HM_WORKSPACE")
if _ws and os.name == "nt" and len(_ws) > 2 and _ws[0] == "/" and _ws[2] == "/":
    # Git Bash style "/d/foo" is NOT understood by Windows Python (it becomes D:\d\foo). Refuse it:
    # review 3 found a run that wrote synthetic files to D:\d\... this way.
    raise RuntimeError(f"HM_WORKSPACE={_ws!r} is a POSIX path; use a Windows path (in Git Bash: $(pwd -W)/...).")
if _ws:
    DATASET_NAME = "legacy-env"
    DATASET_SPEC = {"kind": "synthetic" if os.environ.get("HM_DATASET_VERSION", "").startswith("synthetic") else "real"}
    WORKSPACE = Path(_ws).resolve()
    DATASET_VERSION = os.environ.get("HM_DATASET_VERSION", "circor-1.0.3")
else:
    DATASET_NAME = os.environ.get("HM_DATASET", "circor")
    _reg = load_registry()
    if DATASET_NAME not in _reg:
        raise RuntimeError(f"HM_DATASET={DATASET_NAME!r} is not in {DATASET_REGISTRY} ({sorted(_reg)})")
    DATASET_SPEC = _reg[DATASET_NAME]
    WORKSPACE = (ROOT / DATASET_SPEC["workspace"]).resolve()
    DATASET_VERSION = DATASET_SPEC["version"]

DATA = WORKSPACE / "data"
RAW = DATA / "raw"
CIRCOR_DIR = RAW / "extracted" / "the-circor-digiscope-phonocardiogram-dataset-1.0.3"
WAV_DIR = CIRCOR_DIR / "training_data"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
# HM_SPLIT_TAG selects an alternative, pre-declared partition (D25 repeated-partition check, D28).
# Unset = the primary partition in data/splits/. A tag must be a plain word, e.g. "rep1".
SPLIT_TAG = os.environ.get("HM_SPLIT_TAG", "")
if SPLIT_TAG and not SPLIT_TAG.isalnum():
    raise RuntimeError(f"HM_SPLIT_TAG={SPLIT_TAG!r} must be alphanumeric")
SPLITS = DATA / ("splits" if not SPLIT_TAG else f"splits_{SPLIT_TAG}")
EXPERIMENTS = WORKSPACE / "results" / "experiments"
RESULTS = WORKSPACE / "results"
MODELS_CACHE = ROOT / "data" / "external" / "models_cache"  # pretrained weights, shared across datasets

IS_SYNTHETIC = DATASET_SPEC["kind"] == "synthetic"
if IS_SYNTHETIC and (WORKSPACE == ROOT or SYNTHETIC_ROOT.resolve() not in WORKSPACE.parents):
    raise RuntimeError(f"Synthetic data must live inside {SYNTHETIC_ROOT} (got {WORKSPACE}).")
if not IS_SYNTHETIC and WORKSPACE != ROOT:
    raise RuntimeError("A real dataset other than the project root is not supported yet: add a registry entry "
                       "and extend these guards deliberately.")
SPOTS = ["AV", "PV", "TV", "MV"]  # the four primary auscultation locations
FS = 4000  # CirCor native sampling rate (Hz)


def assert_synthetic_workspace() -> None:
    """Called by every entry point in synthetic mode: the env var alone is not trusted (review 3).

    The workspace must carry the generator's marker file, its CirCor folder must not resolve into the
    real raw data (e.g. via a junction), and its training_data.csv must not be the real one."""
    if not IS_SYNTHETIC:
        return
    if not (WORKSPACE / SYNTHETIC_MARKER).exists():
        raise RuntimeError(f"{WORKSPACE} has no {SYNTHETIC_MARKER}; not a generated synthetic workspace.")
    real_raw = (ROOT / "data" / "raw").resolve()
    if CIRCOR_DIR.exists() and (CIRCOR_DIR.resolve() == real_raw or real_raw in CIRCOR_DIR.resolve().parents):
        raise RuntimeError("Synthetic workspace resolves into the real raw data.")
    csv = CIRCOR_DIR / "training_data.csv"
    if csv.exists() and sha256_file(csv) == REAL_TRAINING_CSV_SHA256:
        raise RuntimeError("Synthetic workspace contains the REAL CirCor training_data.csv.")


def set_seed(seed: int) -> None:
    """Seed every RNG we use so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj) -> str:
    """Stable hash of a JSON-serialisable config (used to key feature caches)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def code_hash() -> str:
    """Hash of every source file under code/src/hm, so a run records the exact code it ran
    even when the working tree has uncommitted changes. Paths are hashed relative to code/
    ("src/hm/..."), as they were before the D33 layout move."""
    h = hashlib.sha256()
    for f in sorted((CODE / "src" / "hm").rglob("*.py")):
        h.update(f.relative_to(CODE).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def git_dirty() -> bool:
    import subprocess

    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", "code/src"], cwd=ROOT, text=True)
        return bool(out.strip())
    except Exception:
        return True


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"
