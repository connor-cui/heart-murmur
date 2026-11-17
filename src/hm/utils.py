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

ROOT = Path(__file__).resolve().parents[2]
# WORKSPACE holds data/, experiments/ and results/. It defaults to the project root (real CirCor).
# Setting HM_WORKSPACE points the whole pipeline at another folder, e.g. the SYNTHETIC dataset made
# by scripts/make_synthetic.py, so code can be smoke-tested without touching real patient data.
WORKSPACE = Path(os.environ.get("HM_WORKSPACE", ROOT)).resolve()
DATA = WORKSPACE / "data"
RAW = DATA / "raw"
CIRCOR_DIR = RAW / "extracted" / "the-circor-digiscope-phonocardiogram-dataset-1.0.3"
WAV_DIR = CIRCOR_DIR / "training_data"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
EXPERIMENTS = WORKSPACE / "experiments"
RESULTS = WORKSPACE / "results"
MODELS_CACHE = ROOT / "models_cache"  # pretrained weights are shared across workspaces

DATASET_VERSION = os.environ.get("HM_DATASET_VERSION", "circor-1.0.3")
IS_SYNTHETIC = DATASET_VERSION.startswith("synthetic")
if IS_SYNTHETIC and WORKSPACE == ROOT:
    raise RuntimeError("Synthetic mode needs HM_WORKSPACE pointing to a separate folder (never the real data root).")
if not IS_SYNTHETIC and WORKSPACE != ROOT:
    raise RuntimeError("HM_WORKSPACE is only for synthetic data; set HM_DATASET_VERSION=synthetic-v1 too.")
SPOTS = ["AV", "PV", "TV", "MV"]  # the four primary auscultation locations
FS = 4000  # CirCor native sampling rate (Hz)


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
    """Hash of every source file under src/hm, so a run records the exact code it ran
    even when the working tree has uncommitted changes."""
    h = hashlib.sha256()
    for f in sorted((ROOT / "src" / "hm").rglob("*.py")):
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def git_dirty() -> bool:
    import subprocess

    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, text=True)
        return bool(out.strip())
    except Exception:
        return True


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"
