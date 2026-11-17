"""Shared paths, constants and small helpers.

Every other module imports paths from here so the project can be moved
without editing code in many places.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CIRCOR_DIR = RAW / "extracted" / "the-circor-digiscope-phonocardiogram-dataset-1.0.3"
WAV_DIR = CIRCOR_DIR / "training_data"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SPLITS = DATA / "splits"
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"

DATASET_VERSION = "circor-1.0.3"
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


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"
