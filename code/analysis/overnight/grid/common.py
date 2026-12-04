"""(Claude, overnight run) Shared pieces for the D46 grid: cohort, labels, folds, scoring, atomic files.

Everything here reads the protected inputs read-only (patients.csv, recordings.csv, the fold files) and
never writes to them.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
if "code/src" not in sys.path:
    sys.path.insert(0, "code/src")

INTERIM = "data/interim/overnight"
GRID_OUT = "results/experiments/overnight_grid"
TABLES = "results/tables/overnight"

TASKS = ["grading", "timing", "shape", "pitch", "quality"]
MAIN = ["timing", "shape", "pitch", "quality"]
CLASSES = {"grading": ["Normal", "Soft", "Loud"],
           "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
           "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"],
           "presence": ["Normal", "Murmur"]}   # presence = systolic murmur yes/no (grading != Normal)
FIT_TASKS = TASKS + ["presence"]
SPOTS = ["AV", "PV", "TV", "MV"]
PARTITIONS = ["primary", "rep1", "rep2", "rep3"]


def split_folder(partition):
    return "data/splits" if partition == "primary" else "data/splits_" + partition


class Cohort:
    """The 598 four-spot patients in patient_id order (the same order as model_c_simple.py and
    model_c_probabilities.py), their labels, groups (children) and primary-spot recordings."""

    def __init__(self):
        p = pd.read_csv("data/processed/patients.csv")
        p = p[p["has_all_four_spots"]].sort_values("patient_id").reset_index(drop=True)
        self.patients = p
        self.ids = p["patient_id"].to_numpy()
        self.groups = p["group_id"].astype(str).to_numpy()
        r = pd.read_csv("data/processed/recordings.csv")
        self.recordings = r[r["is_primary_spot"] & r["patient_id"].isin(self.ids)].reset_index(drop=True)
        self.labels = {}
        for task in TASKS:
            y = np.full(len(p), -1, dtype=int)
            names = p["y_" + task + "_A"].to_numpy()
            for i, n in enumerate(names):
                if n in CLASSES[task]:
                    y[i] = CLASSES[task].index(n)
            self.labels[task] = y
        g = self.labels["grading"]
        self.labels["presence"] = np.where(g < 0, -1, (g > 0).astype(int))

    def spot_rows(self):
        """For each patient and spot, the recording rows at that spot (usually one)."""
        out = []
        rec = self.recordings
        by = {(pid, loc): idx for (pid, loc), idx in rec.groupby(["patient_id", "location"]).indices.items()}
        for pid in self.ids:
            out.append([by.get((pid, s), np.array([], dtype=int)) for s in SPOTS])
        return out


class Folds:
    """Outer folds and inner folds for one partition, plus extra inner repeats for the shortlist re-score."""

    def __init__(self, cohort, partition):
        self.partition = partition
        folder = split_folder(partition)
        outer = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")
        self.outer = outer.loc[cohort.ids, "fold"].to_numpy()
        inner = pd.read_csv(folder + "/inner_folds.csv")
        self.inner = {}   # (outer k, repeat 0) -> array of inner fold per patient (-1 = not in outer training)
        pos = {pid: i for i, pid in enumerate(cohort.ids)}
        for k in range(5):
            a = np.full(len(cohort.ids), -1, dtype=int)
            sub = inner[inner.outer_fold == k]
            for pid, j in zip(sub.patient_id, sub.inner_fold):
                if pid in pos:
                    a[pos[pid]] = j
            self.inner[(k, 0)] = a
        self.cohort = cohort

    def inner_split(self, k, repeat):
        """repeat 0 = the saved inner folds; repeats 1, 2 = new grouped, stratified 4-fold splits of the same
        outer-training children (seeded by partition, outer fold and repeat; label counts only)."""
        if (k, repeat) in self.inner:
            return self.inner[(k, repeat)]
        from sklearn.model_selection import StratifiedGroupKFold
        from heart_murmur.support.data.splits import strat_label
        tr = np.flatnonzero(self.outer != k)
        strat = strat_label(self.cohort.patients).to_numpy()
        seed = 50_000 + 1_000 * repeat + 10 * k + PARTITIONS.index(self.partition)
        a = np.full(len(self.outer), -1, dtype=int)
        sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        for j, (_, va) in enumerate(sgkf.split(tr, strat[tr], groups=self.cohort.groups[tr])):
            a[tr[va]] = j
        self.inner[(k, repeat)] = a
        return a


def macro_recall(y_true, y_pred):
    """UMS as in model_c_simple.py: mean recall over the classes present in y_true."""
    recalls = [np.sum((y_pred == c) & (y_true == c)) / np.sum(y_true == c) for c in np.unique(y_true)]
    return float(np.mean(recalls))


def macro_recall_fixed(y_true, y_pred, n_classes):
    """UMS over the fixed class list (errors if a class is missing, as the protocol's metric does)."""
    rec = []
    for c in range(n_classes):
        m = y_true == c
        if not m.any():
            raise ValueError(f"class {c} missing")
        rec.append(np.mean(y_pred[m] == c))
    return float(np.mean(rec))


def stable_hash(obj, n=16):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def atomic_savez(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def free_ram_gb():
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MEMORYSTATUSEX()
        s.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullAvailPhys / 2 ** 30
    except Exception:
        return float("nan")
