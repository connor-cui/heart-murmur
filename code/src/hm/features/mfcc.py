"""Paper-style MFCC features per recording, with a hash-keyed cache.

For each recording:
  1. band-pass 20-750 Hz, peak-normalise (recording-level, no fitted statistics)
  2. candidate 3 s windows starting at annotated S1 onsets (ANNOTATION-ASSISTED)
  3. pick one representative window (k-means + silhouette, largest cluster, nearest centroid),
     clustering on per-window MFCC summary statistics
  4. MFCC matrix of that window: 25 ms window, 10 ms hop, 300 frames (Nogueira et al. Sec. 4),
     storing the first MAX_MFCC coefficients so n_mfcc in {2,3,4,6} can be chosen later by
     slicing (inner-CV choice) without recomputing.

Cache key = hash(dataset version, audio config, MFCC config, code version, recording ids). A change
to any of them writes a new cache instead of silently reusing a stale one.

Smoke test (PREPARATION MODE, <= 20 patients):
    PYTHONPATH=code/src .venv/Scripts/python.exe -m hm.features.mfcc --max-patients 20
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass

import librosa
import numpy as np
import pandas as pd

from hm.features.audio import AudioConfig, fallback_segment, load_wav, pick_segment, preprocess, windows_for_recording
from hm.utils import DATASET_VERSION, INTERIM, PROCESSED, sha256_json

FEATURE_CODE_VERSION = "mfcc-v2-paper-matrix"


@dataclass(frozen=True)
class MFCCConfig:
    max_mfcc: int = 6          # paper tunes n_mfcc over {2,3,4,6}; we store 6 and slice
    win: int = 100             # 25 ms at 4 kHz
    hop: int = 40              # 10 ms at 4 kHz
    n_fft: int = 128
    n_mels: int = 40           # not given in the paper (declared choice)
    n_frames: int = 300        # paper: 300 frames per 3 s segment
    select_n_mfcc: int = 13    # coefficients used only to cluster candidate windows

    def as_dict(self):
        return asdict(self)


def mfcc_matrix(seg: np.ndarray, fs: int, cfg: MFCCConfig, n_mfcc: int) -> np.ndarray:
    m = librosa.feature.mfcc(y=seg, sr=fs, n_mfcc=n_mfcc, n_fft=cfg.n_fft, win_length=cfg.win,
                             hop_length=cfg.hop, n_mels=cfg.n_mels, fmax=fs / 2)
    if m.shape[1] >= cfg.n_frames:
        return m[:, : cfg.n_frames]
    return np.pad(m, ((0, 0), (0, cfg.n_frames - m.shape[1])))  # short recordings only


def _summary(seg, fs, cfg):
    m = mfcc_matrix(seg, fs, cfg, cfg.select_n_mfcc)
    return np.concatenate([m.mean(1), m.std(1)])


def _one(args):
    r, acfg, mcfg = args
    x, fs = load_wav(r["wav_relpath"])
    x, fs = preprocess(x, fs, acfg)
    cands = windows_for_recording(x, fs, r["tsv_relpath"], acfg)
    ab, _ = pick_segment(x, fs, cands, lambda s: _summary(s, fs, mcfg), acfg.selection)
    fallback = ab is None
    if fallback:
        ab = fallback_segment(x, fs, acfg.segment_s)
    a, b = ab
    mat = mfcc_matrix(x[a:b], fs, mcfg, mcfg.max_mfcc).astype("float32")
    meta = {"recording_id": r["recording_id"], "patient_id": r["patient_id"], "location": r["location"],
            "repeat_index": r["repeat_index"], "seg_start_s": a / fs, "seg_end_s": b / fs,
            "n_candidates": len(cands), "fallback_segment": fallback}
    return meta, mat


def extract(recordings: pd.DataFrame, acfg: AudioConfig, mcfg: MFCCConfig, workers: int = 8):
    jobs = [(r, acfg, mcfg) for r in recordings.to_dict("records")]
    res = None
    if workers > 1 and len(jobs) > 20:
        try:
            with ProcessPoolExecutor(workers) as ex:
                res = list(ex.map(_one, jobs, chunksize=8))
        except BrokenProcessPool:
            # Seen once on Windows with 8 workers (probably a numba JIT-cache race on first use).
            # Results are identical either way, so fall back to one process.
            res = None
    if res is None:
        res = [_one(j) for j in jobs]
    meta = pd.DataFrame([m for m, _ in res])
    mats = np.stack([x for _, x in res])
    return meta, mats


def cache_key(rec_ids, acfg, mcfg) -> str:
    from hm.features.segmentation import SEG_CODE_VERSION

    seg = SEG_CODE_VERSION if acfg.alignment == "auto" else None
    return sha256_json({"dataset": DATASET_VERSION, "audio": acfg.as_dict(), "mfcc": mcfg.as_dict(),
                        "code": FEATURE_CODE_VERSION, "seg": seg, "recordings": sorted(rec_ids)})[:16]


def load_or_build(recordings: pd.DataFrame, acfg=AudioConfig(), mcfg=MFCCConfig(), workers=8):
    key = cache_key(recordings["recording_id"].tolist(), acfg, mcfg)
    base = INTERIM / "mfcc" / f"mfcc_{key}"
    if base.with_suffix(".npz").exists():
        z = np.load(base.with_suffix(".npz"), allow_pickle=False)
        return pd.read_csv(base.with_suffix(".meta.csv")), z["mfcc"], key
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta, mats = extract(recordings, acfg, mcfg, workers)
    np.savez_compressed(base.with_suffix(".npz"), mfcc=mats)
    meta.to_csv(base.with_suffix(".meta.csv"), index=False)
    manifest = {"cache_key": key, "dataset_version": DATASET_VERSION, "feature_code_version": FEATURE_CODE_VERSION,
                "audio_config": acfg.as_dict(), "mfcc_config": mcfg.as_dict(), "n_recordings": len(meta),
                "matrix_shape": list(mats.shape),
                "n_fallback_segments": int(meta["fallback_segment"].sum()), "seconds": round(time.time() - t0, 1),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    base.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return meta, mats, key


def select_recordings(max_patients: int, four_spot_only: bool = False) -> pd.DataFrame:
    rec = pd.read_csv(PROCESSED / "recordings.csv")
    rec = rec[rec["is_primary_spot"]]
    if four_spot_only:
        pat = pd.read_csv(PROCESSED / "patients.csv")
        rec = rec[rec["patient_id"].isin(pat.loc[pat["has_all_four_spots"], "patient_id"])]
    if max_patients:
        keep = sorted(rec["patient_id"].unique())[:max_patients]
        rec = rec[rec["patient_id"].isin(keep)]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-patients", type=int, default=20,
                    help="PREPARATION MODE: keep <= 20. 0 = all patients (FULL MODE only).")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rec = select_recordings(args.max_patients)
    meta, mats, key = load_or_build(rec, workers=args.workers)
    print("cache", key, "matrices", mats.shape, "fallback segments:", int(meta["fallback_segment"].sum()))


if __name__ == "__main__":
    main()
