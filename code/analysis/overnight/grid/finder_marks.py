"""(Claude, overnight run) The D42 trained heartbeat finder again, but SAVING its beat marks, per partition.

Why: the D42 caches (`cycle_trained_<partition>.npz`) keep only the 835-number vectors, not where the beats are.
Grid levels that work beat by beat (other band layouts, phase bins, MFCC per state, beat pooling, beat bootstrap)
need the marks themselves. This script reruns exactly the D42 procedure, imported from
`code/analysis/trained_heartbeat_finder.py` (unchanged): for outer fold k, logistic regression on the 20 ms step
features of up to 1,200 recordings from every child not in fold k (seed k), then the ordered Viterbi decoder on
fold k's cohort recordings. It is cross-fitted the same way, so a child's beats never come from a finder that
saw that child's marks.

Two variants:
  plain   : identical to D42. Check: the 835-vectors rebuilt from the saved marks must equal the D42 cache.
  wiener  : the grid's "Wiener-denoised segmenter" level (Asmare et al.): the finder is trained and run on a
            Wiener-denoised copy of each recording (noise spectrum = 10th percentile of each frequency's power
            over time; gain = SNR / (1 + SNR), floored at 0.05). Only the SEGMENTER sees the denoised sound;
            features are later taken from the raw recording.

Speed: step features are computed once per recording and variant and cached on disk
(data/interim/overnight/steps/<variant>/<recording_id>.npy, float64, identical to recomputing them).

Run from the project root:
  python code/analysis/overnight/grid/finder_marks.py steps <variant> [workers]
  python code/analysis/overnight/grid/finder_marks.py marks <variant> <partition> [workers]
Output: data/interim/overnight/marks/<variant>_<partition>.csv.gz (recording_id, start, end, label 1-4)
        results/tables/diagnostics/overnight/finder/<variant>_<partition>_agreement.csv
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import istft, stft

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, "code/src")
sys.path.insert(0, "code/analysis")
import trained_heartbeat_finder as thf  # noqa: E402  (D42 code, unchanged)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, beats_from_tsv, features_for_signal  # noqa: E402
from heart_murmur.methods.features.heartbeat_detector import onset_agreement  # noqa: E402

STEPS = "data/interim/overnight/steps"
MARKS = "data/interim/overnight/marks"
AGREE = "results/tables/diagnostics/overnight/finder"


def wiener_denoise(x, fs):
    """STFT-domain Wiener gain with a stationary noise estimate (10th percentile of power per frequency)."""
    x = np.asarray(x, dtype="float64")
    f, t, Z = stft(x, fs=fs, nperseg=256, noverlap=192)
    P = np.abs(Z) ** 2
    noise = np.percentile(P, 10, axis=1, keepdims=True) + 1e-20
    snr = np.maximum(P / noise - 1.0, 0.0)
    gain = np.maximum(snr / (1.0 + snr), 0.05)
    _, y = istft(Z * gain, fs=fs, nperseg=256, noverlap=192)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def all_recordings():
    recordings = pd.read_csv("data/processed/recordings.csv")
    return recordings[recordings.signal_valid & recordings.tsv_exists].reset_index(drop=True)


def _steps_one(args):
    variant, rows = args
    os.makedirs(f"{STEPS}/{variant}", exist_ok=True)
    for r in rows:
        out = f"{STEPS}/{variant}/{r['recording_id']}.npy"
        if os.path.exists(out):
            continue
        x, fs = sf.read(r["wav_relpath"], dtype="float32")
        if variant == "wiener":
            x = wiener_denoise(x, fs)
        F = thf.step_features(x, fs)
        tmp = out + ".tmp.npy"
        np.save(tmp, F)
        os.replace(tmp, out)
    return len(rows)


def load_steps(variant, recording_id):
    return np.load(f"{STEPS}/{variant}/{recording_id}.npy")


def train_finder(recs, seed, variant):
    """Same as thf.train_finder, reading the cached step features (identical numbers)."""
    recs = recs.sample(min(1200, len(recs)), random_state=seed)
    xs, ys = [], []
    for _, r in recs.iterrows():
        F = load_steps(variant, r.recording_id)
        lab = thf.step_labels(pd.read_csv(r.tsv_relpath, sep="\t", header=None, names=["start", "end", "label"]), len(F))
        keep = np.where(lab > 0)[0][::2]
        xs.append(F[keep])
        ys.append(lab[keep])
    return LogisticRegression(C=1.0, max_iter=2000).fit(np.concatenate(xs), np.concatenate(ys))


def _segment(args):
    model, variant, rows = args
    cfg = CycleConfig()
    out = []
    for r in rows:
        log_prob = np.log(np.clip(model.predict_proba(load_steps(variant, r["recording_id"])), 1e-9, 1))
        marks = thf.path_to_marks(thf.viterbi(log_prob))
        x, fs = sf.read(r["wav_relpath"], dtype="float32")
        vec, n_beats = features_for_signal(x, fs, beats_from_tsv(marks), cfg)   # raw audio for features
        expert = pd.read_csv(r["tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
        marked = expert[expert.label > 0]
        found = marks[marks.label == 1].start.to_numpy()
        if len(marked):
            found = found[(found >= marked.start.min() - 0.03) & (found <= marked.end.max() + 0.03)]
        agree = onset_agreement(found, expert[expert.label == 1].start.to_numpy())
        marks.insert(0, "recording_id", r["recording_id"])
        out.append((r["recording_id"], marks, vec, n_beats, agree))
    return out


def run_steps(variant, workers):
    rows = all_recordings().to_dict("records")
    t0 = time.time()
    chunks = [(variant, rows[i::workers]) for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        n = sum(pool.map(_steps_one, chunks))
    print(f"step features ({variant}): {n} recordings, {round((time.time() - t0) / 60, 1)} min", flush=True)


def run_marks(variant, partition, workers):
    t0 = time.time()
    patients = pd.read_csv("data/processed/patients.csv")
    cohort = set(patients[patients["has_all_four_spots"]]["patient_id"])
    recordings = all_recordings()
    folder = "data/splits" if partition == "primary" else "data/splits_" + partition
    fold_of = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")["fold"].to_dict()
    recordings["fold"] = [fold_of.get(p, -1) if p in cohort else -1 for p in recordings.patient_id]
    results = []
    for k in range(5):
        model = train_finder(recordings[recordings.fold != k], seed=k, variant=variant)
        todo = recordings[(recordings.fold == k) & recordings.is_primary_spot].to_dict("records")
        chunks = [(model, variant, todo[i::workers]) for i in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            for part in pool.map(_segment, chunks):
                results.extend(part)
        print("fold", k, "done,", len(todo), "recordings,", round((time.time() - t0) / 60, 1), "min", flush=True)
    os.makedirs(MARKS, exist_ok=True)
    os.makedirs(AGREE, exist_ok=True)
    marks = pd.concat([r[1] for r in results], ignore_index=True)
    tmp = f"{MARKS}/{variant}_{partition}.tmp.csv.gz"
    marks.to_csv(tmp, index=False)
    os.replace(tmp, f"{MARKS}/{variant}_{partition}.csv.gz")
    agree = pd.DataFrame([dict(recording_id=r[0], n_beats=r[3], **r[4]) for r in results])
    agree.to_csv(f"{AGREE}/{variant}_{partition}_agreement.csv", index=False)
    p = agree.tp.sum() / agree.n_pred.sum()
    rc = agree.tp.sum() / agree.n_ref.sum()
    print(f"S1 agreement ({variant}, {partition}): F1 {round(2 * p * rc / (p + rc), 4)}", flush=True)
    # Check: the plain variant must rebuild the D42 cache exactly
    d42 = f"data/interim/cycle/cycle_trained_{partition}"
    if variant == "plain" and os.path.exists(d42 + ".npz"):
        meta = pd.read_csv(d42 + ".meta.csv")
        X = np.load(d42 + ".npz")["X"]
        row = dict(zip(meta.recording_id, range(len(meta))))
        same = np.mean([np.array_equal(X[row[r[0]]], r[2]) for r in results])
        print(f"identical to the D42 cache: {same:.4f} of {len(results)} recordings", flush=True)
    print("minutes:", round((time.time() - t0) / 60, 1), flush=True)


if __name__ == "__main__":
    mode, variant = sys.argv[1], sys.argv[2]
    if mode == "steps":
        run_steps(variant, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    else:
        run_marks(variant, sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
