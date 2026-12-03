"""(Claude) A heartbeat finder that LEARNS from the experts' marks, to fix the automatic version of model C.

Why: model C needs to know where each heartbeat's S1, systole, S2 and diastole are. With the experts' marks
it scores 0.644; with the old rule-based finder (heartbeat_detector.py) it falls to about 0.57, because that
finder only matches the experts' S1 about 60% of the time. That finder was never trained: it guesses from
fixed rules. This one is trained on the experts' marks, the way most CinC 2022 entries did it (Springer's
method: a classifier per time step, then a decoder that forces the S1 -> systole -> S2 -> diastole order).

How it works:
  1. Every 20 ms (50 times a second), measure the loudness in 5 pitch bands, plus the same numbers a little
     before and after (so it sees the shape of the sound around that moment): 35 numbers per time step.
  2. (Connor's) Logistic regression learns, from the experts' marks, which of the 4 states each time step is in.
  3. Decoder (Viterbi): find the single sequence of states that agrees best with step 2 while following the
     heart's order (S1, systole, S2, diastole, S1, ...) and keeping each state's length realistic
     (S1 40-200 ms, systole 60-600 ms, S2 40-160 ms, diastole 60-1600 ms).

No leakage: a child's heartbeats are always found by a finder that never saw that child's marks. The finder
for outer fold k is trained on every other child (the 4 other folds, plus the CirCor children who are not in
the four-spot cohort and so are never tested). Each child is segmented once, by its own fold's finder.
No murmur labels are used anywhere in this file.

Run from the project root:  python code/analysis/trained_heartbeat_finder.py primary
Output: data/interim/cycle/cycle_trained_<partition>.npz / .meta.csv (same layout as the other caches),
        results/tables/diagnostics/<partition>/trained_finder_agreement.csv
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, hilbert, sosfiltfilt
from sklearn.linear_model import LogisticRegression

os.chdir("D:/Connor's_Drive/heart-murmur")
sys.path.insert(0, "code/src")
from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, beats_from_tsv, features_for_signal
from heart_murmur.methods.features.heartbeat_detector import onset_agreement

STEPS_PER_SECOND = 50
BANDS = [[25, 50], [50, 100], [100, 200], [200, 400], [400, 800]]
CONTEXT = [-6, -3, -1, 0, 1, 3, 6]          # time steps before / after used as extra numbers
MIN_STEPS = [2, 3, 2, 3]                     # shortest S1, systole, S2, diastole (in 20 ms steps)
MAX_STEPS = [10, 30, 8, 80]                  # longest


def step_features(x, fs):
    # Loudness (log of the envelope) in each band, averaged over each 20 ms step, then standardized per recording
    x = x / (np.max(np.abs(x)) + 1e-9)
    step = fs // STEPS_PER_SECOND
    columns = []
    for low, high in BANDS:
        y = sosfiltfilt(butter(4, [low, high], btype="band", fs=fs, output="sos"), x)
        envelope = sosfiltfilt(butter(2, 20, btype="low", fs=fs, output="sos"), np.abs(hilbert(y)))
        n = len(envelope) // step
        loud = np.log(np.maximum(envelope[: n * step].reshape(n, step).mean(axis=1), 1e-6))
        columns.append((loud - np.median(loud)) / (np.std(loud) + 1e-6))
    F = np.stack(columns, axis=1)
    shifted = [F[np.clip(np.arange(len(F)) + c, 0, len(F) - 1)] for c in CONTEXT]
    return np.concatenate(shifted, axis=1)


def step_labels(marks, n_steps):
    # 0 = not marked by the experts; 1 S1, 2 systole, 3 S2, 4 diastole
    lab = np.zeros(n_steps, dtype=int)
    for _, m in marks.iterrows():
        lab[int(round(m.start * STEPS_PER_SECOND)):min(int(round(m.end * STEPS_PER_SECOND)), n_steps)] = int(m.label)
    return lab


def viterbi(log_prob):
    # Best state sequence (0 S1, 1 systole, 2 S2, 3 diastole) that follows the heart's order and the length limits.
    # Each state is split into "how many steps so far" sub-states; a state can only end after MIN_STEPS.
    phase = np.concatenate([np.zeros(MAX_STEPS[p], dtype=int) + p for p in range(4)])
    sub = np.concatenate([np.arange(MAX_STEPS[p]) for p in range(4)])
    first = [int(np.where((phase == p) & (sub == 0))[0][0]) for p in range(4)]
    can_end = [np.where((phase == p) & (sub >= MIN_STEPS[p] - 1))[0] for p in range(4)]
    keep_going = np.where(sub > 0)[0]
    T, S = len(log_prob), len(phase)
    best = log_prob[0, phase].copy()
    came_from = np.zeros((T, S), dtype=np.int32)
    for t in range(1, T):
        new = np.full(S, -1e18)
        frm = np.zeros(S, dtype=np.int32)
        new[keep_going] = best[keep_going - 1]
        frm[keep_going] = keep_going - 1
        for p in range(4):
            j = can_end[p][np.argmax(best[can_end[p]])]
            target = first[(p + 1) % 4]
            if best[j] > new[target]:
                new[target] = best[j]
                frm[target] = j
        best = new + log_prob[t, phase]
        came_from[t] = frm
    path = np.zeros(T, dtype=int)
    s = int(np.argmax(best))
    for t in range(T - 1, -1, -1):
        path[t] = phase[s]
        s = came_from[t, s]
    return path


def path_to_marks(path):
    # Turn the state sequence into the same table as the experts' .tsv files: start, end, label (1-4)
    rows = []
    start = 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            rows.append([start / STEPS_PER_SECOND, t / STEPS_PER_SECOND, path[start] + 1])
            start = t
    return pd.DataFrame(rows, columns=["start", "end", "label"])


def train_finder(recs, seed):
    # (Connor's) logistic regression on the marked time steps of up to 1,200 recordings (every 2nd step, for speed)
    recs = recs.sample(min(1200, len(recs)), random_state=seed)
    xs, ys = [], []
    for _, r in recs.iterrows():
        x, fs = sf.read(r.wav_relpath, dtype="float32")
        F = step_features(x, fs)
        lab = step_labels(pd.read_csv(r.tsv_relpath, sep="\t", header=None, names=["start", "end", "label"]), len(F))
        keep = np.where(lab > 0)[0][::2]
        xs.append(F[keep])
        ys.append(lab[keep])
    return LogisticRegression(C=1.0, max_iter=2000).fit(np.concatenate(xs), np.concatenate(ys))


def segment_and_featurize(args):
    model, rows = args
    cfg = CycleConfig()
    out = []
    for r in rows:
        x, fs = sf.read(r["wav_relpath"], dtype="float32")
        log_prob = np.log(np.clip(model.predict_proba(step_features(x, fs)), 1e-9, 1))
        marks = path_to_marks(viterbi(log_prob))
        vec, n_beats = features_for_signal(x, fs, beats_from_tsv(marks), cfg)
        # agreement with the experts' S1, inside the stretch they marked
        expert = pd.read_csv(r["tsv_relpath"], sep="\t", header=None, names=["start", "end", "label"])
        marked = expert[expert.label > 0]
        found = marks[marks.label == 1].start.to_numpy()
        if len(marked):
            found = found[(found >= marked.start.min() - 0.03) & (found <= marked.end.max() + 0.03)]
        agree = onset_agreement(found, expert[expert.label == 1].start.to_numpy())
        out.append((r["recording_id"], r["patient_id"], r["location"], vec, n_beats, agree))
    return out


if __name__ == "__main__":
    partition = sys.argv[1] if len(sys.argv) > 1 else "primary"
    t0 = time.time()
    patients = pd.read_csv("data/processed/patients.csv")
    cohort = set(patients[patients["has_all_four_spots"]]["patient_id"])
    recordings = pd.read_csv("data/processed/recordings.csv")
    recordings = recordings[recordings.signal_valid & recordings.tsv_exists].reset_index(drop=True)
    folder = "data/splits" if partition == "primary" else "data/splits_" + partition
    fold_of = pd.read_csv(folder + "/outer_folds.csv").set_index("patient_id")["fold"].to_dict()
    recordings["fold"] = [fold_of.get(p, -1) if p in cohort else -1 for p in recordings.patient_id]

    results = []
    for k in range(5):
        model = train_finder(recordings[recordings.fold != k], seed=k)   # never sees fold k's marks
        todo = recordings[(recordings.fold == k) & recordings.is_primary_spot].to_dict("records")
        chunks = [(model, todo[i::6]) for i in range(6)]
        with ProcessPoolExecutor(6) as pool:
            for part in pool.map(segment_and_featurize, chunks):
                results.extend(part)
        print("fold", k, "done,", len(todo), "recordings,", round((time.time() - t0) / 60, 1), "min", flush=True)

    ids = [r[0] for r in results]
    np.savez_compressed(f"data/interim/cycle/cycle_trained_{partition}.npz", X=np.stack([r[3] for r in results]))
    pd.DataFrame({"recording_id": ids, "patient_id": [r[1] for r in results], "location": [r[2] for r in results],
                  "n_beats": [r[4] for r in results]}).to_csv(f"data/interim/cycle/cycle_trained_{partition}.meta.csv",
                                                              index=False)
    agree = pd.DataFrame([dict(recording_id=r[0], location=r[2], **r[5]) for r in results])
    os.makedirs(f"results/tables/diagnostics/{partition}", exist_ok=True)
    agree.to_csv(f"results/tables/diagnostics/{partition}/trained_finder_agreement.csv", index=False)
    p = agree.tp.sum() / agree.n_pred.sum()
    rc = agree.tp.sum() / agree.n_ref.sum()
    print("S1 agreement with the experts: precision", round(p, 3), "recall", round(rc, 3),
          "F1", round(2 * p * rc / (p + rc), 3), "| median per recording", round(agree.f1.median(), 3))
    print("minutes:", round((time.time() - t0) / 60, 1))
