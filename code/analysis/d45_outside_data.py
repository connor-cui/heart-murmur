"""(Claude) D45: checks of the method on other people's heart-sound datasets (declared in docs/decisions.md, D45).

No other public dataset has CirCor's murmur timing / shape / pitch / quality labels, so none of this is a second
test of the main score. It checks parts of the method on recordings it has never seen:

  finder   The trained heartbeat finder (D42) on PhysioNet 2016, whose beats were hand-corrected by the challenge
           organisers. The finder is trained once on CirCor (resampled to PhysioNet's 2 kHz) and never sees a
           PhysioNet mark. Scored like D42: S1 (and S2) onsets matched one-to-one within +-60 ms.
  hls      A recording-level version of C-simple's features + logistic regression, trained on CirCor, applied to
           HLS-CMDS (manikin recordings with named murmurs). Descriptive only.
  bmd      The same recording-level model applied to BMD-HS (adults with aortic stenosis, mitral regurgitation, ...).
           Do the predicted murmur types match the textbook for each disease?

The datasets live in data/external/datasets/ (git-ignored, never shared). Downloads: results/run_logs/d45/.
Run from the project root:  python code/analysis/d45_outside_data.py finder|hls|bmd
Outputs: results/tables/diagnostics/d45/
"""
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.io as sio
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.chdir("D:/Connor's_Drive/heart-murmur")
sys.path.insert(0, "code/src")
sys.path.insert(0, "code/analysis")
from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, beats_from_tsv, features_for_signal
from heart_murmur.methods.features.heartbeat_detector import detect_s1_s2, onset_agreement
from trained_heartbeat_finder import path_to_marks, step_features, step_labels, viterbi

EXT = "data/external/datasets"
OUT = "results/tables/diagnostics/d45"
TASKS = ["timing", "shape", "pitch", "quality"]
STATE = {"S1": 1, "systole": 2, "S2": 3, "diastole": 4}


def load_audio(path, fs_target):
    # Read a .wav file, keep one channel, and resample it to fs_target (whole-number ratio, so no drift in time)
    x, fs = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if fs != fs_target:
        g = np.gcd(int(fs), int(fs_target))
        x = resample_poly(x, fs_target // g, int(fs) // g).astype("float32")
    return x


def train_finder_on_circor(fs_target, n=1200, seed=0):
    # Same as train_finder() in trained_heartbeat_finder.py (logistic regression on the experts' marks, every 2nd
    # marked 20 ms step, up to 1,200 recordings), but on audio resampled to fs_target and using every CirCor child.
    recs = pd.read_csv("data/processed/recordings.csv")
    recs = recs[recs.signal_valid & recs.tsv_exists].sample(n, random_state=seed)
    xs, ys = [], []
    for _, r in recs.iterrows():
        F = step_features(load_audio(r.wav_relpath, fs_target), fs_target)
        lab = step_labels(pd.read_csv(r.tsv_relpath, sep="\t", header=None, names=["start", "end", "label"]), len(F))
        keep = np.where(lab > 0)[0][::2]
        xs.append(F[keep])
        ys.append(lab[keep])
    return LogisticRegression(C=1.0, max_iter=2000).fit(np.concatenate(xs), np.concatenate(ys))


def find_beats(model, x, fs):
    log_prob = np.log(np.clip(model.predict_proba(step_features(x, fs)), 1e-9, 1))
    return path_to_marks(viterbi(log_prob))


# ----------------------------------------------------------------------------- check 1: PhysioNet 2016

def read_state_ans(path, fs=2000):
    # Hand-corrected marks: (start sample, state). Returns S1 / S2 onsets (s) and the noisy stretches to skip.
    rows = sio.loadmat(path)["state_ans"]
    marks = [(int(r[0].item()), str(r[1].item().item() if hasattr(r[1].item(), "item") else r[1].item())) for r in rows]
    s1 = np.array([(s - 1) / fs for s, name in marks if name == "S1"])
    s2 = np.array([(s - 1) / fs for s, name in marks if name == "S2"])
    noisy, start = [], None
    for s, name in marks:
        if name == "(N":
            start = (s - 1) / fs
        elif name == "N)" and start is not None:
            noisy.append((start, (s - 1) / fs))
            start = None
    return s1, s2, noisy


def outside_noise(t, noisy):
    keep = np.ones(len(t), bool)
    for a, b in noisy:
        keep &= ~((t >= a) & (t <= b))
    return t[keep]


def score_physionet(args):
    model, rows = args
    out = []
    for r in rows:
        x = load_audio(r["wav"], 2000)
        ref_s1, ref_s2, noisy = read_state_ans(r["ann"])
        ref_s1, ref_s2 = outside_noise(ref_s1, noisy), outside_noise(ref_s2, noisy)
        marks = find_beats(model, x, 2000)
        new_s1 = outside_noise(marks[marks.label == 1].start.to_numpy(), noisy)
        new_s2 = outside_noise(marks[marks.label == 3].start.to_numpy(), noisy)
        old_s1, old_s2, _ = detect_s1_s2(x, 2000)
        old_s1, old_s2 = outside_noise(np.asarray(old_s1), noisy), outside_noise(np.asarray(old_s2), noisy)
        row = dict(record=r["record"], source=r["source"], abnormal=r["abnormal"], seconds=len(x) / 2000)
        for name, pred, ref in [("new_s1", new_s1, ref_s1), ("new_s2", new_s2, ref_s2),
                                ("old_s1", old_s1, ref_s1), ("old_s2", old_s2, ref_s2)]:
            a = onset_agreement(pred, ref)
            row.update({f"{name}_tp": a["tp"], f"{name}_pred": a["n_pred"], f"{name}_ref": a["n_ref"]})
        out.append(row)
    return out


def pooled_f1(d, name):
    p = d[f"{name}_tp"].sum() / max(d[f"{name}_pred"].sum(), 1)
    r = d[f"{name}_tp"].sum() / max(d[f"{name}_ref"].sum(), 1)
    return round(float(2 * p * r / (p + r)) if p + r else 0.0, 3)


def check_finder():
    t0 = time.time()
    rows = []
    for ann in sorted(glob.glob(f"{EXT}/physionet2016/annotations/hand_corrected/training-*_StateAns/*_StateAns.mat")):
        source = ann.replace("\\", "/").split("/")[-2].split("_")[0]          # training-a ... training-f
        record = os.path.basename(ann).replace("_StateAns.mat", "")
        rows.append(dict(record=record, source=source[-1], ann=ann, wav=f"{EXT}/physionet2016/{source}/{record}.wav"))
    labels = pd.concat([pd.read_csv(f, header=None, names=["record", "y"])
                        for f in glob.glob(f"{EXT}/physionet2016/training-*/REFERENCE.csv")]).set_index("record").y
    rows = [dict(r, abnormal=bool(labels.get(r["record"], 0) == 1)) for r in rows if os.path.exists(r["wav"])]
    print(len(rows), "PhysioNet 2016 recordings with hand-corrected marks", flush=True)

    model = train_finder_on_circor(2000)
    print("finder trained on CirCor at 2 kHz,", round((time.time() - t0) / 60, 1), "min", flush=True)
    results = []
    with ProcessPoolExecutor(6) as pool:
        for part in pool.map(score_physionet, [(model, rows[i::6]) for i in range(6)]):
            results.extend(part)
    d = pd.DataFrame(results)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(f"{OUT}/physionet2016_finder.csv", index=False)

    summary = {"n_recordings": len(d), "pooled": {}, "by_source": {}, "by_label": {}}
    for name in ["new_s1", "new_s2", "old_s1", "old_s2"]:
        summary["pooled"][name] = pooled_f1(d, name)
    for s, g in d.groupby("source"):
        summary["by_source"][s] = {"n": len(g), **{name: pooled_f1(g, name) for name in ["new_s1", "new_s2", "old_s1", "old_s2"]}}
    for lab, g in d.groupby("abnormal"):
        summary["by_label"]["abnormal" if lab else "normal"] = {"n": len(g), **{name: pooled_f1(g, name) for name in ["new_s1", "new_s2", "old_s1", "old_s2"]}}
    s1 = summary["pooled"]["new_s1"]
    summary["reading_rule"] = {"rule": "pooled S1 F1 >= 0.79 and above the old finder",
                               "met": bool(s1 >= 0.79 and s1 > summary["pooled"]["old_s1"])}
    with open(f"{OUT}/physionet2016_finder.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    print("minutes:", round((time.time() - t0) / 60, 1))


# ----------------------------------------------------------------------------- checks 2 and 3: recording-level model

def circor_recording_table():
    # One row per CirCor recording (cross-fitted trained-finder features, primary partition) with its labels:
    # Normal if the child has no murmur; the child's murmur labels if the murmur is heard at this spot; else dropped.
    X = np.load("data/interim/cycle/cycle_trained_primary.npz")["X"]
    meta = pd.read_csv("data/interim/cycle/cycle_trained_primary.meta.csv")
    pats = pd.read_csv("data/processed/patients.csv").set_index("patient_id")
    keep, y = [], {t: [] for t in TASKS}
    for i, r in meta.iterrows():
        p = pats.loc[r.patient_id]
        if p.Murmur == "Absent":
            lab = {t: "Normal" for t in TASKS}
        elif p.Murmur == "Present" and isinstance(p["Murmur locations"], str) and r.location in p["Murmur locations"].split("+"):
            lab = {t: p[f"y_{t}_A"] for t in TASKS}
        else:
            continue
        keep.append(i)
        for t in TASKS:
            y[t].append(lab[t])
    meta = meta.loc[keep].reset_index(drop=True)
    return X[keep], meta, {t: np.array(v, dtype=object) for t, v in y.items()}


def new_model():
    # Fixed in advance (D45): no tuning on CirCor or on the outside data
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def macro_recall(y_true, y_pred):
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


def fit_recording_models():
    X, meta, y = circor_recording_table()
    fold_of = pd.read_csv("data/splits/outer_folds.csv").set_index("patient_id")["fold"]
    folds = fold_of.loc[meta.patient_id].to_numpy()
    cv, models = {}, {}
    for t in TASKS:
        ok = np.array([isinstance(v, str) for v in y[t]])
        pred = np.empty(ok.sum(), dtype=object)
        Xt, yt, ft = X[ok], y[t][ok].astype(str), folds[ok]
        for k in range(5):
            pred[ft == k] = new_model().fit(Xt[ft != k], yt[ft != k]).predict(Xt[ft == k])
        cv[t] = {"macro_recall": round(macro_recall(yt, pred.astype(str)), 3), "n_recordings": int(ok.sum()),
                 "classes": {c: int((yt == c).sum()) for c in np.unique(yt)}}
        models[t] = new_model().fit(Xt, yt)
    print("CirCor recording-level macro recall (5-fold, grouped by child):",
          {t: cv[t]["macro_recall"] for t in TASKS}, flush=True)
    return models, cv


def featurize_outside(args):
    finder, paths = args
    cfg = CycleConfig()
    out = []
    for path in paths:
        x = load_audio(path, cfg.fs)
        marks = find_beats(finder, x, cfg.fs)
        beats = beats_from_tsv(marks)
        vec, n_beats = features_for_signal(x, cfg.fs, beats, cfg)
        out.append((path, vec, n_beats, len(x) / cfg.fs))
    return out


def predict_outside(paths):
    finder = train_finder_on_circor(4000)
    feats = []
    with ProcessPoolExecutor(6) as pool:
        for part in pool.map(featurize_outside, [(finder, paths[i::6]) for i in range(6)]):
            feats.extend(part)
    feats.sort(key=lambda f: paths.index(f[0]))
    X = np.stack([f[1] for f in feats])
    table = pd.DataFrame({"path": [f[0] for f in feats], "n_beats": [f[2] for f in feats],
                          "seconds": [round(f[3], 1) for f in feats]})
    return X, table


def add_probabilities(table, X, models):
    for t, m in models.items():
        P = m.predict_proba(X)
        for j, c in enumerate(m.classes_):
            table[f"p_{t}_{c}"] = P[:, j]
        table[f"pred_{t}"] = m.classes_[P.argmax(1)]
    table["p_murmur"] = np.mean([1 - table[f"p_{t}_Normal"] for t in TASKS], axis=0)
    return table


def check_hls():
    t0 = time.time()
    models, cv = fit_recording_models()
    root = f"{EXT}/hls_cmds"
    # HS.zip (heart sounds only) unpacked into hls_cmds/HS/; skip the macOS "._" side files
    paths = sorted(p.replace("\\", "/") for p in glob.glob(f"{root}/HS/**/*.wav", recursive=True)
                   if "__MACOSX" not in p and not os.path.basename(p).startswith("._"))
    info = [f"{root}/HS.csv"]
    print(len(paths), "HLS-CMDS heart-sound recordings; label files:", info, flush=True)
    X, table = predict_outside(paths)
    table = add_probabilities(table, X, models)
    table["file"] = [os.path.basename(p) for p in table.path]
    if info:
        lab = pd.read_csv(info[0])
        lab.columns = [c.strip() for c in lab.columns]
        key = next(c for c in lab.columns if "id" in c.lower() or "file" in c.lower() or "name" in c.lower())
        lab["file"] = [str(v) if str(v).endswith(".wav") else f"{v}.wav" for v in lab[key]]
        table = table.merge(lab, on="file", how="left")
    os.makedirs(OUT, exist_ok=True)
    table.drop(columns=["path"]).to_csv(f"{OUT}/hls_cmds_predictions.csv", index=False)
    np.savez_compressed(f"{OUT}/hls_cmds_features.npz", X=X, names=table.file.to_numpy().astype(str))
    hls_timing()
    with open(f"{OUT}/recording_model_circor_cv.json", "w") as f:
        json.dump(cv, f, indent=1)
    show = [c for c in table.columns if c in ("file", "n_beats", "p_murmur", "pred_timing", "pred_shape")] + \
           [c for c in table.columns if c not in ("file", "path") and not c.startswith(("p_", "pred_", "n_beats", "seconds"))]
    print(table[show].to_string())
    print("minutes:", round((time.time() - t0) / 60, 1))


def hls_timing():
    # Declared check: are early, mid and late systolic murmurs ordered the same way by where their systolic
    # energy sits? Same numbers as C-simple-plus's timing features (c_simple_plus.py, timing_shape): from the
    # typical beat relative to S1/S2 (numbers 208..415 = 8 bands x 26 bins; systole = bins 3..14), the energy
    # centre of systole (0 = just after S1, 1 = just before S2) and the share of energy in the last third.
    f = np.load(f"{OUT}/hls_cmds_features.npz")
    lab = pd.read_csv(f"{EXT}/hls_cmds/HS.csv")
    lab["file"] = lab["Heart Sound ID"] + ".wav"
    rows = []
    for v, name in zip(f["X"], f["names"]):
        power = 10 ** (v[208:416].reshape(8, 26)[:, 3:15] / 10)
        total = power.sum(axis=1)
        rows.append(dict(file=name, centre=float(np.mean((power * np.arange(12)).sum(axis=1) / total / 11)),
                         last_third=float(np.mean(power[:, 8:12].sum(axis=1) / total))))
    d = pd.DataFrame(rows).merge(lab[["file", "Heart Sound Type"]], on="file")
    order = ["Early Systolic Murmur", "Mid Systolic Murmur", "Late Systolic Murmur", "Normal"]
    summary = d[d["Heart Sound Type"].isin(order)].groupby("Heart Sound Type")[["centre", "last_third"]].agg(["mean", "count"])
    summary = summary.reindex(order).round(3)
    d.to_csv(f"{OUT}/hls_cmds_systolic_timing.csv", index=False)
    print(summary.to_string())
    with open(f"{OUT}/hls_cmds_systolic_timing.json", "w") as fh:
        json.dump({t: {"centre_mean": summary.loc[t, ("centre", "mean")], "last_third_mean": summary.loc[t, ("last_third", "mean")],
                       "n": int(summary.loc[t, ("centre", "count")])} for t in order}, fh, indent=1)


def auc_with_ci(pos, neg, draws=2000):
    # P(a random positive patient scores higher than a random negative one), with a patient bootstrap
    def auc(a, b):
        return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))
    rng = np.random.default_rng(0)
    boot = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(draws)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"auc": round(auc(pos, neg), 3), "ci95": [round(lo, 3), round(hi, 3)], "seen": bool(lo > 0.5),
            "n_pos": len(pos), "n_neg": len(neg)}


def predict_bmd(lab, root):
    models, _ = fit_recording_models()
    rec_cols = [c for c in lab.columns if c.startswith("recording_")]
    long = lab.melt(id_vars=[c for c in lab.columns if c not in rec_cols], value_vars=rec_cols, value_name="rec")
    long = long.dropna(subset=["rec"])
    long["path"] = [f"{root}/train/{r}.wav" for r in long.rec]
    long = long[[os.path.exists(p) for p in long.path]].reset_index(drop=True)
    print(len(long), "BMD-HS recordings from", long.patient_id.nunique(), "patients", flush=True)
    X, table = predict_outside(long.path.tolist())
    long = pd.concat([long, add_probabilities(table, X, models).drop(columns=["path"])], axis=1)
    long["position"] = [r.split("_")[2] for r in long.rec]
    long["spot"] = [r.split("_")[3] for r in long.rec]
    murmur_classes = {"timing": ["Holo"], "shape": ["Diamond", "Plateau"], "quality": ["Harsh", "Blowing"]}
    for t, cs in murmur_classes.items():
        for c in cs:
            long[f"cond_{t}_{c}"] = long[f"p_{t}_{c}"] / (1 - long[f"p_{t}_Normal"]).clip(lower=1e-6)
    os.makedirs(OUT, exist_ok=True)
    long.to_csv(f"{OUT}/bmd_hs_predictions.csv", index=False)
    return long



def check_bmd():
    t0 = time.time()
    root = f"{EXT}/bmd_hs/repo"
    lab = pd.read_csv(f"{root}/train.csv")
    dis = ["AS", "AR", "MR", "MS"]
    lab[dis + ["N"]] = lab[dis + ["N"]].apply(pd.to_numeric, errors="coerce")   # the MVP patient is "N/A"
    saved = f"{OUT}/bmd_hs_predictions.csv"
    if os.path.exists(saved):   # the slow part (finding beats, features, predictions) was already done
        long = pd.read_csv(saved)
        with open(f"{OUT}/recording_model_circor_cv.json") as f:
            cv = json.load(f)
    else:
        long = predict_bmd(lab, root)
        cv = fit_recording_models()[1]
    n_dis = lab[dis].fillna(0).to_numpy().sum(axis=1)
    group = np.where(lab.N == 1, "Normal", "other (MVP / unlabelled)").astype(object)
    for d in dis:
        group[(lab[d] == 1).to_numpy() & (n_dis == 1)] = f"{d} only"
    group[n_dis > 1] = "more than one"
    lab["group"] = group
    cols = ["p_murmur"] + [c for c in long.columns if c.startswith("cond_")]
    per_patient = long.groupby("patient_id")[cols].mean().join(lab.set_index("patient_id")["group"])
    per_patient.to_csv(f"{OUT}/bmd_hs_per_patient.csv")

    def g(name, col, spot=None):
        d = long if spot is None else long[long.spot == spot]
        pp = d.groupby("patient_id")[col].mean().to_frame().join(lab.set_index("patient_id")["group"])
        return pp[pp.group == name][col].to_numpy()

    res = {"circor_recording_cv": cv, "groups": per_patient.group.value_counts().to_dict(),
           "group_means": per_patient.groupby("group")[cols].mean().round(3).to_dict(orient="index"), "expectations": {}}
    E = res["expectations"]
    E["P(murmur): AS only > Normal"] = auc_with_ci(g("AS only", "p_murmur"), g("Normal", "p_murmur"))
    E["P(murmur): MR only > Normal"] = auc_with_ci(g("MR only", "p_murmur"), g("Normal", "p_murmur"))
    E["Diamond: AS only > MR only"] = auc_with_ci(g("AS only", "cond_shape_Diamond"), g("MR only", "cond_shape_Diamond"))
    E["Harsh: AS only > MR only"] = auc_with_ci(g("AS only", "cond_quality_Harsh"), g("MR only", "cond_quality_Harsh"))
    E["Holo: MR only > AS only"] = auc_with_ci(g("MR only", "cond_timing_Holo"), g("AS only", "cond_timing_Holo"))
    E["Plateau: MR only > AS only"] = auc_with_ci(g("MR only", "cond_shape_Plateau"), g("AS only", "cond_shape_Plateau"))
    E["Blowing: MR only > AS only"] = auc_with_ci(g("MR only", "cond_quality_Blowing"), g("AS only", "cond_quality_Blowing"))
    # Descriptive: the textbook spot only (aortic area for AS, mitral area for MR)
    res["textbook_spot_descriptive"] = {
        "P(murmur) AS only at Aor vs Normal at Aor": auc_with_ci(g("AS only", "p_murmur", "Aor"), g("Normal", "p_murmur", "Aor")),
        "P(murmur) MR only at Mit vs Normal at Mit": auc_with_ci(g("MR only", "p_murmur", "Mit"), g("Normal", "p_murmur", "Mit"))}
    with open(f"{OUT}/bmd_hs_face_validity.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    print("minutes:", round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    {"finder": check_finder, "hls": check_hls, "hls_timing": hls_timing, "bmd": check_bmd}[sys.argv[1]]()
