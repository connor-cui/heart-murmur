"""Synthetic CirCor-format dataset for end-to-end testing WITHOUT real patient data.

Writes the same file layout as CirCor v1.0.3 (.wav 4 kHz, .hea, .tsv segmentation, patient .txt,
training_data.csv) under <workspace>/data/raw/extracted/... so every pipeline step can run unchanged
with HM_WORKSPACE=<workspace> and HM_DATASET_VERSION=synthetic-v1.

Signal model (deliberately simple and LEARNABLE, so it works as a positive control):
  - S1 and S2: short decaying low-frequency tone bursts, heart rate 70-130 bpm
  - systolic murmur (if the "patient" has one) at the spots where it is "heard":
      timing -> which part of systole is filled (early / mid / holo)
      shape  -> amplitude envelope (decrescendo / diamond / plateau)
      pitch  -> band of the noise (low / medium / high)
      quality-> harsh = broadband noise, blowing = smoother narrowband noise
      grade  -> amplitude; soft murmurs are heard at fewer spots (mimics CirCor's grade/spread link)
  - the most-audible spot gets the largest murmur amplitude
  - background noise at every spot; ~60% of "Unknown" patients get heavy noise (not all, so Unknown is
    not trivially detectable)
Nothing here is derived from real recordings. Numbers produced on this data say ONLY that the code
runs and can learn an obvious signal; they say nothing about real murmurs.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m hm.data.synthetic --out data/interim/synthetic_ws --n 120
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

FS = 4000
SPOTS = ["AV", "PV", "TV", "MV"]
TIMING = {"Early-systolic": (0.0, 0.5), "Mid-systolic": (0.25, 0.75), "Holosystolic": (0.0, 1.0)}
PITCH_BAND = {"Low": (60, 150), "Medium": (150, 300), "High": (300, 600)}


def _burst(n, f, fs=FS, decay=30.0):
    t = np.arange(n) / fs
    return np.sin(2 * np.pi * f * t) * np.exp(-decay * t)


def _band_noise(n, lo, hi, rng, smooth=False):
    spec = np.fft.rfft(rng.normal(size=n))
    freqs = np.fft.rfftfreq(n, 1 / FS)
    spec[(freqs < lo) | (freqs > hi)] = 0
    if smooth:  # "blowing": narrower, smoother band
        mid = (lo + hi) / 2
        spec *= np.exp(-((freqs - mid) / ((hi - lo) / 4 + 1e-9)) ** 2)
    x = np.fft.irfft(spec, n)
    return x / (np.std(x) + 1e-9)


def _envelope(n, shape):
    u = np.linspace(0, 1, n)
    return {"Decrescendo": 1 - u, "Diamond": 1 - np.abs(2 * u - 1), "Plateau": np.ones(n)}[shape]


def make_recording(dur_s, hr, murmur, amp, noise, rng):
    """Return (signal, segmentation rows [(start, end, label)])."""
    n = int(dur_s * FS)
    x = np.zeros(n)
    rows = []
    period = 60.0 / hr
    t = rng.uniform(0.05, 0.3)
    rows.append((0.0, t, 0))
    period = max(period, 60.0 / 180.0)  # generator supports <= 180 bpm (review 3: crash above ~182)
    while t + period < dur_s:
        s1, sys_len = 0.10, 0.30 * period + 0.05
        s2 = 0.08
        a = int(t * FS)
        x[a:a + int(s1 * FS)] += _burst(int(s1 * FS), rng.uniform(40, 60))
        b = int((t + s1) * FS)
        e = int((t + s1 + sys_len) * FS)
        if murmur is not None and amp > 0:
            lo_f, hi_f = TIMING[murmur["timing"]]
            m0, m1 = b + int(lo_f * (e - b)), b + int(hi_f * (e - b))
            band = PITCH_BAND[murmur["pitch"]]
            seg = _band_noise(m1 - m0, *band, rng, smooth=murmur["quality"] == "Blowing")
            x[m0:m1] += amp * _envelope(m1 - m0, murmur["shape"]) * seg
        c = int((t + s1 + sys_len) * FS)
        x[c:c + int(s2 * FS)] += 0.7 * _burst(int(s2 * FS), rng.uniform(50, 80))
        rows += [(t, t + s1, 1), (t + s1, t + s1 + sys_len, 2), (t + s1 + sys_len, t + s1 + sys_len + s2, 3),
                 (t + s1 + sys_len + s2, t + period, 4)]
        t += period
    rows.append((t, dur_s, 0))
    x += noise * rng.normal(size=n)
    x = 0.9 * x / (np.max(np.abs(x)) + 1e-9)
    return x.astype("float32"), rows


def _check_out(out: Path) -> None:
    """Refuse to write next to real data (review 3): only an empty/marked folder under data/interim,
    or a pytest tmp folder outside the project."""
    from hm.utils import ROOT, SYNTHETIC_MARKER, SYNTHETIC_ROOT

    out = out.resolve()
    inside_project = ROOT.resolve() == out or ROOT.resolve() in out.parents
    if inside_project and SYNTHETIC_ROOT.resolve() not in out.parents:
        raise RuntimeError(f"refusing to write synthetic data to {out}: use a folder under {SYNTHETIC_ROOT}")
    if out.exists() and any(out.iterdir()) and not (out / SYNTHETIC_MARKER).exists():
        raise RuntimeError(f"refusing to write into non-empty, non-synthetic folder {out}")


def generate(out: Path, n_patients: int = 120, seed: int = 0, null_signal: bool = False) -> pd.DataFrame:
    """null_signal=True: same labels and files, but NO murmur sound anywhere (negative control:
    every attribute metric must then be at chance; anything better means leakage)."""
    _check_out(out)
    rng = np.random.default_rng(seed)
    base = out / "data" / "raw" / "extracted" / "the-circor-digiscope-phonocardiogram-dataset-1.0.3"
    tdir = base / "training_data"
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    values = {k: list(v) for k, v in {"timing": TIMING, "shape": ["Decrescendo", "Diamond", "Plateau"],
                                      "pitch": PITCH_BAND, "quality": ["Blowing", "Harsh"],
                                      "grade": ["I/VI", "II/VI", "III/VI"]}.items()}
    # Each attribute gets its OWN balanced random sequence, so attributes are independent of each
    # other (an earlier version cycled them in lockstep, making timing/shape/pitch/grade collinear).
    seqs = {k: list(rng.permutation(np.resize(v, n_patients))) for k, v in values.items()}
    for i in range(n_patients):
        pid = 90000 + i
        status = rng.choice(["Absent", "Present", "Unknown"], p=[0.45, 0.48, 0.07])
        spots = list(SPOTS)
        if rng.random() < 0.12:  # some patients miss a spot
            spots.remove(rng.choice(SPOTS))
        reps = {s: (2 if (i % 37 == 5 and s == "MV") else 1) for s in spots}
        extra_phc = i % 53 == 7
        murmur = None
        heard, most = [], None
        if status == "Present":
            # cycle through attribute values so every class is well populated
            murmur = {k: seqs[k][i] for k in seqs}
            n_heard = 4 if murmur["grade"] == "III/VI" else (int(rng.integers(1, 4)) if murmur["grade"] == "I/VI" else int(rng.integers(2, 5)))
            heard = list(rng.choice(spots, size=min(n_heard, len(spots)), replace=False))
            most = heard[int(rng.integers(len(heard)))]
        noise = (0.6 if rng.random() < 0.6 else rng.uniform(0.02, 0.08)) if status == "Unknown" else rng.uniform(0.02, 0.08)
        hr = rng.uniform(70, 130)
        rec_lines = []
        locs = []
        for s in spots + (["Phc"] if extra_phc else []):
            for r in range(reps.get(s, 1)):
                stem = f"{pid}_{s}" + (f"_{r + 1}" if reps.get(s, 1) > 1 else "")
                amp = 0.0
                if murmur is not None and s in heard and not null_signal:
                    g = {"I/VI": 0.15, "II/VI": 0.3, "III/VI": 0.55}[murmur["grade"]]
                    amp = g * (1.5 if s == most else 1.0)
                x, seg = make_recording(rng.uniform(7.0, 10.0), hr, murmur, amp, noise, rng)
                sf.write(tdir / f"{stem}.wav", x, FS, subtype="PCM_16")
                (tdir / f"{stem}.hea").write_text(f"{stem} 1 {FS} {len(x)}\n{stem}.wav 16+44 1 16 0 0 0 0 {s}\n")
                pd.DataFrame(seg).to_csv(tdir / f"{stem}.tsv", sep="\t", header=False, index=False)
                rec_lines.append(f"{s} {stem}.hea {stem}.wav {stem}.tsv")
                locs.append(s)
        fields = {
            "Age": "Child", "Sex": rng.choice(["Female", "Male"]), "Height": "120.0", "Weight": "25.0",
            "Pregnancy status": "False", "Murmur": status,
            "Murmur locations": "+".join(heard) if heard else "nan", "Most audible location": most or "nan",
            "Systolic murmur timing": murmur["timing"] if murmur else "nan",
            "Systolic murmur shape": murmur["shape"] if murmur else "nan",
            "Systolic murmur grading": murmur["grade"] if murmur else "nan",
            "Systolic murmur pitch": murmur["pitch"] if murmur else "nan",
            "Systolic murmur quality": murmur["quality"] if murmur else "nan",
            "Diastolic murmur timing": "nan", "Diastolic murmur shape": "nan", "Diastolic murmur grading": "nan",
            "Diastolic murmur pitch": "nan", "Diastolic murmur quality": "nan",
            "Outcome": "Normal", "Campaign": "CC2015", "Additional ID": "nan",
        }
        rows.append({"Patient ID": pid, "Recording locations:": "+".join(dict.fromkeys(locs)), **fields})
        txt = [f"{pid} {len(rec_lines)} {FS}"] + rec_lines + [f"#{k}: {v}" for k, v in fields.items()]
        (tdir / f"{pid}.txt").write_text("\n".join(txt) + "\n")
    # Two "same child" record pairs, to exercise the Additional ID grouping.
    df = pd.DataFrame(rows)
    for a, b in [(0, 1), (10, 11)]:
        pa, pb = df.loc[a, "Patient ID"], df.loc[b, "Patient ID"]
        df.loc[a, "Additional ID"], df.loc[b, "Additional ID"] = str(pb), str(pa)
        for idx, other in [(a, pb), (b, pa)]:
            p = tdir / f"{df.loc[idx, 'Patient ID']}.txt"
            p.write_text(p.read_text().replace("#Additional ID: nan", f"#Additional ID: {other}"))
    cols = ["Patient ID", "Recording locations:", "Age", "Sex", "Height", "Weight", "Pregnancy status", "Murmur",
            "Murmur locations", "Most audible location", "Systolic murmur timing", "Systolic murmur shape",
            "Systolic murmur grading", "Systolic murmur pitch", "Systolic murmur quality", "Diastolic murmur timing",
            "Diastolic murmur shape", "Diastolic murmur grading", "Diastolic murmur pitch",
            "Diastolic murmur quality", "Outcome", "Campaign", "Additional ID"]
    df[cols].to_csv(base / "training_data.csv", index=False)
    (out / "SYNTHETIC_DATA_README.txt").write_text(
        f"Synthetic CirCor-format data made by hm.data.synthetic (seed={seed}, null_signal={null_signal}). NOT real patients. "
        "Any metric computed here only checks that the code runs and can learn an obvious signal.\n")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="output workspace (or use --from-registry with HM_DATASET=<name>)")
    ap.add_argument("--from-registry", action="store_true",
                    help="take workspace and n/seed/null from code/configs/datasets.yaml for HM_DATASET")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null", action="store_true", help="negative control: labels kept, no murmur sound")
    a = ap.parse_args()
    if a.from_registry:
        from hm.utils import DATASET_SPEC, IS_SYNTHETIC, WORKSPACE

        if not IS_SYNTHETIC:
            raise SystemExit("--from-registry needs HM_DATASET to name a synthetic dataset")
        g = DATASET_SPEC.get("generate", {})
        a.out, a.n, a.seed, a.null = str(WORKSPACE), g.get("n", a.n), g.get("seed", a.seed), g.get("null", a.null)
    if not a.out:
        raise SystemExit("give --out or --from-registry")
    df = generate(Path(a.out), a.n, a.seed, a.null)
    print(df["Murmur"].value_counts().to_dict())


if __name__ == "__main__":
    main()
