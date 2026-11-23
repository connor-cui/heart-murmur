# Independent review 3: commit cee0b11 (synthetic workspace, auto-S1 detector, CNN14-8k)

Scope: only code added in `cee0b11` (HEAD) relative to `43ad34c`. No repo file was edited; no pipeline step was run on real CirCor data. Scratch scripts are in `%TEMP%\claude\...\scratchpad\review3\` (guard probes, detector stress tests, generator leakage scan, pickle-global listing). Two NTFS junctions I made in the scratch folder for the guard probe were removed afterwards (links only). I checked that `data/raw` and `src` were still intact.

Note: during the review, other files in the working tree changed (README, docs, `code/tests/test_synthetic.py`, `code/scripts/synthetic_e2e.sh` being rewritten by another process). Everything below refers to HEAD.

**Unit tests:** `.venv\Scripts\python.exe -m pytest -q code/tests` gave **50 passed, 1 xfailed** in 132 s. The CNN14 reference test ran; it was not skipped, because the checkpoint is present.

## Ranked findings

| # | Severity | Status | Finding |
|---|---|---|---|
| 1 | major | verified | `synthetic_e2e.sh` puts the workspace at `D:\d\Connor's_Drive\...` (outside the repo). The bash-side checks look elsewhere, so the location and compare steps get empty arguments |
| 2 | major | verified (path logic) | In synthetic mode, `run_compare --allow-smoke` accepts and scores the real prep-smoke runs in `ROOT/experiments` |
| 3 | major | verified | The synthetic guard checks only the label. A workspace whose `data/` is a junction to, or a copy of, real data is accepted as "synthetic", and every runner then forces full metrics |
| 4 | major | verified by reading (not executed) | `hm.data.synthetic --out <ROOT>` would overwrite the real `training_data.csv` and add files to the real CirCor folder |
| 5 | major | verified | Detector S1/S2 parity is global: one missed or extra heart sound halves F1 for the whole recording |
| 6 | major | verified | Detector fails on low-pitch murmurs already at the generator's II/VI amplitude, and at ≥ 145 bpm. D18 overstates its robustness, and alignment failure is label-correlated (pitch) |
| 7 | minor | verified | Cache keys do not cover `segmentation.py` or `panns_cnn14.py` code, nor the synthetic seed |
| 8 | minor | verified | `run_location_analysis` in synthetic mode accepts a run folder from anywhere |
| 9 | minor | verified | `_safe_load` allowlist is wider than needed; no code-execution path found |
| 10 | minor | verified | CNN14 "only 2-4 kHz empty" claim is wrong: the band-pass removes everything above 750 Hz first |
| 11 | minor | verified | `run_segmentation_check` evaluates the detector on raw audio, while the pipeline uses preprocessed audio; other small edge cases |
| 12 | minor / design | verified | Positive control cannot reveal leakage; a negative control is missing. Unknown is trivially detectable; small generator edge cases |

---

## Q1. Separation between synthetic and real

### Guard probe results (`guards.py`, each case in a fresh interpreter)

| Env | Result |
|---|---|
| default | real root, OK |
| `synthetic-v1` + `HM_WORKSPACE=ROOT` | RuntimeError (good) |
| same, lowercase + trailing `\` | RuntimeError (good; WindowsPath equality ignores case) |
| same, `ROOT\src\..` | RuntimeError (good) |
| same, junction → ROOT | RuntimeError (good; `resolve()` follows the junction) |
| `synthetic-v1` + workspace whose `data\` is a junction → `ROOT\data` | **accepted; `CIRCOR_DIR/training_data.csv` exists (real)** |
| `synthetic-v1` + `ROOT\data` | accepted, but `data\data\...` does not exist, so it fails later (harmless) |
| real version + `HM_WORKSPACE=synthetic_ws` | RuntimeError (good) |
| `Synthetic-v1` (capital) + workspace | RuntimeError (good; case-sensitive prefix) |
| `HM_DATASET_VERSION=circor-x` at real root | accepted (changes only cache keys; prep guard still applies) |
| `HM_WORKSPACE=""` | resolves to cwd: RuntimeError unless cwd is ROOT |

Mixing env vars inconsistently is handled. The remaining holes are below.

### Finding 1 (major, verified): `code/scripts/synthetic_e2e.sh:9` writes the workspace outside the repo, and the script's own path checks miss it

- `HM_WORKSPACE="$PWD/data/interim/synthetic_ws"` exports a POSIX path (`/d/Connor's_Drive/...`). Git Bash does **not** convert environment variables, and here it does not convert the `--out` argument either (checked: Python receives the raw string). Python on Windows reads `/d/...` as rooted on the current drive, giving **`D:\d\Connor's_Drive\heart-murmur\data\interim\synthetic_ws`**.
- That is where the current workspace actually is: `D:\d\...\synthetic_ws\{data,experiments}`, holding runs from 09:40 and from 12:03 onwards. `D:\Connor's_Drive\heart-murmur\data\interim\synthetic_ws` does not exist.
- Consequences:
  - The data lives outside the project folder and outside `.gitignore`'s protection, contrary to D16 and the script header.
  - Line 10, `[ ! -f "$HM_WORKSPACE/data/splits/outer_folds.csv" ]`, is evaluated by bash on the *other* path, so it is always true. Every run does `rm -rf` on the non-existent path and regenerates into `D:\d\...` again (same seed, so the content is identical, but the "reuse" logic never works).
  - Line 24, `M=$(ls -d "$E"/*_m_attention_mtl_synthetic ...)`, and every `ls -d` in the compare call look at the bash path and find nothing. `run_location_analysis --run ""` and `run_compare --reference --runs ...` then fail with argparse or file errors.
  - With `set -u` only (no `-e` and no `pipefail`), and output filtered through `grep`/`tail`, the script still prints `SYNTHETIC_E2E_DONE`.
- Fix:
  - Use `export HM_WORKSPACE="$(pwd -W)/data/interim/synthetic_ws"` (Git Bash gives `D:/Connor's_Drive/...`) or `cygpath -m`.
  - Add `set -euo pipefail`.
  - Assert that each `ls -d` result is non-empty.
  - In `utils.py`, require synthetic `WORKSPACE` to resolve inside `ROOT/data/interim/` (or an explicit allow-list), so a wrong path fails loudly instead of creating `D:\d`.
  - Afterwards, delete `D:\d\Connor's_Drive` by hand. It holds synthetic data only, but check it first.

### Finding 2 (major, verified via path logic): `code/src/hm/run_compare.py:34` lets synthetic mode score real prep-smoke runs

- In synthetic mode, `EXPERIMENTS` is the synthetic workspace's folder. The probe showed `EXPERIMENTS.resolve() in (ROOT/'experiments'/'x').resolve().parents` gives **False**.
- So with `HM_DATASET_VERSION=synthetic-v1 HM_WORKSPACE=<any separate dir>`, running `python -m hm.run_compare --allow-smoke --reference results/experiments/20261117-035736_b0_late_fusion_prep-smoke --runs ...` passes `load_run`. `evaluate_predictions` then computes UMS, F1 and bootstrap CIs on **real patients' smoke predictions**. Eleven such real prep-smoke run folders, each with `predictions.csv`, exist in `ROOT/experiments`.
- Before this commit, the only way to do this was to copy a run outside `ROOT/experiments`; now no copy is needed.
- Fix:
  - Test against the fixed real folder, `(ROOT / "experiments").resolve()`, and against `ROOT / "data"`, not `EXPERIMENTS`.
  - In synthetic mode, accept **only** `mode == "synthetic"` runs located under `WORKSPACE`, and reject `--allow-smoke` entirely.

### Finding 3 (major, verified): the guard checks only the label, not the content (`code/src/hm/utils.py:20-37`, plus every `if IS_SYNTHETIC: full, mode = True, "synthetic"`)

- `IS_SYNTHETIC` is just `HM_DATASET_VERSION.startswith("synthetic")`, and the only structural check is `WORKSPACE != ROOT`.
- Verified: a workspace whose `data\` is a junction to `ROOT\data` is accepted, and the real `training_data.csv` is visible. The same holds for a plain copy of the project (for example a backup clone on another drive, or the zip extracted into a fresh workspace).
- Then `run_late_fusion.py:45-47` and `run_multispot.py:172-174` force `full=True`, so all patients are used and metrics are written. `run_location_analysis.py:34` and `run_segmentation_check.py:29` likewise skip the FULL-mode flags. Real data would be scored under the label "synthetic", with no `--i-confirm-isef-forms-signed`.
- This needs a deliberate or careless setup; ordinary use cannot trigger it. But the prep-mode guard is a compliance control, and it currently depends on trusting an env var.
- Fix: in `utils.py`, when `IS_SYNTHETIC`:
  1. Require the marker `WORKSPACE/SYNTHETIC_DATA_README.txt`, ideally containing a hash of the generated `training_data.csv`.
  2. Require `CIRCOR_DIR.resolve()` (which follows links) not to lie under `ROOT/data/raw`.
  3. Require `sha256(training_data.csv)` to differ from the verified real CirCor hash already recorded in Stage 0-2.
  4. Optionally, require every patient ID to be ≥ 90000. Do this lazily in `build_tables` and the runners if import-time I/O is unwanted.

### Finding 4 (major, verified by reading; deliberately not executed): the generator has no output guard (`code/src/hm/data/synthetic.py:90-92, 164`)

- `generate(out)` writes `out/data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/training_data/*` and `.../training_data.csv`.
- `python -m hm.data.synthetic --out .` run from the repo root, an easy slip given the docstring's relative example, would **overwrite the real `training_data.csv`** and add about 470 synthetic files into the real `training_data/` folder. The next real `build_tables` would then mix synthetic patients 90000+ into the real cohort.
- The data can be recovered by re-extracting the zip, but it would silently corrupt tables if nobody noticed.
- Fix: refuse when `Path(out).resolve()` equals ROOT, or is an ancestor or descendant of `ROOT/data/raw`. Refuse a non-empty `out` without `--force`. Write the marker file first.

### Guard still intact for real runs? Yes

Without `HM_DATASET_VERSION=synthetic*`, every new branch is inert:

- `run_late_fusion` and `run_multispot`: the `IS_SYNTHETIC` block is skipped.
- `run_location_analysis`: `full` is the flag pair, and the mode check reduces to `not in ("full", "full")`.
- `run_compare`: the first branch needs `IS_SYNTHETIC`.
- `run_segmentation_check:29`: requires both flags.

Synthetic runs never write into `ROOT/experiments` or `ROOT/results`. All outputs derive from `WORKSPACE`, except two:

- `MODELS_CACHE` (pretrained weights, intended).
- A user-supplied `run_compare --out`: a relative path is resolved against cwd, so `--out results/...` from the repo root writes synthetic tables into the real `results/` folder (minor; default it under `RESULTS` and reject paths outside `WORKSPACE` in synthetic mode).

## Q2. Cache safety

- **Synthetic vs real: safe.** Both `mfcc.cache_key` (mfcc.py:99-101) and `embeddings.cache_key` (embeddings.py:107-109) include `DATASET_VERSION`, and `INTERIM` itself is per-workspace.
  - Manifests confirm this: real `data/interim/emb` holds only `circor-1.0.3` AST caches (n = 75-80 recordings, prep); the synthetic one holds `synthetic-v1` (n = 465).
  - The one cross-over route is Finding 3: real data under a synthetic label would get its own, synthetic-labelled cache.
- **CNN14 vs AST: no collision.** `cfg.as_dict()` contains `encoder` (`panns_cnn14_8k` vs the HF id) and `encoder_fs`, and `commit` differs (`zenodo3987831-md5-...` vs the HF hash).
- **Finding 7 (minor, verified): stale-cache risks.**
  - `EMB_CODE_VERSION` and `FEATURE_CODE_VERSION` are manual strings. Changes to `segmentation.py` (which feeds `alignment="auto"` for both MFCC and embeddings) or to `panns_cnn14.py`'s forward pass do not change any key. D17 records exactly such a forward-pass bug (an extra 1-D pooling step). Had a CNN14 cache been built before that fix, it would have been silently reused afterwards; none exists yet.
  - Every synthetic dataset is `synthetic-v1`, so regenerating with another `--seed` but the same `--n` into an existing workspace reuses features computed from different audio.
  - Fix: add `sha256` of `segmentation.py`, `panns_cnn14.py` and `audio.py` (or `code_hash()` of `hm/features`) to both keys. Add a hash of `recordings.csv`, or of the generator seed and n, to the synthetic dataset version.

## Q3. Segmentation correctness

Stress tests (`seg.py`, `seg2.py`) used `make_recording` with noise 0.03-0.05 and 10 seeds per cell.

- **Heart period** (segmentation.py:37-43): accurate. Median estimate within 0.01 s of the truth at 60-160 bpm. Note that the period is used *only* to set `sys_expected`; peak picking and parity do not use it.
- **Finding 5 (major, verified): global parity** (segmentation.py:54-59). The S1/S2 parity is chosen once for the whole recording from all even and odd gaps. Any single missed or extra peak shifts the alternation for every later beat:

  | Perturbation (one event, mid-recording) | 80 bpm F1 | 110 bpm F1 |
  |---|---|---|
  | drop one S2 | 0.43-0.58 | 0.48-0.56 |
  | drop one S1 | 0.45-0.52 | 0.48-0.51 |
  | one extra transient in diastole | 0.42-1.0 (7 of 10 seeds ≈ 0.5) | 1.0 |

  Real CirCor recordings often have dropped S2s, movement clicks and noisy stretches, so expect much worse agreement than on clean synthetic data. MFCC `auto` uses *all* detected onsets as window starts, so it is directly affected. Embeddings use only `on[0]`, so they are less affected.
  Fix: decide parity locally, per gap. Classify each gap as systole or diastole against `sys_expected` and `period - sys_expected`, then re-synchronise after any gap of about `period` or longer (a missed sound) or shorter than about 0.6 × `sys_expected` (an extra peak). A sliding 3-4-beat parity vote also works. The proper fix is a Springer-style HSMM.
- **Finding 6 (major, verified): coverage is narrower than D18 says.**

  | Murmur pitch, amplitude (generator scale) | F1 at 70 / 90 / 110 / 130 bpm |
  |---|---|
  | Low, 0.30 (= II/VI) | 0.60 / 0.15 / 0.47 / 0.49 |
  | Low, 0.55 (= III/VI) | 0.32 / 0.32 / 0.14 / 0.29 |
  | Medium, 0.55 / 0.825 | 0.67-1.0 |
  | High, any | 1.0 |

  - The strict-xfail test covers only Low at 0.8. In the synthetic cohort a third of Present patients are Low-pitch, so under `alignment: auto` the alignment quality is **correlated with the pitch label**. A model can then partly learn "the detector failed", which confounds the `m_auto_s1`/`b0_auto_s1` positive control.
  - Clean recordings at ≥ 145 bpm give F1 ≈ 0.65, because `distance=0.15 s` (line 50) merges S2 with the next S1 when diastole is under 0.15 s. D18's "75-140 bpm" is accurate, but CirCor includes infants, whose rates often exceed 140.
  - Fix: state both limits in D18. Add parametrised tests at II/VI Low and 150 bpm (as xfail if not fixed). Consider tying `distance` to the period, e.g. `0.35 * min(sys_expected, period - sys_expected)`.
- Peak picking otherwise: `prominence=0.5` on a z-scored envelope is reasonable. When `len(peaks) < 3` (line 51), *all* peaks are returned as S1, including any S2 (minor). The onset offset of −0.03 s is fine within ±60 ms.
- **`onset_agreement`: correct.** Greedy nearest-unused matching equals optimal matching whenever reference onsets are more than 2 × tol apart, which always holds here. Two predictions near one reference give tp = 1 and P = 0.5 (checked).
- **Circularity:** the spectral tie-break (S1 has a lower frequency than S2) and the systole model mirror the generator (S1 40-60 Hz vs S2 50-80 Hz; systole = 0.3·P + 0.15 s). F1 = 1 on synthetic data says little about real data. D18 says so, which is good.
- **`run_segmentation_check` (Finding 11, minor):**
  - The span restriction is right: predictions are kept in `[a0 − tol, a1]`, and references are by construction inside the span.
  - Two issues:
    1. The detector runs on **raw** `x` (line 42), whereas the pipeline runs it on band-passed, peak-normalised `x` (audio.py:139, embeddings.py:80). The measured agreement is therefore for a slightly different input. Call `preprocess` first.
    2. Unannotated (label-0) gaps *inside* the span count predictions there as false positives. Mask label-0 intervals, not just the outer span.

## Q4. `panns_cnn14.py`

- **md5** (line 112): checked before loading, and matches the published value. That is fine against corruption or substitution by accident. A sha256 would be stronger against deliberate collisions (minor), but the threat model here is weak.
- **Safe loading** (lines 101-106, Finding 9, minor): `weights_only=True` with an allowlist. The checkpoint is the legacy non-zip format. Listing its pickle globals *without unpickling* (`globs.py`) gives:
  - `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2`, `torch.FloatStorage` and `torch.LongStorage` (all torch defaults);
  - `_codecs.encode`;
  - `numpy dtype`, `numpy ndarray` and `numpy.core.multiarray._reconstruct`.

  The ~30 `numpy.dtypes.*DType` classes added on line 104 are **not needed**. They are also harmless: restricted unpickling still prevents arbitrary callables, and `_reconstruct` and `ndarray.__setstate__` only build arrays from already-restricted objects. I found no code-execution path.
  - Fix: allowlist exactly `_reconstruct`, `np.ndarray` and `np.dtype` (plus the specific dtype classes, if numpy 2 needs them during reduction).
  - The private import `numpy._core.multiarray` requires numpy ≥ 2. Pin numpy, or import with a fallback.
- **Architecture:** verified against the authors' implementation by the fixture test, which passes. `strict=True` is good.
- **Sample rate** (embeddings.py:93): `resample_poly(x, encoder_fs // fs, 1)` gives ×2 for CNN14 and ×4 for AST, which is correct because `preprocess` always resamples to 4000 Hz first.
  - There is no assertion that `encoder_fs % fs == 0` (minor). A different `target_fs` would mis-resample silently.
  - **Finding 10 (minor):** the claim in the panns_cnn14.py docstring ("only the 2-4 kHz band empty", unlike AST's "2-8 kHz") is not true of this pipeline. `preprocess` band-passes 20-750 Hz *before* upsampling, so both encoders see nothing above 750 Hz. The ablation motivation should be reworded.
  - Also, `m_cnn14_8k.yaml`'s header comment still says "frozen AST embeddings".

## Q5. Synthetic generator as a positive control

Leakage scan (`leak.py`, n = 120, seed 0):

| | mean duration (s) | mean RMS |
|---|---|---|
| Absent | 8.54 | 0.137 |
| Present | 8.46 | 0.141 |
| Unknown | 8.63 | **0.202** |
| grade I / II / III | 8.71 / 8.29 / 8.46 | 0.143 / 0.152 / 0.129 |

- Recordings per patient: Absent 3.87, Present 3.93, Unknown 3.86.
- File names (`9xxxx_<spot>`) carry no label. Attribute sequences are independent permutations indexed by patient, uncorrelated with ID order or status.
- Duration, heart rate, missing spots, repeats and Phc are label-independent.
- Attribute counts are balanced. Grade ↔ number of heard spots is intended, and imitates CirCor.

Remaining issues (Finding 12):

- **Unknown is trivially detectable** (synthetic.py:118): *every* Unknown patient gets noise 0.6, whereas the docstring says "some". Any presence or Unknown metric on synthetic data is meaningless (minor; fix the docstring or randomise it).
- **Pitch-correlated auto-alignment failure** (see Finding 6) confounds the `auto` configs on synthetic data.
- **Design gap (major as a recommendation, not a bug):** the planted signal is so strong (murmur amplitude 0.15-0.83 against noise 0.02-0.08) that a fold leak, label leak or patient-grouping bug would not change the positive-control numbers. The control proves only that the code *can* learn. Add a **negative control**: the same generator with murmur amplitude 0, or with labels permuted within each fold. Every metric must then be at chance, with the CI covering the majority baseline. That control is the one that would catch leakage.
- Minor: `make_recording` crashes with a broadcast error for heart rates above about 182 bpm, because the S2 burst overruns the buffer when 0.7·P < 0.23 s. This is outside the generator's 70-130 range, but it will bite anyone who reuses the function in tests at higher rates (I hit it at 190 bpm).
- Minor: the location aux task is learnable mainly through the 1.5× amplitude at the most-audible spot. This is fine, but say so when quoting location accuracy.

## Summary of fixes, in priority order

1. Fix the `synthetic_e2e.sh` path (`pwd -W`), add `set -euo pipefail`, and assert non-empty run globs. Remove the stray `D:\d\` tree.
2. `run_compare.load_run`: test against `ROOT/experiments`, and in synthetic mode accept only `mode=="synthetic"` runs under `WORKSPACE`.
3. Add content checks to the synthetic guard (marker file, CIRCOR_DIR not under real raw after resolving links, `training_data.csv` hash ≠ real, IDs ≥ 90000). Restrict `WORKSPACE` to `ROOT/data/interim/*`.
4. Add an output guard to the generator.
5. Make detector parity local and add tests for a missed or extra sound, Low II/VI and 150 bpm. Correct D18.
6. Add code hashes for segmentation and CNN14 to the cache keys, and a dataset-content hash for synthetic data.
7. Add a negative-control synthetic run.
8. Minor items: narrow the allowlist, fix the CNN14 docstring, preprocess before `run_segmentation_check`, restrict `run_location_analysis --run` to `EXPERIMENTS`, check the `--out` location.
