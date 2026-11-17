# Decisions

Each entry: date-time, decision, reason, alternatives considered. Newest last.

### D1 — 2026-11-17 02:40 — Execution mode: PREPARATION MODE
- **Decision:** run in preparation mode. No scored experimental comparisons, no research performance metrics. Code may be smoke-tested on ≤20 patients only to verify that it runs.
- **Reason:** nothing in the project folder documents completed/signed ISEF Forms 1, 1A (+ research plan) and 1B, or local SRC review. The project's own README says "Get Forms 1, 1A and 1B approved before running experiments", and `docs/run_prompt.md` itself says to use prep-only if those forms are not yet signed. A setting written in a file cannot establish that signatures exist. Details and rule citations: `docs/compliance_review.md`.
- **How to switch to FULL MODE:** the student records in `docs/compliance_review.md` the dates Forms 1, 1A, research plan and 1B were completed/signed (and any SRC approval the affiliated fair requires), then reruns the commands in `docs/next_actions.md`.

### D2 — 2026-11-17 02:37 — Python 3.12 venv via uv, CPU-only PyTorch
- Default Python is 3.14; 3.12 chosen for the widest wheel support (torch, xgboost, librosa). No CUDA GPU exists, so the CPU wheel index was used.

### D3 — 2026-11-17 02:38 — Dataset stored as downloaded zip + untouched extraction
- `data/raw/circor-1.0.3.zip` and `data/raw/extracted/...` are never modified. Every file was verified against PhysioNet's official SHA256SUMS. `data/` is git-ignored.

### D4 — 2026-11-17 02:41 — Missing labels stay missing
- Patient tables keep CirCor's missing attribute values as empty. They are never converted to "normal". Task eligibility is computed explicitly per task (see `src/hm/data/labels.py`).

### D5 — 2026-11-17 ~02:55 — Cohort: public four-spot cohort (598), paper's 735 not reproducible
- arXiv 2608.21499 (checked directly) says the 735 came "From the total of 1,568 patients in the dataset", which includes non-public PhysioNet 2022 validation/test patients. Public v1.0.3 has 942 patients, and 598 of them have all four spots.
- The primary cohort is the 598. The paper's numbers are context only, never a matched comparison.

### D6 — 2026-11-17 ~02:56 — Group splits by child, not by record
- 140 public records carry an `Additional ID` naming another public record of the same child (2014 and 2015 campaigns). Folds group on `group_id` (union of the two IDs): 872 groups overall, 568 in the four-spot cohort.

### D7 — 2026-11-17 ~03:00 — Nominal-task fusion rule declared before any result
- The paper gives no severity order for timing, shape, pitch or quality. Primary rule: Normal only if all spots predict Normal; otherwise the murmur class with the highest mean probability among murmur-predicting spots. Sensitivity rule: argmax of the mean probability. Both are saved in predictions.csv.

### D8 — 2026-11-17 ~03:00 — Model selection moved into inner folds
- The paper appears to choose model and n_mfcc on the reported folds. We choose RF vs XGB and n_mfcc ∈ {2,3,4,6} by inner 4-fold CV inside each outer training set. This makes the reproduction more conservative than the paper.

### D9 — 2026-11-17 ~03:05 — Encoder: AST (BSD-3) first; M2D rejected
- M2D had the best published frozen CirCor result, but its LICENSE.pdf (text extracted locally) is an NTT "SOFTWARE LICENSE AGREEMENT FOR EVALUATION". It allows only internal non-commercial use "for testing, analyzing, and evaluating the methods or mechanisms as shown in the research paper", and it is accepted by use. The assistant will not accept a licence agreement for the student, and the terms likely do not cover a new research project.
- Chosen instead: AST `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3, via `transformers`, not gated). Published frozen CirCor presence evidence: W.acc 0.604 vs M2D 0.737 (arXiv 2504.18004), so AST is the weaker but clean option.
- Planned comparator: PANNs CNN14 at 8 kHz (CC-BY-4.0).
- The student may revisit M2D after reading its licence with their Adult Sponsor.

### D10 — 2026-11-17 03:20 — Fixes from independent review 1 (all verified in code)
See `docs/review/review_1_response.md`. Protocol-relevant changes:
- **Two baseline arms:** B0 (the paper's rule, unweighted) and B0-cw (class-weighted, the same weighting as M). The unified model is compared with both, so a gain cannot come only from class weighting.
- **Unified model refit:** inner early stopping picks the epoch count, then the model is retrained on all outer-training patients.
- **Bootstrap unit is the child** (group_id).
- **Single-task ablation** has no presence or location heads.

### D11 — 2026-11-17 03:20 — Training-label variant "heard_at_spot"
- In the four-spot cohort, 49 of 120 murmur patients have the murmur annotated at fewer than four spots. B0-heard trains each spot model with Normal targets at spots where the murmur was not heard (CirCor `Murmur locations`).
- This is a training-target change only: inputs and the evaluation labels are unchanged. It is reported as a separate, labelled variant and is not the paper reproduction.

### D12 — 2026-11-17 03:15 — AST windows: 10.24 s chunks instead of 3 s windows
- AST pads every input to 10.24 s, so a 3 s window costs a full pass. Smoke timing was 1.0–1.2 s per chunk across three smoke caches (12 threads), which projects to about 1.6 h for the full dataset with ≤2 chunks per recording. Chunks start at the first annotated S1.

### D13 — 2026-11-17 03:29 — Novelty revision: most-audible location is not new
- A verification subagent found that PAHNet (MICCAI 2026) evaluates most-audible-site prediction on CirCor from a weakly supervised site-attention branch, for murmur presence only. The coordinator confirmed this from the PDF text ("most audible auscultation site prediction" is one of four tasks in its Table 2).
- H2 is reframed: a supervised location head vs the attention readout vs baselines, inside an attribute-characterization model. PAHNet is cited as prior work. "First to predict the most-audible location" must never be claimed.

### D14 — 2026-11-17 03:28 — Annotation-free variants added
- `alignment: none` (configs `b0_audio_only`, `m_audio_only`) uses no expert S1 segmentation. It lets the student report how much the annotation-assisted setup inflates results, and whether the system could run on new recordings.
Note: entries are numbered in the order they were written; their timestamps are not strictly increasing because some were written after the event. Times marked ~ in decisions.md before D10 were estimated within a few minutes of the logged clock checks.

### D15 — 2026-11-17 03:34 — Second encoder (PANNs CNN14-8k) deferred
- `pip install panns-inference` was tried and then uninstalled. On import it tries to fetch files with `wget` into the user's home folder (`~/panns_data`), outside the project. That is not allowed here, and `wget` is missing anyway. The import created an empty `~/panns_data` folder (03:32); it was removed with `rmdir` (empty-only). Nothing else was written outside the project.
- A clean route for later: vendor the MIT-licensed `Cnn14_8k` class from the PANNs repo into `src/hm/features/`, and download the CC-BY-4.0 checkpoint from Zenodo 3987831 into `models_cache/`. This is only worth doing after H1 has been run with AST.

## Work block 2 (resumed 2026-11-17 09:36 EST after the user's instruction "skip my decisions for now and work"; the user then chose "Prep work only")

### D16 — 09:40 — Synthetic workspace for smoke tests and a positive control
- Following review 2's compliance point, future smoke tests should not touch real patients. `hm.data.synthetic` writes a CirCor-format dataset with a planted, learnable signal. `HM_WORKSPACE` + `HM_DATASET_VERSION=synthetic-v1` point every pipeline step at it, and `utils.py` refuses to mix synthetic and real paths.
- On synthetic data the runners run the complete path, metrics included (mode `synthetic`). This exercises code paths the ≤ 20-patient smoke tests never reached: metrics, bootstrap, comparison, location analysis.
- **Synthetic metrics only show that the code runs and can learn an obvious planted signal. They are never research results and never appear in REPORT tables.**

### D17 — 09:50 — Second encoder: PANNs CNN14-8k, verified bit-exact
- Re-implemented the CNN14 architecture in `src/hm/features/panns_cnn14.py`. Weights come from Zenodo 10.5281/zenodo.3987831 (CC-BY-4.0; md5 matches the Zenodo record), loaded with `strict=True` and a minimal `weights_only` allowlist (numpy array types only).
- First version had a bug: an extra 1-D pooling step that belongs to the decision-level PANNs variant. It was caught by comparing against the authors' own `models.Cnn14`, installed temporarily and imported without its package `__init__`, so nothing was written outside the project. After the fix, the difference was exactly 0.0 on three inputs. A fixture from the reference implementation now guards this (`tests/test_panns_cnn14.py`), and the reference package was uninstalled again.
- Config `m_cnn14_8k.yaml` is ablation 4 (encoder choice).

### D18 — 09:45 — Automatic S1 detector (`alignment: auto`)
- `hm.features.segmentation`: band-pass envelope, autocorrelation heart period, peak picking, and S1/S2 parity from the expected systole length, with a spectral tie-break.
- On synthetic recordings: F1 = 1.0 at 75–140 bpm with no or moderate murmur. A known failure is a loud low-pitched murmur, kept as a strict `xfail` test rather than tuned away. Tuning a detector to my own synthetic generator would be circular.
- Its agreement with the expert segmentation on real CirCor is **not measured**, since that is data analysis and needs FULL mode: `python -m hm.run_segmentation_check`.
- Configs `b0_auto_s1.yaml` and `m_auto_s1.yaml` give a fully automatic system.
