# Heart-murmur CirCor project: full chronological method and experiment history (D1 to D50)

Scope note. All sources are local project files (paths relative to the project root `D:/Connor's_Drive/heart-murmur/`). "Main score" / "primary endpoint" = macro UMS (mean per-class recall over a fixed class list) averaged over timing, shape, pitch and quality (grading excluded), on pooled out-of-fold predictions; CIs are paired child-level stratified bootstrap (2,000 resamples) unless stated, conditional on the trained models and partition (no retraining variance). Chance on the main score = 0.271. Cohort = public CirCor v1.0.3 four-spot cohort, 598 patients / 568 distinct children; 5 outer folds grouped by child, 4 inner folds per outer-training set. Partitions: primary (seed 76), rep1 (seed 6), rep2 (seed 45), rep3 (seed 16, added in D46). Other researchers cover in depth: C-simple code internals, D46 per-cell grid details, and Round 2 (D50) / literature recommendations; those are summarised here only briefly with pointers.

Scale warning for the report writer: `results/tables/diagnostics/primary/summary_mean_over_tasks.csv` reports macro recall averaged over FIVE tasks (including grading), so its numbers are higher than the four-task main score (e.g. C-simple 0.678 there vs 0.644 main score; M-CNN14 0.386 there vs 0.357 main score). D43's "macro 0.386" for M-CNN14 uses that five-task scale; REPORT §7 and D27 use 0.357 (four-task).

## Q1. What was decided or tested in each decision D1 to D50, and with what outcome?

### Takeaway
The log moves from a preparation phase (D1 to D21) through the first real-data comparison of a frozen-AST multi-spot attention network M against a re-implemented published per-spot baseline (D22 to D28; M won robustly), four pre-declared method changes against M (D29 to D32, none adopted), the switch to a course-methods model C on hand-made cardiac-cycle features (D34, adopted as non-inferior), its simplification to the 4-family C-simple (D39, presented model since 2026-11-28), post-hoc fixes and outside-data checks (D42 to D45), a 110-cell pre-registered method grid (D46, Inconclusive), and Round 2 (D50, Inconclusive). D47, D48 and D49 were declared or reserved but never run.

### Cited Findings

Preparation and protocol (2026-11-17)
- D1: run started in preparation mode (no scored real-data experiments; smoke tests on <=20 patients only) because no signed ISEF forms were documented — [docs/decisions.md D1](docs/decisions.md)
- D2: Python 3.12 venv, CPU-only PyTorch (no CUDA GPU) — [docs/decisions.md D2](docs/decisions.md)
- D3: CirCor v1.0.3 zip kept untouched, every file verified against PhysioNet SHA256SUMS — [docs/decisions.md D3](docs/decisions.md)
- D4: missing CirCor attribute labels stay missing (never converted to Normal); eligibility computed per task — [docs/decisions.md D4](docs/decisions.md)
- D5: primary cohort = 598 public four-spot patients (of 942 public); the reference paper's 735 (arXiv 2608.21499) used 1,568 patients incl. non-public ones, so it cannot be reproduced and is context only — [docs/decisions.md D5](docs/decisions.md)
- D6: folds grouped by child (`group_id` = union with `Additional ID`; 140 records name another record of the same child): 872 groups overall, 568 in the cohort — [docs/decisions.md D6](docs/decisions.md)
- D7: fusion rule for nominal tasks declared before results: Normal only if all spots predict Normal, else murmur class with highest mean probability among murmur-predicting spots; sensitivity rule argmax of mean probability — [docs/decisions.md D7](docs/decisions.md)
- D8: model selection (RF vs XGB; n_mfcc in {2,3,4,6}) moved into inner 4-fold CV (paper appears to tune on reported folds) — [docs/decisions.md D8](docs/decisions.md)
- D9: frozen encoder AST `MIT/ast-finetuned-audioset-10-10-0.4593` (BSD-3) chosen; M2D rejected on licence (evaluation-only NTT licence) although it had the best published frozen CirCor result (W.acc 0.737 vs AST 0.604, arXiv 2504.18004); PANNs CNN14-8k planned as comparator — [docs/decisions.md D9](docs/decisions.md)
- D10 (review 1 fixes): two baseline arms B0 (paper rule, unweighted) and B0-cw (class-weighted like M); M refit on all outer-training patients at inner-early-stopping epoch count; bootstrap unit = child; single-task ablation without presence/location heads — [docs/decisions.md D10](docs/decisions.md)
- D11: B0-heard variant: spot models trained with Normal targets where murmur not heard (49 of 120 murmur patients have the murmur at <4 spots); training-target change only — [docs/decisions.md D11](docs/decisions.md)
- D12: AST input = 10.24 s chunks (<=2 per recording) starting at first annotated S1, instead of 3 s windows (AST pads to 10.24 s); ~1.6 h projected extraction — [docs/decisions.md D12](docs/decisions.md)
- D13: novelty revision: most-audible-location prediction is NOT new (PAHNet, MICCAI 2026, does it on CirCor); H2 reframed as supervised location head vs attention readout vs baselines — [docs/decisions.md D13](docs/decisions.md)
- D14: annotation-free variants `alignment: none` (b0_audio_only, m_audio_only) added — [docs/decisions.md D14](docs/decisions.md)
- D15: PANNs via `panns-inference` abandoned (writes outside the project); superseded by D17 — [docs/decisions.md D15](docs/decisions.md)
- D16: synthetic CirCor-format workspace with planted signal for smoke tests / positive control; synthetic metrics never reported as results — [docs/decisions.md D16](docs/decisions.md)
- D17: CNN14-8k re-implemented and verified bit-exact (difference 0.0) against authors' reference after fixing an extra pooling bug; config `m_cnn14_8k.yaml` = ablation 4 (encoder) — [docs/decisions.md D17](docs/decisions.md)
- D18: rule-based automatic S1 detector (`alignment: auto`): band-pass envelope, autocorrelation heart period, peak picking, S1/S2 parity; synthetic F1 1.0 without murmur, >=0.95 with medium-pitch murmurs, degrades with low-pitched murmurs (moderate 0.6–0.8, loud 0.1–0.2) — [docs/decisions.md D18](docs/decisions.md)
- D19: synthetic runs had written outside the project (path bug); guards added; negative control added — [docs/decisions.md D19](docs/decisions.md)
- D20: per-feature z-scoring of encoder inputs fitted on training patients only, default for all M configs; triggered by synthetic positive control where CNN14 was near chance (synthetic: CNN14 pitch UMS 0.37 to 0.60, shape 0.29 to 0.44; AST timing 0.673 to 0.763, quality 0.860 to 0.950) — [docs/decisions.md D20](docs/decisions.md)
- D21 (protocol v2): single proposed primary endpoint = macro-UMS over timing/shape/pitch/quality, M − B0-cw, paired child bootstrap, superiority / non-inferiority δ = 3 points (provisional); Holm over five per-task tests; grade confound stated (Loud ⇒ all four spots 46/46; all four ⇒ Loud 46/71; annotation reference rule 0.886) — [docs/decisions.md D21](docs/decisions.md)

Real-data phase begins (2026-11-17 to 11-18)
- D22 (first): FULL mode authorised by the user for a class project; all 942 public patients available, primary cohort 598 — [docs/decisions.md D22](docs/decisions.md)
- D22 (second, negative control): synthetic null seed 0 flagged p = 0.003 (B0 quality), 0.005 (M timing), 0.033 (B0 timing); independent replicate seed 1: B0 quality p = 0.87, B0 timing 0.89, M timing 0.37, M shape 0.036 (1 of 7, chance-level); concluded no evidence of leakage, more seeds recommended — [docs/decisions.md D22](docs/decisions.md)
- D23: dataset registry `code/configs/datasets.yaml`; real datasets other than project root refused — [docs/decisions.md D23](docs/decisions.md)
- D24: declared before any real M result: the 20–750 Hz band-pass leaves ~70% of encoder mel bands empty (CNN14: 19 of 64 bands <=750 Hz; AST ~36 of 128); an explanatory "M-unfiltered" arm (20 Hz high-pass only) declared — never run as declared (see Q4) — [docs/decisions.md D24](docs/decisions.md)
- D25 (Amendment A, before any test-fold result): primary unchanged; if MDD > 3 points, a "not shown" verdict is "underpowered"; Holm family gated on primary; grading-as-loudness test in the all-four stratum (25 Soft vs 46 Loud; pass if lower bound of Soft/Loud macro recall > 0.5); negative-control rule replaced (Holm + replication); Wilson intervals; 3×5 repeated-partition check; calibration for presence/location; TRIPOD+AI; explanatory arms M-unfiltered and S1-aligned systole/diastole frame pooling — [docs/decisions.md D25](docs/decisions.md)
- D26: minimum detectable differences (see Q5): primary macro MDD ≈ 0.04–0.06 — [docs/decisions.md D26](docs/decisions.md)
- D27: post-hoc diagnosis of M-CNN14 (main score 0.357): 68.6% embedding zeros, 991 of 2,048 features constant, presence probe 0.61 ± 0.03 vs AST 0.81 ± 0.03, 34–37 of 64 mel bands below −80 dB vs bn0 expecting −32 to −39 dB; no code error; encoder–input mismatch — [docs/decisions.md D27](docs/decisions.md)
- D28: repeated-partition check set up (rep1 seed 6, imbalance 0.321; rep2 seed 45, 0.340; primary seed 76, 0.304; ARI vs primary 0.001); result: all three primary verdicts robust (Q2/Q5) — [docs/decisions.md D28](docs/decisions.md); [REPORT.md §3](REPORT.md)

Methodology changes against M (2026-11-18 to 11-22), all declared before results, rule "lower bound > 0 in all three partitions"
- D29 cardiac-cycle-synchronous front end: M-cycle+AST − M = +0.023 [−0.021, +0.067] / +0.047 [−0.004, +0.095] / +0.024 [−0.027, +0.070]: NOT adopted — [docs/decisions.md D29](docs/decisions.md)
- D30 per-spot audibility supervision head: M-aud − M = −0.005 [−0.029, +0.018] / +0.022 [−0.006, +0.051] / −0.007 [−0.024, +0.009]: NOT adopted, no effect — [docs/decisions.md D30](docs/decisions.md)
- D31 small 1-D CNN trained from scratch at 4 kHz: M-cnn+AST − M = −0.001 [−0.033, +0.031] / −0.008 [−0.034, +0.018] / −0.024 [−0.057, +0.007]: NOT adopted — [docs/decisions.md D31](docs/decisions.md)
- D32 clinical Outcome task: model does not beat "murmur heard ⇒ abnormal" rule (Outcome balanced accuracy ≈ 0.64) — [docs/decisions.md D32](docs/decisions.md)
- D33: project layout reorganised, no method change; checks reproduced M − B0-cw +0.134 — [docs/decisions.md D33](docs/decisions.md)

Course-methods model C and its simplification (2026-11-23 to 11-29)
- D34: model C (cycle features, 4 spots concatenated = 3,340 features, nested choice among 60 scikit-learn pipelines from 13 families) ADOPTED as main model: rules (a) C − M lower bound > −0.03, (b) C − B0-cw > 0, (c) no task upper bound < 0 in >=2 partitions, all passed — [docs/decisions.md D34](docs/decisions.md); [results/tables/course_arms/decision.json via REPORT.md §3](REPORT.md)
- D35: engineering speed-up (Woodbury shrinkage LDA ~130× faster, bootstrap lookup 8× faster; 10.4 h / 2.9 h to 49 min per partition) with byte-identical results — [docs/decisions.md D35](docs/decisions.md)
- D36: restored C-ast and C-cycle-auto, learning curve, L2 grid-edge check (explanatory): C's gain is from the cycle features, and requires expert segmentation; learning curve still rising — [docs/decisions.md D36](docs/decisions.md)
- D37: the student's own course code (hand-written ZMUV + gradient-descent logistic regression) inside C ("C-own"), plus a P3-style presence readout; WITHDRAWN 2026-11-28 after four launches all died in stage 1 with no results — [docs/decisions.md D37, "D37 withdrawn"](docs/decisions.md)
- D38: one-method C-lda (PCA → LDA) vs C: not presented as equivalent (rule (a) failed by 0.004 and 0.005) — [docs/decisions.md D38](docs/decisions.md)
- D39: C-simple (4 families, 18 pipelines) vs C: passed on all three partitions, became the presented main model — [docs/decisions.md D39](docs/decisions.md)
- D40: code folder reorganised (package `hm` renamed `heart_murmur`; D37 code archived), no result change — [docs/decisions.md D40](docs/decisions.md)
- D41: C-simple rewritten as one plain file `code/model_c_simple/model_c_simple.py`; reproduces 2,917 of 2,917 saved predictions and C-simple − C = +0.009 [−0.015, +0.034] — [docs/decisions.md D41](docs/decisions.md)

Post-hoc diagnostics, fixes, outside data (2026-12-02 to 12-03), all explanatory
- D42: diagnostics of every failed arm; Fix 1 trained heartbeat finder PASSED (main score 0.647 vs 0.536 with old finder, +0.111 [+0.067, +0.157]); Fix 2 "Normal offset" decision rule NOT adopted (−0.001 [−0.012, +0.009] on expert marks) — [docs/decisions.md D42](docs/decisions.md)
- D43: neural-network fixes: A (CNN14 + AdaBN + 20–1,950 Hz) fixed but below M; B (5-CNN ensemble) fixed, level with M; C (M-cycle + trained finder) not called fixed — [docs/decisions.md D43](docs/decisions.md)
- D44: C-simple-plus (extra partial-spot children + where-in-systole features): not an improvement (+0.004 [−0.032, +0.042] primary) — [docs/decisions.md D44](docs/decisions.md)
- D45: outside datasets: trained finder holds on PhysioNet 2016 (S1 F1 0.906); BMD-HS adults 6 of 7 textbook directions seen; HLS-CMDS manikin timing labels do not carry over — [docs/decisions.md D45](docs/decisions.md)

Pre-registered search and Round 2 (2026-12-04 to 12-06)
- D46: 139-cell (cut to 110) pre-registered method grid with nested search procedure; both confirmatory contrasts Inconclusive (deployable +0.018 / +0.048 / +0.050 / −0.013) — [docs/decisions.md D46](docs/decisions.md); [results/tables/overnight/d46_verdict.json via REPORT.md](REPORT.md)
- D47, D48: reserved for two audit-and-refine rounds of the grid (Phases 4–5); not run before the D46 result, now post hoc — [docs/decisions.md D46 result, D49](docs/decisions.md); [docs/overnight/STATE.md](docs/overnight/STATE.md)
- D49 (declared 2026-12-04, committed a82e25d): Phase 6 reruns (audibility inside C-simple; D43 fix C on rep1/rep2 plus branch-collapse check; D44 extra children for timing only with missing-spot indicators, tested on rep3; optional pretrained CNN ensemble). Not run: "Phases 4–6 (D47–D49) not run; now post hoc" — [docs/decisions.md D49](docs/decisions.md); [docs/overnight/STATE.md](docs/overnight/STATE.md)
- D50 Round 2 (murmur-only heads R1, physics descriptor block R2, TabICL R3, joint timing×shape decoding T): both confirmatory contrasts Inconclusive, named model stays C-simple — [docs/decisions.md D50](docs/decisions.md)

### Inferences
- Decision numbering is not strictly chronological: D49 (2026-12-04) appears in the file after the D46 result (2026-12-06), and two entries are labelled D22. D47/D48 have no entries at all.
- The presented model has been C-simple (expert marks) since D39; everything after D41 is explanatory/post hoc and did not change it.

### Gaps
- No decision entry records the outcome of D49 items; STATE.md says they were not run, and I found no `phase6` result tables under `results/tables/overnight/`.

## Q2. Which models were built and compared, with every main score and paired difference?

### Takeaway
On the primary partition the main score ladder is: B0-cw 0.456 < B1 0.526 < M 0.590 < C-cycle 0.635 ≈ C-simple 0.644 ≈ fully automatic C-simple 0.647 < D46 nested search 0.665 (Inconclusive vs C-simple). M beat B0-cw and B1 robustly; C and C-simple are non-inferior to M but never shown better across all partitions; C's advantage comes from the cycle features, not the classifiers.

### Cited Findings

Baselines and M (FULL run 2026-11-17/18, code_hash b75d398a94b8b265)
- Arm definitions: B0 = paper-style S1-aligned 3 s segment, MFCC, RF/XGB per spot (chosen in inner CV with n_mfcc ∈ {2,3,4,6}), max-severity late fusion, recording label = patient label; B0-cw = B0 with balanced class weights (the declared reference); B0-heard; B0-auto-S1 / B0-audio-only; B1 = AST features, per-spot logistic probes, late fusion; M = frozen AST (<=2 × 10.24 s per spot) → spot-tagged MLP → gated attention → multi-task heads (presence, 5 attributes) + location head, 3-seed ensemble — [REPORT.md §2](REPORT.md); [code/configs/baselines/b0_class_weighted.yaml](code/configs/baselines/b0_class_weighted.yaml)
- M config: formulation A, d = 64, dropout 0.3, lr 0.001, weight decay 0.01, batch 32, max 200 epochs, patience 20, seeds [0,1,2], weighted CE, location weight 0.5, attention pooling, refit on all training, z-score inputs — [code/configs/model_m/m_attention_mtl.yaml](code/configs/model_m/m_attention_mtl.yaml)
- Main scores (grading / pitch / quality / shape / timing / main): B0 0.632/0.504/0.547/0.406/0.395/0.463; B0-cw 0.635/0.478/0.515/0.445/0.387/0.456; B0-heard 0.635/0.486/0.502/0.422/0.408/0.454; B1 0.712/0.547/0.588/0.507/0.462/0.526; M 0.800/0.682/0.621/0.534/0.524/0.590; M-mean 0.730/0.664/0.645/0.555/0.519/0.596; M-no-loc-aux 0.769/0.660/0.619/0.545/0.518/0.585; M single-task grading 0.755 (grading only); M-hier-B (→A) 0.720/0.636/0.623/0.495/0.511/0.566 — [REPORT.md §3](REPORT.md)
- M − B0-cw main +0.134 [+0.092, +0.180] (verdict superior); per task grading +0.164, pitch +0.204, quality +0.107, shape +0.089 [+0.012, +0.163] (Holm p = 0.026), timing +0.137 — [REPORT.md §3; results/tables/main_comparison_prelim/endpoints.json](REPORT.md)
- M − B1 main +0.064 [+0.012, +0.114]; after Holm only pitch (+0.135) and grading (+0.087) significant; M-mean − B1 +0.069 [+0.024, +0.113] — [REPORT.md §3; results/tables/m_vs_b1_prelim/endpoints.json](REPORT.md)
- Per-class recall gains M vs B0-cw: grading Soft 0.08 → 0.55; pitch Low 0.00 → 0.42; timing Early 0.02 → 0.39, Mid 0.00 → 0.33; B0 collapses onto one sub-class per task (a weakness of copying the patient label to every spot + max-severity fusion) — [REPORT.md §3](REPORT.md)
- M seed variability: single seeds 0.569, 0.580, 0.579 vs ensemble 0.590 — [REPORT.md §3](REPORT.md)
- Ablations vs M (main score): M-auto-S1 −0.002 [−0.036, +0.031]; M-audio-only −0.015 [−0.047, +0.015] (grading −0.048 [−0.092, −0.011]); M-mean +0.005 [−0.031, +0.040] (grading −0.069 [−0.115, −0.028]); M-no-loc-aux −0.005 [−0.032, +0.022] (grading −0.031). B0 variants vs B0-cw: B0-auto-S1 −0.035 [−0.066, −0.004]; B0-audio-only −0.052 [−0.085, −0.020]; B0-heard −0.002 [−0.028, +0.023] — [REPORT.md §6; results/tables/ablations_vs_m/, b0_variants_vs_b0cw/](REPORT.md)
- Attention matters only for grading; heard-at-spot labels do not change B0 — [REPORT.md §6](REPORT.md)
- Grade-stratum test (all-four stratum, 25 Soft / 46 Loud), Soft/Loud macro recall: C-cycle 0.786 [0.680, 0.879]; M 0.767 [0.660, 0.869]; B1 0.738; M-mean 0.704; M-audio-only 0.666; B0-cw 0.538 [0.475, 0.617] (only B0-cw fails); spread-only rule 0.886 grading UMS overall — [REPORT.md §5; results/tables/grade_stratum_test.json](REPORT.md)
- Most-audible location (n = 120): M head 0.592 [0.500, 0.680] (UMS 0.544); attention argmax 0.483; RMS energy 0.383; majority 0.317; C L2-LR over spots 0.525 [0.438, 0.613] — [REPORT.md §4; results/tables/course_arms/location.json](REPORT.md)
- Diagnostics (primary, ROC where probabilities saved): B0 ROC AUC 0.805, B0-cw 0.797, B1 0.848 — B0 "ranks children well but calls most murmurs Normal (63–74% of its murmur errors)", a decision-rule failure — [results/tables/diagnostics/primary/summary_mean_over_tasks.csv](results/tables/diagnostics/primary/summary_mean_over_tasks.csv); [docs/decisions.md D42](docs/decisions.md)

Encoder and representation arms on M's back end
- M-CNN14 (PANNs CNN14-8k): main 0.357; per task grading 0.501, pitch 0.366, quality 0.423, shape 0.350, timing 0.289; Normal recall 0.57–0.71 — [REPORT.md §7](REPORT.md); [docs/decisions.md D27](docs/decisions.md)
- D29 cycle arms (primary): M-cycle (cycle features only, 835-d) − M = +0.036 [−0.014, +0.081] (quality +0.062 [+0.016, +0.109], shape +0.074, pitch −0.049); M-cycle+AST per-task: shape +0.053/+0.012/+0.074 (rep2 CI +0.001 to +0.149), quality +0.031/+0.026/+0.011, timing +0.011/+0.079/+0.038, pitch −0.003/+0.071/−0.028; auto-segmentation arms ≈ M (+0.005) — [docs/decisions.md D29](docs/decisions.md); [REPORT.md §3](REPORT.md)
- D30 M-aud readouts (primary): CirCor-rule grade decoding worse than grading head −0.042 [−0.086, −0.004] (UMS 0.742 vs 0.784); per-spot audibility AUROC 0.80, balanced accuracy 0.74 (480 spot entries); audibility-argmax location 0.567 [0.479, 0.653] vs location head 0.600; M-cycle-aud − M +0.021 [−0.025, +0.067] — [docs/decisions.md D30](docs/decisions.md)
- D31 CNN design: log-mel 64 bands 25–2,000 Hz, 64 ms window, 16 ms hop, random 4 s crops, light SpecAugment; recording-level targets (audibility + attributes only where heard); amended before results from 2-D to 1-D CNN (channels 64/64/96/128, kernels 5/5/5/3, 0.13 M params) for CPU budget; M-cnn alone 0.564, − M = −0.026 [−0.080, +0.021], grading −0.077 [−0.129, −0.026]; best epoch 3–19 — [docs/decisions.md D31](docs/decisions.md)
- D32 Outcome arms (Outcome UMS primary/rep1/rep2): murmur rule 0.641/0.642/0.642; M-out 0.613/0.623/0.628; Out-only 0.622/0.591/0.598. M-out − Out-only −0.009 [−0.041, +0.021], +0.031 [+0.000, +0.064], +0.030 [−0.003, +0.064]; M-out − rule −0.028 [−0.057, +0.001], −0.020 [−0.050, +0.009], −0.014 [−0.046, +0.017]; Out-only − rule −0.019, −0.051, −0.044 (last two exclude 0); M-out − M murmur main −0.004, +0.006, +0.005; abnormal-outcome children without murmur flagged 13.5–21.1% (M-out), 19.5–24.9% (Out-only). Cohort: 295 Abnormal / 303 Normal; 185 of 465 no-murmur patients Abnormal — [docs/decisions.md D32](docs/decisions.md). Note: REPORT.md says Out-only 0.622/0.591/0.598 while D32 gives the Out-only range 0.591–0.622; consistent.

Model C (13 families, 60 pipelines) and arms
- Configuration: cycle features (per beat, 8 bands 25–2,000 Hz binned over S1 3 / systole 12 / S2 3 / diastole 8 time-normalised bins, absolute dB and relative-to-S1/S2; median, IQR and 3 scalars = 835 per recording; 4 spots concatenated = 3,340); StandardScaler; families L2-LR, L1-LR, PCA→LR, PLS-DA→LR, LDA (shrinkage or PCA→LDA), linear SVM, RBF SVM, PCA→KNN, PCA→GaussianNB, decision tree, random forest, histogram gradient boosting, 1-hidden-layer MLP; inverse-frequency weights or equal priors; per task × outer fold nested 4-fold inner selection by pooled inner macro recall; location by L2-LR over spots; amendment before results: GB on PCA-64, L1 saga tol 1e-2, RF 300 trees — [docs/decisions.md D29, D34](docs/decisions.md); C-simple internals covered by another researcher
- C-cycle main 0.635 / 0.631 / 0.638 (M 0.590 / 0.589 / –); C − M +0.045 [−0.003, +0.090], +0.042 [−0.012, +0.092], +0.040 [−0.011, +0.091]; C − B0-cw +0.179 [+0.144, +0.213], +0.167 [+0.126, +0.208], +0.167 [+0.119, +0.214]; per task C − M: grading +0.006/+0.015/−0.004, timing +0.061/+0.106/+0.050, shape +0.062/−0.000/+0.098 [+0.004, +0.196], pitch +0.057/+0.117 [+0.041, +0.194]/+0.059, quality −0.000/−0.056/−0.045 (upper bounds +0.059, +0.006, +0.009) — [REPORT.md §3; results/tables/course_arms/decision.json](REPORT.md)
- C family point estimates (primary main score): LDA 0.635, L1-LR 0.614, PCA→LR 0.610, PLS-DA→LR 0.601, linear SVM 0.599, L2-LR 0.597, MLP 0.568, RBF SVM 0.561, random forest 0.548, naive Bayes 0.545, gradient boosting 0.497, decision tree 0.486, KNN 0.470 — [REPORT.md §3; results/tables/course_arms/families.csv](REPORT.md)
- Selection counts over 15 outer folds: pitch PLS-DA 12; grading PCA→LR 7; quality LDA 7; timing and shape L1-LR 5–6; trees, forests, boosting, NB, KNN, RBF SVM never selected; MLP selected 2 of 90 task×fold choices (correction in D38 to D37's "never selected") — [REPORT.md §3](REPORT.md); [docs/decisions.md D38](docs/decisions.md)
- Training vs validation: most families reach training macro recall ~1.0 vs inner validation 0.5–0.6 (overfitting 3,340 features from ~350 children) — [REPORT.md §3](REPORT.md)
- D36 (primary): C-ast 0.555, − C-cycle −0.080 [−0.126, −0.035], − M −0.035 [−0.086, +0.014] (grading −0.086 [−0.143, −0.029]); C-cycle-auto 0.533, − C-cycle −0.102 [−0.145, −0.059] (shape −0.154, pitch −0.140), − M −0.057 [−0.103, −0.011] — [REPORT.md §3; results/tables/course_arms/primary/explanatory_vs_c/, explanatory_vs_m/](REPORT.md); [docs/decisions.md D36](docs/decisions.md)
- C-own (D37): no result exists (withdrawn) — [docs/decisions.md D37 withdrawn](docs/decisions.md)

Simplifications
- C-lda / "LDA-only" (D38; script `code/analysis/model_c_lda_only.py`, formerly `simplified_lda.py`): − C-cycle −0.000 [−0.034, +0.034], −0.000 [−0.035, +0.036], +0.009 [−0.029, +0.045]; fails rule (a) on primary and rep1 by 0.004/0.005; ~90% prediction agreement; best accuracy/MCC/kappa of all arms (primary five-task: accuracy 0.869, MCC 0.608) but misses more murmurs — [docs/decisions.md D38, D42](docs/decisions.md); [results/tables/simplified_lda/rule.json via decisions.md](docs/decisions.md); [code/README.md](code/README.md); [results/tables/diagnostics/primary/summary_mean_over_tasks.csv](results/tables/diagnostics/primary/summary_mean_over_tasks.csv)
- C-simple / "4-method version" (D39; `code/analysis/model_c_simple_4_methods.py`, formerly `simple_c.py`): families L2-LR, L1-LR, PLS-DA→LR, PCA→LDA (18 pipelines; later 17 setups after dropping shrinkage LDA, never chosen, D41); built from saved family predictions, rebuild check reproduced C exactly. C-simple − C +0.009 [−0.015, +0.034], +0.003 [−0.012, +0.018], −0.002 [−0.027, +0.027]; main 0.644 / 0.633 / 0.637 vs C 0.635 / 0.631 / 0.638; agreement 94.6% / 98.0% / 95.1%; C-simple − M +0.054 [+0.004, +0.103], +0.044 [−0.011, +0.096], +0.039 [−0.016, +0.090] (reported non-inferior, not better; family choice not blind). Families chosen (primary): grading PLS-DA 3, L1 1, L2 1; timing L1 3, LDA 2; shape L1 4, LDA 1; pitch PLS-DA 5; quality LDA 3, L1 2; L2-LR picked 3 of 75 choices over three partitions — [docs/decisions.md D39, D41](docs/decisions.md); [REPORT.md Outcome first](REPORT.md)
- C-simple per task, primary (expert marks): timing 0.588, shape 0.630, pitch 0.739, quality 0.621, grading 0.812, main 0.644; with D42 finder: timing 0.625, shape 0.578, pitch 0.712, quality 0.676, grading 0.782, main 0.647 — [results/tables/overnight/primary_real/summary.json](results/tables/overnight/primary_real/summary.json)
- C-simple five-task diagnostics (primary): macro recall 0.678, accuracy 0.832, MCC 0.568, kappa 0.56, mean ROC AUC 0.873 (expert), 0.776 (old finder), 0.890 (trained finder); class-weighted probabilities miscalibrated (mean P(Normal) 0.57–0.70 vs true 0.80) — [results/tables/diagnostics/primary/summary_mean_over_tasks.csv](results/tables/diagnostics/primary/summary_mean_over_tasks.csv); [docs/decisions.md D42](docs/decisions.md)
- C-simple soft-murmur detection 73%, loud 100%; C-auto false-alarm rate 0.25 vs 0.10 for C-simple — [docs/decisions.md D42](docs/decisions.md)

Post-hoc fixes and extensions
- D42 Fix 2 Normal offset b ∈ [−3, +3] step 0.25 picked in inner CV: −0.001 [−0.012, +0.009] (expert), −0.006 [−0.017, +0.005] (old finder), +0.003 [−0.004, +0.012] (trained finder); not adopted — [docs/decisions.md D42](docs/decisions.md)
- D43 Fix A M-CNN14 + AdaBN (BatchNorm stats re-measured on 344 non-cohort children, bn0 variance floor 1 dB², input 20–1,950 Hz): 0.500 vs 0.357, +0.143 [+0.096, +0.188]; − M −0.090 [−0.133, −0.045]; MCC 0.382 (broken 0.117, M 0.542), false alarms 13.4% (36.3%, M 7.4%), soft murmurs 41% (43%, M 60%) — [docs/decisions.md D43](docs/decisions.md); [REPORT.md §3 D43; results/tables/diagnostics/primary/d43_fixes.json](REPORT.md)
- D43 Fix B 5-CNN ensemble (5 seeds, 320-d, patience 10, max 60 epochs): 0.617 vs 0.564, +0.052 [+0.019, +0.088]; − M +0.026 [−0.024, +0.077]; MCC 0.544, false alarms 8.2%, soft murmurs 69% (single 47%) — [docs/decisions.md D43](docs/decisions.md)
- D43 Fix C M-cycle + trained finder: 0.630 vs 0.595 (old finder) and 0.626 (expert); trained − old +0.035 [−0.006, +0.076] (not fixed); − expert +0.004 [−0.029, +0.036]; − M +0.040 [−0.004, +0.083]; MCC 0.621, false alarms 4.2%, soft 69% — [docs/decisions.md D43](docs/decisions.md)
- D44 C-simple-plus (344 partial-spot children in training only; 40 where-in-systole features per spot): 0.649 vs 0.644, +0.004 [−0.032, +0.042]; rep1 +0.019 [−0.015, +0.053]; rep2 +0.006 [−0.029, +0.043]; extra children alone −0.014 [−0.049, +0.023]; systole features alone +0.007 [−0.021, +0.036]; timing up on all three (0.674 vs 0.588 primary), pitch down on all three (0.704 vs 0.739 primary), grading not pulled down — [docs/decisions.md D44](docs/decisions.md); [results/tables/diagnostics/d44_c_simple_plus.json via decisions.md](docs/decisions.md)
- D45 recording-level model (standardise + LR, balanced, C = 0.1 fixed) on CirCor 5-fold grouped CV: timing 0.581, shape 0.540, pitch 0.621, quality 0.624; BMD-HS (109 adults): P(murmur) AS 0.939, MR 0.729, AR 0.396, MS 0.088, Normal 0.033; AS>Normal and MR>Normal AUC 1.00; Diamond AS>MR 0.920 [0.773, 1.0]; Harsh 0.841; Plateau MR>AS 0.784 [0.545, 0.955]; Blowing 0.841; Holo MR>AS 0.659 [0.386, 0.909] not seen; almost all patients called Harsh (0.97–1.00). HLS-CMDS manikin: murmur called in early systolic 6/6, late systolic 4/5, mid systolic 1/7, normal 2/9; all early murmurs given timing Holo — [docs/decisions.md D45](docs/decisions.md)

Grid and Round 2 (brief; covered in depth elsewhere)
- D46 nested deployable search 0.665 / 0.691 / 0.686 / 0.660 vs C-simple with D42 finder 0.647 / 0.643 / 0.636 / 0.673; deployable diff +0.018 [−0.013, +0.050], +0.048 [+0.019, +0.079], +0.050 [+0.022, +0.080], −0.013 [−0.046, +0.020]; oracle diff +0.024 [−0.013, +0.064], +0.062 [+0.026, +0.097], +0.055 [+0.018, +0.092], +0.015 [−0.029, +0.056]; Inconclusive. Shape improved on all four (+0.016, +0.105, +0.084, +0.062); winners usually added MFCC-per-state or statistics features with ANOVA filter and often a hard presence gate — [docs/decisions.md D46](docs/decisions.md); [REPORT.md D46 section](REPORT.md)
- D50: C1 = R1 − R0 murmur-only −0.038/−0.021/−0.033/−0.016; C2 = R2 − R1 +0.037 [+0.008, +0.069]/+0.024/+0.009/+0.005; R0 − C-simple main score +0.035/+0.036/+0.044/+0.000; joint decoding on R0 +0.027/+0.029/+0.044/+0.049 murmur-only; R3 TabICL − R1 +0.034/+0.047/+0.048/+0.088, R3 main 0.680/0.698/0.691/0.728 (exploratory) — [docs/decisions.md D50](docs/decisions.md)

### Inferences
- The two big jumps in the history are representation changes: AST over MFCC (B1 − B0-cw +0.070) and hand-made cycle features over AST (C-ast − C-cycle −0.080, i.e. features worth ~0.08 with classifiers fixed). Classifier/fusion/menu changes (attention vs mean, 60 vs 4 vs 1 family, Normal offset, murmur-only heads) are all within about ±0.01–0.04 and inside CIs.
- Grading is the one task where attention / multi-task structure clearly mattered (M-mean −0.069, C-ast grading −0.086).

### Gaps
- No per-task C-cycle absolute UMS table was found in REPORT.md (only C − M differences and main score); per-task absolutes would be in `results/tables/course_arms/` (not read).
- M's main score on rep2 is not given in REPORT.md's C table (blank cell).

## Q3. Which segmentation front ends were tried and what was their effect?

### Takeaway
Expert CirCor S1/S2 marks were the default for B0 alignment, M chunk start and the cycle features. The rule-based detector (S1 F1 ~0.59–0.60 vs experts) badly hurt anything using cycle features (C −0.102) but barely affected AST-based M. A trained (logistic regression + Viterbi, Springer-style) finder with S1 F1 0.894 removed the loss entirely (fully automatic C-simple level with expert marks on all three partitions) and generalised to PhysioNet 2016 (S1 F1 0.906). Wiener denoising and fixed 0.8 s windows were included only as D46 grid levels.

### Cited Findings
- Expert marks: B0 uses S1-aligned 3 s segments from expert .tsv segmentation; M's AST chunks start at first annotated S1; cycle features (D29/D34) cut beats at expert S1/S2 — [code/configs/baselines/b0_class_weighted.yaml](code/configs/baselines/b0_class_weighted.yaml); [docs/decisions.md D12, D29](docs/decisions.md)
- No alignment (`alignment: none`, D14): M-audio-only 0.576 (−0.015 [−0.047, +0.015]); B0-audio-only 0.404 (−0.052 [−0.085, −0.020] vs B0-cw) — [REPORT.md Outcome first, §6](REPORT.md)
- Rule-based automatic S1 detector (D18): agreement with experts F1 0.592 pooled, median 0.699 per recording over 3,159 recordings — [REPORT.md §6; results/run_logs/full_run/segcheck.log](REPORT.md); D42 states "the old rule-based finder matches the experts' S1 only 60% of the time" (`results/tables/segmentation_agreement.json`), and the cross-fitted value 0.597 — [docs/decisions.md D42](docs/decisions.md); on PhysioNet 2016 the old finder scored S1 F1 0.683 — [docs/decisions.md D45](docs/decisions.md)
- Effects of rule-based detector: M-auto-S1 0.589 (−0.002); B0-auto-S1 0.421 (−0.035 [−0.066, −0.004]); M-cycle-auto and M-cycle+AST-auto ≈ M (+0.005), lose pitch; C-cycle-auto 0.533 (−0.102 vs C-cycle; −0.057 vs M); C-simple old finder 0.536 — [REPORT.md §3, §6](REPORT.md); [docs/decisions.md D29, D36, D42](docs/decisions.md)
- D29 auto arms used S1 = 100 ms and S2 = 80 ms from detected onsets — [docs/decisions.md D29](docs/decisions.md)
- Trained heartbeat finder (D42): logistic regression on 20 ms loudness steps in 5 bands learned from expert marks + Viterbi decoder forcing S1 → systole → S2 → diastole with realistic durations (Springer-style); cross-fitted so a child is segmented by a finder trained without that child (other 4 folds + non-cohort CirCor children); no murmur labels used. S1 F1 0.87 prototype, 0.894 cross-fitted (primary, rep1, rep2) — [docs/decisions.md D42](docs/decisions.md)
- Fully automatic C-simple with trained finder: 0.647 / 0.643 / 0.636 vs expert 0.644 / 0.633 / 0.637; vs expert +0.003 [−0.029, +0.038], +0.010 [−0.024, +0.044], −0.001 [−0.042, +0.043]; vs old finder +0.111 [+0.067, +0.157]; vs M +0.057 [+0.008, +0.106], +0.054 [+0.011, +0.097], +0.038 [−0.022, +0.098] — [docs/decisions.md D42](docs/decisions.md); [REPORT.md Outcome first](REPORT.md)
- Known limitation: the finder for fold k is trained partly on the non-cohort visits of 28 fold-k children (beat marks only) — [docs/decisions.md D46 amendment 1](docs/decisions.md)
- Trained finder on PhysioNet 2016 (3,153 recordings, trained only on CirCor resampled to 2 kHz): pooled S1 F1 0.906 (S2 0.832) vs old 0.683 (S2 0.637); by source a 0.865, b 0.817, c 0.913, d 0.869, e 0.940, f 0.682; normal 0.927, abnormal 0.829 — [docs/decisions.md D45](docs/decisions.md)
- D46 front ends: expert marks (oracle), D42 finder ("plain"), D42 finder on Wiener-denoised sound, fixed 0.8 s windows (control), feature-input denoising (control); 1 s trim with spike removal cut by amendment 4 — [docs/decisions.md D46](docs/decisions.md)
- Finder S1 agreement in the D46 caches (2,406 recordings each; pooled F1 I computed from tp / n_pred / n_ref): plain 0.894 on primary, rep1, rep2, rep3; Wiener 0.893 / 0.894 / 0.893 / 0.893 — [results/tables/diagnostics/overnight/finder/*_agreement.csv](results/tables/diagnostics/overnight/finder/)
- Phase 1: "Segmentation is no longer a leading cause with expert marks or with the D42 finder" — [docs/diagnostics_overnight.md](docs/diagnostics_overnight.md)

### Inferences
- Wiener denoising leaves finder agreement unchanged (0.893 vs 0.894), so it is unlikely to matter as a front end on its own.
- Pretrained-AST features are nearly insensitive to segmentation; hand-made cycle features are highly sensitive to it, until a trained segmenter is used.

### Gaps
- Per-segmenter grid outcomes (e.g. fixed windows vs finder vs Wiener scores in D46) are in the D46 per-cell tables, covered by another researcher.
- A true Springer HSMM (pyPCG) and CUED's segmenter were never run (build-tools and licence reasons; see Q4).

## Q4. Which runs failed, were abandoned, killed or cut, and why?

### Takeaway
Many declared items were never run: M-unfiltered (D24), S1-phase frame pooling (D25), C-own (D37, four dead launches), D47–D49, the 750 Hz AdaBN split (D43, killed/paused repeatedly), C-simple permutation nulls 3–5, 29 D46 grid cells (MIL + 26 L/M), and several literature ideas excluded for licence, install or GPU reasons. Several runs failed on out-of-memory on a 5.8 GB laptop and were rerun unchanged.

### Cited Findings
Declared but never run / abandoned
- D24/D25 M-unfiltered (20 Hz high-pass for AST and CNN14) — "has not been run" (REPORT §7); needs a ~5 h AST re-extraction; the D43 AdaBN fix later used a 20–1,950 Hz input for CNN14 only — [REPORT.md §7, §9](REPORT.md); [docs/gaps_and_next_steps.md](docs/gaps_and_next_steps.md)
- D25 S1-aligned systole/diastole frame pooling for AST and CNN14, calibration for presence/location (until D50 descriptive), Wilson intervals (until D50 descriptive), TRIPOD+AI, more negative-control seeds: listed as "Not yet done, although declared" — [REPORT.md §9](REPORT.md)
- D34 scope note: C-ast and C-cycle-auto dropped on 2026-11-23 (each ~10 h) along with per-family paired CIs; later restored and run in D36 after the D35 speed-up — [docs/decisions.md D34, D36](docs/decisions.md)
- D37 C-own: four launches 2026-11-25 to 11-27 all stopped in stage 1 with no results (machine sleep/hibernation, then twice the process tree stopped with no error); withdrawn 2026-11-28; folders `results/experiments/*_c_own_full_failed_*`; code archived (D40). Later attributed to a Windows process memory quota that silently killed jobs (D46 infrastructure note). D37 pre-result checks found scikit-learn's saga L1 not converged (objective 36.0 after 300,000 iterations vs 31.92 for the hand-written proximal method at C = 0.3) — [docs/decisions.md D37, D37 withdrawn, D46](docs/decisions.md); [results/experiments/ listing](results/experiments/)
- D37 P3-style presence readout (ROC/AUC, false-negatives-first threshold, weight map): never produced (withdrawn with D37) — [docs/decisions.md D37 withdrawn](docs/decisions.md)
- D43 fix A 750 Hz split (`m_cnn14_8k_adabn_750`, AdaBN with original 20–750 Hz input): attempts killed (`20261203-113753_..._failed_killed`, `20261204-025752_..._failed_killed_wmi_quota`), then paused to free memory (`20261204-124007_..._failed_paused_memory`, exit 127 on 2026-12-04 14:50); still open, so the AdaBN vs wider-band split of the +0.143 is unknown — [docs/decisions.md D43, D46 amendment 4](docs/decisions.md); [results/run_logs/overnight/run_750.out](results/run_logs/overnight/run_750.out); [docs/overnight/STATE.md](docs/overnight/STATE.md)
- D43 fix A scored run had two earlier killed launches (`20261202-220919_..._failed_killed`, `20261203-024111_..._failed_killed`), no error; relaunched unchanged — [docs/decisions.md D43](docs/decisions.md)
- D47/D48 (audit-and-refine rounds) and D49 (Phase 6 reruns: audibility in C-simple, fix C on rep1/rep2 + branch-collapse check, D44 timing-only extra children on rep3, pretrained CNN ensemble) not run — [docs/decisions.md D46 result](docs/decisions.md); [docs/overnight/STATE.md](docs/overnight/STATE.md)
- D44 "not done": quality-weighted beats; C + M probability ensemble (M probabilities exist on primary only); CUED segmenter (academic-only licence, old torch); M2D (licence); fine-tuning and self-supervised pretraining (need GPU); Nogueira re-implementation already done as B0 (0.497 five-task vs their reported 85.6–93.8% on 735 partly non-public patients) — [docs/decisions.md D44](docs/decisions.md)
- D42 "not attempted": D30/D32 arms (no failure pattern), M-CNN14 deferred to D43 — [docs/decisions.md D42](docs/decisions.md)
- D43 left alone: B0 decision rule (would no longer be the paper's method), M-aud, M-out, M-auto-S1 — [docs/decisions.md D43](docs/decisions.md)
- D49 "not rerun": D32 (outcome at a published ceiling), D36 (fixed by D42), D37 (infrastructure failure), D38 (sample-size limit), frozen encoders — [docs/decisions.md D49](docs/decisions.md)

D46 grid exclusions and cuts (brief; per-cell detail elsewhere)
- Excluded by design (X levels): SMOTE with LDA/shrinkage LDA/NSC/QDA; label-corrupting augmentation; frozen AST, CNN14 and BEATs encoders. Practical exclusions: MiniRocket (aeon would downgrade numpy/pandas/scipy), pyPCG Springer (needs C++ build tools), TabPFN (no token), CardioPHON (not budgeted). Budget cuts: stability selection, elastic net without reduction, joint stacking, ordinal grading, beat bootstrap and bagged winner, L1-LR in B2/B3, PLS k = 16 — [docs/decisions.md D46](docs/decisions.md)
- Amendment 3: three MIL beat-pooling cells cut (>35 CPU-min each unfinished vs 13 min estimate) — [docs/decisions.md D46 amendment 3](docs/decisions.md)
- Amendment 4: 26 unstarted L/M cells cut (phase bins 12 and 4, trim/spike clean-up, catch22, trimmed-mean pooling, audibility and concat+mean spots, ridge, LightGBM, scattering, envelope PCA, SMOTE); grid 139 → 110 cells (2 reference, 100 H, 2 M bagging, 6 controls) — [docs/decisions.md D46 amendment 4](docs/decisions.md)
- D50 "not done": location-masked per-spot targets, bilinear models, QUANT, stacking, the cut D46 cells, frozen audio encoders — [docs/decisions.md D50](docs/decisions.md)

Failures rerun unchanged (out of memory, interruptions)
- B1 out of memory in the FULL run (`_failed_20261117-225557_b1_ast_probe_oom`), rerun alone; B0-auto-S1 stopped (`_failed_20261117-225553_b0_auto_s1_stopped`); first comparison stopped by a time limit — [REPORT.md §10](REPORT.md); [results/experiments/ listing](results/experiments/)
- rep2 B0-cw OOM and killed (`_failed_20261118-121825_..._oom`, `_failed_20261118-131159_..._killed`), rerun with joblib capped at 2 workers — [REPORT.md §3](REPORT.md); [results/experiments/ listing](results/experiments/)
- C-cycle rep1 and rep2 OOM (`20261123-114031_..._split-rep1_failed_oom`, `20261123-121336_..._split-rep2_failed_oom`), restarted with 1 worker (shrinkage LDA 3,340×3,340 covariance) — [results/experiments/ listing](results/experiments/); [git log a415c8b](.git); [REPORT.md §3](REPORT.md)
- D32 m_out primary attempt 1 failed on a transient DLL lock, rerun unchanged — [docs/decisions.md D32](docs/decisions.md)
- D46 plain rep2 front end ran out of memory after 6 h and was redone — [docs/decisions.md D46 amendment 4](docs/decisions.md)
- First MDD script was wrong (correlated-model construction diluted effect to 0.4·δ), fixed — [docs/decisions.md D26](docs/decisions.md)
- First CNN14 implementation had an extra pooling bug (decision-level variant), fixed to bit-exact — [docs/decisions.md D17](docs/decisions.md)
- D31 2-D CNN replaced by 1-D CNN before results for CPU budget (1.3 s/batch, >45 min/fold) — [docs/decisions.md D31](docs/decisions.md)
- D46 amendment 1 audit fixes before real-label results: L1-LR intercept unpenalised, grouped audibility cross-fit, failure-row exclusion, cross-fitted inner temperatures, BLAS threads, Li & Ji rounding — [docs/decisions.md D46 amendment 1](docs/decisions.md)

### Inferences
- Every "not adopted" verdict from D29 to D50 had positive or near-zero point estimates with CIs spanning 0; none was a clear negative except C1 (murmur-only heads, negative on 4/4) and the rule-based segmenter.

### Gaps
- No result for the student's planned data augmentation (noise, time shift) appears anywhere in decisions.md; it is only in the original timeline plan — [docs/course_timeline.md](docs/course_timeline.md). D46 explicitly excluded label-corrupting augmentation.

## Q5. Which repeated partitions, learning curves, MDD and permutation / negative-control results exist?

### Takeaway
Partitions primary/rep1/rep2 (seeds 76/6/45) from D28 onward, rep3 (seed 16) added for D46/D50. Paired MDD on the main score ≈ 0.04–0.06, so most method differences in the project are below detectability. C's learning curve was still rising at 100% (variance-limited). Null controls: synthetic nulls (seed 0 flagged, seed 1 clean), D46 grouped-permutation grid null at chance (0.266–0.275 vs 0.271) with +0.044 winner's curse, and a C-simple permutation null at chance (2 permutations summarised; 3–5 open).

### Cited Findings
Repeated partitions
- D28: rep1 seed 6, rep2 seed 45, label-count rule, ARI vs primary 0.001; M − B0-cw +0.134 / +0.126 [+0.086, +0.167] / +0.126 [+0.079, +0.177]; B1 − B0-cw +0.070 [+0.029, +0.116] / +0.061 [+0.016, +0.106] / +0.072 [+0.023, +0.119]; M − B1 +0.064 / +0.065 [+0.021, +0.106] / +0.055 [+0.015, +0.097]; all "robust" — [REPORT.md §3; results/tables/repeated_partitions/summary.json](REPORT.md)
- rep3: seed 16, rank 3, label counts only, in `data/splits_rep3/`, unscored until Phase 7 — [docs/decisions.md D46](docs/decisions.md)
- D46 note: the four partitions reuse the same 568 children, so the spread between them (contrast range −0.013 to +0.050) is refitting and fold-assignment variance that the per-partition bootstrap leaves out — [docs/decisions.md D46 result](docs/decisions.md)
- D38 reading: with ~570 children the 95% CI of a paired difference is ~±0.035, wider than δ = 0.03, so equivalence cannot be shown — [docs/decisions.md D38](docs/decisions.md)

Minimum detectable difference (D26; `code/analysis/precision_mdd.py`, renamed `minimum_detectable_difference.py`; output `results/tables/precision_mdd_label_counts_only.json`)
- Assumptions: base recall 0.6, 60% shared correct/incorrect outcomes, power 0.8, paired child bootstrap. Primary macro MDD ≈ 0.04–0.06 (power 0.37 at 0.03, 0.70 at 0.04, 0.97 at 0.06); single tasks: grading and quality 0.08, timing/shape/pitch 0.10; location (n = 120) CI half-width ≈ ±0.088; δ = 3 points is below the detectable range — [docs/decisions.md D26](docs/decisions.md)
- D50 stated prior: murmur-only MDD roughly 0.055–0.08 — [docs/decisions.md D50](docs/decisions.md)

Learning curve and grid edge (D36; `code/analysis/course_learning_curve.py`, now `model_c_learning_curve.py`)
- Selected C pipeline per fold refitted on 25/50/75/100% (3 draws, mean training records 116/233/350/467): main score outer test 0.545 / 0.589 / 0.613 / 0.635; training 0.912 / 0.881 / 0.868 / 0.855; grading 0.734 / 0.787 / 0.809 / 0.807; rise 75→100% +0.022 vs draw spread 0.010 ⇒ still rising (variance-limited); train–test gap 0.22 — [REPORT.md §3 D36; learning_curve_summary.json](REPORT.md); [docs/decisions.md D36](docs/decisions.md)
- Grid edge: L2-LR at C = 0.00001–0.0001 beat 0.0003 by >0.01 on 1 of 5 tasks (timing 0.576 at 0.00003 vs 0.558); grid adequate — [REPORT.md §3; grid_edge_summary.json](REPORT.md)
- Contrast: D44's extra 344 partial-spot children did not raise the main score (+0.004), though they helped timing — [docs/decisions.md D44](docs/decisions.md)

Negative controls / permutation nulls
- Synthetic null seed 0: three p-values < 0.05 (0.003, 0.005, 0.033); replicate seed 1: 1 of 7 marginal (M shape p = 0.036) — [docs/decisions.md D22](docs/decisions.md). Phase 1 re-check: `synthetic_null_s1` all 7 intervals include chance; `data/interim/synthetic_null` is not a valid null (`null_signal=False`) — [docs/diagnostics_overnight.md](docs/diagnostics_overnight.md)
- D34 leakage test: scrambling outer-test labels leaves outer-test predictions unchanged (unit test) — [docs/decisions.md D34](docs/decisions.md)
- D46 quick null gate: 113 of 139 null1 cells, nested single-inner-run estimate 0.268 [0.240, 0.296] vs chance 0.271 — [docs/decisions.md D46 note 2; results/tables/overnight/primary_null1/quick_null_check.json](docs/decisions.md)
- D46 full null: nested null 0.266 (deployable), 0.275 (oracle); best fixed configuration on null 0.319 ⇒ +0.044 winner's curse over 1,452 candidates; real-label winner's curse +0.025 / −0.002 / +0.004 / +0.034; effective number of independent configurations ~254 (Li & Ji) and ~898 (Nyholt) on primary — [REPORT.md D46 section](REPORT.md); [docs/decisions.md D46 result](docs/decisions.md)
- C-simple grouped label-permutation null on real features: `n_permutations` 2, main scores 0.2677 and 0.2813 (mean 0.274 vs chance 0.2708); 10 of 10 task rows have CIs including chance — [results/tables/overnight/perm_null_csimple.json](results/tables/overnight/perm_null_csimple.json). The log shows null3 and null4 finished (exit 0, 2026-12-05) and null5 started without an exit line — [results/run_logs/overnight/perm_null.log](results/run_logs/overnight/perm_null.log); STATE.md lists "C-simple permutation nulls 3–5" as still open — [docs/overnight/STATE.md](docs/overnight/STATE.md)

Other ceilings and stability (descriptive)
- Oracle best-of (C-simple, C, M, B0-cw) per child reaches 0.797 on the main score; label stability between visits κ 0.55–0.64 (presence 0.61, grading 0.59, timing 0.64, shape 0.61, pitch 0.55, quality 0.60; pitch 0.46 for four-spot children); C-simple inner − outer gap quality +0.052, timing +0.029; outer-fold SD 0.06–0.09; 14 of 25 task×fold choices at a grid edge; pitch PLS-DA k = 2 in 4 of 5 folds — [docs/diagnostics_overnight.md](docs/diagnostics_overnight.md)
- C-simple errors on murmur children: 0.176 called Normal, 0.285 wrong type (averaged over tasks and partitions); label-ceiling kappa on 30 twice-recorded children timing 0.66, shape 0.56, pitch 0.46, quality 0.57, grading 0.71 — [REPORT.md D50 descriptive](REPORT.md). Note these kappas differ from Phase 1's (different child sets: 58 vs 30 children) — [docs/diagnostics_overnight.md](docs/diagnostics_overnight.md)

### Inferences
- Since most tested deltas (0.00–0.05) sit at or below the 0.04–0.06 MDD and partition-to-partition swings are ~0.06, further single-method changes on this cohort are unlikely to produce a confirmable verdict without more data, a different design (e.g. more partitions with a variance-aware test), or a larger effect.

### Gaps
- The C-simple permutation null summary covers only 2 permutations although logs show at least 4 completed; the summary file was not refreshed.
- The D28 repeated-partition check was not extended to rep3 for M/B0/B1.
