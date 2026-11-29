It's 2026-11-17. You're working in D:\Connor's_Drive\heart-murmur, a high-school student's research project aimed at ISEF 2027 and a Computing in Cardiology 2027 abstract. You have about six hours of unattended time. Take the project as far through the stages below as you can. Work rigorously, and leave everything in files the student can read, rerun, and defend in a judge interview.

<run_settings>
MODE = full
# full: run every stage.
# prep-only: run Stages 0–3 in full. For Stages 4–6, write the code and smoke-test it on at most 20 patients. Report no metrics and skip the ablations.
#   Use prep-only if ISEF Forms 1, 1A and 1B are not yet signed, because experimentation must start after them.
</run_settings>

<context>
Project: a model that listens to a child's heart, recorded at four chest spots (AV, PV, TV, MV), and writes a cardiologist-style murmur report. The report covers:
- murmur present / absent / unknown
- the most audible spot
- for systolic murmurs: timing, shape, grade, pitch and quality

Data: CirCor DigiScope v1.0.3 (PhysioNet, open access, ODC-By). README.md, code/scripts/data/download_data.py and code/scripts/data/check_data.py already exist; read them first.

Baseline to beat: Nogueira et al., arXiv 2611.03654, "Towards Automatic Heart Murmur Characterization from Multi-spot Phonocardiograms."
- Setup: 735 patients with all four spots, patient-level stratified 5-fold CV. The metric is UMS (macro-averaged recall).
- Late fusion of per-spot XGBoost/RF on MFCCs: grading 93.8, timing 86.5, shape 86.5, pitch 85.6, quality 87.0.
- Multi-input CNN: 73.9–80.0. Unified multi-output CNN: 72.6–79.4.
- Grading classes: 625 normal, 40 soft, 70 loud.
- The authors' stated future work: shared multi-task representations, class- and uncertainty-aware losses, hierarchical constraints between attributes, and external validation.

Planned contribution: a single multi-spot, multi-task model with attention across the four spots, built on a pretrained audio encoder. It should clearly beat their unified CNN and approach late fusion, and its attention should identify the most audible spot. Treat this as a hypothesis; Stage 1 may change it.

Why rigor matters: judges and reviewers will probe for data leakage and tiny classes, and will ask whether the numbers are real. One soft-murmur patient is worth about 2.5 UMS points. An honest smaller result is worth far more than an impressive wrong one.
</context>

<folder_layout>
Create and keep to this layout. Update README.md when it changes.
docs/            progress_log.md, decisions.md, ai_log.md, data_card.md, method_plan.md, literature/
data/raw/        untouched download (git-ignored)
data/interim/    cached features and embeddings
data/processed/  patients.csv, recordings.csv
data/splits/     fold assignments
code/src/heart_murmur/          package code: data/, features/, models/, eval/, utils.py
code/configs/         one YAML file per experiment
results/experiments/     one folder per run: copy of config, log.txt, metrics.json
results/         tables/ and figures/ used in the report
code/tests/
code/notebooks/
The existing scripts may move into code/src/heart_murmur/, as long as they still work and README.md shows the new commands.
</folder_layout>

<stages>
Each stage lists when it is done. The time estimates are guides, not limits.

Stage 0: Setup (about 10 minutes)
- Record the start time with `date` in docs/progress_log.md.
- Create the folder layout. Initialize a local git repository (never add a remote).
- Create .venv. Check for a GPU with `nvidia-smi`, and check whether torch installs on the default Python (3.14). If it doesn't, build .venv on Python 3.12 via the `py` launcher or uv, and log that choice.
- Done when the imports work.

Stage 1: Literature and method choice (about 60–90 minutes)
Use the deep-research skill, with its research_notes/ and reports/ folders placed under agents/literature/. Cover:
(a) arXiv 2611.03654 in full: exact protocol, features, splits, numbers and future work.
(b) Novelty check: work since August 2026 that may already do multi-spot attention or multi-task murmur characterization. If someone has, say so at the top of method_plan.md and propose the nearest open angle.
(c) The top murmur methods from the PhysioNet 2022 Challenge, and how they combined the chest spots.
(d) Pretrained audio or heart-sound encoders that run on this machine (for example BEATs, PANNs, AST, CLAP, OPERA; verify availability and licenses), plus evidence on frozen vs. fine-tuned encoders on CirCor.
(e) Attention-based multiple-instance pooling and multi-task losses for small, imbalanced data.
Done when agents/literature/ holds a report with linked sources, and docs/method_plan.md states the chosen method, the rejected alternatives with reasons, and a ranked list of experiments.

Stage 2: Data acquisition and audit (about 45 minutes)
- Download CirCor, verify the files against PhysioNet's SHA256SUMS, and extract them untouched into data/raw/.
- Build data/processed/patients.csv: one row per patient, with all labels.
- Build data/processed/recordings.csv: one row per recording, with path, spot, duration, sample rate, and whether a segmentation .tsv exists.
- Reproduce the 735-patient subset and the class counts above.
- Write docs/data_card.md: counts, missing values, label definitions, and quirks such as the Phc location, repeated spots, "Unknown" murmurs and diastolic murmurs.
Done when the counts reconcile with the paper, or every difference is explained.

Stage 3: Splits and pipeline (about 45 minutes)
- Create patient-level stratified 5-fold CV splits that match the paper as closely as its description allows. Use a fixed seed and save the splits to data/splits/.
- Write tests in tests/ that fail if any patient appears in two folds, or if test-fold data reaches normalization, feature selection or tuning.
- Write feature and embedding extraction code that caches to data/interim/.
Done when `pytest` passes.

Stage 4: Baseline reproduction (about 60 minutes)
- Reimplement the late-fusion MFCC + XGBoost/RF baseline with the paper's maximum-severity fusion rule.
- For each attribute, report UMS, F1 and accuracy, with patient-level bootstrap 95% confidence intervals.
- Compare with the paper. If you are more than about 3 points off, investigate before moving on, then document whatever gap remains.

Stage 5: Proposed model (about 90 minutes)
- Extract frozen embeddings with the chosen encoder and cache them.
- Train the multi-spot attention, multi-task head:
  - Mask the attribute losses for patients without a murmur.
  - Use class-weighted or focal losses.
  - Try the hierarchical constraints if time allows.
- Keep the model small, because the dataset is tiny. Tune hyperparameters only with inner folds inside each training fold, never on test folds.

Stage 6: Evaluation and ablations (about 60 minutes)
- Use the same folds, metrics and confidence intervals as Stage 4.
- Ablations, in order of value:
  1. attention vs. mean pooling
  2. multi-task vs. single-task
  3. encoder choice
  4. frozen vs. lightly fine-tuned, if compute allows
- Attention check: how often the spot with the highest attention matches the annotated most-audible location, compared with chance.
- Error analysis on the soft murmurs.
- Save figures to results/figures/ and tables to results/tables/.

Stage 7: Wrap-up (about 30 minutes; start by the 5.5-hour mark)
Write REPORT.md as described in <final_report>, make a final git commit, and stop.
</stages>

<how_to_work>
Subagents: delegate work that is genuinely independent and large enough to be worth a separate context. Good fits:
- the Stage 1 subtopics, researched in parallel
- one subagent writing baseline code while embeddings extract in the background
- a fresh reviewer subagent that audits the splits and evaluation code for leakage at the end of Stages 4 and 6, given the code but not your conclusions

Keep sequential steps and quick checks yourself, and never have two agents edit the same file. Give each subagent a self-contained brief: goal, files, what "done" means, and where to write its output. Check a subagent's claims against the files before relying on them.

Long jobs: run them in the background, logging to results/experiments/<run>/log.txt, and keep working on independent tasks meanwhile.

Decisions: the student is away, so don't stop to ask questions. Make the reasonable choice, record it with its reason in docs/decisions.md, and continue. If a stage is blocked, document why and move on to the next work that doesn't depend on it.

Memory: docs/progress_log.md is your memory across context compaction. After each stage, append what was done, the key numbers, the files created, and the next step, then commit. Re-read the log whenever you're unsure where you are.

Time: compare `date` with the start time at every stage boundary. While stages and time remain, keep working; don't end your turn early. If every stage finishes early, work down the ranked experiment list in method_plan.md, then add robustness: repeat the cross-validation with 3 seeds.

Approvals:
- No approval needed: installing pip packages into .venv, and downloading the open dataset and model weights from official sources (PhysioNet, Hugging Face, the original authors' GitHub).
- Not allowed: creating accounts, using paid APIs or services, pushing to any git remote, and changing anything outside D:\Connor's_Drive\heart-murmur.

Honesty:
- Every number in any document must come from a file in results/ or results/experiments/ produced by code in src/. Never type a metric from memory.
- Cite papers with links, and mark anything you couldn't verify.
- If the proposed model loses to the baseline, report that plainly; it is still a result.

ISEF:
- The student must write the research plan, abstract and poster themselves, so don't draft those.
- Keep docs/ai_log.md listing the files you wrote and the main decisions you made; the student needs it for their AI disclosure.
- Write code a student can follow, with short comments explaining why, not what.
</how_to_work>

<final_report>
Write REPORT.md at the project root, under about 1,000 words, and lead with the outcome. Include:
- which stages were completed
- a headline results table vs. the paper, with confidence intervals
- whether the novelty still holds after Stage 1
- what failed or remains uncertain
- the three most valuable next steps
- exact commands to reproduce everything
</final_report>
