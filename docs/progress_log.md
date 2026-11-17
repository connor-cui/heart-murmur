# Progress log

Resume rule: read this file top to bottom, then `docs/next_actions.md`, then `docs/decisions.md`.
All times are local system time (EST) from `date`.

## Session 1 — 2026-11-17

- **Start: 2026-11-17 02:36:46 EST** (recorded with `date` as the first command of the session).

### Stage 0 — environment and audit (02:36–02:45)
- Existing project inspected: `README.md`, `src/download_data.py`, `src/check_data.py`, `requirements.txt`, `.gitignore`, `docs/run_prompt.md` (an earlier copy of the session brief; contains `MODE = full` but conditions it on Forms 1/1A/1B being signed — see compliance review).
- No git repository existed → `git init` (no remote).
- Disk: D: 277 GB free. GPU: **no NVIDIA GPU** (`nvidia-smi` not found); AMD Radeon 760M integrated graphics only → CPU-only work. 12 logical CPUs, ~58 GB RAM.
- Python: default 3.14.5; created `.venv` on **Python 3.12.10** with `uv` (log: `experiments/_setup/venv_log.txt`). torch 2.15.0+cpu, torchaudio 2.11.1+cpu, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, librosa 1.0.1. Imports verified.
- Folder layout created (`docs/literature/...`, `data/{raw,interim,processed,splits}`, `src/hm/...`, `configs`, `experiments`, `results/{tables,figures}`, `tests`).

### Stage 2 (started early, while literature agents run) — data acquisition
- Downloaded official zip (471,283,852 bytes) from PhysioNet → `data/raw/circor-1.0.3.zip`; sha256 `8c8126c3…616d` (`experiments/_setup/download_log.txt`).
- Official `SHA256SUMS.txt` fetched from physionet.org; identical to the copy inside the zip. `sha256sum -c` over all 10,434 listed files: **0 failures** (`experiments/_setup/sha256_check.txt` empty = all OK).
- Extracted untouched to `data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/`: 942 `.txt`, 3,163 each of `.wav/.hea/.tsv`.
- `python -m hm.data.build_tables` → `data/processed/patients_raw.csv`, `data/processed/recordings.csv`, summary json. 942 patients, 3,163 recordings, 0 txt/csv metadata mismatches, 0 invalid recordings.
- **Key observation:** only **598** patients have all four of AV/PV/TV/MV in v1.0.3 (both by the CSV `Recording locations:` field and by the files). The brief says the paper used 735. Among the 598: Murmur Present 120, Absent 465, Unknown 13. This does not match the brief's grading counts (625 normal/40 soft/70 loud). Under investigation — waiting for the full-paper extraction.

### Stage 1 — literature (02:37–03:00), 5 research subagents + 1 report writer
- Agents (deep-research skill): Nogueira extraction; novelty + Challenge 2022; pretrained encoders; CirCor label definitions; ISEF 2027 + CinC 2027. Notes in `docs/literature/research_notes/`; synthesis in `docs/literature/reports/Multi spot murmur characterization.md`.
- Coordinator verified directly: arXiv 2608.21499 "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion"; Table 8 of 2611.03654 grading recalls 99.84/90/90 → mean 93.28 vs reported UMS 93.81; ISEF forms "signed before any research takes place"; public-dataset exemption; M2D licence = NTT evaluation-only agreement.
- Novelty verdict: five-attribute four-spot prediction already published (Nogueira). Open: spot attention for attributes, most-audible-location target + attention agreement test, presence→attribute hierarchy, frozen encoders for attributes, public reproducible benchmark.
- Compliance → PREPARATION MODE (`docs/compliance_review.md`).

### Stage 2/3 — data, labels, splits, pipeline (02:40–03:25)
- `patients.csv` with Formulation A/B labels, eligibility reasons, `group_id` (140 Additional-ID records → 872 children; 568 in four-spot cohort).
- Folds: `data/splits/` (seed 76 chosen on label counts only; every class in every four-spot test fold).
- Features: MFCC paper-style matrices (k-means S1-aligned 3 s segment), AST frozen embeddings (10.24 s chunks; 1.1 s/chunk on CPU → ~1.6 h full).
- Models/runners: B0 late fusion (+ class-weighted and heard-at-spot variants), unified MultiSpotNet (+ 4 ablation configs), location analysis, comparison script, structured report.
- Independent review 1 (fresh subagent) found 2 blocking/major bugs (runner crash; inner CV mixing outer folds) + fairness/protocol gaps; all verified and fixed (`docs/review/review_1_response.md`).
- Tests: 35 passing. Smoke tests (≤20 patients, no metrics) for all configs: `experiments/*_prep-smoke/`, `experiments/_setup/smoke_all_log.txt`.
