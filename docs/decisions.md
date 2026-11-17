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
