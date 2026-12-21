# Round 4 state (resume here)

Goal (student request, 2026-12-10): full evaluation metrics, analysis of what goes wrong, deep research, then refine the model,
committing often.

## Latest (2026-12-21) - read this first
- **Paused 2026-12-21 at the student's request, after a push they asked for (merge 69edce2).** The DPH 2027 abstract is drafted, audited and on GitHub; the student chose to push even though the public repo can reveal the author to reviewers. Everything is in `docs/dph2027/` (start with its `README.md`). Deadline: treat it as 22 December, 11:59 PM ET. The student submits through EasyChair; no account was made and nothing was submitted.
- D63 finished: **Inconclusive** (B4f − C-simple above 0 on 5 of 6 partitions; rep5 lower bound −0.0005). Step A stays the named model on finder marks, and B4 is reported as needing expert marks. B4f − A is level (−0.002).
- D65 (descriptive): B4 detection AUROC 0.963, B4 − rebuilt recipe +0.213 to +0.230, murmur records called Normal 15% (`d65_missed.csv`). All D65 tables are saved at full precision.
- Two independent audits of the abstract are in `docs/dph2027/audit/`: numbers all match; source errors fixed.
- Still to fix in `docs/cinc2027/`: "about 16%" becomes 15% (`d65_missed.csv`), blowing 0.39 becomes 0.40 (six partitions), "14 changes" becomes the 12-arm D53 to D58 table, and add the D63 result.
- Student is working on sections 1 to 4 of `docs/project_summary.md` only; leave 5 to 7 as they are.
- **Pick up here:** (1) ask whether the student submitted to DPH or wants help with their rewrite, checking it against `docs/dph2027/numbers.md` and rebuilding with `code/analysis/round4/dph_build.py`; (2) update `docs/cinc2027/` drafts with the corrected numbers above and the D63 result; (3) the next model ideas in `agents/literature/research_notes/Murmur data and model next steps/data_and_models.md` (beat resampling with spot dropout for MR, spot-and-beat presence model). No runs are in progress.

## Latest (2026-12-15 05:00) - read this first
- **D61 confirmed (Better): +0.033 [+0.014, +0.055] on rep5.** Named model = C-simple + Step A. Recorded in `docs/decisions.md`.
- **D53 to D58 recorded in `docs/decisions.md` (2026-12-15). Only D58 B4 (C-simple + MR average) is Better: +0.042 to +0.070, 5 of 5.** Next: confirm B4 on a fresh partition, and test B4 with Step A.
- Research notes in progress: `agents/literature/research_notes/Heart murmur paper venues 2027/` and `.../Murmur data and model next steps/`.
- Student's current request: find the next heart-specific event from the Gmail "Competition Finder" emails of 2026-12-14 (ICHI registration, Heart Murmur paper preparation), deep research it and its technical bar, draft what it needs; also deep research on data and model improvements. Commit everything here.
- Account weekly usage was 96% at 05:00 (resets 2026-12-16 22:00 ET), so work may be cut off; resume from this note.

- **Student, 2026-12-15: "disregard 5-7 from now on, i'm only doing 1-4. keep 5-7 in the doc for now".** Read as `docs/project_summary.md`: work only on sections 1 to 4; leave sections 5 to 7 in place, unedited. (My reading, not confirmed.)
- January venues checked on official pages (`january_ieee_venues.md`): CBMS Jan 20, DSP Jan 23, EMBC Jan 24, ICHI abstract Jan 25 and paper Feb 1. Heart-only venues: see `heart_specific_venues.md` when present.
- `code/analysis/round4/d62_explore.py` (exploratory: does Step A stack on B4?) writes `results/tables/round4/d62_explore.csv`.

- **Target event: Computing in Cardiology (CinC) 2027, Auckland, 19 to 22 September 2027; abstracts due by 15 April 2027 (standing rule, 2027 call not open yet).** Notes: `heart_specific_venues.md`.
- **D62 running since 2026-12-15:** `results/run_logs/round4/rep6_pipeline.sh` (log `rep6_pipeline.log`, marker `REP6_PIPELINE_DONE`, result `results/tables/round4/d62_contrast.json`). If it stopped, rerun the script; saved work is skipped. Step A does not stack on B4.

- **CinC drafts written:** `docs/cinc2027/` (README plan, abstract_draft, paper_draft, organizer_questions_draft). Nothing sent or submitted.
- **D63 queued 2026-12-15 (B4 with trained-finder marks, six partitions):** `results/run_logs/round4/d63_chain.sh` waits for `REP6_PIPELINE_DONE`, then fits about 10 to 15 minutes per partition. Log `d63.log`, marker `D63_DONE`, tables `d63_contrasts.csv` and `d63_verdict.json`. Rerun the script if it stopped.
- **When both finish:** record D62 and D63 in `docs/decisions.md`, then fill the [brackets] in `docs/cinc2027/`.

- **Data and model research done** (`Murmur data and model next steps/data_and_models.md`): no new labeled dataset; ranked experiments listed there. **D64 screen: TabICL adds nothing to B4 (+0.004), not pursued.** Next candidate after D62 and D63: beat resampling and spot dropout for MR (declare first).

- **D62 confirmed (+0.063 [+0.036, +0.092]), recorded and added to the drafts.** D63 started 06:20 on 2026-12-15.

## Paused (2026-12-13 ~02:50, student asked to pause; pick up from here)
- Overnight plan the student set (work until 9:00, aim at a publishable result): (1) D61 fresh confirmation of D51 Step A on new partition rep5; (2) D62 protocol audit (re-score C-simple under published shortcuts: no Additional-ID grouping, fold-tuned selection, recording-level split, oracle murmur-positive input); (3) a large evaluation pass, deep research on the weaknesses, then fixes.
- All Round 4 runs had died around 2026-12-12 09:50 with no error (external kill, no reboot). Restarted 02:22 under `supervisor.ps1`; `autocommit.sh` restarted too. Still running in the background at pause time.
- D61 declared and pushed (4d2a5dd). `rep5_pipeline.sh` is running under the supervisor (split done: seed 62; finder marks, then features about 70 min, then the C-simple fit about 75 min). `d61_chain.sh` (runs `d61.py` after `REP5_PIPELINE_DONE`) is in the supervisor list but the supervisor was NOT restarted after it was added, so start it by hand or restart the supervisor.
- Next on resume: check supervisor.log and the *_DONE files; start `d61_chain.sh` if REP5_PIPELINE_DONE exists; declare and build D62; record D53-D58 verdicts as readouts appear.

## Where I stopped (earlier) (2026-12-12 06:00)
Running on their own under `results/run_logs/round4/supervisor.ps1` (detached PowerShell; restarts any chain without a `<CHAIN>_DONE` file every 180 s; log `supervisor.log`). Nothing needs a person until they finish.
- `results/run_logs/round4/autocommit.sh` (detached, started 2026-12-12 06:10) commits and pushes `results/experiments/round4`, `results/run_logs/round4` and `results/tables/round4` every 20 min and stops after all five `CHAIN_*_DONE` files exist. Log: `results/run_logs/round4/autocommit.log`. It commits the whole index, so stage and commit your own files in one command.
- If the computer restarted, nothing is running: relaunch `supervisor.ps1` and `autocommit.sh` with `Invoke-CimMethod Win32_Process Create` (finished work is skipped).
- Done: D52, D53 (`D52_DONE`, `D53_DONE`). D52 result recorded; **D53 verdict not yet written in `docs/decisions.md`** (readout runs after D54).
- At stop: D54 at rep3 (primary, rep1, rep2 saved); D55 at rep2; D56 at rep3; D57 at rep3; D58 at rep2. Saved files per partition: `results/experiments/round4/<partition>/d5*_*.npz`.
- Each chain runs its readout when its partitions finish: `d53_d54_readout.py` (chain A), `d55_readout.py` (B), `d56_readout.py` (C, after D55), `d57_readout.py` (D, after D55 and D56), `d58_readout.py` (E, after D57); logs `results/run_logs/round4/d5*_readout.log`.
- D59 (Jordan) finished and recorded in `docs/decisions.md`.
- D60 (research-grade gaps: label ceiling, detection vs description, pooled intervals) finished and recorded; `code/analysis/round4/d60.py`, `results/tables/round4/d60_*.csv`. It points to D51 A as the candidate for one fresh declared confirmation.
- Michigan Heart Sound and Murmur Library saved (25.8 MB zip, CC BY-SA 4.0) in `data/external/datasets/umich_library/`, **not unzipped or used yet**. Its server refuses command-line downloads (403); the browser pane's Download button worked.

**Next session, in order:**
1. Check `supervisor.log` and the `*_DONE` files; if a chain stopped with an error, read its `d5*_<partition>.log`.
2. When readouts exist, write the D53, D54, D55, D56, D57, D58 verdicts in `docs/decisions.md` (Better / Equivalent / Harm / Inconclusive, rule in D55), commit tables and logs.
3. Unzip the Michigan library (list entries first, check paths), read its murmur names, and decide with the student whether it is worth a declared face-validity check (it is about 23 teaching recordings, likely too few to train on).
4. Give the student the CL flagged children (`d58_CL_*.npz`, key `flagged`) for listening review.
5. Student decision still open: one declared contrast per round instead of the five-partition rule.

## Done
- [x] Full evaluation of C-simple: `docs/evaluation_deep_dive.md`, tables in `results/tables/eval_deep_dive/`.
- [x] Research notes 1-2 of 3 in `agents/literature/research_notes/Rare murmur class fixes/` (decision rules; acoustic definitions and label reliability).

## In progress
- [x] Research report done: `agents/literature/reports/Rare murmur class fixes.md` (order: decision layer, selection fixes, routed envelope features, TabICL all-children head, blind self-relabel).

## Next
- [x] Research report `Feature reduction networks and missing labels` pushed. D57 declared (B1 blend, R residual network, T TabICL all children, P1c control); `chain_d.sh` added to the supervisor.
- [x] Outside-data audit: every outside dataset is separable from CirCor even after per-source z-scoring (AUROC 0.998 to 1.00). D58 declared (MR multi-task network on all 942 children, CL label cleaning, B4 blend, MRo outside-data check); `chain_e.sh` added to the supervisor.
- [x] D59 (descriptive, done: AUROC 0.999 separable, transfer AUROC 0.405): Jordan regurgitation dataset downloaded (Mendeley jfbdvjw6sf, 400 recordings, Littmann 3200 at 4 kHz) into `data/external/datasets/jordan_regurg/`; `jordan_audit.py` finished (domain AUROC, transfer AUROC). Output `results/tables/round4/jordan_*.csv`, log `results/run_logs/round4/jordan_audit.log`.
- [x] Michigan Heart Sound and Murmur Library (Deep Blue, CC BY-SA 4.0) saved into `data/external/datasets/umich_library/` through the browser pane; not used yet. HeartWave (1,353 recordings) has no public download found.
- [x] D52 done and recorded: A and B Inconclusive (above 0 on all five partitions, lower bound above 0 on 2 and 1); exploratory C highest everywhere (+0.018 to +0.064). rep4 expert cell done.
- [x] Outside features saved (7,064 recordings, `data/external/datasets/outside_features.npz`, local only); D56 pretraining done (training loss 0.71 to 0.24, 6,736 labelled recordings, 80 s). D56 partitions running in chain C.
- [x] D56 declared (P1 PCA learned from outside recordings + N1 network; P2 N2 CNN pretrained on outside recordings). `chain_c.sh` under the supervisor: waits for `outside_features.npz`, pretrains once, runs five partitions, readout after D55.
- [x] 2026-12-11 16:06: both runs were interrupted again (exit 130, around 15:05). Now `supervisor.ps1` (detached PowerShell) restarts `chain_a.sh` (rep4 fit, D52 rep4 + readout, D53, D54) and `chain_b.sh` (D55) whenever they stop; each step skips saved work. Log: `results/run_logs/round4/supervisor.log`.
- [x] 2026-12-11: outside datasets downloaded and audited (`docs/external_datasets.md`): ZCHSound, PASCAL, Yaseen added to PhysioNet 2016, BMD-HS and HLS-CMDS. About 7,100 usable recordings, 34 h, for neural-network pretraining.
- [x] 2026-12-11: the D52-D54 chain had stopped (rep4 log empty, no processes). Restarted as `launch_resume.sh` (rep4 fit, D52 rep4 + readout, then D53, then D54).
- [x] D55 declared (N1 reduce-then-MLP, N2 1-D CNN on the band grid). Runs in parallel via `launch_d55.sh` (rep4 waits for the rep4 expert cell), then `d55_readout.py`.
- [x] Research report `agents/literature/reports/Pediatric murmur data sources and contacts.md` (who to email for more data).
- [x] D54 declared (all 942 children, spot-pooled features); pooled features extracted and checked. Runs detached after D53 (`launch_d54.sh`, waits for `D53_DONE`), then `d53_d54_readout.py`.
- [x] D53 declared (envelope block for timing and shape); envelope features extracted. D53 runs detached after D52 (`launch_d53.sh`, waits for `D52_DONE`).
- [x] D52 declared in `docs/decisions.md` (shared gate + inner-tuned tau; top-3 averaging). rep4 expert cell fitting in a detached process (log `results/run_logs/round4/rep4_expert.log`).
- [ ] Declare D52 in `docs/decisions.md` before any result.
- [ ] Run D52, commit each step's outputs.

## Rules that stay
- `code/model_c_simple/model_c_simple.py` is never imported, edited or committed; use `code/analysis/overnight/grid/csimple_ref.py`.
- Protected-file check before every commit: `set -o pipefail; .venv/Scripts/python.exe code/analysis/overnight/check_protected.py check` (never piped through `tail`). Never change `data/processed/*.csv`, `data/splits*/`, CirCor `.wav`/`.tsv` under `data/raw/`, or `data/interim/cycle/cycle_fefd1bf6d6e44cff.*`.
- Never commit `docs/course_timeline.md`, the overnight and round3 `autocommit.log`, `agents/literature/r.json` or `results/run_logs/own_arms/.committed`.
- Commit as `git -c user.name="heart-murmur project" -c user.email="noreply@localhost" commit`, end the message with the Co-Authored-By line, push with `git push origin master`; if rejected, `git fetch` then `git merge --no-edit origin/master`. No force-push, rebase, stash or branches.
- Outside datasets stay in git-ignored `data/external/datasets/` and are never committed or shared. Python that reads downloaded files runs with `-I`.
- Every experiment is declared in `docs/decisions.md` before any result. Better = 95% lower bound above 0 on all five partitions; Equivalent = 90% interval inside ±0.03 on all five; otherwise Inconclusive. The named model (C-simple) changes only if an arm is Better.
