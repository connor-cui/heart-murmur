# Round 4 state (resume here)

Goal (student request, 2026-12-10): full evaluation metrics, analysis of what goes wrong, deep research, then refine the model,
committing often.

## Done
- [x] Full evaluation of C-simple: `docs/evaluation_deep_dive.md`, tables in `results/tables/eval_deep_dive/`.
- [x] Research notes 1-2 of 3 in `agents/literature/research_notes/Rare murmur class fixes/` (decision rules; acoustic definitions and label reliability).

## In progress
- [x] Research report done: `agents/literature/reports/Rare murmur class fixes.md` (order: decision layer, selection fixes, routed envelope features, TabICL all-children head, blind self-relabel).

## Next
- [x] Research report `Feature reduction networks and missing labels` pushed. D57 declared (B1 blend, R residual network, T TabICL all children, P1c control); `chain_d.sh` added to the supervisor.
- [x] Outside-data audit: every outside dataset is separable from CirCor even after per-source z-scoring (AUROC 0.998 to 1.00). D58 declared (MR multi-task network on all 942 children, CL label cleaning, B4 blend, MRo outside-data check); `chain_e.sh` added to the supervisor.
- [ ] D59 (descriptive): Jordan regurgitation dataset downloaded (Mendeley jfbdvjw6sf, 400 recordings, Littmann 3200 at 4 kHz) into `data/external/datasets/jordan_regurg/`; `jordan_audit.py` running (domain AUROC, transfer AUROC). Output `results/tables/round4/jordan_*.csv`, log `results/run_logs/round4/jordan_audit.log`.
- [ ] Michigan Heart Sound and Murmur Library (Deep Blue, CC BY-SA 4.0, 24.6 MB zip): automated download refused by the permission check; waiting for the student to save it into `data/external/datasets/umich_library/`. HeartWave (1,353 recordings) has no public download found.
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
- Protected-file check before every commit.
