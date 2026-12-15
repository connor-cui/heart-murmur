# Data and model steps most likely to help next (15 December 2026)

## Short answer

- **No new public dataset with CirCor-style timing, shape, pitch or quality labels turned up.** The nearest lead is HeartWave, which reportedly has murmur grades 1 to 6 and is available only on request.
- **The best remaining fuel is inside CirCor**: more varied models in the average, more varied views of the same children, and spot-level labels that the current models do not use.
- **The next gains will probably be small, about 0.00 to 0.02 each.** With 568 children, most single contrasts of that size will end Inconclusive. The priors below say so.
- D62 (fresh confirmation of B4) and D63 (B4 on trained-finder marks) are already running. Finish them before starting anything here.

How to read this file: "project files" means a result taken from this repository. "My estimate" marks a judgment with no source. I link only pages I opened. Abstract-only readings are marked.

## Where the project stands (project files)

| Result | Difference from C-simple | Source |
|---|---|---|
| D58 B4, C-simple averaged with MR | +0.042 to +0.070, lower bound above 0 on 5 of 5 | `docs/decisions.md`, D53 to D58 results |
| D58 MR alone | +0.041 to +0.072, 3 of 5 | same |
| D57 T, TabICL on every child | +0.018 to +0.039, 0 of 5 | same |
| D61 Step A on rep5 (finder marks) | +0.033 [+0.014, +0.055] | D61 |
| Step A added to B4 | about -0.001 on average | D62 exploratory look |
| Outside recordings added to MR | about -0.001 on average | D58 |

Three points shape the ranking:

1. Step A does not stack on B4, so more decision-rule work on B4 looks like a poor use of time.
2. B4 scores about the same as MR alone but with a narrower interval. Averaging bought stability more than height.
3. B4's gain is smallest for quality on three of the five partitions (+0.006 to +0.046 over all five). Timing gained +0.053 to +0.091 and shape +0.047 to +0.115 (`results/tables/round4/d58_contrasts.csv`).

The 28 of 118 murmurs called Normal is the quality head of C-simple. On the other heads C-simple misses about 16 to 18 (`docs/diagnostics_overnight.md`). On timing and shape, wrong-type errors outnumber misses (34 against 18, and 48 against 16).

## 1. Data

### New or changed since the earlier reports

| Dataset | Labels | Size | Access and licence | Can a student get it? | Use here |
|---|---|---|---|---|---|
| HeartWave (known before; label detail is new) | 9 disease classes, marked S1, S2 and murmurs, murmur severity 1 to 6 | 1,353 recordings, 401 healthy and 952 diseased, 2 to 4 kHz, described as adult-centric | [2025 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12575608/) calls it in-house and says data come from the author on request. No dataset licence found | Only by asking, probably through a mentor | Possible outside check of grade. No shape, pitch or quality labels described |
| [Radar heart sounds with echo](https://arxiv.org/abs/2610.29267) (2026, abstract only) | Echo findings, including valve regurgitation | 537 recordings, 162 patients | Abstract presents it as a resource; access terms not checked | Unknown | None. Radar signals, no murmur labels |
| [Canine murmur set](https://arxiv.org/abs/2507.05950) (abstract only) | Holosystolic murmur intensity from several experts | 140 recordings | Access not checked | Unknown | None for training. Useful reading on label noise |
| [PhonoTrack](https://arxiv.org/abs/2605.23516) (2026, abstract only) | Heart rate and blood pressure | 15 people | Access not checked | Unknown | None |

A search summary said HeartWave is on GitHub. The paper's data statement does not support that, and a GitHub search found only an unrelated app with the same name. Treat the GitHub claim as false until someone finds the repository.

### Datasets already in the project's reports

PhysioNet 2016, PASCAL, ZCHSound, BMD-HS, HLS-CMDS, Yaseen, EPHNOGRAM, SUFHSDB, Michigan, Jordan regurgitation, CaReSound, HSS, CARD, StethAid, HSDreport, Yunnan, Bangladesh CHD, Eko, Tromso and ECU. I did not repeat those checks. See `Pediatric murmur data sources and contacts.md`.

### CirCor hidden data

The [Moody Challenge FAQ](https://moody-challenge.physionet.org/faq/) still says test data and labels from current and past Challenges are not shared. The organizers may run code for past Challenges, "subject to available resources". Conditions include a public code repository, a detailed article and no further entries from the team. The earlier report notes that this scoring covered presence and outcome only. Scoring the timing, shape, pitch and quality heads would need the CirCor team in Porto.

### Is more outside audio worth it?

No, on current evidence. The project's own tests show about zero gain, and two outside results agree:

- A [2026 cross-dataset benchmark](https://doi.org/10.3390/jcm15208058) (abstract only) trained 11 approaches on CirCor. The best external AUROC on PhysioNet 2016 was 0.738. Models trained the other way, from PhysioNet 2016 to CirCor, reached 0.612 to 0.677.
- A [2024 mean-teacher study](https://www.mdpi.com/1424-8220/24/20/6646) added 2,054 unlabeled PhysioNet 2016 recordings to CirCor training. Murmur score rose from 0.807 to 0.818. There was no separate test set and no significance test for that comparison.

## 2. Pretrained encoders

Numbers are for murmur presence. I found no released encoder with a published timing, shape, pitch or quality result under a split this project would accept.

| Model | CirCor result | Split | Judgment |
|---|---|---|---|
| M2D | Frozen 0.737 weighted accuracy, 0.693 average recall; fine-tuned 0.832 and 0.713 ([2025 benchmark](https://arxiv.org/html/2504.18004v1)) | Follows an earlier paper's splits; the page does not restate the unit | Best frozen numbers. The project excluded it on licence |
| AST | Frozen 0.604 and 0.631 (same source) | same | Already used as model M |
| BYOL-A | Frozen 0.618 and 0.566 (same source) | same | Weak |
| BEATs | Frozen 0.381 and 0.493; fine-tuned 0.809 and 0.673 (same source) | same | Weak frozen. Fine-tuning is slow on this laptop |
| OPERA-CT, Audio-MAE | Frozen AUROC 0.673 and 0.671; fine-tuned 0.757 and 0.744 ([CinC 2025](https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf)) | Authors say official Challenge splits | Frozen is weak |
| HeAR | About equal to OPERA-CT and Audio-MAE frozen (same paper, no numbers) | same | No reason to prefer it |
| CLAP | Best in preliminary runs of the same paper, no numbers given | same | The one untested encoder with a positive sign. Check the licence of the exact checkpoint first |
| Scattering Transformer | 0.786 and 0.697 ([2025 preprint](https://arxiv.org/html/2509.18424v2)) | Patient-level 75/25 | No weights needed, so it may suit a CPU. Baselines were copied from another paper, and no code or timing is given |
| SS-DPPN | Claims best results on four cardiac benchmarks ([abstract](https://arxiv.org/abs/2510.10719)) | Not checked; the PDF was too large to open | No weights link on the abstract page. Unverified |

The table columns from the CinC 2025 PDF were scrambled by text extraction. The frozen and fine-tuned rows above match that paper's Table 2 for OPERA-CT. The Audio-MAE values are my reading of the column order.

That paper also found that extra unlabeled pretraining on CirCor itself raised Audio-MAE's frozen AUROC from about 0.67 to 0.76 (same column-order caution). That is an encoder-sized training job, so it does not fit this laptop well.

**CPU use.** Frozen features for 3,163 recordings should take a few hours on a laptop (my estimate, not timed). Fine-tuning inside nested cross-validation would not be practical.

## 3. Small CNNs and augmentation

| Evidence | Gain | Caution |
|---|---|---|
| [PCGmix](https://pubmed.ncbi.nlm.nih.gov/39255074/) (abstract only, read through Europe PMC) cuts and rejoins heartbeats | With little data, matched training on 31 to 69% more recordings | Public normal/abnormal data, not murmur types. Split unit not in the abstract |
| HearHeart small CNN with noise and spectrogram masking ([CinC 2022](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-165.pdf), search summary only) | 0.791 in patient-level cross-validation, 0.751 on hidden data | No separate figure for the augmentation seen |
| Noise training on two CirCor pipelines ([2026 preprint](https://arxiv.org/abs/2609.37161)) | No significant gain for the networks' own decision rules | Five folds, one seed each |
| Project's own CNNs | 1-D CNN -0.041 on average; five-CNN ensemble 0.617 against 0.644 | Patient-level, nested |

A new CNN is not in the top five. The useful idea from this literature is to resample heartbeats, which also works for the existing MR network.

**A leak to watch for.** The public release has 942 records but 872 distinct children. A paper that splits "by patient ID" can still put one child in both training and test. The 2026 noise preprint reports five patient-level folds on 942 patients and does not mention the repeat visits. I saw no mention of them on the other pages either.

## 4. Rare classes and label noise

| Method | Evidence at a few hundred subjects | Verdict |
|---|---|---|
| Multi-task training with missing labels skipped | The project's own MR and B4 | Strongest evidence available. Build on it |
| Averaging different models | B4; TabICL alone is also positive | Cheap next step |
| Stacking with fitted weights | No murmur-type evidence found. With 12 Mid children, fitted weights would be unstable | Use equal weights |
| Semi-supervised learning | Mean teacher helped most when only 20% of labels were used (0.702 to 0.754), and about +0.011 with 80% ([source](https://www.mdpi.com/1424-8220/24/20/6646)) | Low value. Almost all public CirCor children are already labeled |
| Ordinal heads | No heart-sound evidence found in this search | Plausible for pitch (Low, Medium, High). Test only as part of a bundle |
| Hierarchical heads | Murmur-only heads lost in D50 | Do not repeat |
| Dropping suspect labels | D58 CL +0.016, 1 of 5 | Flag and listen, do not delete |

The [canine study](https://arxiv.org/abs/2507.05950) reports large gains after keeping the 70 cleanest of 140 recordings. The abstract says training data were expanded from single heart cycles and does not say whether cycles from one recording were kept together. Dropping hard recordings from a test set also makes it easier. It does not support deleting children here.

## 5. Missed faint murmurs

- [Heart2Beat](https://pmc.ncbi.nlm.nih.gov/articles/PMC10950224/) is the main multiple-instance paper on CirCor, with patient-level folds. It has no comparison of its pooling against a plain average, and it does not report faint murmurs separately. Its text and table also disagree about which score is the hidden-test one (0.714 or 0.751).
- The [2026 aggregation preprint](https://arxiv.org/abs/2609.37161) gives the clearest number. A network's own rule, where any positive part makes the child Present, had Present recall 30.7 points above majority vote on clean data. It cost 19.1 points of Unknown recall. This shows that pooling moves the trade-off. It does not show better ranking.
- Project files: 78% of soft murmurs were detected against 100% of loud ones. Quality recall is 0.20 for murmurs heard at 1 to 3 spots against 0.56 at all four.
- D30 tried a per-spot "audible here" head on the AST model and found no effect (-0.005, +0.022, -0.007). A new test has to differ from D30: cycle features, the upper tail over beats, and a matched false-alarm rate.

## 6. Five experiments, ranked by expected gain per CPU-hour

Rules for all five:

- The baseline is B4, with the marks D63 selects.
- Develop on inner folds only. Make one fresh partition (rep7 onward; rep6 belongs to D62) for each confirmation.
- A fresh partition costs about 75 minutes for C-simple and 10 to 35 minutes for MR (project logs). Finder marks and features add about 70 minutes.
- Every partition reuses the same children, so a pass shows stability to the split only.

### 1. Three-model average: C-simple, MR and TabICL

**Design.** Average the three sets of probabilities with equal weights. D57's TabICL already divides out the class shares, so nothing needs fitting. All predictions exist for primary and rep1 to rep4 on expert marks, so the first look costs minutes. D57 looked at C-simple plus TabICL as an explanatory arm, but I found no record of the three together. If the average difference on those five partitions is below +0.005, stop. Otherwise declare it and run one fresh partition, where TabICL adds about 25 minutes.

- **Single contrast:** (C-simple + MR + TabICL) minus B4, main score, one fresh partition.
- **Prior:** 0.00 to +0.015; about 20% chance that the lower bound clears 0.
- **Failure:** screening mean below +0.005, or a fresh lower bound at or below 0.
- **Cost:** minutes to screen, about 2 to 3 CPU-hours to confirm.

### 2. Heartbeat resampling and spot dropout for MR

**Design.** For each training child, build about 10 extra versions by drawing a random subset of that child's beats and recomputing the median and spread features. In some versions, drop one or two spots before pooling, so four-spot children look like the 344 partial-spot children. Give the copies a total weight of one child. Make copies only from training children, after the split, and never change the test rows. This copies the beat-level idea of PCGmix without mixing different children, so labels stay valid. One risk is dropping the only spot where a murmur is heard, so keep at least one audible spot for murmur children.

- **Single contrast:** B4 with augmented MR minus B4, main score, one fresh partition.
- **Prior:** 0.00 to +0.02; about 20% chance of confirming.
- **Failure:** lower bound at or below 0, or inner-fold macro recall no higher than plain MR on the development partitions.
- **Cost:** about 3 to 6 CPU-hours including features (my estimate).

### 3. Spot-and-beat presence model for missed murmurs

**Design.** Train one regularized logistic model on single spots, using CirCor's list of spots where the murmur was heard. Spots where it was not heard count as negative. Describe each spot by the 75th and 90th percentile over beats of systolic energy above that beat's own diastolic floor, beside the usual median. Combine the four spot probabilities into a child probability with a noisy-or rule, then average that with the current presence probability. Choose the threshold on inner folds so that the false-alarm rate matches B4's.

- **Single contrast:** sensitivity for murmur children at a matched false-alarm rate, new presence score minus B4's presence score (one minus the mean Normal probability over the four heads), one fresh partition. Report the main score as secondary.
- **Prior:** +0.01 to +0.04 in sensitivity, which is one to five children, and 0.00 to +0.01 on the main score; about 15% chance of confirming.
- **Failure:** lower bound at or below 0, or a test false-alarm rate more than 0.02 above B4's. D30's null result makes failure a realistic outcome.
- **Cost:** about 2 to 4 CPU-hours (my estimate).

### 4. Extra training targets for MR

**Design.** Add heads that cost no new data: audible or not at each spot, the loudest spot, and an ordered version of pitch (Low, Medium, High). Mask any label that is missing, as MR already does. Keep the four main heads, the inputs and the menu unchanged, with a fixed weight of 0.2 for each new head. The argument is that MR gained from shared labels and more children, though the project has not separated those two causes. Report an MR run on four-spot children only, as an explanatory arm, to separate them.

- **Single contrast:** B4 with the extended MR minus B4, main score, one fresh partition.
- **Prior:** -0.005 to +0.015; about 12% chance of confirming.
- **Failure:** lower bound at or below 0, or a drop of more than 0.02 in quality.
- **Cost:** about 15 to 40 minutes per partition on top of C-simple.

### 5. One frozen audio model as a varied fourth opinion

**Design.** Start with a free check. Average the saved AST model M with B4 on primary, rep1 and rep2. If M adds nothing, stop, because a second general audio encoder is unlikely to do better. If M helps, extract frozen CLAP features once, after checking the licence and getting approval for the download. Fit a regularized logistic regression on spot-pooled CLAP features and average it with B4.

- **Single contrast:** (B4 + CLAP model) minus B4, main score, one fresh partition.
- **Prior:** -0.01 to +0.01; about 8% chance of confirming.
- **Failure:** the free AST check is at or below 0, or a fresh lower bound at or below 0.
- **Cost:** minutes for the check, then about 4 to 8 CPU-hours (my estimate).

### Not worth running now

- Another small CNN trained alone, or pretraining on outside recordings. Both have failed here.
- Semi-supervised training on outside audio. The published gain with most labels in use is about +0.01, on validation data.
- More decision-rule tuning on B4.
- Synthetic heart sounds. A [2026 diffusion study](https://arxiv.org/abs/2606.02448) (abstract only) used recording-level splits and normal/abnormal labels.

## 7. How much to trust this

- **Multiple testing is now the main risk.** Round 4 tried about a dozen arms on the same children. Each new arm raises the chance of a lucky pass, so the count should be reported.
- The probabilities above are judgments, not calculations.
- The published gains concern murmur presence or normal/abnormal, not murmur type.
- **An unfinished check.** I tried to list which murmurs B4 and MR still miss, by grade and number of spots, from the saved predictions. The run was blocked by a permission rule, so it was not done. The figures in section 5 are C-simple's, and B4's own misses should be counted before experiment 3 starts.
- The web work ran slightly over the 20-call target, at about 25 requests including small index lookups.
