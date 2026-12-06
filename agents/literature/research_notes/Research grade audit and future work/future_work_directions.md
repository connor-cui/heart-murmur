# Future-work directions for pediatric murmur characterization (CirCor v1.0.3, CPU laptop)

Scope note: 2023-2026 literature, searched 2026-12-06. Two earlier project reports were read first and are not repeated here except to mark ideas as "already covered/tested": `reports/Murmur methodology overhaul options.md` (cycle-synchronous representation, small 4 kHz CNN, spot-level audibility and grade decomposition, frozen-encoder weaknesses, SSL/mean-teacher, ordinal/long-tail losses rated as tweaks) and `reports/Murmur method grid overnight search.md` (factorial grid, logit adjustment, soft gate, voting, MIL pooling, encoders as controls, winner's-curse measurement, label-stability check on the 140 repeat-campaign children). Where a finding below comes from those reports, the original URL they cite is given. "Shown" = a reported result. "Speculation" = stated future work or my inference.

## 1. What future work do 2023-2026 heart-sound / murmur papers and reviews name?

### Takeaway
The named future-work items cluster into six themes: external/multi-device validation, uncertainty communication for hard classes (pitch, rare shape/timing), hierarchical and task-weighted multi-task learning, heart-sound foundation models (none is public yet), audio-language models, and explainability with clinician-facing evaluation. Almost all of these are stated as aspirations, and the closest paper to this project (Nogueira et al., the only all-five-attribute multi-spot CirCor study) names uncertainty-aware losses, hierarchical attribute relations and external validation as its next steps.

### Cited Findings
**The direct comparator's own future work (Nogueira et al. 2026, five-attribute multi-spot CirCor)**
- Stated limitations: single dataset (735 four-spot patients from all 1,568 CirCor patients); severe imbalance (decrescendo has only 13 patients); the maximum-severity late-fusion rule may amplify spot-level false positives; no single best configuration (best model family and MFCC count vary by attribute); the multi-output model weights all task losses equally and ignores hierarchical relations (timing with shape, grade with quality). — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Stated future work: refine shared multi-task representations; add class-aware and uncertainty-aware losses and task-dependent loss weights; model hierarchical relationships among attributes; validate externally; focus on pitch and the rarest shape/timing classes by improving sensitivity *or communicating uncertainty to clinicians*. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- The paper does not address inter-rater agreement, label noise or foundation models at all. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)

**Foundation models**
- An EMBC 2025 benchmark of off-the-shelf audio foundation models on heart and lung tasks (including CirCor murmur) found general-purpose audio models beat a respiratory-specific model, and states that no heart-sound foundation model is publicly available. — [arXiv 2504.18004](https://arxiv.org/html/2504.18004); [EMBC 2025 DOI](https://doi.org/10.1109/embc58623.2025.11254427)
- Frozen encoders on CirCor murmur detection: M2D 0.737 / AST 0.604 / BYOL-A 0.618 / BEATs 0.381 weighted accuracy; authors judge fine-tuning necessary for noisy data like CirCor. — [arXiv 2504.18004](https://arxiv.org/html/2504.18004) (already in overhaul report)
- Apple's heart-rate-from-auscultation study found pretrained acoustic models (including an in-house CLAP model, ViT-B ~86M parameters, ~3M audio clips) encode heart-sound information despite domain mismatch; its future work lists testing on pathological conditions, comparing with HeAR and other bioacoustic models, and pruning/distillation for lighter models. — [arXiv 2505.20745](https://arxiv.org/html/2505.20745v1)
- HeAR (Google) is a masked-autoencoder transformer on 2 s clips; its benchmark is 33 tasks across 6 datasets (health acoustic events, cough, spirometry), none cardiac. Weights are downloadable from Hugging Face, with a PyTorch version. — [arXiv 2403.02522](https://arxiv.org/abs/2403.02522); [HeAR model card](https://developers.google.com/health-ai-developer-foundations/hear/model-card). Use is governed by custom Health AI Developer Foundations terms (per the overhaul report's reading of the model card).
- Linear probes of Audio-MAE and OPERA-CT on CirCor reach macro-AUROC ~0.67 vs 0.744-0.757 fine-tuned and 0.841 with continued pretraining plus fine-tuning (GPU). — [Biermann et al., CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf) (already covered)
- CardioSSL (NeurIPS 2026): SSL methods 0.938-0.954 AUROC in-distribution but 0.49-0.52 on CirCor transfer; SSL helped only at 10% labels. — [NeurIPS 2026](https://neurips.cc/virtual/2026/162724) (already covered)

**Audio-language models (CLAP-style / audio-LLMs)**
- AcuLa post-trains audio encoders by contrastive alignment with a medical language model, using ~100,000 *synthetic* auscultation reports generated from clip metadata. — [arXiv 2512.04847](https://arxiv.org/html/2512.04847v2)
- StethoLM, described as the first audio-language model for cardiopulmonary auscultation (TMLR), is trained on 77,027 instruction-response pairs synthesized from 16,125 labelled recordings. — [arXiv 2603.00355](https://arxiv.org/abs/2603.00355)
- A multi-site auscultation QA model aligns several auscultation sites to a frozen LLM via gated cross-attention: 42.6% Contains-Match (+7.75 points) and 0.865 macro-F1 on the CaReSound benchmark. — [arXiv 2603.13362](https://arxiv.org/abs/2603.13362)
- LoRA-tuned Qwen2-Audio on CirCor features reports near-perfect accuracy on four systolic attributes but 33.4% on grading; its split/metric make the numbers hard to interpret. — [arXiv 2501.13884](https://arxiv.org/html/2501.13884) (already covered)

**Reviews**
- A 2026 systematic review of ML for PCG classification (Computer Methods in Biomechanics and Biomedical Engineering) recommends larger datasets from different devices, ethnic groups and clinical conditions (since models do well on PhysioNet/CirCor benchmarks), real-time processing and interpretable outputs. Full text was not accessible (HTTP 403); this is from the search snippet only. — [Taylor & Francis 2026](https://www.tandfonline.com/doi/full/10.1080/10255842.2026.2690183)

**Uncertainty / abstention**
- De Simone et al. (CirCor, presence only): MC-dropout confidence filtering removed ~20% of test segments (no patients) and raised patient-level recall of a 23k-parameter CNN from 79.80% to 82.83% (accuracy 91.18% to 91.40%); for the 2.33M-parameter model recall *fell* 80.81% to 75.76%. Stated future work: external validation on other stethoscopes and wearables, edge deployment, and combining saliency with uncertainty for clinician feedback. The stated 60/30/10 split does not match the table counts. — [arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)
- A CinC 2022 entry flagged hard cases as "unknown" when uncertainty was high, to protect murmur sensitivity. — [CinC 2022-234](https://www.physionet.org/files/challenge-2022/1.0.0/papers/CinC2022-234.pdf)
- A parallel-attentive model with MC dropout and temperature scaling reports 79.8% weighted accuracy on CirCor presence. — [arXiv 2405.03953](https://arxiv.org/abs/2405.03953)
- No paper combining conformal prediction with murmur or heart-sound classification was found.

**Domain shift across devices / sites**
- A CinC 2026 preprint reports a heart-sound pulmonary-hypertension model whose AUC fell from 0.89 to 0.48 across datasets, attributed to sensor/acquisition differences; authors conclude domain adaptation is needed. — [CinC 2026 preprint 99](https://cinc.org/2026/Program/accepted/99_Preprint.pdf)
- A Brazilian (ENIAC/SBC) paper argues murmur classifiers can learn device or environment textures (shortcut learning), recommends leave-one-group-out CV, and reports near-chance cross-site performance (snippet-level; not read in full). — [SBC ENIAC](https://sol.sbc.org.br/index.php/eniac/article/download/46867/46624/)
- CirCor itself was recorded with a single stethoscope model (Littmann 3200), so device shift cannot be studied within it. — [arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)
- Best CirCor-to-PhysioNet-2016 AUROC is 0.738 (presence/abnormality). — [Kutlu & Çolak 2026](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/jcm15208058&format=json&resultType=core) (already covered)

**Evaluation choices**
- "The Vote Hides the Failure" (NeurIPS 2026): in murmur detection under controlled noise, the aggregation rule changed robustness conclusions; majority-vote accuracy improved after noise-augmented training while individual window predictions did not; a training effect was significant under one accuracy metric but not another. — [NeurIPS 2026](https://neurips.cc/virtual/2026/162771)

**Explainability**
- An accepted CinC 2026 paper uses a hierarchical graph attention network (detect, then classify AS / MR / MVP) and turns attention weights into shape descriptors (e.g., a peak-to-mean "peakiness" ratio); it reports 100%/98% accuracy and says clinical validation is pending. — [CinC 2026 paper 181](https://cinc.org/2026/Program/accepted/181.html)
- Rohr et al.'s MIL model localises murmurs from weak labels and fuses hand-crafted interpretable features (CirCor weighted accuracy 0.714). — [PLOS Digital Health 2024](https://doaj.org/article/1673f0ed5d224b768b502a1b72f7b579)
- An attention-augmented CNN paper (Bioengineering 2025) checks whether attention focuses on clinically relevant regions and flags that variable segmentation quality affects reliability. — [MDPI Bioengineering 12(6):558](https://www.mdpi.com/2306-5354/12/6/558)

**Synthetic data**
- A 2026 diffusion-based heart-sound generator is evaluated with physiological metrics, classifiers and expert listening. — [arXiv 2606.02448](https://arxiv.org/pdf/2606.02448) (title/abstract only; not read in full)

### Inferences
- The field's own to-do list for attributes is short and mostly about *multi-task structure, uncertainty and external validation*. Multi-task coupling and presence gating are already tested in this project and did not help (overhaul and grid reports), so the open, untested items from Nogueira's list are uncertainty communication and hierarchical modelling of timing-shape / grade-quality relations.
- Foundation-model and audio-LLM work in 2025-2026 is moving fast but is almost entirely presence/disease-level and GPU-scale, often trained on synthetic text. None reports patient-grouped attribute results.

### Gaps
- Could not read the 2026 systematic review in full (403), so its full list of open problems is unknown.
- No OPERA model card or heart-sound evaluation of HeAR was found; HeAR's suitability for 4 kHz PCG is untested in the literature.
- No CinC 2025/2026 paper on murmur *attributes* under patient-grouped CV was found beyond those already in the earlier reports.

## 2. Which have shown gains specifically on murmur characteristics, not just presence?

### Takeaway
Very few. Shown attribute-level gains are limited to (a) representative/aligned segment selection (Nogueira), (b) patient-level rules that exploit CirCor's grading definition (Elola), and (c) label cleaning for murmur *intensity* in dogs. Foundation models, SSL, uncertainty, domain adaptation and audio-LLMs have no credible patient-grouped attribute evidence.

### Cited Findings
- Segment selection matters for attributes: in Nogueira, adding all minority-class segments without representative filtering dropped grading late-fusion UMS from 93.81% to 77.89%; S1-aligned clustering-selected segments beat random segments (p = 0.003). — [arXiv 2611.03654](https://arxiv.org/html/2611.03654); [arXiv 2608.21499](https://arxiv.org/html/2608.21499)
- Late fusion beat a multi-input CNN on every attribute by 7-16 UMS points (timing 86.52 vs 78.26; shape 86.47 vs 73.86; pitch 85.56 vs 76.11; grading 93.81 vs 78.16; quality 86.97 vs 80.00), and pitch was hardest across models. These use a non-public-overlapping cohort and selection on reported folds; the project's re-implementation on public data scored 0.456. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654); project overhaul report
- Elola's patient-level grading rule (soft whenever not all locations are available) added 6.7 UMS points in CV; CV 86.3 fell to 80.4 on the hidden test. — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2); [PubMed 37163396](https://pubmed.ncbi.nlm.nih.gov/37163396/) (already covered)
- Label-noise reduction on murmur *intensity* (canine MMVD, EMBC 2025): keeping the 70 of 140 recordings with expert consensus raised XGBoost sensitivity for mild murmurs from 37.71% to 90.98% (specificity 76.70% to 93.69%), moderate 30.23% to 55.81% (64.56% to 97.19%), loud/thrilling 58.28% to 95.09% (84.84% to 89.69%). — [arXiv 2507.05950](https://arxiv.org/abs/2507.05950)
- A veterinary study fine-tuning a network trained on human murmurs reached exact agreement with cardiologist grades in 57.0% of recordings, after collapsing Levine grades to 4 levels. — [PubMed 39431513](https://pubmed.ncbi.nlm.nih.gov/39431513/); [PMC11586535](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11586535/)
- No murmur-grading paper using ordinal regression or an ordinal loss was found; Elola and Nogueira treat grade as nominal soft/loud. — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385); [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Systolic-murmur "type" classification (AS/MR/MVP) papers report 96-100% accuracy, but these are valve-disease labels on other data, not CirCor attributes. — [CinC 2026 paper 181](https://cinc.org/2026/Program/accepted/181.html); [arXiv 2604.16563](https://arxiv.org/html/2604.16563v1)
- A 2025 Addis Ababa thesis (HMS-Net) reports 74.3-81.5% accuracy on CirCor characteristic tasks (metric is plain accuracy, protocol unknown). — [AAU thesis](https://etd.aau.edu.et/handle/123456789/5611)

### Inferences
- The canine result is the only quantitative evidence that label quality, not model choice, dominates intensity/grade performance. It comes from a tiny set (140 recordings) where half the data was discarded, so its effect size will not transfer, but its direction supports a ceiling analysis for CirCor.
- Every attribute "gain" that survived scrutiny in the earlier reports is about *what part of the signal is used* (aligned segments, spots) or *how the label is defined*, not about bigger models. This is consistent with the project's negative grid result.

### Gaps
- No inter-rater kappa for murmur timing, shape, pitch or quality was found in any population (human or veterinary). The closest is murmur presence: median kappa 0.67 (range 0.29-0.90) across physicians, intrarater ~0.64, on Tromsø-7 recordings. — [Andersen et al. 2022](https://informahealthcare.com/doi/abs/10.1080/02813432.2022.2159204)
- ST-CAG (2026, 95.00% three-class grading) remains paywalled; its split unit is unknown (from grid report).

## 3. Which give scientific value even if accuracy does not improve?

### Takeaway
The highest-value non-accuracy directions are: measuring the label ceiling (repeat-campaign stability and, if possible, a second rater), uncertainty/abstention curves for the hard classes, a physically interpretable low-dimensional descriptor model that explains *why* the simple model works, and a within-CirCor shortcut/domain test. Each fills a gap the literature explicitly leaves open (no attribute kappa, no conformal murmur work, clinician validation "pending", single-device data).

### Cited Findings
- Human agreement on even murmur presence is only moderate (median kappa 0.67), so part of the error on soft murmurs and pitch is probably irreducible. — [Andersen et al. 2022](https://informahealthcare.com/doi/abs/10.1080/02813432.2022.2159204)
- CirCor attributes come from a single annotator with no reported inter-rater agreement; Grade I/II is defined partly by audibility across locations. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [Oliveira et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Expert-consensus relabelling changed intensity results more than any algorithm change in the canine study. — [arXiv 2507.05950](https://arxiv.org/abs/2507.05950)
- Nogueira explicitly asks for uncertainty communication on pitch and rare classes. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654)
- Confidence-based selective classification can raise murmur sensitivity for small models but can hurt large ones (recall 80.81% to 75.76%). — [arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)
- Attention-derived shape descriptors ("peakiness") are proposed as clinician-readable outputs but not validated with clinicians. — [CinC 2026 paper 181](https://cinc.org/2026/Program/accepted/181.html)
- Aggregation and metric choices can reverse robustness conclusions. — [NeurIPS 2026](https://neurips.cc/virtual/2026/162771)
- Fused heart-sound models can silently ignore one branch; branch deletion and untrained-control probes are proposed checks. — [arXiv 2611.22556](https://arxiv.org/abs/2611.22556) (already in grid report)
- Shortcut learning on device/environment texture is a documented risk; leave-one-group-out CV is the suggested probe. — [SBC ENIAC](https://sol.sbc.org.br/index.php/eniac/article/download/46867/46624/)

### Inferences
- **Label ceiling (speculation, but cheap):** The 140 children recorded in both CirCor campaigns allow a test-retest estimate of label stability per attribute. Caveat: if the same single annotator labelled both campaigns, this measures annotator consistency plus physiological change, not inter-rater agreement, so it is an upper bound on agreement, not a kappa between experts. Comparing model-vs-label agreement with label-vs-label agreement gives a "how close to the ceiling" statement that accuracy alone cannot.
- **Physics-aligned interpretability:** Each attribute has a physical correlate the phase-band features should capture: timing = onset/offset of systolic energy relative to S1/S2; shape = position of the envelope peak and slope sign; pitch = systolic spectral centroid/bandwidth; quality = spectral flatness/harmonicity; grade = amplitude relative to S1/S2 and spread across spots. A model restricted to ~10-25 named descriptors that matches C-simple within the MDD would show the 3,340-feature model's signal is physically meaningful; a large drop would show the opposite. Either outcome is reportable.
- **Failure analysis:** Confusion structure (e.g., are errors adjacent on the ordinal/temporal scale: early vs holosystolic, medium vs high pitch?), segmenter-error correlation with misclassification, and per-campaign and per-age error rates are all computable from saved predictions.
- **Uncertainty:** Risk-coverage curves and split-conformal prediction sets per attribute from existing out-of-fold probabilities would be, as far as found, the first conformal results for murmur characterization.

### Gaps
- No study validates any murmur-attribute explanation with clinicians.
- Whether CirCor's 2014 and 2015 campaigns differ in equipment or protocol enough to act as a "domain" was not verified here.

## 4. What would make a strong follow-up paper for a negative-result main finding?

### Takeaway
The strongest follow-up is not another model but an account of *why* nothing beats the simple model: a label-ceiling plus protocol-audit paper ("how much of published attribute performance is cohort, split and selection, and how much headroom do the labels allow?"). A second option is an uncertainty/abstention paper on the rare classes, which directly answers Nogueira's stated future work.

### Cited Findings
- Published attribute numbers are inflated by cohort (735 patients incl. non-public sets), fold-tuned selection, overlapping windows and oracle recording selection; a faithful public re-implementation scored 0.456 vs reported 85-94 UMS. — [arXiv 2611.03654](https://arxiv.org/html/2611.03654); project overhaul report
- Fold-tuned CV overstates test performance (Elola 86.3 to 80.4). — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)
- Leakage is common across ML-based science (329 papers, 17 fields) and correcting it erased claimed ML advantages over logistic regression. — [Kapoor & Narayanan, arXiv 2207.07048](https://arxiv.org/abs/2207.07048)
- Evaluation choices can matter as much as models in murmur detection. — [NeurIPS 2026](https://neurips.cc/virtual/2026/162771)
- Augmented copies in test sets produced a 79.8% to 99.7% jump in a 2025 CirCor paper. — [PMC12523318](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12523318/fullTextXML) (already covered)
- Label cleaning, not model change, produced the largest intensity gains in the canine study. — [arXiv 2507.05950](https://arxiv.org/abs/2507.05950)

### Inferences
- **Paper A (recommended): "Protocol and label ceilings in murmur characterization."** Contents: (1) the specification curve and nested-vs-non-nested gap from the main grid; (2) a controlled protocol audit that re-scores the same simple model under each published shortcut (recording-level split, no Additional-ID grouping, overlapping windows, fold-tuned selection, oracle murmur-positive recordings) to show how many UMS points each adds; (3) the repeat-campaign label-stability ceiling; (4) error structure. This converts the negative result into a quantified explanation and needs no new data. Plausible venues: CinC (4-page format) or Physiological Measurement / PLOS Digital Health (speculation; check scope and deadlines).
- **Paper B: "Knowing when not to characterize."** Selective prediction and conformal sets per attribute, reporting at what coverage each attribute reaches clinically useful recall, with the rare classes (Mid timing n = 12, decrescendo/diamond n ~22-24) as the focus.
- **Paper C (needs a collaborator): blinded second-rater study** on a subset of murmur children to produce the first per-attribute inter-rater agreement for CirCor, then compare model-vs-rater with rater-vs-rater. Highest novelty, but depends on clinician access, and ISEF/human-participant review rules would need checking first.

### Gaps
- No published "negative-result" or protocol-audit paper on CirCor attributes was found, which supports novelty but means there is no template to compare against.
- Venue scope/deadlines for CinC 2027 and journals were not checked.

## 5. Which are realistic on a CPU laptop in days, not weeks?

### Takeaway
Everything that reuses saved out-of-fold probabilities or cached features (uncertainty/conformal, protocol audit, failure analysis, descriptor model, campaign-shift test, rule-aware grading) is feasible in hours to a few days. Foundation-model fine-tuning, continued SSL pretraining, audio-language models and diffusion augmentation are GPU-scale and should be dropped or kept to a single frozen-embedding control.

### Cited Findings
- Fine-tuning AST/OPERA-class models and continued pretraining needed GPUs (wav2vec2 continued pretraining took 24-31 h on two V100s). — [Panah et al., EUSIPCO 2023](https://eurasip.org/Proceedings/Eusipco/Eusipco2023/pdfs/0001010.pdf); [Biermann et al., CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf) (already covered)
- Audio-language models are trained on tens of thousands of instruction pairs or ~100k synthetic reports. — [arXiv 2603.00355](https://arxiv.org/abs/2603.00355); [arXiv 2512.04847](https://arxiv.org/html/2512.04847v2)
- Small heart-sound CNNs are tiny (23k parameters, 10M MACs) and CPU-trivial at inference. — [arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)
- HeAR weights are downloadable and run locally; it embeds 2 s clips. — [HeAR model card](https://developers.google.com/health-ai-developer-foundations/hear/model-card)
- The project's own frozen encoders (C-ast 0.555, CNN14 + AdaBN 0.500) lost to the handcrafted model. — project grid report

### Inferences
Ranked list (rank = expected scientific value per CPU-day for *this* project, given the negative main result). Effort estimates are mine.

| Rank | Direction | Evidence for it (shown vs speculative) | What it would test | CPU feasibility | Risk |
|---|---|---|---|---|---|
| 1 | Label-ceiling analysis: repeat-campaign (140 children) label stability per attribute; model-vs-label vs label-vs-label agreement | Shown: presence kappa 0.67 among physicians ([Andersen](https://informahealthcare.com/doi/abs/10.1080/02813432.2022.2159204)); label cleaning 37.71% to 90.98% mild-murmur sensitivity in dogs ([2507.05950](https://arxiv.org/abs/2507.05950)). No attribute kappa exists (gap) | Whether remaining error is irreducible label noise | Hours (counting and bootstrap) | Low compute risk; interpretive risk: same annotator and possible real physiological change between campaigns make it an upper bound, not a kappa |
| 2 | Protocol audit: re-score C-simple under each published shortcut (record split, no Additional-ID grouping, overlapping windows, fold-tuned selection, oracle positive recordings) | Shown: 0.456 vs 85-94 gap; CV-to-test drop 86.3 to 80.4 ([2209.13385](https://arxiv.org/pdf/2209.13385v2)); leakage literature ([2207.07048](https://arxiv.org/abs/2207.07048)) | How many UMS points each protocol choice adds | 1-2 days (existing pipeline, new split code) | Low; must avoid seeming to attack specific authors; frame as sensitivity analysis |
| 3 | Uncertainty and abstention: risk-coverage curves, split-conformal prediction sets per attribute, focused on pitch and rare classes | Shown (presence only): +3 points recall at ~20% segment rejection, but harmful for a large model ([2511.00966](https://arxiv.org/html/2511.00966v1)). Requested by Nogueira. No conformal murmur paper found | Whether the model can identify which children it characterizes reliably | Hours (saved OOF probabilities) | Low; conformal sets may be uninformatively large for n = 12 classes, which is itself a finding |
| 4 | Physics-aligned descriptor model + failure analysis (10-25 named descriptors per attribute; confusion adjacency; segmenter-error vs misclassification) | Speculative; nearest: attention "peakiness" descriptors ([CinC 2026-181](https://cinc.org/2026/Program/accepted/181.html)), MIL localisation ([Rohr](https://doaj.org/article/1673f0ed5d224b768b502a1b72f7b579)) | Whether the simple model's signal is physically meaningful and where it fails | 1-2 days | Low compute; risk that descriptors lose a lot of accuracy (still reportable) |
| 5 | Within-CirCor shortcut/domain test: leave-one-campaign-out (2014 vs 2015) and age-group shift | Shown elsewhere: AUC 0.89 to 0.48 across datasets ([CinC 2026-99](https://cinc.org/2026/Program/accepted/99_Preprint.pdf)); shortcut-learning LOGO argument ([SBC](https://sol.sbc.org.br/index.php/eniac/article/download/46867/46624/)) | Whether attribute models rely on campaign-specific acoustics | Hours | Medium: one device only, so not a true device-shift test; campaign class balance may differ and confound |
| 6 | Rule-aware grade decomposition + ordinal grading (spread head + loudness head; within-stratum 25 Soft vs 46 Loud test; cumulative-link or Frank-Hall) | Shown: Elola patient rule +6.7 UMS in CV; no ordinal PCG study found. Already proposed (overhaul #3); D30 audibility head had no effect | Whether any model estimates loudness beyond spread | Hours | Medium: n = 71 for the loudness test; grading is outside the primary endpoint |
| 7 | Hierarchical attribute relations (timing-shape, grade-quality), e.g., classifier chains on linear models | Speculative; Nogueira's stated future work. Project's neural hierarchy and presence gates did not help | Whether label dependencies reduce variance for rare classes | Hours | High chance of null; already partly tested |
| 8 | One frozen foundation-model control (HeAR, phase-pooled embeddings) | Weak: HeAR untested on heart; linear probes insufficient ([Biermann](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)); CardioSSL chance transfer; project's frozen encoders lost | Whether a health-audio FM adds anything over CNN14 | Likely hours to a day for extraction (not measured; model size not checked) | High null risk; user must accept HAI-DEF terms personally; 2 s windows vs 4 kHz PCG resampling issues |
| 9 | Mean-teacher / SSL pretraining of the 0.13M-parameter CNN on non-cohort CirCor audio | Presence-only evidence (murmur score 0.82, Luo 2024); already listed as D31/D43 rerun | Whether unlabelled audio helps a small trunk | 1-3 days CPU | High null risk; CNN already lost to linear model |
| — | Drop: fine-tuning AST/BEATs/AudioMAE/OPERA, continued SSL on transformers, CLAP/audio-LLM training (AcuLa, StethoLM), diffusion data synthesis, true cross-stethoscope adaptation | GPU-scale or no attribute-labelled second dataset exists | — | Weeks or infeasible | — |

- The common thread of ranks 1-5 is that they explain the negative result rather than chase the +0.018. They also map onto ISEF's "interpretation and limitations" criteria (from grid report) better than another accuracy attempt.
- Ranks 1-4 need no new data and can mostly be written from saved predictions; ranks 1-3 together could form Paper A plus a section of Paper B within about a week of work (estimate).

### Gaps
- HeAR's parameter count and CPU embedding time were not checked; the cost in rank 8 is a guess.
- Whether the two CirCor campaigns were labelled by the same person and with the same protocol was not verified; this decides how rank 1 and rank 5 can be interpreted.
- No CPU timing exists for conformal or selective-prediction workflows on this pipeline, but these are post-hoc on saved probabilities and should be negligible.
