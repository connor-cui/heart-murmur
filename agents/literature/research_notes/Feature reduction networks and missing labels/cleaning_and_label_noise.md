# Data cleaning, label noise and missing labels for small heart-sound datasets (CirCor focus)

Scope: what cleaning and label handling is worth doing for a 598-child CirCor four-spot cohort, with recipes and expected effect sizes. Searched 11 Dec 2026. Earlier project notes already cover inter-rater agreement in depth (`research_notes/Rare murmur class fixes/acoustic_definitions_and_label_reliability.md`) and dataset licences/overlap (`research_notes/CirCor papers gaps methods datasets/datasets_usable.md`); those findings are restated briefly and marked "(earlier notes)". "Snippet level" means only a search summary was seen, not the paper.

## 1. How noisy are CirCor murmur labels? Inter-rater agreement and known CirCor inconsistencies

### Takeaway
No study reports clinician agreement for murmur timing subclass, shape, pitch or quality. Coarser judgements agree only moderately (any murmur κ about 0.2-0.7; grade κ about 0.45), so fine attributes are probably noisier. CirCor has one murmur annotator and no reliability data. The project's own two-visit kappas (0.46-0.71) are the best available noise estimate. I found no published list of CirCor label errors; the documented quirks are structural (grade defaults, patient-level labels, campaign-specific quality reviewers).

### Cited Findings
- Murmur labels in CirCor came from "a single cardiac physiologist"; the Challenge authors write "We expect disagreements between annotators" and list this as a limitation. — [Reyna et al. 2023, PLOS Digit Health](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Signal quality and segmentation were reviewed by a different expert in each campaign (2014, 2015), while the murmur annotator was the same throughout. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- "Unknown" murmur status: "The presence or absence of murmurs was unclear for the annotator." 119 participants had recordings that did not meet quality standards and "were considered as unidentifiable (unknown) by the annotator." — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Grade I/VI is assigned when a murmur is barely audible or was "not recorded in all auscultation locations"; "In such cases, murmurs were classified by default as grade I/VI." The page gives no rule for "most audible location" when sites are missing. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The only documented erratum (v1.0.3) fixed a segmentation file: 50782_MV.tsv was replaced by 50782_MV_1.tsv and 50782_MV_2.tsv. No corrected murmur labels are listed for v1.0.0-1.0.3. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Some subjects attended both campaigns under different IDs (the "Additional ID" field); the official splits keep each subject on one side. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Attribute labels are patient-level and set at the most audible location. Guo et al. note there are "no recording level murmur annotations". In their worst errors, segments "do not show consistent murmur timing and shape information with the patient level labelling (holosystolic vs early-systolic, plateau vs decrescendo)". — [Guo, Davenport & Peng 2022, arXiv 2204.07420](https://arxiv.org/pdf/2204.07420) (earlier notes)
- Clinician agreement, coarse judgements only: any systolic murmur κ = 0.19, loud murmur at 2nd right intercostal space κ = 0.45 ([Etchells et al. 1998, PMC1500900](https://pmc.ncbi.nlm.nih.gov/articles/PMC1500900)); intrarater on any murmur median κ 0.64, agreement with reference median κ 0.67, driven by murmur intensity ([Andersen et al. 2022, Scand J Prim Health Care](https://informahealthcare.com/doi/abs/10.1080/02813432.2022.2159204), abstract level); family physicians vs paediatric cardiologist on innocent vs pathological κ = 0.679 ([PMC3275982](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3275982/), snippet level). All (earlier notes).
- Canine murmur grade, three veterinary cardiologists: inter-rater Krippendorff α = 0.46, intra-rater 0.55-0.71. After removing poor-quality and highly discordant recordings, α rose to 0.68 inter. Training on majority-vote labels instead of single-clinician labels raised XGBoost sensitivity for "mild" from 37.7% to 91.0% (pilot, no cross-validation). — [Bisgin et al. 2025, arXiv 2507.05950](https://arxiv.org/html/2507.05950) (earlier notes)
- Project's own label-stability check, children recorded twice about a year apart (both visits four-spot, n 28-30): κ presence 0.81, grading 0.71, timing 0.66, shape 0.55, quality 0.57, pitch 0.46. — project file `results/tables/diagnostics/overnight/common/label_stability.csv` (earlier notes; mixes true change between visits with annotator noise)

### Inferences
- Pitch (κ 0.46) and shape (0.55) are the attributes most likely to have noise near the decision boundary. Treat errors there as partly label noise, not only model failure.
- The canine result suggests the size of the prize: cleaner labels changed per-class sensitivity by tens of points, far more than typical model tweaks. But that gain came from extra annotators, which this project cannot get. Algorithmic cleaning only approximates it.
- The grade-default rule means "Soft" (grade I) partly encodes "not all sites recorded". In the four-spot cohort this matters less, but children with fewer spots should not be pooled into grade analyses without a flag.

### Gaps
- No published audit of CirCor label inconsistencies was found: murmur locations listed for sites with no recording, timing/shape conflicts, Unknown children with attribute fields. The project can check these directly from the .txt headers. I found no source to cite.
- No auscultation-vs-echo agreement data for murmur attributes (timing, shape, pitch, quality) was found.

## 2. Label-noise methods at n ≈ 600 with rare classes: confident learning, label smoothing, robust losses, co-teaching

### Takeaway
Confident learning (cleanlab) is the most practical tool here, used to **flag and review**, not to delete. It needs out-of-fold probabilities and has a `min_examples_per_class` guard. The main risk is well documented: under class imbalance, loss- or confidence-based noise detectors mistake clean rare-class examples for noise. Robust losses (GCE, SCE) and co-teaching were developed and tested on large image sets with synthetic noise. I found no evidence they help at n ≈ 600.

### Cited Findings
- Confident learning assumes class-conditional noise. It estimates the joint distribution of given and true labels by "counting with probabilistic thresholds", then prunes and ranks. It beat seven noisy-label methods on CIFAR and found 645 ImageNet "missile" images labelled as "projectile". Cleaning before training "moderately" improved ResNet accuracy. — [Northcutt, Jiang & Chuang, JAIR 2021, arXiv 1911.00068](https://arxiv.org/abs/1911.00068) (abstract level)
- cleanlab `find_label_issues`: results "are most accurate when they are computed based on out-of-sample pred_probs" (cross-validation). Default `filter_by='prune_by_noise_rate'`. Other options include `'prune_by_class'`, `'both'`, `'confident_learning'`, `'predicted_neq_given'`, `'low_self_confidence'` and `'low_normalized_margin'`. `min_examples_per_class` (default 1) "is useful to avoid deleting too much data from one class when pruning noisy examples in datasets with rare classes". `return_indices_ranked_by` (`'self_confidence'`, `'normalized_margin'`, `'confidence_weighted_entropy'`) gives a severity-ranked list. — [cleanlab docs, filter](https://docs.cleanlab.ai/stable/cleanlab/filter.html)
- Imbalance conflict: under heavy imbalance the small-loss rule marks clean minority or hard samples as noisy (medical-imaging context) ([arXiv 2407.05973](https://www.arxiv.org/pdf/2407.05973), snippet level). Networks "cannot distinguish correctly-labeled and mislabeled examples on tail classes" ([arXiv 2108.11569](https://arxiv.org/pdf/2108.11569), snippet level). High-loss examples are favoured for imbalance while small-loss examples are favoured for noise, so the goals conflict ([Song et al. survey, arXiv 2007.08199](https://arxiv.org/pdf/2007.08199), snippet level).
- Proposed fixes use distance to class centroids or prototypes instead of loss ([IJCAI 2023](https://ijcai.org/proceedings/2023/434.md); [arXiv 2108.11569](https://arxiv.org/pdf/2108.11569)). One tabular method, Robust-GBDT, puts a nonconvex loss into gradient boosting for joint noise and imbalance ([arXiv 2310.05067](https://arxiv.org/pdf/2310.05067)). All snippet level.
- On medical images, confident-learning variants "prioritize precision at significant expense to recall" in label-error detection: they flag few examples, and most flags are real errors. — [arXiv 2309.06961](https://arxiv.org/html/2309.06961v2) (snippet level; attribution to this exact paper not verified)
- Generalized cross-entropy (GCE) loss is (1 − p_y^q)/q. It equals CE in the limit q→0 (since (1 − p^q)/q → −ln p) and MAE up to a constant at q = 1; the paper's default is q = 0.7. A secondary snippet states the limits the other way round, which is wrong by this algebra; the q = 0.7 default is from memory and not re-verified. It was tested on CIFAR-10/100 and Fashion-MNIST with synthetic noise. — [Zhang & Sabuncu, NeurIPS 2018](https://papers.nips.cc/paper/2018/hash/f2925f97bc13ad2852a7a551802feea0-Abstract.html); [arXiv 1805.07836](https://arxiv.org/pdf/1805.07836) (abstract level)
- Symmetric cross-entropy adds a reverse-CE term to CE. The authors argue CE overfits noisy labels on easy classes and under-learns hard classes. Commonly used weights are α = 0.1, β = 1.0. — [Wang et al. 2019, arXiv 1908.06112](https://arxiv.org/pdf/1908.06112) (abstract/snippet level)
- On noisy PhysioNet 2016 recordings, a segmental CNN *trained on noisy segments* reached 87.5% vs 84.6% for the baseline, an example where keeping noisy data helped. — [Kui et al., arXiv 1612.01943](https://arxiv.org/pdf/1612.01943) (snippet level)

### Inferences
- **Recipe (flag-and-review, per task):** (1) Get out-of-fold probabilities from the existing child-grouped CV, repeated over several seeds and averaged. (2) Run `find_label_issues(labels, pred_probs, filter_by='both', min_examples_per_class=<about 80% of the class size or at least 10>, return_indices_ranked_by='self_confidence')`. (3) Report the flag count per class. Listen to or plot only the top 10-20 flags. (4) **Do not drop any flag from a class with fewer than about 40 children** (mid-systolic, plateau and blowing in this cohort). Down-weight instead (e.g. weight 0.5), or leave as is and report. (5) Compare per-class recall with and without the down-weights inside the same outer CV, never by re-scoring on cleaned test labels. Cleaning test labels inflates scores.
- **Expected effect:** small and uncertain. At n ≈ 600 with label κ around 0.5-0.7, many flags will be true ambiguity rather than error. A realistic expectation is ≤ 0.01-0.03 macro recall, within the CV noise band the project already measured. The main value is the error-analysis exhibit, such as "N children flagged as likely Normal-vs-Soft confusions".
- **Label smoothing** (e.g. ε 0.05-0.1 on murmur attribute targets) is the cheapest robust option for neural models. For LDA, logistic or tree models, the analogue is class-weight tempering or soft targets. Expect little change in ranking metrics. It may help calibration, which the project noted was biased.
- **GCE/SCE/co-teaching:** low priority. They were designed for deep nets on tens of thousands of images with 20-80% synthetic noise. Co-teaching's small-loss selection is exactly the mechanism shown to discard rare-class examples.
- A **leakage-free check** that cleaning helps: flag on the training folds only, then evaluate on untouched test folds.

### Gaps
- No study was found that applies confident learning, GCE, SCE or co-teaching to CirCor or any PCG murmur-attribute task.
- No published effect size was found for label cleaning at n < 1,000 with classes under 20 examples.
- I did not retrieve the co-teaching paper (Han et al. 2018) or label-smoothing-under-noise papers (Lukasik et al. 2020) this session, so I make no specific claims about their results.

## 3. "Unknown" murmur status and missing attribute labels

### Takeaway
In CirCor, "Unknown" means the annotator could not decide, and is tied to poor recording quality. Challenge teams treated it as a third class, often detected by quality features. For attribute models (which need murmur-present children), the defensible options are: drop it (the current practice), or use Unknown children only in unsupervised or semi-supervised losses or as a quality-detector training signal. Never assign them pseudo-labels for the test set.

### Cited Findings
- The Challenge metric weighted Unknown 3× relative to Absent (Present 5×), to reflect "the difficulty and importance of indicating when the recordings are not adequate for diagnosis". Unknown counts as a referral outcome in pre-screening. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Team PathToMyHeart (4th on murmur, weighted accuracy 0.771) split the task into two binary problems: present vs unknown-or-absent, and unknown vs present-or-absent. Missing demographics were mean-imputed. — [Walker et al., arXiv 2305.16691](https://arxiv.org/pdf/2305.16691v1) (full text extracted)
- Team "Murmur Mia!" assumed Unknown labels relate to poor-quality recordings. They used audio-quality features in a dedicated Unknown detector, applied first, and called a patient Unknown only above about 90% confidence. — [PhysioNet Challenge 2022 papers index](https://physionet.org/content/challenge-2022/1.0.0/papers/) (search snippet level; the exact paper was not opened)
- Voting ensembles of top entries gave murmur weighted accuracy 0.790 and 0.789 vs 0.780 for the best single entry, which is not significant. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- **For attribute tasks:** keep dropping Unknown children from the supervised target. They have no attribute labels, and their murmur status is undefined.
- **Ways to use them:** (a) as negative-quality examples to train or validate a recording-quality score (section 4); (b) in self-supervised or contrastive pretraining of the encoder, where no labels are needed; (c) as a sensitivity analysis, scoring them with the final model and reporting the fraction predicted as murmur. Treating Unknown as "absent" would inject label noise, because by definition the annotator could not tell.
- **Missing attribute fields among murmur-present children** (e.g., a child with timing but no shape): use per-task masking of the loss (a multi-task loss with a mask), which is equivalent to the current per-task drop for separate models. Partial-label learning fits only when the candidate set is known (e.g., "systolic, timing unrecorded" means any systolic timing class). CirCor does not provide candidate sets, so it adds complexity for little gain.
- Report the count of Unknown and missing-attribute children excluded per task in the methods table.

### Gaps
- The number of Unknown children in the public 942 was not re-verified this session (it is in the .csv; Challenge Tables 1-2 were not reproduced in the fetched text).
- No study was found that tests semi-supervised use of CirCor Unknown children for attribute prediction.

## 4. Recording quality: PCG signal-quality indices and whether filtering helps

### Takeaway
PCG quality indices are mature as quality classifiers (about 90-94% binary accuracy). The standard features are kurtosis, band energy ratios, envelope and autocorrelation periodicity, and degree of periodicity. **No paper found shows that quality filtering improves downstream murmur classification**, and one PhysioNet result shows training on noisy data helping. Quality is best used as a down-weight, a covariate, or a stratification variable for error analysis, not as a hard exclusion.

### Cited Findings
- Tang et al. 2021 use ten features: kurtosis; band energy ratios at 24-144, 144-200 and 200-500 Hz; envelope SD; envelope sample entropy; maximum autocorrelation peak at 0.3-2.0 s lag; autocorrelation kurtosis; autocorrelation sample entropy; and degree of periodicity. Preprocessing: resample to 1 kHz, 2 Hz high-pass, exclude recordings under 6 s. Binary SVM accuracy is 94.3 ± 0.7% (90% training data) or 90.5% (10% training); degree of periodicity alone gives 73.1%; three-class accuracy is 85.7%. Good vs excellent was hard to separate, partly due to annotator disagreement. **No downstream classification test.** No numeric reject cut-off is given. — [Tang et al. 2021, BioMed Res Int, PMC7929673](https://pmc.ncbi.nlm.nih.gov/articles/PMC7929673)
- Other quality methods reviewed there: cepstral distance, cycle quality, Springer et al.'s nine indices, Zabihi's 18 features with an ensemble, and Mubarak's time-domain features (zero-crossing ratio above 0.3 flags noise). — [Tang et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7929673)
- Springer/Brennan et al. 2016 define nine signal-quality indices for mobile-phone heart sounds, with logistic regression for binary quality. — [Automated signal quality assessment of mobile phone-recorded heart sound signals, J Med Eng Technol 2016](https://informahealthcare.com/doi/ref/10.1080/03091902.2016.1213902) (snippet level)
- In PhysioNet 2016, about 11% of training and 16% of test recordings were labelled "unsure" ("too noisy to make a decision; retake the recording"). The scoring let uncertain outputs on noisy recordings count toward sensitivity or specificity, rewarding abstention on bad audio. — [Liu et al. 2016, PMC7199391](https://pmc.ncbi.nlm.nih.gov/articles/PMC7199391) (counts estimated from table percentages); [PhysioNet Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/)
- CirCor segmentation labels exist only for segments judged "high quality and representative"; label 0 marks unannotated segments. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The Challenge organisers left background noise and high paediatric heart rates in the data and did not enumerate or fix them. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Training on noisy segments helped one PhysioNet 2016 CNN (87.5% vs 84.6%). — [arXiv 1612.01943](https://arxiv.org/pdf/1612.01943) (snippet level)

### Inferences
- **Free quality proxy in CirCor:** the fraction of each recording labelled 0 in the expert .tsv. This is a curated "unusable segment" mask. Use it (a) to weight recordings when averaging repeats per spot, and (b) to restrict beat-level features to annotated beats, which the expert-marks pipeline may already do.
- **Recipe for a per-recording SQI** (cheap, no new labels): compute kurtosis, the maximum autocorrelation peak at 0.3-2.0 s lag on the envelope, and the 24-144 / 200-500 Hz band ratio. Then (1) correlate with the 0-label fraction to sanity-check; (2) use a weighted mean over repeats per spot with weight = SQI rank, instead of a plain mean; (3) **report per-class recall by SQI tertile**. If soft-murmur errors concentrate in the lowest tertile, that is evidence for a quality explanation of the soft-murmur and Normal-leak failures.
- **Hard exclusion:** only for clear failures (flat or clipped segments, recordings under about 5 s after trimming). Do not exclude whole children: in a 598-child cohort with 12 mid-systolic children, losing even one rare-class child costs more than the noise it removes.
- **Clipping (~1% of outside data):** detect samples within about 0.1% of full scale in runs of 3 or more. Mask those frames from spectral features, or drop clips where more than 1% of samples are clipped. Stereo files: take a single channel, or the mean if the channels are highly correlated (check the correlation first, since a pair could be two different sensors).
- **Friction, crying and speech:** typical cues are broadband energy above about 500-800 Hz and loss of periodicity (low autocorrelation peak). Frame-level masking with a periodicity or energy-outlier rule is the usual approach. This is unsourced here; see Gaps.
- **Expected effect:** quality weighting of repeats is likely ≤ 0.01-0.02 macro recall. The diagnostic (errors by SQI tertile) is more valuable than the gain.

### Gaps
- No paper found compares murmur (presence or attribute) classification with vs without quality filtering on the same split. Tang et al. explicitly leave it untested.
- No sourced method was found specifically for crying or speech removal in paediatric PCG, or for stethoscope-friction detection. Clipping-handling conventions for PCG were not found either.
- Brennan/Springer 2016's nine indices were not read in full.

## 5. Detecting bad heartbeat segmentations

### Takeaway
Segmenters (HSMM, or a trained finder) carry duration priors that fail on tachycardia and arrhythmia, both common in young children. Sanity rules based on CirCor's own systole-duration distribution, beat counts, and agreement between finders are the practical detector. No published standard rejection rule was found.

### Cited Findings
- In the public CirCor set, S1-start to systole-end ranged 0.095-1.32 s, with mean 0.256 s and median 0.259 s. — [Guo et al. 2022, arXiv 2204.07420](https://arxiv.org/pdf/2204.07420) (earlier notes)
- HSMM methods (Schmidt; Springer's LR-HSMM) build in duration densities. Their dependence on prior state durations makes them "prone to false negatives during arrhythmia, particularly for tachycardia and bradycardia". — [Temporal-Framing Adaptive Network, arXiv 2005.04426](https://arxiv.org/pdf/2005.04426) (snippet level); [Springer LR-HSMM paper](https://moody-challenge.physionet.org/2022/refs/LR_HSMM_Segmentation_IEEE_Springer_Tarassenko_Clifford.pdf)
- CirCor segmentations came from voting between three published algorithms, followed by expert review and manual correction where the expert disagreed. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- PhysioNet 2016 reference segmentations were produced by Springer's algorithm, then each beat was manually reviewed and corrected. — [Liu et al. 2016, PMC7199391](https://pmc.ncbi.nlm.nih.gov/articles/PMC7199391)

### Inferences
- **Recipe (per recording, for the trained finder):** flag if (a) fewer than about 5 complete cycles; (b) median systole outside the 1st-99th percentile of the expert-marked CirCor distribution, roughly 0.12-0.40 s (compute the exact bounds from the .tsv files); (c) systole/diastole ratio above about 1.0 at heart rates under 150 bpm, since diastole normally exceeds systole except at very high rates; (d) beat-to-beat interval coefficient of variation above about 0.25; (e) disagreement with expert marks above some tolerance on the training children, which gives a calibration set for the rule.
- **What to do with a flag:** fall back to unsegmented or fixed-window features for that recording, or down-weight it. Do not drop the child. Report the flag rate by murmur class: if holosystolic or loud children are flagged more often, the murmur itself is breaking S1/S2 detection, which is a known failure mode.
- The gap between expert-marks and trained-finder scores already in the project (mean ROC AUC 0.873 vs 0.890 vs 0.776, from earlier notes) gives an upper bound on how much segmentation quality matters.

### Gaps
- No published numeric rejection rule for PCG segmentations was found. The thresholds above are my suggestions, not sourced values.

## 6. Missing chest spots and missing labels at the child level

### Takeaway
Challenge entries mostly aggregated whatever recordings existed per patient (averaging, or any-positive voting), with imputation for missing demographics. The 598-child four-spot cohort avoids missing spots by design. For the 344 excluded children, the options are masked pooling (mean or attention over available spots plus a missing-indicator) or per-spot models. Grade labels for children with missing spots are confounded by the I/VI default rule.

### Cited Findings
- "The choice of locations, the number of recordings at each location, and the duration of the PCGs varied between patients." The Challenge paper does not prescribe an aggregation rule. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- PathToMyHeart averaged over a patient's log-mel spectrograms (all recordings) before thresholding, and mean-imputed missing demographic values. — [Walker et al., arXiv 2305.16691](https://arxiv.org/pdf/2305.16691v1)
- Repeated recordings at one spot are sequential and not time-synchronised, named ABCDE_XY_n.wav. Durations range from 4.8 to 80.4 s (mean 22.9 ± 7.4 s). — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Missing locations default murmur grade to I/VI. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)

### Inferences
- **Recipe to extend beyond four-spot children** (if ever wanted): per-spot feature vector, plus a 4-bit availability mask, then mean or max pooling over available spots only, with the mask appended as features. Grade is the exception: exclude children with missing spots from grade training, or add the mask as a covariate, because of the default rule.
- Zero-imputation of a missing spot without an indicator teaches the model that "silent" means "normal", which is a plausible route for Normal leaking into soft classes in mixed cohorts.
- The four-spot restriction is itself a selection step. State it, and if feasible test the final model on the excluded children as a robustness check.

### Gaps
- I did not find a systematic survey of how the 2022 Challenge teams handled missing locations (masking vs imputation vs ignoring). Only the PathToMyHeart text was read.

## 7. Harmonising outside datasets: sample rates, normalisation, duplicates, leakage

### Takeaway
**PhysioNet 2016 does not contain DigiScope recordings.** Its nine source databases are from the USA, Denmark, Greece, Iran, France and China. PASCAL Set B is DigiScope (Recife) but dates from 2011, before CirCor's 2014-15 campaigns, so it cannot hold CirCor recordings, although it may share the device, region and team. The one confirmed internal leak is that PhysioNet 2016's validation set is a copy of about 300 training records. The CirCor-derived corpora (CaReSound and others) are not independent. Resample everything to a common rate and band-limit features to ≤ 1 kHz (below PhysioNet's 2 kHz Nyquist limit). Dataset identity is easy to learn from spectra, so per-dataset normalisation and dataset-held-out checks matter.

### Cited Findings
- PhysioNet 2016 sources: MITHSDB (MIT, USA; Welch Allyn Meditron; 44.1 kHz), AADHSDB (Aalborg, Denmark; Littmann E4000; 4 kHz), AUTHHSDB (Thessaloniki, Greece; 4 kHz), TUTHSDB (K.N. Toosi, Iran; **Littmann 3200**, 4 kHz), UHAHSDB (Haute Alsace, France; 8 kHz), DLUTHSDB (Dalian, China), SUAHSDB and SUFHSDB (Shiraz, Iran), SSHHSDB (Skejby, Denmark). None from DigiScope, Portugal or Brazil. — [Liu et al. 2016, PMC7199391](https://pmc.ncbi.nlm.nih.gov/articles/PMC7199391)
- PhysioNet 2016 recordings were all resampled to 2,000 Hz. The validation set is "a copy of 300 records from the training set". — [PhysioNet Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/)
- A 2026 audit found all 301 official validation recordings inside the training release and used content-hashed partitions to group identical recordings before splitting. — [arXiv 2611.22556](https://arxiv.org/pdf/2611.22556) (snippet level)
- PhysioNet 2016 sub-datasets can be identified with 98% accuracy from spectral features, mainly due to recording sensors. — CEUR 2020 paper (search snippet; exact URL not retrieved, cited via [search results listing PMC7199391 and related](https://pmc.ncbi.nlm.nih.gov/articles/PMC7199391)). **Uncertain attribution.**
- PASCAL Set B: DigiScope, clinical unit in Recife; organisers include the Coimbra (CirCor) team. It predates CirCor's 2014-15 campaigns, so no CirCor recording overlap is possible. — [datasets_usable.md](../CirCor%20papers%20gaps%20methods%20datasets/datasets_usable.md) citing [Bentley PASCAL page](http://www.peterjbentley.com/heartchallenge/index.html) and [Han et al., CinC 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf) (earlier notes)
- CaReSound, StethoLM and CaReAQA murmur content is rebuilt from CirCor and is not independent. — [CaReSound on HF](https://huggingface.co/datasets/tsnngw/CaReSound) (earlier notes)
- General audio datasets contain exact duplicates, reprocessed copies and partial overlaps across splits. — [Data leakage in cross-modal retrieval, arXiv 2302.12258](https://arxiv.org/pdf/2302.12258) (snippet level)
- Quality work commonly resamples to 1 kHz and high-passes at 2 Hz before feature extraction. — [Tang et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7929673)

### Inferences
- **Sample rate recipe:** resample all sources to 4 kHz (CirCor native) for storage. Compute shared features on a ≤ 1 kHz band (e.g. 25-800 Hz or 25-1,000 Hz). PhysioNet 2016 has no content above 1 kHz, so any feature using 1-2 kHz becomes a dataset identifier. Use the same anti-alias filter (e.g. polyphase `resample_poly`) for every source.
- **Normalisation:** per-recording amplitude normalisation (e.g. divide by the 99th-percentile absolute value, robust to clipping spikes), then per-dataset z-scoring of features. Or keep the source as a covariate and check a "which-dataset" probe classifier: if it is near 100%, domain cues dominate.
- **Duplicate and leakage recipe:** (1) exact duplicates by hash of the decoded float waveform, not the file bytes; (2) near-duplicates by cross-correlating 2-3 s envelope snippets, or by cosine similarity of log-mel embeddings above 0.98, run *across* datasets, including CirCor vs PASCAL B and CirCor vs Yaseen; (3) group detected duplicates into one cluster before any split; (4) never use both PhysioNet 2016 training and validation folders as separate data.
- **CirCor inside outside datasets:** no evidence that ZCHSound, PhysioNet 2016, BMD-HS or Yaseen contain CirCor audio. PASCAL B is ruled out by date. Only the derived LLM corpora definitely contain CirCor. A quick embedding-similarity scan against CirCor would close this empirically.

### Gaps
- No published duplicate audit of Yaseen 2018 or ZCHSound was found. Yaseen's clips come from compiled teaching sources (earlier notes), so duplicates are plausible but unverified.
- The CEUR 2020 "98% sub-dataset detection" paper's URL and authors were not retrieved.
- No study was found that quantifies how much per-dataset normalisation helps cross-dataset murmur transfer from PhysioNet 2016 to CirCor.
