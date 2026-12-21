# Describing children's heart murmurs from four-site digital stethoscope recordings: a repeated, pre-declared evaluation on public screening data

## Introduction

Where pediatric cardiologists are scarce, a clinician with a stethoscope is often a child's only heart screen. Whether a murmur needs referral depends on its timing, shape, pitch and quality, yet most machine-learning work on children's murmurs reports only whether one is present. I trained models to describe all four from recordings at four chest sites, using the public CirCor DigiScope data from pediatric screening campaigns in north-east Brazil. Under a rule set in advance, a combined model (the average of a linear model and a multi-task neural network) beat the linear model on five cross-validation partitions and on a fresh sixth (+0.042 to +0.070; fresh partition +0.063, 95% CI 0.036 to 0.092) and detected murmurs with a mean AUROC of 0.963. These are internal estimates on 568 children with expert heartbeat marks; the model is a research prototype, not a medical device.

## Background

Congenital heart disease affects about 9.4 per 1,000 births [1] and caused about 261,000 deaths in 2017, mostly in low- and low-middle-income settings [2]. Low-income countries have 0.13 congenital cardiac surgeons per million children, against 8.68 in high-income countries [3]. In one north-east Brazilian state without pediatric cardiology facilities, recorded congenital heart disease rose from 4.09 to 11.62 per 1,000 live births once a telemedicine screening network began [4]. Most childhood murmurs are innocent, and referral guidance singles out holosystolic, harsh and diastolic murmurs [5], so a description tells a non-specialist more than a yes or no. The 2022 PhysioNet Challenge scored only murmur presence on CirCor, although timing, shape, pitch and quality were annotated [6–8]. One preprint describes them from a single five-fold run on a partly non-public cohort [9].

## Methods and datasets

*Data.* CirCor v1.0.3 [7] has 942 public records. The test cohort was the 598 records from 568 children with all four sites (120 with a murmur, 465 without, 13 unknown). One annotator labeled every murmur; missing labels stayed missing. Heartbeat phases came from the dataset's expert segmentation.

*Models.* The linear model uses 835 heartbeat-phase features per site and chooses among 17 linear setups in inner folds. The neural network also trains on the 344 partial-site records, pooling features over the recorded sites. Its six task heads share one 64-unit layer, each starts from a frozen class-weighted logistic regression, and a missing label adds no loss. The combined model averages the two models' class probabilities.

*Evaluation.* All fitting and tuning ran inside nested 5×4 cross-validation grouped by child. The main score was macro recall (the unweighted mean sensitivity used in [9]) averaged over timing, shape, pitch and quality; chance is 0.271. Contrasts used a paired, class-stratified child bootstrap with 2,000 resamples. The rule, committed to version control before the results: a change is better only if the 95% lower bound is above zero on all five partitions. The one change that passed was then tested on a fresh partition, declared before that partition existed. For reference, I rebuilt the published recipe from its description [9] (MFCC features and a tree classifier per site, class weighted). For murmur detection, the score was one minus the mean probability of Normal. Reporting follows TRIPOD+AI [10].

## Results

The combined model beat the linear model on all six partitions (Table 1), raising the mean main score from 0.637 to 0.692. It was the only one of 12 changes declared in that round to pass. On the fresh partition the largest gain was in shape (+0.102, 95% CI 0.035 to 0.176). With heartbeat marks from a trained finder instead of the annotators, the gain was smaller (+0.026 to +0.051) and one lower bound was −0.0005, so that version missed the rule. Against the rebuilt published recipe, the combined model gained +0.213 to +0.230 on the three partitions where both ran, mostly in classes the recipe rarely predicted, such as mid-systolic timing and low pitch (Figure 1). It detected murmurs with a mean AUROC of 0.963 (range 0.957 to 0.967); at an untuned threshold of 0.5, sensitivity averaged 0.92 and specificity 0.88. Each descriptor still labeled about 15% of murmur records Normal (linear model 17%), and recall for blowing murmurs was 0.40.

**Table 1.** Main score of each model, their paired difference and the combined model's detection AUROC, with 95% CIs.

| Partition | Linear | Combined | Difference [95% CI] | Detection AUROC [95% CI] |
|---|---|---|---|---|
| 1 | 0.644 | 0.687 | +0.042 [0.012, 0.074] | 0.965 [0.947, 0.982] |
| 2 | 0.633 | 0.689 | +0.055 [0.029, 0.081] | 0.964 [0.943, 0.982] |
| 3 | 0.637 | 0.685 | +0.048 [0.024, 0.072] | 0.958 [0.932, 0.979] |
| 4 | 0.645 | 0.700 | +0.055 [0.026, 0.085] | 0.967 [0.948, 0.983] |
| 5 | 0.625 | 0.696 | +0.070 [0.044, 0.099] | 0.957 [0.931, 0.977] |
| 6 (fresh) | 0.634 | 0.696 | +0.063 [0.036, 0.092] | 0.967 [0.949, 0.983] |

**Figure 1.** Recall per class for the rebuilt recipe (3 partitions), the linear model and the combined model (6 partitions).

## Conclusion

Averaging a linear model with a multi-task network improved murmur description on every partition tested with expert heartbeat marks. The limits are large: all six partitions reuse the same 568 children, so they show stability across splits, not performance on new children, devices or sites. There is no external test: the rest of CirCor is unreleased, and a published CirCor grading model lost about six points of mean sensitivity on its hidden test [11]. Models from this project also failed on 100 adults recorded with the same stethoscope model in Jordan (AUROC 0.405 for regurgitation). One annotator labeled the data, only 120 records have a murmur, many changes were tried on the same children, and auscultation misses defects that make no murmur. There has been no clinical validation; the next step is an external pediatric test set.

*Use of generative AI.* Claude Code (Anthropic, Claude Opus 5.5) wrote and ran most of the analysis code, proposed model variants, searched literature and drafted this text under my direction. I chose the question, approved each pre-declared experiment and checked every number and reference against the saved results.

## References

1. Liu Y, Chen S, Zühlke L, et al. Global birth prevalence of congenital heart defects 1970–2017: updated systematic review and meta-analysis of 260 studies. Int J Epidemiol. 2019;48(2):455–463. doi:10.1093/ije/dyz009
2. GBD 2017 Congenital Heart Disease Collaborators. Global, regional, and national burden of congenital heart disease, 1990–2017: a systematic analysis for the Global Burden of Disease Study 2017. Lancet Child Adolesc Health. 2020;4(3):185–200. doi:10.1016/S2352-4642(19)30402-X
3. Francis J, Peng E, Corno AF. Beyond borders: an appraisal of the global congenital cardiac surgery workforce. Transl Pediatr. 2024;13(6):897–907. doi:10.21037/tp-24-38
4. Mattos SS, Hazin SMV, Regis CT, et al. A telemedicine network for remote paediatric cardiology services in north-east Brazil. Bull World Health Organ. 2015;93(12):881–887. doi:10.2471/BLT.14.148874
5. Ford B, Lara S, Park J. Heart murmurs in children: evaluation and management. Am Fam Physician. 2022;105(3):250–261.
6. Oliveira J, Renna F, Costa PD, et al. The CirCor DigiScope dataset: from murmur detection to murmur classification. IEEE J Biomed Health Inform. 2022;26(6):2524–2535. doi:10.1109/JBHI.2021.3137048
7. Oliveira J, Renna F, Costa P, et al. The CirCor DigiScope Phonocardiogram Dataset (version 1.0.3). PhysioNet. 2022. doi:10.13026/tshs-mw03
8. Reyna MA, Kiarashi Y, Elola A, et al. Heart murmur detection from phonocardiogram recordings: the George B. Moody PhysioNet Challenge 2022. PLOS Digit Health. 2023;2(9):e0000324. doi:10.1371/journal.pdig.0000324
9. Nogueira M, Oliveira JH, Ferreira CG, Coimbra MT, Jorge AM. Towards automatic heart murmur characterization from multi-spot phonocardiograms. arXiv:2611.03654 [preprint]. 2026.
10. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378
11. Elola A, Aramendi E, Oliveira J, et al. Beyond heart murmur detection: automatic murmur grading from phonocardiogram. IEEE J Biomed Health Inform. 2023. doi:10.1109/JBHI.2023.3275039
