# Recent CirCor attribute work, data that can be added, and failed arms worth rerunning

Search date 2026-12-04. These notes build on the 2026-12-03 report `reports/CirCor papers gaps methods datasets.md` and its three research notes, and do not repeat what those already cover. Already covered there: Nogueira 2026, Elola 2023, Wu 2024, Teshager 2025, Deep CardioSound, Özcan, Florea, Fakhry, Xu, the ST-CAG abstract, PAHNet, the H-LDM dataset table and the CUED timing masks. Everything here is new, or adds detail to an item listed there. Project facts are taken from `REPORT.md` and `docs/decisions.md` (D24–D45).

Search coverage: a Europe PMC query (CirCor + murmur + attribute words, 2025–2026, 23 hits), an arXiv API query (murmur + CirCor/phonocardiogram, 22 newest), and targeted web searches. CinC 2025 proceedings were checked through one paper, read in full. CinC 2026 proceedings were not indexed by any tool I used, so they are a gap.

## 1. Newest methods and their reported numbers on CirCor attributes

### Takeaway
No new CirCor *attribute* paper appeared after the 3 Dec report. The newest items are the peer-reviewed version of ST-CAG (grading only, accuracy-style numbers, split not stated, paywalled), a multi-task paper on detection, outcome and quality (no attributes), and several presence-only papers. None reports timing, shape, pitch or quality under a patient-grouped protocol with a Normal class. The comparison table in the 3 Dec report is still complete for attributes. The newest relevant evidence is about **how to adapt encoders**: a CinC 2025 study finds linear probing is not enough for CirCor and that continued pretraining helps. That bears directly on this project's frozen-encoder arms.

### Cited Findings
- **ST-CAG is now published:** Han A, Tang H, Wang M, Long J, Zhao Q, Liang X, Chen Y, *Phys Eng Sci Med*, online ahead of print 2026-10-29, DOI 10.1007/s13246-026-01818-z.
  - Method: a Swin Transformer on CWT images, with a spatial attention module, cross-task attention between detection and grading, and a "grade gate".
  - Reported on an "independent test set": detection 98.99% accuracy and 94.28% macro-F1; three-class grading 95.00% accuracy and 94.07% macro-F1.
  - Not stated: split unit and patient counts. No data or code statement. Subscription only.
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s13246-026-01818-z&format=json&resultType=core)
  - *Unverified:* whether the split is by patient. The full text was not readable.
- **Zhang Y, Zhou Y, Li Y, Zhang Z,** *Med Biol Eng Comput* 64(10):3947–3958, online 2026-09-15, DOI 10.1007/s11517-026-03672-3.
  - Method: raw waveform, MFCC and statistical features fused with bidirectional cross-modal attention, plus task masking and uncertainty-based loss weighting, trained jointly on murmur detection, outcome and signal quality across CirCor and a quality dataset.
  - Numbers: murmur weighted accuracy 0.766 ± 0.026; Challenge clinical cost 10,490 ± 491; outcome cost 10,553 ± 1,134; quality macro-F1 0.845 ± 0.015.
  - Scope: no attribute tasks. Split not stated.
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s11517-026-03672-3&format=json&resultType=core)
- **Biermann, Han, Mascolo (Cambridge), "Adapting Audio Foundation Models for Heart Sound Analysis",** CinC 2025, DOI 10.22489/CinC.2025.253.
  - Setup: Audio-MAE and OPERA-CT, each adapted three ways: linear probing (LP), fine-tuning (FT), and continued self-supervised pretraining (CP) on unlabelled heart sounds from CirCor, PhysioNet 2016, PASCAL and ZCHSound. Official Challenge 2022 splits; macro AUROC over 5 seeds; weighted cross-entropy; no augmentation.
  - Headline claims: "LP alone is insufficient for heart sound analysis"; FT beats LP by up to 12% but generalises poorly to other tasks; all-corpora CP "improves LP and FT performance by up to 13%".
  - Clearly legible numbers:
    - OPERA-CT, CirCor Murmur macro AUROC: 0.673 with baseline LP vs 0.757 after FT on CirCor Murmur.
    - The CirCor-Murmur-fine-tuned model, probed on PhysioNet 2016, drops to 0.622, against 0.831 for the baseline.
    - CirCor Outcome stays at about 0.56–0.64 under every strategy and both models.
  - Preliminary LP/FT runs: CLAP did best on all tasks; HeAR showed smaller gains after FT.
  - Source: [CinC 2025 PDF](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
  - *Caveat:* the Audio-MAE cells of Table 1 were garbled in text extraction, so per-cell Audio-MAE CP numbers are **unverified**. Only the claims quoted above are reliable.
- **Kutlu & Çolak,** *J Clin Med* 15(20):8058, 2026-10-17, open access, PMC13706609.
  - Setup: 11 classifiers trained on CirCor (murmur presence) and tested on external data without fine-tuning.
  - Internal AUROC: 0.82–0.90 for deep models, 0.67–0.69 for classical ones.
  - PhysioNet 2016 external: best AUROC 0.738, and no deep model reached sensitivity and specificity both ≥ 0.80.
  - A curated five-class external set: 0.985.
  - The authors themselves call this "technical cross-dataset transfer", not clinical validation. Presence only.
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/jcm15208058&format=json&resultType=core)
- **Khan, Islam, Iqbal, arXiv 2611.22556 (2026-11-17), "Strong Fused Performance Can Mask Branch Collapse in a Dual-View Heart-Sound Classifier".**
  - Finding: in a spectrogram-transformer plus waveform-CNN model, deleting the spectrogram branch barely changes the fused score, and its features probe no better than an untrained copy. Yet the same branch trained alone exceeds 0.9 AUC.
  - Proposal: a three-part check (branch deletion, untrained-control probe, standalone training).
  - Source: [arXiv 2611.22556](https://arxiv.org/abs/2611.22556)
  - A search snippet attributed an AUC of 0.7871 for "sub-database identity predicts the label" on PhysioNet 2016 to this paper, but the abstract page does not contain it. **Unverified** ([search result PDF link](https://arxiv.org/pdf/2611.22556)).
- **Other 2025–2026 CirCor papers are presence-only:**
  - Scattering Transformer, training-free ([arXiv 2509.18424](https://arxiv.org/pdf/2509.18424))
  - Edge-AI STM32 ([arXiv 2511.00966](https://arxiv.org/abs/2511.00966))
  - "The Vote Hides the Failure", on aggregation and noise robustness ([arXiv 2609.37161](https://arxiv.org/pdf/2609.37161))
  - Sondermann 2025, CNN vs zero-shot BEATs with heart-cycle normalisation ([arXiv 2507.07058](https://arxiv.org/abs/2507.07058))
  - Althaph & Challa, *Sci Rep* 2025: disease classes on HeartWave, CirCor, PhysioNet and Shenzhen; 96.7% accuracy; split not stated ([Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1038/s41598-025-21971-x&format=json&resultType=core))
  - Source for the list: [arXiv API listing](https://export.arxiv.org/api/query?search_query=all:murmur%20AND%20(all:CirCor%20OR%20all:phonocardiogram)&sortBy=submittedDate&sortOrder=descending&max_results=40)
- **Code availability is unchanged:** none of the new papers above states public code. As before, the only public attribute code is the Teshager thesis (prior report).

### Inferences
- The project's "no comparable attribute benchmark" position still holds as of 2026-12-04. ST-CAG's 95% grading accuracy cannot be compared with the project until its split unit is known. Its "grade gate" is the same idea as M-hier-B (detection, then conditional attributes), which scored 0.566 vs M's 0.590 here (REPORT §3).
- The CinC 2025 paper is the strongest published argument that the project's frozen-AST and frozen-CNN14 arms under-use the encoders. On CirCor Murmur, FT adds about +0.08 macro AUROC over LP for OPERA-CT. CP on CirCor-only unlabelled audio ("in-corpus") is the variant most consistent for LP. That matters for a CPU-bound project, because CP is done once and LP is then cheap.
- The branch-collapse paper is a ready-made diagnostic for M-cycle+AST and M-cnn+AST (D29, D31), where adding a second feature block did not help. A branch-deletion and untrained-control probe would show whether M ignored one block.

### Gaps
- CinC 2026 proceedings (held in autumn 2026) could not be searched. No CinC 2026 murmur-attribute paper was found through the tools used.
- ST-CAG and Zhang MBEC full texts are paywalled, so their split units, patient counts and per-class recall are unknown.
- I found no 2025–2026 paper reporting timing, shape, pitch or quality UMS under patient-grouped CV beyond those already in the 3 Dec report.

## 2. Extra datasets and labels that could be added without changing the existing CirCor files

### Takeaway
No newly released public dataset (2025–2026) carries CirCor-style murmur attributes. The additions that keep CirCor's files untouched fall into three groups:
- **Labels already inside CirCor** that the main model does not use: the 344 partial-spot children, non-primary-spot recordings, systolic/diastolic attribute columns, demographics.
- **Unlabelled or coarsely labelled audio** for pretraining, adaptation or semi-supervision: PhysioNet 2016 (already downloaded), ZCHSound, PASCAL, HLS-CMDS, BMD-HS.
- **Disease-labelled sets** usable for face validity only.

Two datasets not covered before, StethAid (Still's murmur) and HSBP-DB, are either not confirmed public or off-target.

### Cited Findings
- **Inside CirCor, unchanged files** (project facts; see also prior note `circor_label_definitions.md`):
  - 344 children lack all four spots: about 289 labelled per task, 59 with a murmur, and all 59 graded Soft by CirCor's grade definition. D44 already added them to training folds, with mixed effects: timing up on all three partitions, pitch down on all three.
  - CirCor defines *Murmur locations* and *Most audible location* per patient, and the annotators described each murmur where it was most audible ([PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)).
  - Diastolic murmurs are rare: about 10 patients in the full dataset (prior note, citing [Oliveira et al. 2022](https://arxiv.org/abs/2108.00813)). Diastolic attribute columns therefore cannot support a separate task.
- **Mean-teacher semi-supervision with unlabelled PhysioNet 2016:** Luo, Fu, Ding, Chen, Ding, *Sensors* 24(20):6646 (2024-10-15), PMC11511235.
  - Setup: labelled CirCor (Challenge 2022) plus unlabelled PhysioNet 2016 for murmur detection.
  - Numbers: Challenge murmur score 0.82, AUC 0.90. The abstract gives no with/without-unlabelled comparison.
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/s24206646&format=json&resultType=core); a search summary states that adding external unlabelled data "improved results over labeled data alone" ([MDPI page, blocked 403](https://www.mdpi.com/1424-8220/24/20/6646)). The size of that gain is **unverified**.
- **Pseudo-labelling at scale for auscultation:**
  - Setup: a model trained on PhysioNet 2016, Challenge 2022 and a lung database pseudo-labelled 482,704 unlabelled recordings and was retrained on them.
  - Effect: a "slightly positive effect" on background heart-sound detection.
  - Scope: event detection, not murmur attributes.
  - Source: [arXiv 2301.06078](https://arxiv.org/pdf/2301.06078)
- **Continued pretraining corpora (Biermann CinC 2025):**
  - Data: CirCor (5,272 recordings), PhysioNet 2016 (3,240), PASCAL (176 + 656) and ZCHSound (941 clean and 318 noisy, 8 kHz, ages 2 days to 14 years, one recording per child), all used without labels.
  - Effect: CP that includes the target dataset gave the most consistent LP gains.
  - Source: [CinC 2025 PDF](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)
- **ZCHSound** (Zhejiang University Children's Hospital, IEEE TBME, DOI 10.1109/tbme.2023.3348800):
  - Contents: 1,259 participants, 2020–2022, split into clean and noisy subsets, labelled normal vs pathological (CHD).
  - No murmur-grade or attribute labels found. No licence found.
  - Sources: [search summary of TBME paper](https://bohrium.dp.tech/paper/arxiv/2409.00724); prior report noted the official site certificate problem.
- **StethAid** (Arjoune et al., *IEEE TBME* 73(4), April 2026, DOI 10.1109/tbme.2025.3606341; NIH manuscript PMC12705212):
  - Contents: 527 pediatric PCGs from four centres with expert diagnoses, labelled Still's (innocent, vibratory/musical) murmur vs other.
  - Results: models reached sensitivity 90.7–100% and specificity 75–98.2%. Pretraining on an earlier Littmann 4100 set of 1,450 recordings improved results by "at least 2%" over training from scratch.
  - Data availability: **not confirmed public**. Europe PMC full text returned 403.
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1109/tbme.2025.3606341&format=json&resultType=core)
- **HeartWave** (Alrabie & Barnawi, IEEE Access 11:118722–118736, 2023): 1,353 recordings, 9 classes, cardiologist-annotated. It is described as adult-centric and has no attribute labels. The download location was still unverified in this pass, as in the prior report ([DOAJ record](https://doaj.org/article/541a1c86210644a3918bdc2818c57708)).
- **HSBP-DB** (*Data in Brief* 69, 2026-08-01, PMC13673018): PCG synchronised with arterial blood pressure, for hypertension staging. No murmur labels; off-target ([Europe PMC listing](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=CirCor%20AND%20murmur%20AND%20(grading%20OR%20timing%20OR%20pitch%20OR%20quality%20OR%20shape)%20AND%20PUB_YEAR%3A%5B2025%20TO%202026%5D&format=json&pageSize=50)).
- **DI-SOUND** (ClinicalTrials.gov NCT07542509): a pediatric digital cardiac sound study. Only the title was seen; there is no evidence it will release data ([ClinicalTrials.gov](https://clinicaltrials.gov/study/NCT07542509)).
- **AuscultaBase:**
  - Contents: self-supervised and contrastive model pretrained on 11 body-sound datasets, 40,317 samples, 322.4 h, with the original test sets excluded.
  - Availability: code and checkpoint on GitHub (github.com/applewpj/AuscultaBase); the code licence was not stated on the abstract page.
  - Source: [arXiv 2411.07547](https://arxiv.org/abs/2411.07547)
  - *Unverified:* whether CirCor murmur or attribute results are reported.
- **The cross-dataset confound is real:** PhysioNet 2016 transfer is hard (best external AUROC 0.738, Kutlu 2026). Fine-tuning on CirCor Murmur hurts transfer to PhysioNet 2016 (0.831 → 0.622, Biermann 2025). So mixed-source pretraining needs care about source identity. Sources: [Kutlu](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/jcm15208058&format=json&resultType=core); [Biermann](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)

### Inferences
- Best additions that leave the CirCor files alone, in rough order of expected value for this project:
  - **(a) Unlabelled audio for neural arms only:** CirCor non-cohort children, which AdaBN already uses; PhysioNet 2016, already downloaded under ODC-By; and optionally ZCHSound (private use, no licence). Uses: continued pretraining, AdaBN statistics, or mean-teacher consistency.
  - **(b) Internal CirCor labels used more selectively:**
    - partial-spot children for timing only, which needs a fresh declaration (D44 note);
    - per-recording audibility as a spot weight, not as an auxiliary head;
    - demographics for the outcome task.
  - **(c) BMD-HS and HLS-CMDS:** face validity only (D45 done).
- None of these can raise the number of attribute-labelled children. The hidden 40% of CirCor remains the only source of more attribute labels (prior report).
- C-simple has no pretrained network, so semi-supervised audio helps C only through a self-training loop on unlabelled CirCor recordings with the same cycle features. There is no published evidence for that on heart-sound attributes.

### Gaps
- Licences not confirmed: ZCHSound, StethAid, HeartWave, and AuscultaBase's code.
- No paper reports a with/without-unlabelled-data ablation number for murmur tasks. The Luo 2024 abstract lacks it.
- I found no public 2025–2026 dataset with murmur timing, shape, pitch, quality or grade labels.

## 3. Failed arms in this project, and what the literature says might fix them

### Takeaway
Most of the failures fall into two groups.
- **(i) Underpowered:** positive point estimates that miss the paired MDD of about 0.04–0.06. These are D29, D38, D43 fix C and D44. The published fix there is pooling or more children, not a new method.
- **(ii) Frozen-encoder or single-network weaknesses:** D24/D27, D31, D30. The literature gives specific remedies: fine-tuning or continued pretraining, input band and normalisation matched to the encoder, ensembling, pretraining on extra unlabelled heart audio, and per-spot labels used to train recording-level networks end to end.

D32 (outcome) has a published ceiling of roughly 0.56–0.64 AUROC from sound alone, which suggests the fix is non-audio inputs. D37 failed for infrastructure reasons, not method.

### Cited Findings and rerun candidates
| Arm (project result) | Literature evidence | Concrete "rerun with fix X" | Evidence strength |
|---|---|---|---|
| **D24 M-unfiltered, never run; D27 M-CNN14 0.357; D43 fix A (AdaBN plus 20–1,950 Hz) 0.500, still −0.090 vs M** | LP "insufficient" on heart sounds; FT +up to 12%; in-corpus CP gave the most consistent LP gain, all-corpora CP up to +13% ([Biermann CinC 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)). Frozen encoders are "less effective on the noisy CirCor dataset" (same paper, citing Niizumi 2025). | (1) Finish the D43 750 Hz split to separate AdaBN from band. (2) Rerun D24 for AST with unfiltered input, since AST also sees an empty band (D27 note). (3) CPU-feasible: continued pretraining is out of reach for AST, but light FT of the last block or a small head on frame-level tokens is the cheapest published direction. *Inference:* still GPU-heavy. | Medium (presence/outcome AUROC, not attributes) |
| **D31 M-cnn 0.564; D43 fix B 5-seed ensemble 0.617 (+0.026 vs M, not shown)** | Pretraining on 1,450 extra recordings gave ≥2% for pediatric Still's-murmur CNNs and transformers ([StethAid TBME 2026](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1109/tbme.2025.3606341&format=json&resultType=core)). Mean teacher with unlabelled PhysioNet 2016 reached murmur score 0.82 ([Luo 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/s24206646&format=json&resultType=core)). Elola's ensemble gain (prior report). | Rerun fix B with (a) self-supervised or mean-teacher pretraining of the 0.13 M-parameter CNN on CirCor non-cohort audio plus PhysioNet 2016 resampled to 2 kHz (or a CirCor-at-4 kHz-only variant), then per-fold fine-tuning; (b) more seeds. Cheap on CPU, because the CNN trains in 1–6 min per fold (D31). | Medium (detection-level evidence only) |
| **D29 M-cycle+AST: +0.023 / +0.047 / +0.024, not shown; D43 fix C trained finder: +0.035 [−0.006, +0.076], not shown** | Branch collapse: a fused model can ignore one branch while the fused score looks fine ([arXiv 2611.22556](https://arxiv.org/abs/2611.22556)). | (1) Run the three-part check (delete the AST block, untrained-control probe, standalone) on M-cycle+AST to see whether AST or cycle features are ignored. (2) Run fix C on rep1 and rep2, as D42 did for C-simple: the primary lower bound misses by only 0.006, and the declared reading is power-limited. | Low–medium (diagnostic, not a gain) |
| **D30 M-aud: per-spot audibility head, no effect (−0.005 / +0.022 / −0.007)** | Elola and Rohr used site-level labels to *train recording-level networks* and then applied a patient rule. The gain came with end-to-end CNNs on more than 1,000 patients (prior report). | Use audibility as a **spot weight or selection** inside C (for example, attributes computed from the spots predicted audible, weighted by predicted audibility from cross-fitted logistic regression on cycle features). This differs from an auxiliary loss on frozen AST. It needs a fresh declaration. *Inference:* likely helps quality, pitch and shape most, because CirCor's attributes are described at the most-audible spot ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)). | Low (no published attribute ablation) |
| **D32 outcome: no model beats "murmur → abnormal" (about 0.64)** | Outcome macro AUROC stays at about 0.56–0.64 for Audio-MAE and OPERA-CT under LP, FT and CP ([Biermann 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)). The multi-task outcome cost is 10,553 ± 1,134 ([Zhang MBEC 2026](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s11517-026-03672-3&format=json&resultType=core)). | Do not rerun with audio changes. If rerun at all, add CirCor's demographic fields (age group, sex, height, weight, pregnancy), which are in the unchanged files ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)), and report the result as a different question. | Medium (consistent ceiling across papers) |
| **D36 C-cycle-auto −0.102** | Already fixed by D42 (trained finder, S1 F1 0.89) and validated externally in D45 (PhysioNet 2016 S1 F1 0.906). | None needed. | n/a |
| **D37 C-own: four launches died (sleep, process stops)** | Not a method failure. | Rerun only with checkpointing per outer fold, and outside a Claude session (as for fix A); optional. | n/a |
| **D38 C-lda: equivalence missed by 0.004–0.005** | The CI width of about ±0.035 is a sample-size limit (D38). | No literature fix. The only route is pooling evidence across partitions, which would need a new declaration, or a wider δ. Neither should be done post hoc. | n/a |
| **D43 fix C:** see the D29 row | — | — | — |
| **D44 C-simple-plus +0.004 [−0.032, +0.042]; timing up and pitch down on all three partitions** | Partial-spot children are all graded Soft by definition (prior report). Gating detection before grading (ST-CAG's grade gate; [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s13246-026-01818-z&format=json&resultType=core)). | Freshly declared, task-specific use: extra children for timing (and shape?) only, with the original training set for pitch. Declare it before running on a *new* partition (rep3), because choosing it from D44's results is post hoc (D44 says so). Also try mean-imputed spots replaced by "spot missing" indicators. *Inference:* pitch may drop because imputed spot blocks distort band-energy ratios. | Low–medium |

Further findings relevant to all reruns:
- **Fine-tuning hurts transfer even between tasks of the same dataset:** OPERA fine-tuned on CirCor Murmur, probed on CirCor Outcome, scores 0.562 against a baseline of 0.571 ([Biermann 2025](https://cinc.org/archives/2025/pdf/CinC2025-253.pdf)). Any FT arm should therefore be checked per attribute, not only on the macro score.
- **The CirCor-to-PhysioNet 2016 domain gap is large for murmur classifiers** (best AUROC 0.738; [Kutlu 2026](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.3390/jcm15208058&format=json&resultType=core)). Extra adult audio is better suited to self-supervised or normalisation use than to pseudo-labelled attributes.

### Inferences
- The cheapest reruns with real published backing:
  - **(1)** Fix C on rep1 and rep2, which is a power issue.
  - **(2)** The D43 750 Hz split, already running.
  - **(3)** CNN-ensemble pretraining on unlabelled audio (CPU-feasible).
  - **(4)** A branch-collapse diagnostic of M-cycle+AST.
- The arms needing a GPU, with the best literature support, are FT and CP of AST or Audio-MAE.
- Each of these changes is expected to move the main score by less than the paired MDD on its own. The prior report's advice still applies: bundle changes under one declared rule.

### Gaps
- No paper tests fine-tuning, continued pretraining or semi-supervision on CirCor *attribute* tasks. All of this evidence is for presence or outcome, so transfer to timing, shape, pitch and quality is assumed.
- I found no published evidence for ordinal losses on human murmur grade. The only ordinal-flavoured grading result found is veterinary: exact grade match 57.0% vs a cardiologist ([McDonald et al. JVIM 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1111/jvim.17224&format=json&resultType=core)). Grade is outside the main score anyway.
- I found no AST-specific guidance in this pass on re-estimating input normalisation statistics for 4 kHz heart audio.

## 4. Known label-noise and annotation issues in CirCor attributes that limit achievable accuracy

### Takeaway
CirCor's attributes come from one annotator per recording, with no published agreement study. Independent human studies show only moderate agreement even for murmur *presence* (kappa about 0.47–0.69), and grading is usually collapsed to faint vs distinct because finer grades are unreliable. Multi-expert consensus labelling measurably improved classifiers in a related veterinary dataset. So part of the remaining error, especially on soft murmurs and pitch, is likely label noise that no method can remove.

### Cited Findings
- **CirCor labelling setup:** murmur attributes were annotated by one expert, at the location where the murmur was most audible, from unfiltered signals ([PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [Oliveira et al. 2022](https://arxiv.org/abs/2108.00813)). The dataset paper warns that pitch is hard to describe and varies with stethoscope (prior report).
- **Noisy segments inherit recording labels:** Patwa et al. relabelled noise-only CirCor segments as "unknown" with a GUI. They argued untreated noisy segments harm deep models, and changed labels only between present/absent and unknown ([arXiv 2303.11423](https://arxiv.org/pdf/2303.11423)).
- **Human agreement on murmurs:** Andersen et al., *Scand J Prim Health Care* 40(4):491–497 (2022), PMC9848245.
  - Raters: 17 GPs, 8 cardiologists and 8 students.
  - Intrarater agreement on "any murmur": median kappa 0.64 (range 0.09–0.86).
  - Agreement with the reference: median kappa 0.67 (range 0.29–0.90); cardiologists 0.69.
  - Grades were collapsed to faint (1–2) vs distinct (3–6); distinct murmurs gave better agreement (OR 2.41).
  - Source: [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1080/02813432.2022.2159204&format=json&resultType=core)
- **Remote digital auscultation, 7 specialists:** Fleiss' kappa 0.469 for murmur presence and 0.199 for technical quality. The authors judged this too low for remote assessment ([search summary, Diagnostics 2023, PMC11383143 / PMC9446597 links](https://pmc.ncbi.nlm.nih.gov/articles/PMC9446597)). *Exact paper identity is unverified;* the numbers come from a search summary.
- **Expert-consensus relabelling improves classifiers:** a canine dataset (140 recordings, 3 veterinary cardiologists) found that label-noise reduction gave significant accuracy gains for all algorithms, most for XGBoost (EMBC 2025; [arXiv 2507.05950](https://arxiv.org/html/2507.05950v2)).
- **Grade agreement ceiling (veterinary):** an ML grader matched the cardiologist's exact grade in 57.0% of recordings (95% CI 52.8–61.0%) ([McDonald et al. JVIM 2024](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1111/jvim.17224&format=json&resultType=core)).
- **Optimism from tuning on one's own folds:** Elola dropped from 86.3 grading UMS in CV to 80.4 on the hidden test (prior report; [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385v2)).

### Inferences
- If expert-to-expert agreement on simple presence is only kappa about 0.65, agreement on 4-class pitch or timing is likely lower. A per-attribute ceiling well below 1.0 should be stated as a limitation, especially for soft murmurs and pitch (no operational definition; REPORT §9).
- Soft murmurs found: C-simple 73% vs Elola's much larger ensemble 75.8% (prior report). That closeness is consistent with a label-noise floor rather than a model gap.
- A cheap, publishable check that needs no new data: a "noise-aware" analysis of where errors fall (low signal quality, Unknown-adjacent recordings, faint murmurs). It is descriptive, not a fix.

### Gaps
- No study re-annotates CirCor with several annotators, and no kappa per attribute (timing, shape, pitch, quality, grade) exists for human murmurs in this search.
- I found no estimate of CirCor's own intra-annotator consistency (for example, the 140 children recorded in both campaigns were not compared for label consistency in any paper found). The project could compute this itself from the *Additional ID* pairs as a descriptive label-stability check.
