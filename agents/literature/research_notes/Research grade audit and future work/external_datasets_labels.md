# External heart-sound datasets and label quality for murmur characterization (audit, 6 Dec 2026)

Scope note: this builds on the dataset sections of `reports/CirCor papers gaps methods datasets.md` and `reports/Murmur characterization gaps refresh.md`. Facts already established there (PhysioNet 2016 training-b weak/strong murmur codes, BMD-HS same Littmann 3200 at 4 kHz, PASCAL host down, CaReSound derived from CirCor) are restated only where needed for the table and marked "(earlier report)". New or corrected items are marked **NEW** or **CHANGED**. No data was downloaded. No file except this one was edited.

## Q1. Which public datasets exist, and which carry timing, shape, pitch, quality or grade labels?

### Takeaway
As of December 2026, CirCor is still the only public, real-patient heart-sound dataset with timing, shape, pitch, quality and Levine grade labels. The only other public sets with any attribute-like label are a manikin set (HLS-CMDS: early, mid and late systolic codes) and PhysioNet 2016 training-b (adult weak/strong, systolic/diastolic codes). Neither can externally validate a CirCor attribute head in the clinical sense. One new 2025 patient dataset (Fraiwan et al., Jordan, regurgitation) was found, but it carries disease labels only.

### Candidate dataset table

Verification date for all web checks: 6 Dec 2026, unless marked "(earlier report)".

| Dataset | Source / access | Licence | Size | Population | Device | Sites | Murmur labels | Mapping to CirCor | External validation verdict per CirCor task |
|---|---|---|---|---|---|---|---|---|---|
| **CirCor v1.0.3** (reference) | [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/), open | ODC-By (earlier report) | 1,568 patients in full set, about 60–70% public | Brazil, 0–21 y, 2014 and 2015 campaigns | Littmann 3200 | AV, PV, TV, MV (+ Phc) | Timing (early/mid/late/holo-systolic), shape (crescendo/decrescendo/diamond/plateau), pitch (low/medium/high), quality (blowing/harsh/musical), grade I–III/VI systolic (III = III and above) | — | — |
| **HLS-CMDS** (CHANGED: label codes now confirmed) | [UCI 1202](https://archive.ics.uci.edu/dataset/1202); open zip | CC BY 4.0 | 35.9 MB; 50 heart-only files plus 145 mixed heart+lung | **Clinical manikin, not patients** (McMaster, Canada) | Digital stethoscope, model not named; 22,050 Hz; 15 s files | Apex, RUSB, LUSB, LLSB, RC, LC | Codes NH, LDM, MSM, LSM, AF, S4, ESM, S3, T, AVB (ESM, MSM, LSM = early-, mid-, late-systolic murmur; LDM = late diastolic murmur, per the descriptor's murmur list) | ESM→Early, MSM→Mid, LSM→Late; no holosystolic class; no shape, pitch, quality or grade | Timing: face-validity only (manikin audio, roughly 5 files per class). Shape, pitch, quality, grade: none |
| **PhysioNet/CinC 2016** | [PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/), open | ODC-By 1.0 (earlier report) | 764 subjects, 3,153 recordings | Adults and some children, several countries | Several; resampled to 2 kHz | Mixed, often unspecified | Normal/abnormal; training-b has weak/strong, systolic/diastolic murmur codes (37 weak + 26 strong systolic, 11 weak diastolic) (earlier report) | Strong/weak ≈ coarse Loud/Soft, thresholds undefined | Grade: coarse ranking check only (adults with coronary disease). Others: none. Also the best external test for S1/S2 segmentation |
| **BMD-HS** | [GitHub sani002/BMD-HS-Dataset](https://github.com/sani002/BMD-HS-Dataset), public repo, no sign-up | CC BY-NC-ND 4.0 | Repo: 59 patients, 872 wav files, 8 × 20 s per patient; paper: 108 patients / 864 recordings (conflict persists) | Adults, Bangladesh (National Institute of Cardiovascular Disease, Dhaka); age bands, sex, smoking, urban/rural | Littmann 3200 per paper (earlier report); repo does not name the device; 4 kHz | 8 positions, not named in repo | Multi-label AS, AR, MR, MS, MD (multi-disease), N; README mentions "severity" but no severity field is described; one MVP patient with no column | Disease → expected attribute only by textbook prior (AS → mid-systolic/diamond/harsh; MR → holosystolic/plateau/blowing) | Disease-proxy face validity for timing, shape, quality. No pitch or grade. Not a validation of accuracy |
| **Fraiwan et al. 2025 regurgitation set** (**NEW**) | [Data in Brief 63:112081](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504997/); data on [Mendeley Data jfbdvjw6sf](https://data.mendeley.com/datasets/jfbdvjw6sf/1) | Article CC BY-NC 4.0; dataset licence not stated on article page (check Mendeley page) | 104 patients, 399 recordings (17 AR, 68 MR, 84 TR, 230 N) | Jordan (King Abdullah University Hospital), 16–85 y | Littmann 3200, extended filter mode | Aortic, mitral, tricuspid | Disease labels; metadata reportedly includes echocardiographic grade (of regurgitation, not murmur loudness) | MR/TR → holosystolic expectation; AR is diastolic (out of CirCor systolic scope) | Same device as CirCor, so a second device-matched face-validity set: does MR/TR get "holosystolic"/"plateau"/"blowing" more than normals? No direct attribute labels |
| **ZCHSound** (CHANGED: still no licence) | [GitHub mirror WeiJieOvO/ZCHSound-Dataset](https://github.com/WeiJieOvO/ZCHSound-Dataset) (ZCHSound.zip via Git LFS); official site zchsound.ncrcch.org.cn (wrong certificate on 3 Dec, earlier report); paper in IEEE TBME ([oa.mg record](https://oa.mg/work/10.1109/tbme.2023.3348800)) | **None stated**; README defers to "the paper and the original project website" | 1,259 children, 566 with CHD; clean and noisy subsets | China (Zhejiang University Children's Hospital), 2020–2022; 2 days–14 y (earlier report) | Electronic stethoscopes, 8 kHz (earlier report) | One recording per child (earlier report); site not stated in README | Normal plus CHD subtypes (VSD, ASD, PDA, PFO); no murmur grade or timing field mentioned | VSD → holosystolic, harsh expectation (prior only) | Only large pediatric set. Disease-proxy face validity for timing (VSD) and unlabeled pediatric audio. No attribute labels. Licence blocks anything beyond private experiments |
| **PASCAL 2011** | [peterjbentley.com](http://www.peterjbentley.com/heartchallenge/index.html) (host down), Kaggle mirror needs account (earlier report) | None stated | 832 recordings | Mixed, includes iStethoscope phone recordings | iPhone app and DigiScope | Unspecified | Normal / murmur / extra sound / artifact (+ extrasystole) | Murmur presence only | Presence only (noisy). No attributes |
| **Yaseen 2018** | [GitHub yaseen21khan](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-) (not re-fetched this session) | None stated (earlier report) | 1,000 clips (earlier report) | Textbook/compiled clips (earlier report) | Unknown | Unknown | Normal, AS, MR, MS, MVP (not re-verified this session) | Disease only | None worth the effort; clips likely curated and possibly duplicated across sources |
| **HeartWave** (**NEW, partly checked**) | IEEE Access 2023, Alrabie and Barnawi ([DOAJ record](https://doaj.org/article/541a1c86210644a3918bdc2818c57708), page returned 403) | Not verified | 1,353 recordings, nine heart-sound classes | Not verified | Not verified | Not verified | Annotated by "a team of experienced cardiologists" per search snippet; whether murmurs are subdivided by timing is unknown | Unknown | Unknown; at best disease/sound-class proxy |
| **SPRSound** (**NEW, excluded**) | [GitHub SJTU-YONGFU-RESEARCH-GRP/SPRSound](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound); [IEEE DataPort](https://ieee-dataport.org/documents/sprsound-open-source-sjtu-paediatric-respiratory-sound-database) | Free for research, cite DOI 10.21227/nfkk-1x47 | 2,683 records, 9,089 events, 292 children | China (Shanghai), 1 month–18 y | — | Chest (respiratory) | **Respiratory only**: normal, rhonchi, wheeze, stridor, crackles | None | None for murmurs. Only relevance: pediatric auscultation noise/background for augmentation |
| **Tromsø 7 heart sounds** (not public) | Used in [Aviles-Solis et al. 2023, Front Cardiovasc Med](https://www.frontiersin.org/articles/10.3389/fcvm.2023.1170804) and [Andersen et al. 2022/23](https://pmc.ncbi.nlm.nih.gov/articles/PMC9848245/) | Not open; access route not verified | 2,124 participants with annotations used for ML | Norway, adults (population cohort) | Littmann Classic II with tube cut and microphone | 4 sites (aortic, pulmonic, tricuspid, mitral) | Normal / systolic / diastolic / noise; reference set graded 1–6 and grouped faint (1–2) vs distinct (3–6) | Faint/distinct = Soft (I–II) vs Loud (III+), exactly Nogueira's merge | Would support coarse grade and systolic/diastolic. Not downloadable; would need an application to the Tromsø Study (route unverified) |
| **CaReSound, StethoLM, CaReAQA corpora** | [CaReSound HF](https://huggingface.co/datasets/tsnngw/CaReSound) (earlier report); [StethoLM](https://arxiv.org/pdf/2603.00355); [CaReAQA](https://arxiv.org/pdf/2505.01199) | Various | Aggregates | — | — | — | Murmur questions rebuilt from CirCor (earlier report) | Identical to CirCor | **Not independent.** Using them for "external" testing would leak CirCor |

### Cited Findings
- CirCor's label scheme: timing, shape, pitch, quality and grade per murmur, with early/mid/late systolic and diastolic timing and Levine-based grade; III/VI covers III and above — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/).
- HLS-CMDS: CC BY 4.0, 35.9 MB, manikin recordings at 22,050 Hz, 15 s each; heart sites Apex, RUSB, LUSB, LLSB, RC, LC; heart codes NH, LDM, MSM, LSM, AF, S4, ESM, S3, T, AVB; descriptor in IEEE Data Descriptions 2025 by Torabi, Shirani and Reilly (McMaster) — [UCI 1202](https://archive.ics.uci.edu/dataset/1202); the descriptor lists mid-, late- and early-systolic murmur types — [ResearchGate descriptor](https://www.researchgate.net/publication/391390555_Descriptor_Heart_and_Lung_Sounds_Dataset_Recorded_from_a_Clinical_Manikin_using_Digital_Stethoscope_HLS-CMDS).
- BMD-HS repo: CC BY-NC-ND 4.0; 59 patients, 872 wav, 8 positions × 20 s, 4 kHz; columns AS, AR, MR, MS, MD, N; README says MD and N use reversed 0/1 coding; one MVP patient without a column; README claims 20 healthy and 20 per disease class, which does not reconcile with 59 patients; collected in Dhaka, Bangladesh — [GitHub](https://github.com/sani002/BMD-HS-Dataset).
- Fraiwan, Ibnian and Haider (Data in Brief 2025): 104 patients, 399 recordings (17 AR, 68 MR, 84 TR, 230 N), Jordan, ages 16–85, Littmann 3200 extended mode, aortic/mitral/tricuspid sites, echo-confirmed, data on Mendeley (10.17632/jfbdvjw6sf.1) — [PMC12504997](https://pmc.ncbi.nlm.nih.gov/articles/PMC12504997/).
- ZCHSound mirror: no licence; README points to the paper and project site for terms; labels normal plus CHD subtypes "such as" VSD, ASD, PDA — [GitHub](https://github.com/WeiJieOvO/ZCHSound-Dataset). 1,259 participants, 2020–2022, clean and noisy subsets, 566 CHD cases — [oa.mg TBME record](https://oa.mg/work/10.1109/tbme.2023.3348800).
- SPRSound: pediatric respiratory sounds, 292 children aged 1 month to 18 years, 2,683 records, respiratory event labels only — [IEEE DataPort](https://ieee-dataport.org/documents/sprsound-open-source-sjtu-paediatric-respiratory-sound-database); [GitHub](https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound).
- HeartWave: 1,353 recordings in nine classes, cardiologist-annotated, IEEE Access 2023 — [DOAJ](https://doaj.org/article/541a1c86210644a3918bdc2818c57708) (search snippet only; full record returned 403).
- A 2024 study pooling CirCor, PhysioNet 2016, PASCAL and ZCHSound states that only CirCor has detailed murmur attributes — [Han et al., CinC 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf) (earlier report).
- Tromsø 7: 2,124 participants, four sites, annotated normal/systolic/diastolic/noise by two annotators with consensus; AS detection AUC 0.979, AR 0.634, MR 0.549 — [Aviles-Solis et al. 2023](https://www.frontiersin.org/articles/10.3389/fcvm.2023.1170804); [medRxiv preprint](https://www.medrxiv.org/content/10.1101/2022.11.28.22279153.full.pdf).
- 2026 pediatric benchmarks (ChildVox) still use CirCor as their murmur dataset, which suggests no replacement pediatric murmur set has appeared — [arXiv 2605.29257](https://arxiv.org/html/2605.29257v2).

### Inferences
- The only device-matched external sets are BMD-HS and the new Fraiwan 2025 set (both Littmann 3200, adults, valve disease). Together they give about 160 adult patients for disease-proxy face validity without resampling. That removes the device confound but adds a population confound (adults, different murmur aetiologies).
- No new 2025–2026 patient dataset with murmur timing, shape, pitch, quality or grade was found. The conclusion of the earlier reports stands: external validation of attribute heads is not possible with public data.
- Presence (murmur present vs absent) is the one CirCor task with genuine public external test options (PASCAL, PhysioNet 2016, ZCHSound via CHD status as a proxy), though all differ in population and device.

### Gaps
- HeartWave's classes, country, device and licence could not be verified (DOAJ 403). Check the IEEE Access full text before ruling it in or out.
- Fraiwan 2025 dataset licence on the Mendeley page was not checked; Mendeley datasets are often CC BY 4.0, but that is unverified.
- Whether the Tromsø Study grants heart-sound data to external (or student) applicants was not verified.
- BMD-HS patient-count conflict (59 vs 108) remains unresolved without downloading.
- I did not search Kaggle directly; Kaggle mirrors are usually re-uploads of PASCAL, PhysioNet 2016 or Yaseen.

## Q2. Can label sets be mapped to CirCor categories, and what is lost?

### Takeaway
Mapping is possible only for timing (HLS-CMDS early/mid/late), coarse loudness (PhysioNet 2016 weak/strong; Tromsø faint/distinct) and, indirectly, through disease priors. Every mapping loses at least one CirCor class, and none touches pitch.

### Cited Findings
- CirCor timing classes are early-, mid-, late- and holosystolic; grade III/VI pools III–VI — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/).
- Nogueira et al. use patient-level timing classes normal, early-, mid- and holosystolic (late merged or absent) — [arXiv 2611.03654](https://arxiv.org/pdf/2611.03654).
- HLS-CMDS has ESM, MSM, LSM and LDM, with no holosystolic code — [UCI 1202](https://archive.ics.uci.edu/dataset/1202).
- Tromsø reference grades 1–6, analysed as faint (1–2) vs distinct (3–6); authors note Levine 4–6 depend on a palpable thrill that recordings cannot capture — [Andersen et al., PMC9848245](https://pmc.ncbi.nlm.nih.gov/articles/PMC9848245/).
- Diastolic murmurs are graded I–IV, not I–VI, so scales should not be mixed — [Wikipedia, Levine scale](https://en.wikipedia.org/wiki/Levine_scale) (tertiary source; use a clinical text for the write-up).
- CirCor grade I/VI and II/VI definitions are tied to the number of auscultation locations where the murmur is heard — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); see the grade-spread analysis in the gaps-refresh report.

### Mapping table (inference, built from the label definitions above)

| CirCor task | Possible external label | Mapping | What is lost |
|---|---|---|---|
| Timing | HLS-CMDS ESM/MSM/LSM | 1:1 to Early/Mid/Late | Holosystolic (CirCor's main class) has no counterpart; manikin audio |
| Timing | "Pansystolic" in any text or disease prior | Pansystolic = holosystolic (synonyms in standard usage) | Only via disease prior (MR, TR, VSD); no recording-level label |
| Shape | None public | Disease prior only (AS → diamond/crescendo-decrescendo) | Everything; prior is probabilistic and adult-specific |
| Pitch | None | — | No public set labels pitch, and CirCor gives no operational definition |
| Quality | None public | Disease prior only (AS → harsh, MR → blowing) | Everything; "musical" has no prior |
| Grade | PhysioNet 2016 weak/strong; Tromsø faint/distinct | Soft (I+II) vs Loud (III+) | I vs II; and CirCor's I/II boundary is a spread rule, so a pure loudness label measures a different construct |

### Inferences
- Even the best grade mapping (Tromsø faint vs distinct) measures loudness, whereas CirCor's I vs II distinction largely encodes spatial spread. A model trained on CirCor and tested on a faint/distinct set would be tested on a different construct, which is arguably a more honest test of loudness, but its result would not validate the CirCor grading head as trained.
- Disease-to-attribute priors are textbook associations, not labels. Any "enrichment" analysis on BMD-HS or Fraiwan 2025 should be framed as construct or face validity and pre-declared, with the expected direction stated before running.

### Gaps
- No published study maps CirCor categories to another dataset's labels. The table above is my own construction.

## Q3. Inter-rater agreement on murmur characteristics and grade: what is published, and what ceiling does it imply?

### Takeaway
Published kappas exist mostly for murmur presence and innocent-vs-pathologic decisions (about 0.6–0.9 depending on setting). For three-class normal/systolic/diastolic, raw agreement is 75–81%. I found **no published human inter-rater kappa for murmur timing subtypes, shape, pitch, quality, or Levine grade on recordings**. CirCor itself has one annotator per patient and no reliability study.

### Cited Findings
- Andersen et al. (Scand J Prim Health Care 2022/2023): 34 raters (17 GPs, 8 or 9 cardiologists, 8 students; the abstract and the text disagree on the count) rated 40 recordings from the Tromsø 7 cohort. Intrarater any-murmur agreement 83%, median κ 0.64 (range 0.09–0.86). Agreement with the reference 81%, median κ 0.67 (range 0.29–0.90); cardiologists 0.69, GPs 0.65, students 0.51. Interrater any-murmur κ 0.46 (GPs), 0.58 (cardiologists), 0.47 (students). Normal/systolic/diastolic agreement 75% overall, 81% for cardiologists, 68% for students. Distinct murmurs, more than 5 years of practice and cardiology specialty predicted agreement (abstract ORs 2.41, 2.19 and 2.53). Intensity grade agreement itself was not reported — [Europe PMC abstract](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22Interrater%20and%20intrarater%20agreement%20on%20heart%20murmurs%22&format=json&resultType=core); [PMC9848245 full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9848245/).
- Family physicians vs an academic pediatric cardiologist, normal/innocent/pathologic classification: κ 0.679 (95% CI 0.630–0.727) — [PMC3275982](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3275982/).
- Pediatric tele-auscultation: analog telephonic stethoscope vs bedside, presence of heart disease κ 0.63, better with the more experienced examiner and children aged 5 years or older — [PubMed 14523166](https://pubmed.ncbi.nlm.nih.gov/14523166/). Other reported values (from search snippets, full texts not read): Stemoscope tele-auscultation vs acoustic κ 0.79–0.80 ([d-nb.info PDF](https://d-nb.info/1273560523/34)); emailed recordings of 47 Norwegian children κ 0.93; three pediatric cardiologists on recordings 92% agreement, κ 0.84 ([search result list](https://www.researchgate.net/publication/6554573_Development_of_a_tele-stethoscope_and_its_application_in_pediatric_cardiology)). Treat these as indicative only.
- Remote digital auscultation reached "fair-to-substantial" consensus among specialist physicians (title only; full text blocked by a browser check) — [PMC10572382](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10572382/).
- A study of a novel intensity-grading method reported weighted κ 0.72–0.87 between online and offline auscultation for four observers, but only 45–75% exact accuracy (search snippet; authors and year not confirmed) — [ResearchGate](https://www.researchgate.net/publication/7927663_Evaluation_of_a_Novel_Method_for_Grading_Heart_Murmur_Intensity).
- CirCor annotations come from a single expert per patient, and pitch has no operational definition — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) (as summarized in the gaps-refresh report).
- In the 2026 diffusion study, two cardiologists listening to real 4 s PhysioNet 2016 clips reached only 52.5–60% normal/abnormal accuracy and 15–25% abnormal recall — [arXiv 2606.02448](https://arxiv.org/html/2606.02448). Short clips without context are hard even for experts.

### Inferences
- **Two different ceilings apply.** For CirCor-internal cross-validation, the reference is one annotator, so the binding limit is that annotator's *intra*-rater consistency (Andersen's median intrarater κ for simple presence was 0.64, range 0.09–0.86; for fine attributes it is likely lower but unmeasured). A model can learn one annotator's habits well, which may be why Nogueira's late-fusion UMS (85–94%) exceeds any plausible human inter-rater level. For external validation against a different annotator, the ceiling is *inter*-rater agreement, which is lower (any-murmur κ 0.46–0.58 between raters).
- **Rough arithmetic for the ceiling.** If a second expert agrees with CirCor's annotator on a K-class attribute at per-class rate a_c, then even a model that perfectly reproduces CirCor's annotator would score macro recall about mean(a_c) against that second expert. Using Andersen's three-class normal/systolic/diastolic agreement among cardiologists (81%) as a generous stand-in, external macro recall for finer attributes would likely sit at or below about 0.8, and lower for pitch and quality, which have no shared definition. This is an extrapolation, not a measured value.
- Because grade I vs II in CirCor is partly a spread rule, its reliability depends on which spots were recorded as much as on hearing. A reliability study would need to rate patients, not single recordings.

### Gaps
- No inter-rater κ for murmur timing subtypes, shape, pitch, quality or Levine grade on recordings was found in human medicine. Veterinary studies report grade agreement (Boxer dogs: κ 0.14–0.75 across six veterinarians, per a search summary), but they do not transfer to children.
- The full texts of the pediatric tele-auscultation studies (κ 0.84, 0.93) were not read, so their rating categories are unconfirmed.
- Nobody has published intra-rater consistency for the CirCor annotator.

## Q4. Can synthetic data or simulators be used for validation or augmentation, and would reviewers accept it?

### Takeaway
Synthetic and manikin audio are acceptable for pipeline unit tests, sanity checks and augmentation ablations, provided they are reported separately. They are not credible as external validation of clinical accuracy. Current generative heart-sound models are validated on normal/abnormal labels at best, and generators conditioned on CirCor labels would be circular.

### Cited Findings
- Bao et al. 2026 (class-conditional diffusion on PhysioNet 2016): a real-trained ResNet-50 scored 92.24% on real test clips and 82.8% on synthetic, with abnormal recall 70.4%. Two cardiologists judged 95% of real and 80–85% of synthetic clips plausible. The authors call the listening study a "pilot sanity check rather than a powered clinical validation" and note that metric-based curation may suppress abnormal cues — [arXiv 2606.02448](https://arxiv.org/html/2606.02448).
- ECG-conditioned diffusion augmentation on PhysioNet 2016 training-a improved a strong model's accuracy by 2.5%, balanced accuracy by 4.1% and F1 by 1.9% — [arXiv 2410.10125](https://arxiv.org/html/2410.10125v2).
- Hierarchical latent diffusion guided by clinical metadata including murmur descriptions reported an 11.3% gain on rare-disease classification after augmentation — [arXiv 2511.14312](https://arxiv.org/html/2511.14312v2). No code was available per the earlier report ("H-LDM (no code)").
- A 2024 PCG synthetic-data study lists murmur synthesis as future work — [arXiv 2412.16207](https://arxiv.org/pdf/2412.16207).
- HLS-CMDS is the physical-simulator option: manikin heart sounds with explicit early/mid/late systolic codes — [UCI 1202](https://archive.ics.uci.edu/dataset/1202).
- The project already found on synthetic data that its S1 detector degrades on low-pitched murmurs (D18, earlier report), showing that synthetic data is useful for stress-testing components.

### Inferences
- A generator trained on CirCor and conditioned on CirCor attribute labels can only reproduce CirCor's annotator. Testing a CirCor-trained classifier on its output is closer to a consistency check than to validation, and reviewers would likely say so.
- Credible uses: (1) controlled stress tests where the ground truth is set by construction (e.g., a murmur placed in mid-systole at a known SNR), reported as "component behaviour on synthetic signals"; (2) augmentation for rare classes (Mid timing, n = 12), evaluated only on real held-out children; (3) HLS-CMDS timing as a manikin face-validity check. Each needs a clear label in the write-up that it is not clinical evidence.
- Augmentation caveats from the earlier report still apply: pitch shifting changes the pitch label, and time reversal turns crescendo into decrescendo.

### Gaps
- No study found validates synthetic murmurs against expert attribute labels (timing, shape, pitch, quality, grade).
- I found no reviewer guideline that explicitly addresses synthetic test sets for audio diagnostics. The judgement above is an inference from TRIPOD+AI's emphasis on real-population validation (cited in the gaps-refresh report).

## Q5. If no dataset supports external validation, what is the accepted fallback?

### Takeaway
The accepted fallback is internal-external validation: hold out natural clusters in turn (centre, period, subgroup) and report heterogeneity, as proposed by Steyerberg and Harrell. For CirCor that means leave-one-campaign-out (2014 vs 2015) and leave-one-age-group-out, plus face-validity checks on BMD-HS, Fraiwan 2025 and HLS-CMDS, all labelled honestly. Auscultation spot is not a valid cluster for patient-level tasks, because every patient contributes all spots.

### Cited Findings
- Steyerberg and Harrell (J Clin Epidemiol 2016;69:245–247, DOI 10.1016/j.jclinepi.2015.04.005) propose internal-external validation at development: leave out one centre (or study) at a time, build on the rest, and test heterogeneity of predictor effects, instead of a single random holdout — [search summary of the commentary and citing works](https://pmc.ncbi.nlm.nih.gov/articles/PMC5578404); [Steyerberg, Validation in prediction research](https://repub.eur.nl/pub/109868/Steyerberg_Validation-in-prediction-research.pdf).
- Steyerberg argues that a split-sample "independent validation" in small samples is window-dressing and wasteful — [Steyerberg, Validation in prediction research](https://repub.eur.nl/pub/109868/Steyerberg_Validation-in-prediction-research.pdf).
- Takada et al. (J Clin Epidemiol 2021) applied internal-external cross-validation to large clustered data to quantify generalisability across settings and populations — [UCL repository PDF](https://discovery.ucl.ac.uk/10126759/1/1-s2.0-S0895435621001074-main.pdf).
- CirCor comes from two screening campaigns (2014, 2015), and the project has 140 repeat-campaign children (gaps-refresh report), so campaign is a natural temporal cluster — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/).
- TRIPOD+AI item 12d asks how clustering is handled; the gaps-refresh report already recommends treating campaigns as clusters — [TRIPOD+AI checklist](https://www.tripod-statement.org/wp-content/uploads/2019/12/TRIPODAI_checklist.pdf).

### Inferences
- **Leave-one-campaign-out** is the closest thing to temporal validation. It must keep repeat children on one side only (assign them by first campaign or drop their second visit from the test side), otherwise it leaks.
- **Leave-one-age-group-out** (e.g., infants vs children vs adolescents) tests transport across age, which matters because heart rate and murmur aetiology change with age. Rare classes (Mid timing, n = 12) will be absent from some folds, so report only the tasks that have enough cases in each held-out group.
- **Device shift cannot be simulated** within CirCor (one device). BMD-HS and Fraiwan 2025 share that device. PhysioNet 2016 and ZCHSound give device shift, but only for presence and segmentation.
- Partition sensitivity (3 × 5 outer partitions), already recommended, addresses a different question (split randomness), not transport, so it does not replace internal-external validation.
- Suggested wording for the limitation: "Attribute heads were validated internally (child-grouped CV) and internal-externally (by campaign and age group). No public dataset with comparable attribute labels exists, so external validation of the attribute heads was not possible. Disease-proxy and manikin checks are reported as face validity only."
- Contacting the CirCor authors about the non-public 30–40% of patients remains the only route to a same-protocol external set. That is the student's decision (earlier report).

### Gaps
- No published CirCor study reporting leave-one-campaign-out results was found; whether campaign shift is large is unknown.
- I did not read the full Steyerberg and Harrell commentary; the points above come from the abstract-level summary and citing papers.
