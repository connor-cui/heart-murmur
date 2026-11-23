# CirCor DigiScope v1.0.3: label definitions and what the labels can support

Sources used (primary):
- PhysioNet project page v1.0.3: https://physionet.org/content/circor-heart-sound/1.0.3/ (plus v1.0.2 and v1.0.1 pages for release notes)
- Oliveira et al., "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification", IEEE JBHI 2022, doi 10.1109/JBHI.2021.3137048. Read via PMC full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/ (arXiv preprint: https://arxiv.org/abs/2108.00813v2, v2 revised 24 Dec 2021; not separately read)
- Challenge 2022 site: https://moody-challenge.physionet.org/2022/ and Challenge data project https://physionet.org/content/challenge-2022/1.0.0/
- Reyna et al., "Heart murmur detection from phonocardiogram recordings: The George B. Moody PhysioNet Challenge 2022", PLOS Digital Health 2023, 2(9): e0000324: https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324

Method note: pages were read through a fetch tool that returns extracted or summarized text. Quotes below are the short verbatim sentences that tool returned. Check any quote that matters for a figure caption or paper against the source page.

## 1. Field names and allowed values (patient .txt / training_data.csv)

### Takeaway
Each patient .txt has a header line (ID, number of recordings, sampling frequency), one line per recording, and `#Field: value` metadata lines. The documented fields and allowed values are listed below. The PhysioNet location list is PV, TV, AV, MV, Phc. "Ot" is not mentioned in any source I read.

### Cited Findings
- File layout: per patient there is a `.wav`, `.hea` (WFDB header) and `.tsv` (segmentation) per recording, and one `ABCDE.txt`. Recordings are named `ABCDE_XY.wav`, and repeats at the same site get an integer index, e.g. `ABCDE_XY_n.wav` — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [Challenge 2022](https://moody-challenge.physionet.org/2022/) ("If more than one recording exists per auscultation location, an integer index follows" the location code)
- .txt first line = subject ID, number of recordings, "the sampling frequency (in Hz)" — [Challenge 2022](https://moody-challenge.physionet.org/2022/)
- Documented variables and allowed values ([PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)):

| Field | Allowed values |
|---|---|
| Age | Neonate, Infant, Child, Adolescent, Young adult |
| Sex | Female, Male |
| Height | cm (>0) |
| Weight | kg (>0) |
| Pregnancy status | True, False |
| Additional ID | second ID for subjects in both campaigns, else `nan` |
| Campaign | CC2014, CC2015 |
| Murmur | Present, Absent, Unknown |
| Murmur locations | PV, TV, AV, MV, Phc joined with "+" |
| Most audible location | PV, TV, AV, MV, Phc |
| Systolic murmur timing | Early-systolic, Holosystolic, Late-systolic, Mid-systolic |
| Systolic murmur shape | Crescendo, Decrescendo, Diamond, Plateau |
| Systolic murmur pitch | Low, Medium, High |
| Systolic murmur grading | I/VI, II/VI, III/VI |
| Systolic murmur quality | Blowing, Harsh, Musical |
| Diastolic murmur timing | Early-diastolic, Holodiastolic, Mid-diastolic |
| Diastolic murmur shape | Decrescendo, Plateau |
| Diastolic murmur pitch | Low, Medium, High |
| Diastolic murmur grading | I/IV, II/IV, III/IV |
| Diastolic murmur quality | Blowing, Harsh |
| Outcome | Normal, Abnormal |

- Doc inconsistency: one passage of the PhysioNet description lists "Holosystolic" as a diastolic timing option, while the variable table says "Holodiastolic" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Age bins (NICHD): "Neonate: birth to 27 days old", "Infant: 28 days old to 1 year old", "Child: 1 to 11 years old", "Adolescent: 12 to 18 years old", "Young Adult: 19 to 21 years old" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Pregnancy status: "Did the patient report being pregnant during screening?" — [Challenge 2022](https://moody-challenge.physionet.org/2022/). "No ages were available for the pregnant individuals" — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- `training_data.csv` has one row per subject with columns matching the .txt tags. The docs say it is not part of the Challenge data package — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Murmur fields, locations, Campaign, Additional ID and Outcome are training-only. The validation and test .txt files give only Age, Sex, Height, Weight and Pregnancy status — [Challenge 2022](https://moody-challenge.physionet.org/2022/)

### Inferences
- Expect `nan` in every systolic field when Murmur is Absent or Unknown, and in the diastolic fields when there is no diastolic murmur. The local audit should confirm this.
- Pregnant patients probably have Age = `nan`, so age-stratified analyses must handle them separately.

### Gaps
- "Ot" does not appear in any source I read (PhysioNet page, Challenge page, JBHI paper). If the local files contain it, treat it as undocumented and check it in the audit.
- The JBHI paper writes the other-location code as "PhC" and the repeat index as a prefix (`ABCDE_nXY.wav`). PhysioNet and the Challenge use "Phc" and a suffix (`ABCDE_XY_n`). Use the PhysioNet/Challenge convention; the files are the final authority.

## 2. Clinical definitions of the murmur labels and the annotation process

### Takeaway
One expert labeled every murmur for the whole dataset. They listened to and looked at the unfiltered signals without segmentation, blinded to clinical notes, and described each murmur at the location where it was most audible. No inter-rater agreement is reported. Grade is capped at III/VI ("III/VI and above"). Because it depends on whether the murmur was heard at all recorded locations, grade is a patient-level, multi-site judgement, not a per-recording loudness label.

### Cited Findings
- Annotator: "A cardiac physiologist manually classified and characterized murmur events blindly"; "the murmur annotation was performed by the same annotator for the entire dataset"; the annotator listened to and viewed "each non-filtered heart sound signal" "through the Audacity software"; "Note that no segmentation data is used by the expert in order to detect and characterize murmur events." — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The JBHI paper names the annotator's profession differently: "A cardiopulmonologist manually classified and characterized murmur events blindly, and independent of other clinical notes." — [Oliveira et al. 2022 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/). Reyna et al. say "a single cardiac physiologist". Both sources agree there was one annotator.
- Single annotator as a limitation: "There was a single human annotator for labeling the heart murmurs," and the authors expect disagreements between annotators — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Inter-rater agreement: none reported for murmur labels in any of the sources — [Oliveira et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Where attributes come from: "Each murmur was classified (at the auscultation point where it is most audible" — [Oliveira et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- "Murmur locations: Auscultation locations where at least one murmur has been observed"; "Most audible location: Auscultation location where murmurs sounded more intense for the annotator" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Murmur labels are not pathology labels: "The murmur annotations did not indicate whether a murmur was pathological or innocent." — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Timing: "Early-systolic: a murmur has been observed at the beginning of the systolic period" — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/). "Holosystolic, which is a murmur that lasts over the full systolic period"; early-systolic murmurs "happen immediately at the beginning of each systolic period" — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/). Mid- and late-systolic are named but not defined in the paper.
- Shape: "Crescendo: the amplitude of the murmur wave increases over time"; "Diamond: the amplitude of the murmur wave first increases for some time but then decreases"; "Plateau: the amplitude of the murmur wave stays approximately constant over the whole period". Decrescendo is described as decreasing — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/). Diastolic: "only murmurs with decrescendo and plateau shapes have been observed" — same source.
- Pitch: "In general, the higher the pitch is, the higher is the pressure gradient felt in the corresponding heart chamber." — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/). The paper adds that "pitch analysis from auscultation is not trivial or easy to describe" and does not give operational thresholds for Low/Medium/High — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Quality: relates "to the presence of harmonics and the overtones" — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/). Paper definitions: blowing = "a sound caused by turbulent (rough) blood flow through the heart valves"; harsh = "a high-velocity blood flow from a higher to a lower pressure gradient"; "Some innocent murmurs are “musical” in quality." — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Grading (systolic, Levine): "Grade I/VI: if barely audible and not heard/present or not recorded in all auscultation locations"; "Grade II/VI: if soft, but easily heard in all auscultation locations"; "Grade III/VI: if moderately loud or loud."; "grade III/VI denotes all grade III/VI and above (IV/VI, V/VI, and VI/VI)" — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Diastolic grading: I/IV and II/IV defined the same way, III/IV "if moderately loud or loud"; "Grades III/IV and IV/IV are merged together." — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Why the grade is capped: "discrimination among grades III/VI, IV/VI, V/VI, and VI/VI are associated with palpable murmurs" (thrill on palpation, which a recording cannot capture). On recordings missing some locations: "In such cases, murmurs were classified by default as grade I/VI." — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/). The paper also says grades may differ from the original Levine definition when not all locations are available, and that some III/VI cases may really be higher — same source.
- Paper-reported attribute distribution among murmur cases (n=314 murmur entries, systolic and diastolic together): Timing Holosystolic 171, Early-systolic 103, Mid-systolic 27, Late-systolic 3, Early-diastolic 8, Holodiastolic 1, Mid-diastolic 1. Shape Plateau 188, Decrescendo 63, Diamond 58, Crescendo 5. Pitch Low 145, Medium 94, High 75. Systolic grade I/VI 176, II/VI 46, III/VI 82. Quality Harsh 165, Blowing 145, Musical 4. Most audible location (n=305): PV 111, TV 91, MV 63, AV 40 — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/) (full 1,568-patient dataset, not the 942 public patients)
- Systolic/diastolic split in the paper: 294 systolic-only, 1 diastolic-only, 9 both (sums to 304, not 305; an internal inconsistency) — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- The paper suggests filtering and stethoscope differences may affect perceived pitch and shape, which may explain the high share of plateau murmurs — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)

### Inferences
- The attributes (timing, shape, pitch, grade, quality) are **patient-level** labels describing the murmur at the most audible site. Copying them onto every recording, or onto every location in "Murmur locations", is an assumption the documentation does not support. The most defensible recording-level target is the most-audible-location recording.
- Grade I/VI mixes two meanings: a truly faint murmur, and "not heard or not recorded at all locations". A patient with fewer recorded sites can be pushed to I/VI by default. Grade therefore depends on how many sites were recorded, not only on loudness. Any grading model should be checked for confounding with recording count.
- Grade III/VI is a censored "≥III" bin.
- Classes such as Late-systolic (3), Crescendo (5), Musical (4) and all diastolic attributes (≤10 patients in the full dataset) are too rare to train or evaluate on, especially in the 942-patient public subset.

### Gaps
- No inter-rater or intra-rater reliability for any attribute.
- No operational definitions (thresholds) for pitch classes or for mid- versus late-systolic timing.
- Not documented: whether an attribute was ever revised by looking at more than one site, or how the most audible location was chosen when loudness looked similar across sites.

## 3. "Unknown" murmur, Phc / other locations, repeated locations

### Takeaway
"Unknown" means the annotator could not decide whether a murmur was present, which the docs tie to poor signal quality (119 patients in the full dataset). Phc is any non-standard auscultation site. Indexed repeats (e.g. `AV_1`, `AV_2`) are extra recordings at the same site.

### Cited Findings
- "Unknown: The presence or absence of murmurs was unclear for the annotator"; "Overall, 119 participants had recordings that did not meet the required signal quality standards"; "These records were considered as unidentifiable (unknown) by the annotator." — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Challenge wording: Murmur "Indicates if a murmur is present, absent or unidentifiable for the annotator" — [Challenge 2022](https://moody-challenge.physionet.org/2022/)
- Full-dataset counts: Absent 1,144 (73.0%), Present 305 (19.5%), low quality/unknown 119 (7.6%) — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- "Phc corresponds to any other auscultation Location." — [Challenge 2022](https://moody-challenge.physionet.org/2022/). The paper's per-location murmur table lists "Other" at 3 of 846 location-level murmur observations (0.4%) — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Repeats: index suffix for more than one recording per location — [Challenge 2022](https://moody-challenge.physionet.org/2022/). "The choice of locations, the number of recordings at each location, and the duration of the PCGs varied between patients." — [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- "Unknown" is a patient-level quality and uncertainty flag, not a third clinical class. It should not be merged with Absent for attribute tasks. For presence detection it can be kept as its own class (as in the Challenge) or excluded.
- The docs do not say why repeats were taken. Re-recording after a noisy first attempt is plausible but undocumented. Repeats should be grouped with their patient and site.

### Gaps
- No documented reason for repeat recordings, and no documentation of which repeat the annotator relied on.
- No list of which non-standard sites Phc covers.

## 4. Additional ID and patient-level splitting

### Takeaway
Additional ID links two records that belong to the same person who attended both the 2014 and 2015 campaigns. Reyna et al. count 1,568 encounters from 1,452 distinct patients, and the JBHI paper says 116 attended both. The official splits keep each person's records in one set. Any split the project makes must group by person (ID plus Additional ID), not by record ID.

### Cited Findings
- "The second record identifier for subjects that participated to both screening campaigns" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- "Furthermore, 116 patients attended both screening campaign." — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- "1568 patient encounters with 1452 distinct patients"; "Data from patients who participated in multiple screening campaigns belonged to only one" split — [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324). Note 1,568 − 1,452 = 116, which matches the JBHI count.
- Splits used stratified random sampling over the murmur classes, with all data "from the same subject (regardless of the screening campaign)" placed "either in the training, validation, or testing set" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)

### Inferences
- In the public 942-patient set, some patients probably appear under two record IDs with linked Additional IDs. A naive split by record ID would leak the same child across folds, with recordings a year apart that may carry different murmur labels. Build connected components over (Patient ID, Additional ID) and use them as CV groups.
- The two encounters of one child may carry different labels, because murmurs change over time and the 2014 and 2015 campaigns had different quality experts. Do not assume they agree.

### Gaps
- The number of linked pairs inside the public 942 is not documented; the local audit should count them.

## 5. Segmentation .tsv files

### Takeaway
Each recording has a .tsv with (start s, end s, label): 0 unannotated, 1 S1, 2 systole, 3 S2, 4 diastole. Labels were produced semi-automatically by three algorithms and checked or corrected by cardiac physiologists, and kept only for high-quality, representative stretches. Long parts of a recording can therefore be label 0. The .tsv files are released only for the training set.

### Cited Findings
- Three columns: start time, end time, label. 1 = S1, 2 = systolic period, 3 = S2, 4 = diastolic period, 0 = unannotated — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); [Challenge 2022](https://moody-challenge.physionet.org/2022/) (training only)
- Method: three algorithms (logistic-regression HSMM, adaptive-sojourn HSMM, deep CNN) proposed segmentations. Two physiologists reviewed mutually exclusive subsets, and when all suggestions were rejected they would "manually segment at least five heartbeat cycles" — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/). The recordings were "semi-automatically segmented" and corrected "as deemed necessary" — [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- "The signal quality assessment and segmentations were performed by a different expert in each campaign"; experts "inspected the algorithms' outputs on mutually exclusive data" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- "Segmentation labels were retained for sections of heart sound recordings that were considered of high quality" "and representative by the cardiac physiologists" — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Volume: 215,780 annotated heart sounds in the full dataset — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- The murmur annotator did not use the segmentation — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- v1.0.3 fixed a missing segmentation file (50782_MV) — see section 7.

### Inferences
- The .tsv files are good for cutting S1/systole/S2/diastole windows, and for checking timing labels (early/mid/late/holo) against the systolic interval. Only labels 1–4 are reliable; label 0 regions are unvetted, not "noise".
- The segmentation is algorithm-proposed and expert-accepted, not fully hand-drawn, so boundary precision is limited by the algorithms.
- The two segmentation experts never overlapped, so there is no segmentation agreement statistic.

### Gaps
- No documented per-recording coverage. Whether every .wav has a non-empty .tsv must be checked locally.

## 6. Splits and recording characteristics

### Takeaway
v1.0.3 on PhysioNet holds only the public Challenge training set: 942 patients, 3,163 recordings. The hidden validation and test data (40%) were not released in the sources I read. Recordings were made with a Littmann 3200 via the DigiScope Collector at 4 kHz, 16-bit, 4.8–80.4 s.

### Cited Findings
- "The training set contains 3163 recordings from 942 patients"; the remaining 40% was kept hidden for validation and test; the hidden sets "only contain heart sound recordings and demographic information" — [Challenge data project](https://physionet.org/content/challenge-2022/1.0.0/); [Challenge 2022](https://moody-challenge.physionet.org/2022/)
- Split proportions: 60% public training, 10% private validation, 30% test — [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324). The JBHI paper, written before the expansion, says only 70% would be public and 30% kept private — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/) (superseded by the actual 60/10/30 release)
- The PhysioNet abstract counts (5,272 recordings, 1,568 subjects) describe the full collection, not the files in the download — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Reported totals conflict: 5,282 recordings (JBHI and arXiv abstract), 5,272 (PhysioNet), and 5,268 in one passage of Reyna et al. — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/); [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Device and signal: Littmann 3200 stethoscope with the DigiScope Collector; "The signal was sampled at 4KHz and with a 16-bits resolution", normalized to [-1, 1] — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Duration: 4.8–80.4 s, mean 22.9 ± 7.4 s, more than 33.5 h in total (PhysioNet). By campaign: CC2014 mean 28.7 s (5.3–80.4), CC2015 mean 19.0 s (4.8–45.4) — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Collection: two "Caravana do Coração" campaigns in Northeast Brazil (Jul–Aug 2014, Jun–Jul 2015). Ages 0–21. Ambulatory recording by one operator, with noise from stethoscope rubbing, speech, crying and laughter — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Outcome: "the pediatric cardiologist's overall assessment of the patient's cardiac condition", made by someone who "did not have access to the digital auscultations and the murmur gradings". It was based on all clinical notes, including echocardiography where available — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- The project's whole labeled universe is the 942 public patients. Class counts will be roughly 60% of the paper's full-dataset numbers, so rare attribute classes shrink to single digits.
- CC2014 recordings are longer on average, which is a campaign/duration confound to control for.

### Gaps
- I found no release of the hidden validation/test labels in the sources I read. The Challenge pages promise release "after the end of the 2022 Challenge", but no later version with them was found.

## 7. Version history / errata

### Takeaway
1.0.0 was the initial ~30% release. 1.0.1 grew it to the 60% Challenge training set and introduced the per-patient .txt and the .tsv naming. 1.0.2 added Outcome. 1.0.3 fixed one segmentation file (patient 50782). The papers also contain several internal count inconsistencies.

### Cited Findings
- Dates: 1.0.0 Jan 11 2022; 1.0.1 Jan 28 2022; 1.0.2 Apr 29 2022; 1.0.3 May 10 2022 — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- 1.0.1: "The initial 30% of the dataset is augmented with another 30% of the dataset to create the training set"; `training_data.csv` updated; per-subject `.txt` files added; segmentation files "(previously with `.txt` extension) are renamed to `.tsv` files"; no Outcome variable yet — [PhysioNet v1.0.1](https://physionet.org/content/circor-heart-sound/1.0.1/)
- 1.0.2: "The clinical outcomes are added to the text files (`.txt`) of the training set"; `training_data.csv` updated with outcomes — [PhysioNet v1.0.2](https://physionet.org/content/circor-heart-sound/1.0.2/)
- 1.0.3: "Version 1.0.3 made corrections to a missing `.tsv` file."; `50782_MV.tsv` removed, `50782_MV_1.tsv` and `50782_MV_2.tsv` added, `50782.txt` updated — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Paper inconsistencies: pregnant 8.1% in the text versus 7.0% in a table; location recording counts sum to 5,283 instead of 5,282; systolic/diastolic counts sum to 304 instead of 305 — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- The Challenge site reports no data errata and notes that the official phase (May 2022) used "updated data and new scoring functions" — [Challenge 2022](https://moody-challenge.physionet.org/2022/)

### Inferences
- Code or papers built on 1.0.0 or 1.0.1 have no Outcome labels and a different patient set. Results are only comparable within 1.0.2 or 1.0.3, which differ only for patient 50782.

### Gaps
- No release notes found for 1.0.0 itself. I did not search community forums or GitHub issues for unofficial errata.

## 8. Which outputs the labels support (assessment)

### Takeaway
Presence (Present/Absent/Unknown) and most-audible location are directly labeled and reasonably sized. The systolic attributes are patient-level, single-annotator labels with heavy class imbalance. Diastolic attributes, and rare classes within the systolic fields, cannot support supervised modeling in the 942-patient public set.

### Cited Findings (basis)
- One annotator, no inter-rater statistics — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Attributes described at the most-audible site — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Grade capped at III/VI, defaults to I/VI with missing locations, and is assessed by auscultation of recordings, not echo or palpation — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/); [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Diastolic murmurs are rare (about 10 patients in the full dataset) and the paper says they are faint and harder to detect — [Oliveira et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)
- Murmur labels say nothing about innocent versus pathological — [Reyna et al.](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences (support rating; all inference)

| Output | Support | Main caveats |
|---|---|---|
| Presence (Present/Absent/Unknown), patient level | Strong | Single annotator. Unknown is a quality flag. "Absent" means not heard by the annotator, not echo-confirmed. |
| Murmur heard at location X (from "Murmur locations"), per recording | Moderate | Gives per-site presence, but not per repeat; Phc is very rare. Absence at a site may mean the site wasn't recorded. |
| Most audible location | Moderate | One subjective choice per patient. Classes are fairly balanced (PV>TV>MV>AV). Must be restricted to sites that were actually recorded. |
| Systolic timing | Moderate for Holo vs Early; weak for Mid; unusable for Late (n≈3) | Patient level, taken from the most-audible site. Can be cross-checked with the .tsv systole boundaries. |
| Systolic shape | Moderate for Plateau/Decrescendo/Diamond; unusable for Crescendo (n≈5) | Plateau may be inflated by filtering and perception (paper's own caveat). |
| Systolic grade | Weak to moderate | III/VI is "≥III". I/VI is partly an artifact of missing locations. Grade is a multi-site judgement, so not a per-recording loudness label. No thrill assessment. |
| Systolic pitch | Weak to moderate | No operational definition; the paper calls pitch hard to describe. |
| Systolic quality | Moderate for Harsh vs Blowing; unusable for Musical (n≈4) | Single annotator; definitions are qualitative. |
| Any diastolic attribute | Not supported | About 10 patients in the full dataset, fewer in the public set. |
| Outcome (Normal/Abnormal) | Separate task | A different expert made it from clinical notes and echo, not from the recordings. Not a murmur label. |

### Gaps
- Exact class counts within the public 942 patients must come from the local audit; the paper's counts cover all 1,568.
