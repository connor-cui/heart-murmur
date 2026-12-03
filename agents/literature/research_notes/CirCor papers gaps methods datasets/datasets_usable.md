# Public heart-sound datasets a student project can download and use (status 3 Dec 2026)

Scope: every public phonocardiogram (PCG) dataset that the murmur literature uses and that a student project could plausibly download, checked against the dataset's own page where possible on 3 Dec 2026. Use codes: **(a)** external test of a CirCor-trained murmur grade/timing model; **(b)** train or test a heartbeat (S1/systole/S2/diastole) segmenter; **(c)** unlabeled audio for self-supervised pretraining or BatchNorm adaptation; **(d)** face-validity check (for example, do predicted "harsh"/"diamond" murmurs cluster in aortic-stenosis patients?). "Unverified" means I could not confirm the item on a primary page. No datasets were downloaded. Two small metadata CSVs from PhysioNet 2016 were read through the web tool to count labels.

## Q0. Master table: what each dataset offers, and what to use it for

### Takeaway
No public dataset other than CirCor can serve as a real external test (a) for grade, shape, pitch or quality. Two datasets come close on timing only: HLS-CMDS, a manikin set with early, mid and late systolic murmur classes, and PhysioNet 2016 training-b, which marks murmurs as weak or strong and systolic or diastolic in adult coronary-artery-disease patients. The best segmenter test (b) is PhysioNet 2016, with S1/systole/S2/diastole labels on every recording not marked "unsure", followed by PASCAL Set A/B normal-subset S1/S2 files. The best face-validity sets (d) are BMD-HS, which uses the same 4 kHz Littmann 3200 as CirCor and has echo-confirmed AS/AR/MR/MS, and PhysioNet 2016 training-c, which has 12 AS and 12 MR recordings. ZCHSound is the only large pediatric non-CirCor set and fits (c) best, but its official site now serves a mismatched TLS certificate and its GitHub mirror has no licence file.

### Cited Findings

**Master table** (S = subjects, R = recordings; links go to the page each fact was verified on)

| Dataset | Download URL (verified 3 Dec 2026) | Licence / access | Size (S / R) | Age | Fs | Sites | Labels | Overlaps CirCor? | Fits |
|---|---|---|---|---|---|---|---|---|---|
| **CirCor DigiScope v1.0.3** (reference) | [physionet.org/content/circor-heart-sound/1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/); ZIP 449.5 MB | ODC-By 1.0, open, no registration ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)) | Full: 1,568 S / 5,272 R; public ≈60% ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)); local audit 942 S / 3,163 R ([project report](../../reports/Multi%20spot%20murmur%20characterization.md)) | Children (3 days–30 y per [Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)) | 4 kHz (Littmann 3200) ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)) | AV, PV, TV, MV (+ other) | Murmur presence, locations, most-audible site, systolic and diastolic timing, shape, pitch, grade, quality; outcome; .tsv S1/sys/S2/dia segmentation checked by an expert ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)) | — | Training set |
| **PhysioNet/CinC 2016** | [physionet.org/content/challenge-2016/1.0.0](https://physionet.org/content/challenge-2016/1.0.0/); full ZIP 1011.4 MB, training.zip 181.3 MB, annotations.zip 10.1 MB | ODC-By 1.0, open ([PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/)) | Training a–f: 764 S / 3,153 R; hidden test 308 S / 1,277 R ([Clifford et al. 2016](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)) | Mostly adults; "children and adults" ([PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/)) | Resampled to 2 kHz ([PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/)) | Varies by source; "one of nine locations" | Normal/abnormal/unsure; signal quality; S1/sys/S2/dia for all non-unsure records (Springer HSMM, then manual review) ([Clifford et al. 2016](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)); diagnoses per database (see Q1) | No (independent sources; inference) | **(b)** primary, (c), (d) via training-a/c, weak (a) via training-b |
| **PASCAL CHSC 2011** (Sets A and B) | Original page [peterjbentley.com/heartchallenge](http://www.peterjbentley.com/heartchallenge/index.html), but its file host `istethoscope.peterjbentley.com` did not resolve (DNS ENOTFOUND, 3 Dec 2026). Mirror: [Kaggle kinguistics/heartbeat-sounds](https://www.kaggle.com/datasets/kinguistics/heartbeat-sounds), 159.4 MB | Original page names no licence and asks for a citation plus email registration of interest ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)). Kaggle mirror says "CC0: Public Domain", set by the re-uploader ([Kaggle API](https://www.kaggle.com/api/v1/datasets/view/kinguistics/heartbeat-sounds)) | A: 176 R (iPhone iStethoscope app); B: 656 R (DigiScope, hospital); subjects not stated ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)) | Unstated (A: general public; B: clinical, Recife, Brazil ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf))) | 4 kHz per [Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf); original page silent (unverified) | Unstated | A: normal/murmur/extra sound/artifact; B: normal/murmur/extrasystole; S1/S2 location CSVs for the *normal* subsets only (Atraining_normal_seg.csv, Btraining_normal_seg.csv; set_a_timing.csv on Kaggle) | No recording overlap (B predates CirCor's 2014–15 campaigns). Same region and device family, and organisers include Coimbra (CirCor team) ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)) | (b) small test, (c); murmur class too coarse for (a) |
| **ZCHSound** | Official [zchsound.ncrcch.org.cn](http://zchsound.ncrcch.org.cn/) served a TLS certificate for a different domain (qwen.xunji.tech) on 3 Dec 2026, so it is unverified and unsafe. Mirror: [GitHub WeiJieOvO/ZCHSound-Dataset](https://github.com/WeiJieOvO/ZCHSound-Dataset), ZCHSound.zip via Git LFS (size not shown) | **No licence file**; README says "refer to the paper and the original project website for usage terms" ([GitHub](https://github.com/WeiJieOvO/ZCHSound-Dataset)); no registration mentioned | 1,259 S, 1 R each: 941 "clean" + 318 noisy newborns (first 5 days) ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)) | **Pediatric**, 2 days–14 y | 8 kHz ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf); [Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13223271/)) | Not stated; supine; ChildCare G-100 smart stethoscope ([Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13223271/)) | Normal/ASD/PDA/PFO/VSD (two-expert diagnosis with ultrasound); quality split; no murmur attributes or segmentation reported | No (China, different cohort) | **(c)** best pediatric unlabeled pool; (d) for CHD (VSD → holosystolic expected) |
| **BMD-HS (BUET)** | [github.com/sani002/BMD-HS-Dataset](https://github.com/sani002/BMD-HS-Dataset). The paper's URL github.com/mHealthBuet/BMD-HS-Dataset returned **404** | **CC BY-NC-ND 4.0** (LICENSE file) ([GitHub](https://github.com/sani002/BMD-HS-Dataset)); no registration | Paper: 108 S / 864 R ([arXiv 2409.00724](https://arxiv.org/html/2409.00724v1)). Repo README: 59 patients, 872 .wav in train/ ([GitHub](https://github.com/sani002/BMD-HS-Dataset)). The two counts **conflict** | Adults (age bands, mostly 20–45) | 4 kHz, **Littmann 3200 (same device as CirCor)** | Aortic, pulmonic, tricuspid, mitral × sitting/supine = 8 × 20 s | Multi-label AS/AR/MR/MS/multi-disease/normal, echo-confirmed; age band, sex, smoking. No murmur attributes or segmentation | No | **(d)** best; (c) |
| **HLS-CMDS** | [UCI 1202](https://archive.ics.uci.edu/dataset/1202) (HLS-CMDS.zip 35.9 MB); also [Mendeley 8972jxbpmp](https://data.mendeley.com/datasets/8972jxbpmp/3) | **CC BY 4.0** ([UCI](https://archive.ics.uci.edu/dataset/1202)) | 535 R: 50 heart, 50 lung, 145 mixed + 145 + 145 sources; **manikin** | n/a (manikin) | 22,050 Hz | Heart: Apex, RUSB, LUSB, LLSB, RC, LC | Heart classes NH, ESM, MSM, LSM, LDM, S3, S4, AF, T, AVB ([UCI](https://archive.ics.uci.edu/dataset/1202)); names (Early/Mid/Late Systolic Murmur, Late Diastolic Murmur) per [Mendeley listing](https://data.mendeley.com/datasets/8972jxbpmp/3) | No | (a)-lite timing sanity check only; (d) |
| **Yaseen & Kwon 2018** | [github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-) (.rar per class) | **No licence stated**; audio taken from books ("Auscultation skills CD", "Heart sound made easy") and 48 websites ([Yaseen et al. 2018](https://www.mdpi.com/2076-3417/8/12/2344)) | 1,000 R (200 each N/AS/MR/MS/MVP); subjects not reported | Unknown | 8 kHz (resampled) | Unknown | Disease class only | No | (d) only, with heavy caveats |
| **EPHNOGRAM** | [physionet.org/content/ephnogram/1.0.0](https://physionet.org/content/ephnogram/1.0.0/), ZIP 6.4 GB | ODC-By 1.0, open | 24 S / 69 R (8 × 30 s rest, 61 × 30 min exercise; page also says 62) | Adults 23–29, healthy, all male | 8 kHz | Chest, custom stethoscope; **simultaneous ECG** | Activity, low-quality flags; no S1/S2 or murmur labels | No | (c); (b) only with ECG-derived timing (no expert labels) |
| **SUFHSDB** (fetal) | [physionet.org/content/sufhsdb/1.0.1](https://physionet.org/content/sufhsdb/1.0.1/), ZIP 632.6 MB | ODC-By 1.0, open | 109 pregnant women; 119 fetal + 92 maternal R | Fetal / maternal adults | 16 kHz (some 44.1 kHz) | Maternal abdomen (JABES stethoscope) | Obstetric metadata; no beat labels | No | Not useful (fetal abdominal PCG); at most (c) |
| **Michigan Heart Sound & Murmur Library** | [Deep Blue record](https://deepblue.lib.umich.edu/items/d9d03331-12f5-414e-9c19-3c5985bedb49) (~24.6 MB ZIP per search snippet; page 403 to my fetcher) | Licence file exists, **contents not read** (unverified) | Teaching set, count unverified | — | — | — | Named murmur teaching examples (unverified) | No | (d) anecdotal at most |
| **HeartWave** (IEEE Access 2023) | No download location found ([DOAJ record](https://doaj.org/article/541a1c86210644a3918bdc2818c57708) blocked 403) | Unverified | 1,353 R, 9 classes, cardiologist-annotated (search snippet) | Unverified | — | — | Disease/sound classes | No | Not usable until a host is found |
| **Regurgitation dataset (Data in Brief 63:112081, Dec 2025)** | Mendeley [10.17632/jfbdvjw6sf.1](https://data.mendeley.com/datasets/jfbdvjw6sf/1) (connection reset); article page 403 | Unverified | Unverified | Unverified | Unverified | Littmann 3200 per search snippet | AR/MR/TR + healthy (search snippet) | No | Possible (d), needs checking |
| **CaReSound** (HF tsnngw/CaReSound) | [huggingface.co/datasets/tsnngw/CaReSound](https://huggingface.co/datasets/tsnngw/CaReSound) | Apache-2.0 (as declared by the re-packager) | 32.6k QA rows | — | — | — | QA pairs from ICBHI, KAUH, CirCor, SPRSound, ZCHSound; murmur grade/location questions come **from CirCor** | **Yes (derived from CirCor)** | None (not independent) |

**Per-dataset recommendations**
- **PhysioNet 2016**: use for **(b)**, as the main cross-device, cross-population segmenter test: S1/sys/S2/dia for all non-unsure training recordings, 84,425 hand-reviewed beats ([Clifford et al. 2016](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)). Use it for **(c)** too. For **(d)**, use training-c (12 AS, 12 MR, 7 controls) and training-a (17 "AD" aortic disease, 134 MVP, 118 benign murmur) from `Online_Appendix_training_set.csv` (my count from the [PhysioNet CSV](https://physionet.org/files/challenge-2016/1.0.0/annotations/Online_Appendix_training_set.csv)). It gives a **weak (a)** through training-b murmur strength and systolic/diastolic fields (Q1).
- **BMD-HS**: use for **(d)**: AS should enrich "harsh"/"diamond"/"mid-systolic", and MR "holosystolic"/"plateau"/"blowing". It has the same device and 4 kHz rate as CirCor, but adults. Use it for **(c)** too, internally only (ND licence, see Q5).
- **HLS-CMDS**: use only as a **timing sanity check** (do ESM, MSM and LSM files get early, mid and late predictions?). The audio is manikin audio at 22.05 kHz, with only 50 heart-only files across 10 classes. Do not call it an external clinical test.
- **ZCHSound**: use for **(c)** pediatric adaptation, and for an exploratory **(d)** (VSD is expected to give holosystolic, harsh murmurs; ASD is classically a soft systolic ejection murmur). The licence is unclear (Q5).
- **PASCAL**: use as a small **(b)** test on normal-subset S1/S2 locations and for **(c)**. Prefer the original files if the host comes back; the Kaggle CC0 tag is the uploader's claim.
- **EPHNOGRAM**: use for **(c)** only (adult exercise noise). ECG-referenced S1 timing is possible but is not an expert PCG annotation.
- **Yaseen 2018**: use for **(d)** only, as a sanity check on textbook AS/MR/MS/MVP murmurs. It has no licence, the material may be copyrighted, and it is not a patient cohort.
- **SUFHSDB, CaReSound, HeartWave, Michigan, Data in Brief 2025**: do not plan on these. They are either the wrong signal (fetal), derived from CirCor, or unverified.

### Inferences
- PASCAL Set B cannot contain CirCor recordings, because the 2011 challenge predates CirCor's 2014–2015 campaigns ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)). It is still the closest "domain-near" external audio (DigiScope, Recife, overlapping team).
- BMD-HS is the only external clinical set that shares CirCor's exact device and sampling rate, so device shift is minimised and the change is mainly population shift (adults with valve disease).
- For any of these, a face-validity result should be called exploratory. None carries murmur attribute ground truth, so agreement only shows plausibility.

### Gaps
- BMD-HS true size (108 S / 864 R in the paper vs 59 patients / 872 .wav in the repo README). Needs checking after download.
- ZCHSound licence, chest site, file format and ZIP size. The official site could not be reached safely.
- PASCAL sampling rate (Han et al. say 4 kHz; the original page is silent) and Set B patient ages.
- Michigan, HeartWave and Data in Brief 2025: the pages were blocked (403 or connection reset), so their licence and content are unverified.

## Q1. Does any public dataset besides CirCor carry murmur timing, grade, shape, pitch or quality labels?

### Takeaway
No public clinical dataset found carries CirCor-style murmur attributes (timing, Levine grade, shape, pitch, quality). Only two partial exceptions exist: HLS-CMDS has early, mid and late systolic murmur classes from a manikin, and PhysioNet 2016 training-b (adult CAD, Aalborg-type data) has per-recording murmur strength (weak/strong) and phase (systolic/diastolic) codes. No 2025–2026 release with attribute labels turned up.

### Cited Findings
- HLS-CMDS heart classes include ESM, MSM, LSM and LDM ([UCI 1202](https://archive.ics.uci.edu/dataset/1202)), listed as "Early Systolic Murmur, Mid Systolic Murmur, Late Systolic Murmur, Late Diastolic Murmur" on the [Mendeley record](https://data.mendeley.com/datasets/8972jxbpmp/3). The recordings come from a clinical manikin, with 50 heart-only recordings in total ([UCI](https://archive.ics.uci.edu/dataset/1202)).
- PhysioNet 2016 `Online_Appendix_training_set.csv` has the columns "Murmurs (2=None 3=Weak 4=Strong 6=Unclear)" and "Murmur Location (2=Sys,3=Dia,4=Both)" ([PhysioNet CSV](https://physionet.org/files/challenge-2016/1.0.0/annotations/Online_Appendix_training_set.csv)). My tabulation shows they are filled **only for training-b** (490 recordings, 106 subjects). Normal 386 are all "None". CAD: weak+systolic 37, strong+systolic 26, weak+diastolic 11, none 25, unclear 4, other 1. The other databases (a, c–f) have these fields empty (same CSV).
- PhysioNet 2016 diagnoses (same CSV, my counts): training-a MVP 134, Benign 118, Normal 117, MPC 23, AD 17; training-b Normal 386, CAD 104; training-c MR 12, AS 12, Controls 7; training-d Pathologic 28, Normal 27; training-e Normal 1,871, CAD 183; training-f Normal 80, Pathologic 34. "AD" = "Aortic disease" and "AS" = "Aortic stenosis" per [Online_Appendix_Diagnosis_meanings.csv](https://physionet.org/files/challenge-2016/1.0.0/annotations/Online_Appendix_Diagnosis_meanings.csv).
- ZCHSound labels are diagnosis classes (Normal, ASD, PDA, PFO, VSD) ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)). A 2026 user of the data reports labels set by two cardiac experts with ultrasound confirmation and does not mention murmur labels ([Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13223271/)).
- BMD-HS has multi-label disease flags plus echo reports. The paper describes no murmur timing, shape, grading or segmentation annotations ([arXiv 2409.00724](https://arxiv.org/html/2409.00724v1); [GitHub](https://github.com/sani002/BMD-HS-Dataset)).
- Yaseen 2018 has disease classes only ([MDPI](https://www.mdpi.com/2076-3417/8/12/2344)). PASCAL has normal/murmur/extra sound classes only ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)).
- Han et al. (CinC 2024), who pooled CirCor, PhysioNet 2016, PASCAL and ZCHSound, state "only the PhysioNet 2022 dataset includes labels for both murmur detection and clinical outcome" ([CinC 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)).
- CaReSound's murmur QA (grade, most-audible location) is derived from CirCor ([HF](https://huggingface.co/datasets/tsnngw/CaReSound)), so it adds no independent labels.
- Searches for a 2025–2026 public dataset with Levine grade or timing labels returned only CirCor-based work ([search: CirCor/2209.13385/2501.13884 results](https://arxiv.org/pdf/2209.13385)).

### Inferences
- A "timing" external check is possible in two weak forms. (1) HLS-CMDS ESM/MSM/LSM should map onto CirCor's early/mid/late systolic classes (CirCor also has holosystolic, HLS-CMDS does not). (2) PhysioNet 2016 training-b systolic vs diastolic murmur flags can test whether systolic predictions fire. Training-b "weak/strong" is not a Levine grade, but a coarse soft-vs-loud ordinal check is defensible if labelled exploratory. The recordings are 2 kHz (resampled), from adults with CAD, and the murmur labels are per recording.
- Shape, pitch and quality have **no** external ground truth anywhere public. Disease-proxy enrichment (AS → harsh, diamond, crescendo-decrescendo; MR → blowing, plateau, holosystolic) on BMD-HS, PhysioNet 2016 training-a/c, ZCHSound VSD or Yaseen is the only route, and it is face validity (d), not accuracy.

### Gaps
- The full 2016 PhysioNet test-set metadata (Test-g, Test-i) is not public, so it is unknown whether murmur codes exist there.
- I could not open the ZCHSound ZIP, which the brief forbade, so there may be unreported label fields. The paper and the 2026 user describe none.
- The CinC 2022 hidden-set labels presumably carry the same attributes as the public set, but they are not released (Q4).

## Q2. Which datasets have expert S1/S2 segmentation annotations usable to test a CirCor-trained segmenter on other devices or populations?

### Takeaway
PhysioNet 2016 is the only large one. It has reference S1/systole/S2/diastole states for every training recording not marked "unsure", produced by the Springer HSMM and then hand-reviewed by a single person (84,425 beats in a–f), at 2 kHz across 6 databases and several devices. PASCAL Sets A/B give S1/S2 locations for the normal subsets only. No other candidate has PCG segmentation labels. EPHNOGRAM's simultaneous ECG allows an R-peak-referenced S1 proxy, but that is not an expert annotation.

### Cited Findings
- "Reference segmentation annotations of the four heart sound states (S1, systole, S2 and diastole) were provided for all recordings that were not labelled as 'unsure'. The reference annotations were obtained by applying... Springer et al... Subsequently, manual review was performed by a single individual to correct any obvious mistakes" ([Clifford et al. 2016](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)).
- Beats after hand correction: training-a 14,559, b 3,353, c 1,808, d 853, e 59,593, f 4,259, total 84,425. Unsure share is 4.2–24.9% by database ([Clifford et al. 2016, Table 1](https://moody-challenge.physionet.org/2016/papers/challenge2016.pdf)).
- PhysioNet ships `annotations/hand_corrected/`, `annotations/springer_alg/` and `annotations/updated/` ([PhysioNet annotations dir](https://physionet.org/content/challenge-2016/1.0.0/annotations/)). The CSV column "# Beats requiring hand correction" is non-zero for 652 of 3,153 training recordings (my count; [CSV](https://physionet.org/files/challenge-2016/1.0.0/annotations/Online_Appendix_training_set.csv)).
- A later paper notes some of the organiser-corrected annotations "were still questionable and required re-annotations" for databases other than training-a (per search snippet of [arXiv 2004.03712](https://arxiv.org/pdf/2004.03712); not read in full).
- PASCAL: `Atraining_normal_seg.csv` (Set A normal) and `Btraining_normal_seg.csv` (Set B normal) give S1/S2 locations. The number of annotated files is not stated ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)). The Kaggle mirror includes `set_a_timing.csv`, "gold-standard timing for the normal recordings in Set A" ([Kaggle API](https://www.kaggle.com/api/v1/datasets/view/kinguistics/heartbeat-sounds)). Set A normal has 31 files and Set B normal 320 files (including noisy) ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)).
- CirCor's own .tsv labels come from three algorithms checked by an expert, who annotated manually where they disagreed ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)).
- EPHNOGRAM has simultaneous ECG + PCG but no S1/S2 annotations ([PhysioNet](https://physionet.org/content/ephnogram/1.0.0/)). ZCHSound, BMD-HS, HLS-CMDS, Yaseen and SUFHSDB describe no segmentation annotations (pages above).

### Inferences
- PhysioNet 2016 labels are "HSMM + correction of obvious mistakes", like CirCor's "algorithms + expert arbitration". Agreement with them partly measures agreement with Springer's HSMM, which should be stated when reporting.
- CirCor is 4 kHz and PhysioNet 2016 is 2 kHz, so a CirCor segmenter must run on 2 kHz-resampled input (or be retrained at 2 kHz) for this test. Features above 1 kHz are lost.
- PhysioNet 2016 training-a (MITHSDB-type: MVP, benign murmurs, AD) is the subset where murmurs most often fill systole, so it is the hardest and most relevant segmenter test for murmur work.

### Gaps
- The exact number of recordings in `hand_corrected/` was not visible on the directory page.
- PASCAL segmentation file row counts are unknown until downloaded, and the original host is down.

## Q3. Which are pediatric, and which match CirCor's device or 4 kHz sampling rate?

### Takeaway
ZCHSound is the only sizeable public pediatric set besides CirCor (1,259 children, 8 kHz, a different stethoscope). PhysioNet 2016 is essentially adult (6 child-aged recordings found in the training metadata). BMD-HS matches CirCor's device and 4 kHz rate exactly but is adult. PASCAL is 4 kHz per Han et al. and Set B used a DigiScope in Recife, the CirCor region.

### Cited Findings
- ZCHSound: ages 2 days–14 years, 8 kHz, 941 clean + 318 noisy newborns ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)); ChildCare G-100 smart stethoscope, supine ([Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13223271/)).
- CirCor: Littmann 3200, 4 kHz, ages 3 days–30 years ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)).
- BMD-HS: 3M Littmann 3200, diaphragm mode, 4 kHz, adults, NICVD Dhaka ([arXiv 2409.00724](https://arxiv.org/html/2409.00724v1)).
- PhysioNet 2016: resampled to 2 kHz; "both healthy subjects and pathological patients include both children and adults" ([PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/)). In the training metadata, ages are filled only for c, e and f. Only 3 recordings in e (ages 10–12) and 3 in f (ages 16–17) are under 18; training-c ages are 18–90 (my count, [CSV](https://physionet.org/files/challenge-2016/1.0.0/annotations/Online_Appendix_training_set.csv)).
- PASCAL: 4 kHz; Set B from DigiScope in a clinical unit in Recife ([Han et al. 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)).
- Other rates: HLS-CMDS 22,050 Hz ([UCI](https://archive.ics.uci.edu/dataset/1202)); EPHNOGRAM 8 kHz ([PhysioNet](https://physionet.org/content/ephnogram/1.0.0/)); SUFHSDB 16 kHz ([PhysioNet](https://physionet.org/content/sufhsdb/1.0.1/)); Yaseen 8 kHz ([MDPI](https://www.mdpi.com/2076-3417/8/12/2344)).
- Not public: DigiScope Portugal (29 youths, 4 kHz) and Heart Sounds Shenzhen are listed as not public in a 2025 CHD dataset review ([arXiv 2501.04493](https://arxiv.org/html/2501.04493v1)).

### Inferences
- For BatchNorm or self-supervised adaptation toward a *pediatric, different-device* domain, ZCHSound (downsampled 8 → 4 kHz) is the only option. For a *same-device, different-population* shift, BMD-HS is.
- Data at 8 kHz or above can be downsampled to 4 kHz without loss relative to CirCor. PhysioNet 2016 (2 kHz) cannot be upsampled meaningfully, so models must accept band-limited input.

### Gaps
- Most PhysioNet 2016 databases lack age fields (a, b, d), so pediatric content there cannot be fully excluded.
- PASCAL Set B ages are not documented.

## Q4. Is the CirCor hidden validation/test set (used by Nogueira et al. 2026 with 735 of 1,568 patients) available to anyone now?

### Takeaway
No. As of 3 Dec 2026 the latest CirCor version on PhysioNet is still v1.0.3 (10 May 2022). The challenge pages still describe the 40% validation/test split as hidden, with a promise of release "after the end of the Challenge" that has not been fulfilled. Nogueira et al. are the dataset creators' group, which is the likely reason they could use all 1,568 patients.

### Cited Findings
- Versions listed: 1.0.0 (11 Jan 2022), 1.0.1 (28 Jan 2022), 1.0.2 (29 Apr 2022), 1.0.3 (10 May 2022). None includes the validation/test sets ([PhysioNet project page](https://physionet.org/content/circor-heart-sound/)).
- "the validation and testing sets not being provided in the current release to comply with the Challenge requirements... These data will be released in this project after the end of the Challenge" ([PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)).
- The challenge site still reads "we have retained the remaining 40% as a hidden data for validation and test purposes... will be released only after the end of the 2022 Challenge", and "The private validation and test sets only contain heart sound recordings and demographic information" (that is, what participant code could see) ([Moody Challenge 2022](https://moody-challenge.physionet.org/2022/)).
- Nogueira's companion paper: "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion" ([arXiv 2608.21499](https://arxiv.org/html/2608.21499)). Its authors include Oliveira and Coimbra (Nogueira, Oliveira, Ferreira, Coimbra, Jorge), per the project bibliography ([arXiv 2608.21499](https://arxiv.org/abs/2608.21499)). Oliveira is first author of the CirCor dataset paper ([Oliveira et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9253493/)).
- A search for a public release of the hidden CirCor data found none ([search results incl. PhysioNet challenge-2022](https://physionet.org/content/challenge-2022/)).

### Inferences
- Outside researchers can only reach the hidden set indirectly (none of the found pages describes a request route). The Nogueira cohort cannot be rebuilt from public data, which is consistent with the earlier project report.
- Han et al. (CinC 2024) quote 1,568 patients / 5,282 recordings for "PhysioNet 2022" in their dataset table ([CinC 2024](https://cinc.org/archives/2024/pdf/CinC2024-023.pdf)). This looks like a copy of the dataset description, not evidence of access.

### Gaps
- Whether the CirCor authors grant hidden-set access on request (no data-access statement found). The only route is to email the corresponding authors.

## Q5. Access conditions, licence problems and practical notes (download size, format)

### Takeaway
Everything on PhysioNet (CirCor, 2016, EPHNOGRAM, SUFHSDB) is open under ODC-By 1.0 with no registration. HLS-CMDS is CC BY 4.0 with no registration. BMD-HS is CC BY-NC-ND 4.0, which allows research use but not sharing modified copies and arguably not sharing derived artefacts. ZCHSound, Yaseen and the original PASCAL files carry no explicit licence, and ZCHSound's official site and PASCAL's file host are effectively broken.

### Cited Findings
- **CirCor**: ODC-By 1.0, "Anyone can access the files"; ZIP 449.5 MB, 558.9 MB uncompressed; WAV + .hea + .tsv + .txt ([PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)).
- **PhysioNet 2016**: ODC-By 1.0, open; full ZIP 1011.4 MB (≈1.1 GB uncompressed); training.zip 181.3 MB (text elsewhere says 169 MB); validation.zip 17.5 MB; annotations.zip 10.1 MB; .wav at 2 kHz ([PhysioNet](https://physionet.org/content/challenge-2016/1.0.0/)).
- **EPHNOGRAM**: ODC-By 1.0; 6.4 GB ZIP, 10.5 GB uncompressed; .mat and WFDB .dat/.hea ([PhysioNet](https://physionet.org/content/ephnogram/1.0.0/)).
- **SUFHSDB**: ODC-By 1.0; 632.6 MB ZIP; WAV + .hea ([PhysioNet](https://physionet.org/content/sufhsdb/1.0.1/)).
- **HLS-CMDS**: CC BY 4.0; 35.9 MB ZIP; .wav (~15 s) + CSV ([UCI](https://archive.ics.uci.edu/dataset/1202)).
- **BMD-HS**: CC BY-NC-ND 4.0; attribution "BUET Multi-disease Heart Sound Dataset (c) 2024 mHealth Lab"; .wav + train.csv + additional_metadata.csv; size not stated. The MD and N columns use the opposite 0/1 coding to the disease columns ([GitHub](https://github.com/sani002/BMD-HS-Dataset)). The URL printed in the paper (mHealthBuet) returns 404, and the paper's own hyperlink points to a sani002 path ([arXiv 2409.00724](https://arxiv.org/html/2409.00724v1)).
- **ZCHSound**: GitHub mirror has no LICENSE; "Please refer to the paper and the original project website for usage terms"; ZIP via Git LFS ([GitHub](https://github.com/WeiJieOvO/ZCHSound-Dataset)). The official site failed TLS verification on 3 Dec 2026: "Host: zchsound.ncrcch.org.cn. is not in the cert's altnames: DNS:qwen.xunji.tech" (direct fetch). The data URL is given as http://zchsound.ncrcch.org.cn/data ([Sci Rep 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13223271/)).
- **PASCAL**: the original page has no licence and asks for a citation and email registration of interest after download ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)). The file host istethoscope.peterjbentley.com did not resolve (direct fetch, 3 Dec 2026). The Kaggle mirror is labelled CC0, 159.4 MB, last updated 27 Nov 2016 ([Kaggle API](https://www.kaggle.com/api/v1/datasets/view/kinguistics/heartbeat-sounds)). Original formats are WAV and AIF ([Bentley](http://www.peterjbentley.com/heartchallenge/index.html)).
- **Yaseen**: no licence; .rar per class (filenames contain Korean "3주기", that is "3 cycles"); audio from books and websites ([GitHub](https://github.com/yaseen21khan/Classification-of-Heart-Sound-Signal-Using-Multiple-Features-); [MDPI](https://www.mdpi.com/2076-3417/8/12/2344)).

### Inferences
- **BMD-HS ND clause**: under CC BY-NC-ND 4.0, sharing "adapted material" is barred. Using the audio to *evaluate* a model and publishing aggregate results is ordinary research use. Releasing resampled or segmented copies is not allowed, and releasing a model *fine-tuned* or BN-adapted on it is a grey area. For a class project: use it for evaluation (d) and do not redistribute derived files or BMD-HS-adapted weights. This is not legal advice.
- **No-licence sets (ZCHSound, Yaseen, original PASCAL)**: default copyright applies. Use them only for private, non-redistributed experiments, cite the papers, and say so in the report. Yaseen's audio originates from commercial teaching CDs and books, which makes it the riskiest.
- **ZCHSound access**: do not enter anything on the official site while its certificate is mismatched. The GitHub LFS mirror is the practical route, and it may hit GitHub LFS bandwidth limits (unverified).
- **Kaggle**: downloading normally needs a (free) Kaggle account or API token (not verified on the page). This is a registration step, though not a data-use agreement.
- **Manikin and textbook audio** (HLS-CMDS, Yaseen, Michigan) can show only that the model responds sensibly. It cannot support claims of clinical generalisation.

### Gaps
- ZCHSound ZIP size and internal format; BMD-HS repo size.
- Michigan library licence text, and HeartWave and Data in Brief 2025 hosts and licences. The fetches were blocked, so these remain unverified.
- Whether arXiv 2410.03280 ("Manikin-Recorded Cardiopulmonary Sounds Dataset", CC BY 4.0 paper) is the preprint of HLS-CMDS ([arXiv](https://arxiv.org/abs/2410.03280)). This is likely but not confirmed.
