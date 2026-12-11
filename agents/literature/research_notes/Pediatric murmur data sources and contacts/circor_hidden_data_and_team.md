# CirCor DigiScope: status of the held-back data, and who to contact

Checked 2026-12-11. Nobody was contacted and no forms were submitted. Every email below comes from a public paper, an institutional profile or the challenge website.

## 1. Has the hidden 2022 validation/test data been released? Is there a newer CirCor version?

### Takeaway
No. As of December 2026, PhysioNet still lists v1.0.3 (10 May 2022) as the latest CirCor version, and it holds only the 60% training split. The dataset page still promises the other 40% "after the end of the Challenge". The Challenge FAQ contradicts that promise: it says test data and labels from current *and past* Challenges are not released. The hidden data does exist and is in active use by the challenge team, who published results on it in 2023.

### Cited Findings
- PhysioNet lists four CirCor versions: 1.0.0 (11 Jan 2022), 1.0.1 (28 Jan 2022), 1.0.2 (29 Apr 2022) and 1.0.3 (10 May 2022). 1.0.3 is the latest and only fixed one segmentation file (50782_MV). There is no v1.0.4 or 2.x. — [PhysioNet CirCor project page](https://physionet.org/content/circor-heart-sound/); [v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The dataset page says the validation and test sets are "not being provided in the current release to comply with the Challenge requirements" and that the held-back 40% "will be released in this project after the end of the Challenge". No date is given. — [PhysioNet CirCor v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- The 2022 Challenge page says the hidden data "will be released only after the end of the 2022 Challenge". It also says the private validation and test sets contain only recordings and demographics, without labels. — [moody-challenge.physionet.org/2022](https://moody-challenge.physionet.org/2022/); [PhysioNet challenge-2022 v1.0.0 (published 28 Sep 2023)](https://physionet.org/content/challenge-2022/1.0.0/)
- **Challenge FAQ (governing policy):** "we prohibit access to both the test data and test labels", for "both current and past Challenges". The stated reason is that access enables repeated re-testing and overfitting. The FAQ adds "we sometimes use data from previous Challenges in future Challenges". Requests for test data or labels are declined. — [Moody Challenge FAQ](https://moody-challenge.physionet.org/faq/)
- The split, per the challenge paper: 5,272 recordings from 1,568 patient encounters (1,452 distinct patients). 60% of recordings were public training data, 10% a private validation set and 30% a private test set. — [Reyna et al. 2023, PLOS Digit Health 2(9):e0000324](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- Conflicting earlier figure: the dataset paper preprint (Dec 2021) says "only 70% of the gathered dataset was publicly released" and the remaining 30% "is currently held as a private repository for test purposes (as unseen data)", and that "it will be released on the same PhysioNet repository after the corresponding data challenge". This 70/30 split does not match the final 60/10/30 split. — [Oliveira et al., arXiv 2108.00813 (JBHI preprint)](https://arxiv.org/pdf/2108.00813)
- A 2024 Cambridge paper says "the test set has not yet been made publicly available". Its test results came from the organisers running each entry once on the test set. — [McDonald, Gales, Agarwal 2024, PLOS Digit Health 3(11):e0000436](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- **The challenge team uses the hidden data themselves.** Elola, Aramendi, Oliveira, Renna, Coimbra, Reyna, Sameni, Clifford and Bahrami Rad (IEEE JBHI 2023, "Beyond Heart Murmur Detection: Automatic Murmur Grading from Phonocardiogram") designed their method on the Challenge training plus validation sets: 3,456 recordings from 1,007 patients after removing "unknown" cases. They then tested it on "the hidden test data of the George B. Moody Physionet Challenge 2022": 1,538 recordings from 442 patients, of whom 233 had no murmur, 50 soft murmurs and 21 loud murmurs. — [arXiv 2209.13385v2](https://arxiv.org/pdf/2209.13385); DOI 10.1109/JBHI.2023.3275039
- I found no newer CirCor release, no extended DigiScope collection and no public statement of a release date in searches of PhysioNet, the challenge site or later papers (2023–2026). — searches summarised above; [PhysioNet CirCor page](https://physionet.org/content/circor-heart-sound/)

### Inferences
- The FAQ's blanket rule for past Challenges, together with four and a half years without a release, strongly suggests the 30% test split will not be posted publicly. The validation split (about 10%) is a less sensitive request than the test split, but no source says either will be shared.
- Hidden split size: 1,568 total encounters minus 942 public leaves about 626 encounters. From the Elola paper, 1,007 train-plus-validation patients with known murmur status minus the public known-status patients suggests a validation set on the order of 60–70 known-label patients. This is my arithmetic and is uncertain.
- For the student's target (timing, shape, pitch, grade, quality), the hidden test set has very few murmur-present patients: 50 soft and 21 loud after excluding unknowns. Even full access would add only about 70 murmur patients.
- The most realistic official route is having a model **scored** on the hidden test set, not receiving the data (see section 3).

### Gaps
- No source states whether the hidden validation/test labels include the full murmur-characterisation annotations (timing, shape, pitch, grading, quality). The challenge only scored presence/absence/unknown and the clinical outcome. The dataset paper says every murmur was characterised, which implies the labels exist for the hidden part too. Unconfirmed.
- I found no post-2023 statement by Oliveira, Coimbra or PhysioNet that withdraws or confirms the "will be released" promise.

## 2. Who are the authors, where are they now, and who controls access?

### Takeaway
The data was collected by Círculo do Coração (Recife NGO, Real Hospital Português; Sandra Mattos) during the 2014 and 2015 "Caravana do Coração" campaigns in Paraíba. It was curated and annotated by the Porto DigiScope group (Jorge Oliveira, Francesco Renna, Miguel Coimbra; INESC TEC / University of Porto / Universidade Portucalense). The Emory Challenge team (Reyna, Clifford) holds and scores the hidden splits. The likely decision-makers are Oliveira (corresponding author), Coimbra (DigiScope PI), Mattos (data origin and ethics) and Reyna/Clifford (challenge test-set policy).

### Cited Findings: data origin and governance
- Collection: "two mass screening campaigns ... 'Caravana do Coração' ... in the state of Paraíba, Brazil between July and August 2014 (CC2014) and June and July 2015 (CC2015)". Ethics approval came from the "5192–Complexo Hospitalar HUOC/PROCAPE institution review board, under Real Hospital Portugues de Beneficiencia em Pernambuco request". The campaigns were promoted by the NGO "Círculo do Coração" (CirCor) and funded by the Paraíba Health Secretary. — [Oliveira et al. arXiv 2108.00813](https://arxiv.org/pdf/2108.00813)
- Of 2,061 people who attended, 493 were excluded as ineligible; inclusion required age under 21 and signed parental consent where needed. 116 patients attended both campaigns. Recordings used a Littmann 3200 with the "DigiScope Collector" app at 4 kHz and 16-bit. — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813)
- Funding: Project DigiScope2 (POCI-01-0145-FEDER-029200 / PTDC/CCI-COM/29200/2017), FEDER/POCI and FCT; also FCT UIDB/50014/2020 (INESC TEC). — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813); [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Licence of the public release: Open Data Commons Attribution License v1.0. — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Dataset-paper affiliations (2021): J. Oliveira, Universidade Portucalense Infante D. Henrique, Porto; F. Renna, Instituto de Telecomunicações, FCUP; M. Nogueira, C. Ferreira, A. Jorge and M. Coimbra, INESC TEC (Nogueira, Jorge, Coimbra and P. D. Costa also FCUP); A. Elola, A. Bahrami Rad, R. Sameni and G. D. Clifford, Emory DBMI (Elola also University of the Basque Country; Clifford also Georgia Tech BME); S. Mattos, T. Hatem and T. Tavares, "Círculo do Coração de Pernambuco". Corresponding author: joliveira@upt.pt. — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813)

### Contact table (public professional contacts only)

| Person | Current role (with source) | Public contact (with source) | Why contact |
|---|---|---|---|
| **Jorge Oliveira** | Universidade Portucalense (REMIT), Porto, per 2023 challenge paper — [PLOS 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324) | joliveira@upt.pt (corresponding author, dataset paper) — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813). The 2023 JBHI preprint instead lists jorgefisicomat@gmail.com — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385). A Ciência Vitae CV (881A-9CFF-2E1E) describes a 2018 Porto PhD on HMM heart-sound segmentation with Coimbra's group but shows no Portucalense link; **unverified that it is the same person** — [Ciência Vitae](https://www.cienciavitae.pt/portal/881A-9CFF-2E1E) | Corresponding author and dataset lead; the first person to ask |
| **Miguel T. Coimbra** | Coordinator of the TEC4Health line, C-BER, INESC TEC; Associate Professor with Habilitation at FCUP. Some sources say full professor (Catedrático), **rank conflicting** — [INESC TEC profile](https://inesctec.pt/en/people/miguel-coimbra); [homepage](https://www.dcc.fc.up.pt/~mcoimbra/) | mcoimbra@fc.up.pt — [Ciência Vitae D01C-339E-4A5D](https://www.cienciavitae.pt/portal/en/D01C-339E-4A5D); [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385). miguel.coimbra@inesctec.pt and +351 222 094 106 appear in a search snippet of the PT INESC TEC page; the EN page shows only a contact form and the phone — [INESC TEC PT](https://inesctec.pt/pt/pessoas/miguel-coimbra) | Senior PI of the DigiScope line; likely decides any sharing from Porto |
| **Francesco Renna** | INESC TEC researcher since 2022 and Assistant Professor, University of Porto; PI of the PULSE project from 15 Jul 2025 — [INESC TEC profile](https://www.inesctec.pt/pt/pessoas/francesco-renna); [Ciência Vitae 5311-6747-67B1](https://www.cienciavitae.pt/portal/en/5311-6747-67B1) | francesco.renna@fc.up.pt — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385) | Co-curator; most active current heart-sound researcher in the group (new collections, below) |
| **Sandra Mattos** | Paediatric cardiologist; founder/president of Círculo do Coração; Unidade de Cardiologia e Medicina Fetal, Real Hospital Português, Recife — [PLOS 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324); [Diario de Pernambuco, 30 Sep 2026](https://www.diariodepernambuco.com.br/vida-urbana/2026/09/11725286-projeto-com-participacao-de-ong-pernambucana-amplia-diagnostico-de-cardiopatias-em-bebes.html) | No public email found. The only public channel found is the NGO's Instagram (instagram.com/circulodocoracao), per the 2026 article | Data origin and clinical owner; any new Brazilian data would need her and the ethics board |
| **Matthew A. Reyna** | Leads the Reyna Lab, Emory Dept. of Biomedical Informatics; co-organiser of the Moody PhysioNet Challenges with Clifford — [reynalab.org](https://reynalab.org/); [Emory directory](https://med.emory.edu/directory/profile/?u=MAREYNA) | matthew.a.reyna@emory.edu (corresponding author, challenge paper) — [PLOS 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324); [reynalab.org](https://reynalab.org/) | Challenge test-set policy; can say whether post-hoc scoring is possible |
| **Gari D. Clifford** | Chair and Professor, Emory BMI; Professor of BME, Emory/Georgia Tech — [Georgia Tech profile](https://people.research.gatech.edu/gari-clifford) | gari@gatech.edu; site gdclifford.info — [Georgia Tech profile](https://people.research.gatech.edu/gari-clifford) | Senior challenge organiser; cc only, do not lead with him |
| **Reza Sameni** | Associate Professor, Emory BMI (since 2020); adjunct at Georgia Tech BME; Scientific Director, Emory MIAI Core — [Emory directory](https://med.emory.edu/directory/profile/?u=RSAMENI); [GT BME](https://s1.bme.gatech.edu/bme/faculty/Reza-Sameni) | Email not captured in this pass (see directory page) | Co-author of both dataset and grading papers |
| **Ali Bahrami Rad** | Emory DBMI as of 2023 — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385) | None found | Last author of the murmur-grading paper that used the hidden test set |
| **Andoni Elola** | Dept. of Electronic Technology, University of the Basque Country (UPV/EHU), Eibar; was also Emory DBMI — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385); [PLOS 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324) | andoni.elola@ehu.eus — [arXiv 2209.13385](https://arxiv.org/pdf/2209.13385) | First author of the murmur-grading work closest to the student's target |
| **Challenge organisers (generic)** | — | "info at physionetchallenge.org" for entry-specific questions (as the page renders it; **check the exact domain on the page**, since the site is physionetchallenges.org). challenge@physionet.org for scoring past entries. The FAQ says other addresses will not get answers — [Challenge FAQ](https://moody-challenge.physionet.org/faq/); [2022 page](https://moody-challenge.physionet.org/2022/) | Official route for post-hoc scoring |

Others listed on the dataset paper (Paulo Dias Costa and Alípio Jorge, FCUP/INESC TEC; Marcelo Nogueira and Carlos Ferreira, INESC TEC; Cristina Oliveira; Thamine Hatem and Thiago Tavares, Círculo do Coração) and Yashar Kiarashi (Emory, challenge paper): only the 2021/2023 paper affiliations were found. No current contacts were searched. — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813); [PLOS 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)

### Inferences
- Porto (Oliveira and Coimbra) are the scientific owners, and the dataset page's release promise is theirs. Emory controls the challenge-scoring infrastructure and the "never release test data" policy. One email to Oliveira, cc Coimbra and Renna, is the natural first step. A separate email to challenge@physionet.org is needed only for scoring.
- Because the hidden data is reused for the team's own papers and possibly future challenges, a request for raw data is less likely to succeed than a request to (a) score a model or (b) collaborate under a data-use agreement. That is my judgement, not a stated policy.

### Gaps
- Sameni's and Bahrami Rad's emails were not verified. Bahrami Rad's current affiliation after 2023 is not confirmed.
- No public email for Sandra Mattos or Círculo do Coração was found. The Real Hospital Português website was not checked.
- I could not confirm whether joliveira@upt.pt is still active.

## 3. What do the papers say about access, and has anyone outside the team received the hidden data?

### Takeaway
Neither paper describes any route to request the private data. Both point only to the PhysioNet training release. The only published results on the hidden test set come from (a) Challenge entrants scored once by the organisers and (b) the team's own 2023 grading paper. I found no outside group that received the hidden data. The FAQ does offer post-hoc **scoring** of past-Challenge entries, subject to resources.

### Cited Findings
- The challenge paper's Data Availability statement points only to the PhysioNet CirCor release (DOI 10.13026/tshs-mw03), and says "we sequestered the validation and test sets during the Challenge". It contains no statement about later release. — [Reyna et al. 2023](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000324)
- The dataset paper's only access statement is the 70/30 public/private note and "will be released ... after the corresponding data challenge". Its future-work section says "In future screening campaigns a broader population from different age groups shall be screened" and that new protocols will collect "the four auscultation spot in a synchronous or asynchronous manner". — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813)
- Outside groups (for example Cambridge) report hidden-test numbers only through the organisers' single official run. — [McDonald et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11588198/)
- Team insiders used the hidden test data directly. — [Elola et al. 2023, arXiv 2209.13385](https://arxiv.org/pdf/2209.13385)
- Post-hoc scoring of past-Challenge entries is offered "subject to available resources". Conditions include public code and a promise that no team member enters again. Running code after missing a Challenge requires that you "check with us that we are able to resource your request". Contact: challenge@physionet.org. — [Challenge FAQ](https://moody-challenge.physionet.org/faq/)
- Later papers (for example a 2025 Politecnico di Torino edge-murmur paper) make their own 60/30/10 splits of the public data and do not use hidden data. — [De Simone et al., arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)

### Inferences
- For a high-school project, the realistic official asks are: (1) "Could my murmur-characterisation model be scored on the hidden set?" (the challenge only scored presence and outcome, so a characterisation-label scoring request would be new work for them and less likely); (2) "Is the promised post-Challenge release still planned?"; (3) "Could I get the validation split under a DUA?"

### Gaps
- I found no paper that thanks the authors for providing the hidden CirCor data to an outside group. Google Scholar acknowledgements were not searched exhaustively.

## 4. Related unreleased or newer data from the same group

### Takeaway
The same people have other heart-sound data, none of it public: an earlier 29-patient DigiScope set, the Multiscope work in Rwanda (Renna, with CMU-Africa), the PULSE project (2025–) and pulmonary-hypertension heart-sound work. Círculo do Coração's current (2026) screening programme uses clinical exam, pulse oximetry and ultrasound, not recorded auscultation.

### Cited Findings
- The earlier "DigiScope" dataset (Oliveira, Renna, Coimbra 2019) has 29 children aged 6 months to 17 years, recorded at Real Hospital Português with a Littmann 3200 and DigiScope Collector at 4 kHz, mitral point only. — [arXiv 2108.00813, Table/§III-D](https://arxiv.org/pdf/2108.00813)
- The DigiScope Collector system is described in Pereira et al., "DigiScope – Unobtrusive collection and annotating of auscultations in real hospital environments", IEEE EMBC 2011. — [arXiv 2108.00813 ref 34](https://arxiv.org/pdf/2108.00813)
- Multiscope (INESC TEC C-BER with CMU-Africa), led by Francesco Renna: preliminary multimodal stethoscope data (heart sounds and ECG) collected in Rwanda, focused on rheumatic heart disease. No dataset name, size or availability given (article dated 28 Sep 2023). — [INESC TEC BIP news](https://bip.inesctec.pt/?p=35086)
- Renna leads PULSE ("Reliable Pervasive mUlti-Sensor cardiac Examination", from 15 Jul 2025). He also co-authors 2025 work on detecting pulmonary hypertension from heart sounds and on ejection fraction from bimodal auscultation (CinC 2025). — [Ciência Vitae](https://www.cienciavitae.pt/portal/en/5311-6747-67B1); [INESC TEC news](https://bip.inesctec.pt/en/noticias/new-heart-sounds-analysis-method-tested-for-non-invasive-diagnosis-of-pulmonary-hypertension/)
- The Caravana do Coração continued beyond 2015: a 4th edition in July 2016 (10,793 procedures in 13 days) and later editions up to a 6th. It was run with the Paraíba Pediatric Cardiology Network. **Whether DigiScope recordings were made at the 2016+ caravans is not stated.** — [A União (PB govt)](https://auniao.pb.gov.br/noticias/caderno_paraiba/caravana-do-coracao-realiza-mais-de-10-mil-procedimentos-e-atende-1-908-pessoas-de-176-municipios); [CONASS](https://www.conass.org.br/?p=7714)
- 2026: Círculo do Coração, the Philips Foundation and Children's HeartLink expand newborn heart screening (clinical exam, pulse oximetry, ultrasound with telemedicine) to eight public hospitals. No digital stethoscope is mentioned. — [Diario de Pernambuco, 30 Sep 2026](https://www.diariodepernambuco.com.br/vida-urbana/2026/09/11725286-projeto-com-participacao-de-ong-pernambucana-amplia-diagnostico-de-cardiopatias-em-bebes.html)

### Inferences
- The 493 participants excluded from CC2014/2015 were ineligible (age or consent), so they are almost certainly not shareable.
- If later caravans had DigiScope recordings, Mattos and Coimbra would be the people to ask. This is speculative.

### Gaps
- I found no evidence of Portuguese paediatric recordings or of DigiScope data from caravans after 2015.
- I did not check the Real Hospital Português website, the Círculo do Coração website or the physionet-challenges Google Group for threads asking about the 2022 test release.
