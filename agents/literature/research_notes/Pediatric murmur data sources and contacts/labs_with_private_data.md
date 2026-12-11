# Groups holding private pediatric heart sound / murmur collections, and who to contact

Scope: groups whose pediatric heart sound data is NOT openly downloadable but might be shared under an agreement or a collaboration. Searched December 2026. About 35 tool calls; several publisher pages (AHA, Springer, PubMed, PMC) blocked automated fetching, so some details come from Europe PMC metadata or search snippets and are marked. No one was contacted.

Short ranked list (detail and sources below):

| Rank | Group | Pediatric data (approx.) | Characterization labels? | Echo confirmed? | Sharing signal | Contact found |
|---|---|---|---|---|---|---|
| 1 | Children's National Hospital + AusculTech Dx (Doroshow, Shekhar) | Murmur Library: 1,473 recordings, ages 2-17, Littmann 4100, 4 sites; plus 470-recording multi-center StethAid set | Diagnosis per recording (no murmur / Still's / other lesions); no timing/shape/pitch labels reported | Yes for pathological; Still's by cardiologist | "Not readily available" (IP), but requests go to Doroshow; StethAid paper says "available upon request" | rdorosho@childrensnational.org; rshekhar@childrensnational.org |
| 2 | Johns Hopkins CARD (W. Reid Thompson) | 800 to 1,200+ patients, outpatient pediatric cardiology clinic; 3,180 recordings / 603 visits used in 2019 paper | Gold-standard auscultatory assessment by attending pediatric cardiologist per patient (exact fields unknown) | Yes, gold-standard echo per patient | Previously gave an outside company (CSD Labs) a blinded test set; database built for teaching via web | Hopkins profile page (no email found) |
| 3 | Círculo do Coração de Pernambuco + Univ. Porto / INESC TEC (Mattos, Coimbra, Renna) | Source of CirCor; any unreleased recordings unknown | CirCor-style timing/shape/pitch/grade/quality | Not stated | Already released CirCor publicly; ran PhysioNet 2022 with Emory | francesco.renna@fc.up.pt; mcoimbra@fc.up.pt (2017, verify) |
| 4 | Weill Cornell / NewYork-Presbyterian (Zhou, Dayton, Flynn) | 757 sounds: 366 normal, 175 innocent, 216 pathologic (some normals from CirCor) | 3-class only; innocent subtypes (Still's, venous hum, flow) and lesion types named | Yes, all referred patients get echo | No statement found | gez4001@med.cornell.edu (first author, 2024) |
| 5 | Monash Univ. (Marzbanrad) + Bangladesh hospitals | 751 children, 1 mo-16 y, 3,004 clips, 4 sites | CHD vs non-CHD | Yes (echo among criteria) | Not public; ethics approvals named | None found in this search |
| 6 | Yunnan Univ. + Fuwai Cardiovascular Hospital of Yunnan (Weilian Wang, Tao Guo) | 7,000 recordings, 8 mo-18 y, Thinklabs, hospital + rural school screening | ASD / VSD / PDA vs normal | Yes, ultrasound + hospital diagnosis | "will be made available by the authors, without undue reservation" | wlwang_47@126.com |
| 7 | AusculThing Oy + Finnish university hospitals (Helsinki, Tampere, Oulu, Turku) | 1,413 patients (1,061 children), Thinklabs One, 4 sites | No murmur / innocent / pathological | Yes | "No datasets were generated or analysed" (company data) | No email shown |
| 8 | Eko Health (Prince, Maidens, Venkatraman) + academic partners (Chorba UCSF, Slamon Nemours, Norozi Western) | >15,000 training recordings, 2,375 validation recordings from 615 subjects, pediatric fraction not stated | Cardiologist annotations (fields not confirmed) | Yes, echo gold standard | Company; NIH SBIR funded; no sharing statement found | None found |
| 9 | Shanghai Children's Medical Center (Huiwen Chen, Liebin Zhao) | 1,362 CHD patients, mean age 2.4 y | Expert auscultation result | Not stated in abstract | Not stated | None found |
| 10 | DI-SOUND, IRCCS AOU Bologna + 4 Italian sites (Egidy Assenza) | Target 1,000 neonates <30 days, Littmann CORE, recruiting/finishing 2026-2027 | Normal vs abnormal; echo core lab | Yes | IPD sharing "Undecided" | gabriele.egidyassenza@aosp.bo.it |
| 11 | babyPHONO, Univ. Sheffield (Lawrence, Clark) | Target 210 newborns/infants, started Sept 2026 | Levine grade 1-6 and loudest location when a murmur is heard | Yes for arm 2 | IPD sharing "Yes", after study completion (2029) | neil.lawrence1@nhs.net; simon.clark4@nhs.net |
| 12 | Nemours / duPont (Slamon) Eko study NCT04317521 | 315 children 0-17, Eko CORE and DUO | Innocent / pathologic / none | Not stated in record | IPD sharing "No" | None beyond registry |

## Who has the largest labeled pediatric murmur collections with characterization labels, and what labels exactly?

### Takeaway
I found no private pediatric collection that is documented to carry CirCor-style timing/shape/pitch/quality/grade labels. The large private sets are labeled by diagnosis (innocent vs pathologic, Still's vs other, or CHD type) with echo confirmation; the closest to characterization labels are the Johns Hopkins CARD ("gold standard auscultatory assessment" by a pediatric cardiologist per patient, fields unspecified) and the new Sheffield babyPHONO study (Levine grade and loudest location). For the student's rare classes, the Children's National Murmur Library is the most relevant: Still's murmur is a mid-systolic vibratory murmur and it holds about 270 labeled Still's recordings.

### Cited Findings

**Children's National Hospital / AusculTech Dx (Washington, DC)**
- Murmur Library compiled by Robin W. Doroshow, board-certified pediatric cardiologist with over 40 years of experience; 1,473 applicable recordings: no murmur 321, Still's 270, other murmurs 882; ages 2-17, supine; 3M Littmann Model 4100; typically 7-15 s from four sites (RUSB, LUSB, LLSB, apex) — [Shekhar et al. 2022, Front Pediatr](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)
- Every recording has a documented definitive diagnosis; all suspected pathological murmurs confirmed by echocardiography; "other" class is mostly VSD, pulmonic stenosis, PDA, plus venous hum and innocent RV outflow murmur — [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)
- Authors: Raj Shekhar (corresponding), Ganesh Vanama, Titus John, James Issac, Youness Arjoune, Robin Doroshow; Sheikh Zayed Institute for Pediatric Surgical Innovation and Children's National Heart Institute; funded by NIH R42HL131081 — [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)
- StethAid platform (2023): 470 recordings of 15 s at LLSB (265 Still's, 205 pathological) recorded by cardiologists at multiple centers; platform deployed at four children's medical centers; co-authors include Robert Geggel and Stephen Teach — [Arjoune et al. 2023, Sensors](https://www.mdpi.com/1424-8220/23/12/5750)
- Earlier feature-based Still's murmur algorithm: 84-93% sensitivity, 91-99% specificity — [Kang, Doroshow et al. 2016, IEEE TBME](https://doi.org/10.1109/tbme.2016.2603787)
- No paper reported timing, shape, pitch or grade labels for this library (labels are diagnoses) — [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full); [Sensors 2023](https://www.mdpi.com/1424-8220/23/12/5750)

**Johns Hopkins Cardiac Auscultatory Recording Database (CARD), Baltimore**
- Built by W. Reid Thompson and Charles Tuchinda; recordings from over 800 patients at the Johns Hopkins Outpatient Pediatric Cardiology Clinic covering more than twenty lesions plus normal and innocent murmurs; each record has a gold-standard echo and a gold-standard auscultatory assessment by a pediatric cardiology attending; a later source says over 1,200 patients — [search summary of JHU Pure record](https://pure.johnshopkins.edu/en/publications/cardiac-auscultatory-recording-database-delivering-heart-sounds-t-4/) (abstract text not fetched directly; treat counts as approximate)
- CARD login page lists Release 6.1 (April 2015) — [murmurlab.com CARD](https://murmurlab.com/card6/)
- 2019 virtual clinical trial: 3,180 recordings from 603 outpatient encounters; CSD Labs (Graz) algorithm, 93% sensitivity / 81% specificity for pathologic murmurs; performance varied by age, heart rate, murmur intensity, location and diagnosis (implying intensity is recorded) — [Thompson et al. 2019, Pediatr Cardiol, via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s00246-018-2036-z&resultType=core&format=json); [AHA 2017 abstract](https://emurmur.com/wp-content/uploads/2018/04/AHA_Abstract_2017.pdf)
- Thompson ran a 2019 Hopkins pilot recording murmurs at the point of care, uploading to a cloud server, reviewed by cardiologist and AI — [Hopkins Medicine 2021](https://www.hopkinsmedicine.org/news/articles/2021/01/home-is-where-the-heart-is)

**Círculo do Coração de Pernambuco + Universidade do Porto / INESC TEC (Brazil/Portugal)**
- CirCor (public) came from two screening campaigns in Northeast Brazil (2014, 2015); 5,282 recordings, 1,568 patients; murmurs annotated for timing, shape, pitch, grading, quality, location — [PhysioNet CirCor](https://physionet.org/content/circor-heart-sound/); [Oliveira et al., arXiv](https://arxiv.org/pdf/2108.00813)
- S. Mattos, T. Hatem and T. Tavares listed with Círculo do Coração de Pernambuco; M. T. Coimbra last author; Gari Clifford co-author — [arXiv 2108.00813](https://arxiv.org/pdf/2108.00813)

**Weill Cornell Medicine / NewYork-Presbyterian (New York)**
- Prospective enrollment of children under 18 in pediatric cardiology; 3M Littmann Core at 4,000 Hz; labels normal/innocent/pathologic by board-certified pediatric cardiologists; all referred patients get echo; final set 366 normal, 175 innocent, 216 pathologic; innocent types Still's, venous hum, flow; pathologic types VSD, ToF, AR, AS, PS, MR/MS, TR; normals supplemented from CirCor — [Zhou et al. 2024, Artif Intell Med (PDF copy)](https://www.binasss.sa.cr/jul24/10.pdf); [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1016/j.artmed.2024.102867&resultType=core&format=json)
- Authors: George Zhou (corresponding), Candace Chien, Justin Chen, Lucille Luan, Yunchan Chen, Sheila Carroll, Jeffrey Dayton, Maria Thanjan, Ken Bayle, Patrick Flynn — [same PDF](https://www.binasss.sa.cr/jul24/10.pdf)

**Monash University + Bangladesh Shishu Hospital / National Heart Foundation Hospital (Bangladesh)**
- 751 pediatric subjects, 1 month-16 years, four sites, 3,004 clips of 15 s at 4,000 Hz; CHD vs non-CHD assigned using imaging, ECG, echo and auscultation; 61% CHD — [search summary of Marzbanrad group papers](https://arxiv.org/html/2503.22773v1); authors Abdul Jabbar, Ethan Grooby, ..., Ahsan Khandoker, Faezeh Marzbanrad — [arXiv 2503.22773](https://arxiv.org/abs/2503.22773)
- Follow-on work on the same 751 patients in 2026 — [CinC 2026 accepted paper 279](https://cinc.org/2026/Program/accepted/279.html); [arXiv 2604.24767](https://arxiv.org/abs/2604.24767)

**Yunnan University + Fuwai Cardiovascular Hospital of Yunnan Province (Kunming, China)**
- Own "HS" database: 7,000 recordings from the hospital and mountainous primary-school screenings, ages 8 months-18 years, ThinkLabs stethoscope at 5,000 Hz, 20 s; labels ASD/VSD/PDA vs normal confirmed by ultrasound and hospital diagnosis; split counts in the paper conflict (4,900/700 vs 2,268/324) — [Wang et al. 2023, Front Physiol](https://www.frontiersin.org/articles/10.3389/fphys.2023.1310434)

**AusculThing Oy + Finnish university hospitals**
- 1,413 patients (1,061 under 18) from five Finnish university hospitals; Thinklabs One, four sites, 10 s at 44 kHz; 514 no murmur, 339 innocent, 560 pathological; echo normal/abnormal; prospective test of 98 children in Helsinki; intensity grades were not recorded — [Papunen et al. 2024, Eur J Pediatr (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11473634/)
- Correction to the brief: "AusculThing" is this Finnish company (Espoo), not Children's National; the Children's National company is AusculTech Dx — [PMC11473634](https://pmc.ncbi.nlm.nih.gov/articles/PMC11473634/); [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)

**Eko Health (Emeryville/Oakland, CA) and partners**
- JAHA 2023: trained on more than 15,000 recordings; validated on 2,375 recordings from 615 subjects; cardiologist annotations; echo gold standard; Eko authors Prince, Maidens, Kieu, Currie, Barbosa, Hitchcock, Saltman, Venkatraman; partners Kambiz Norozi (Western/Hannover), Philipp Wiesner (Cox Medical Center), Nicholas Slamon and Erica Del Grippo (Nemours), Padmanabhan, Subramanian, Manjunath (Sri Jayadeva Institute, Bengaluru), John Chorba (UCSF); funding NHLBI R44 HL144297, R01 HL146404, K08 HL124068 — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1161/JAHA.123.030377&resultType=core&format=json)
- Pediatric fraction not given; algorithm reported timing (systolic vs diastolic) and did slightly better in adults than children — [JAHA landing page, search snippet](https://www.ahajournals.org/doi/10.1161/JAHA.123.030377)
- 2018 pediatric study: 54 patients recorded at duPont Hospital for Children with Eko CORE; Maidens (Eko) and Slamon (Nemours) — [Eko blog](https://www.ekohealth.com/blogs/published-research/pediatric-heart-murmur-detection); [HIT Consultant](https://hitconsultant.net/2018/11/12/ekos-ai-algorithm-detects-pediatric-heart-murmurs)

**Shanghai Children's Medical Center (SCMC), Shanghai Jiao Tong University**
- 1,397 CHD patients enrolled, 1,362 analyzed, mean age 2.4 ± 3.1 years; digital stethoscope; remote expert vs AI vs face-to-face expert auscultation; senior authors Liebin Zhao and Huiwen Chen; industry partner Shanghai FitGreat — [Lv et al. 2021, EHJ Digital Health via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC9708038&resultType=core&format=json)
- A registered Shanghai multi-center AI heart-sound CHD screening study (NCT04307030), ages 0-18 — [ClinicalTrials.gov NCT04307030](https://clinicaltrials.gov/study/NCT04307030) (whether it is the same cohort was not confirmed)

**New prospective cohorts (2024-2026)**
- DI-SOUND (NCT07542509): IRCCS AOU Bologna lead, plus Policlinico Umberto I (Paolo Versacci), Bambino Gesù (Giulio Calcagni), Monaldi Naples (Maria Giovanna Russo), Politecnico di Milano; target 1,000 neonates under 30 days; Littmann Core with Eko software; echo core lab; started July 2024; IPD sharing "Undecided" — [ClinicalTrials.gov API](https://clinicaltrials.gov/api/v2/studies/NCT07542509)
- babyPHONO (NCT07976397): University of Sheffield / Jessop Wing; target 210 babies; Littmann CORE 2nd gen + Eko+ app with automated detection off; clinicians record where the murmur is loudest and Levine grade 1-6; echo for arm 2; started Sept 2026, completion 2029; IPD sharing "Yes" after completion, with consent — [ClinicalTrials.gov API](https://clinicaltrials.gov/api/v2/studies/NCT07976397)
- Nemours (NCT04317521): PI Nicholas Slamon; 315 children 0-17; Eko CORE and DUO; innocent vs pathologic vs none; completed March 2022; no results posted; IPD sharing "No" — [ClinicalTrials.gov API](https://clinicaltrials.gov/api/v2/studies/NCT04317521)

### Inferences
- None of the private sets I found is labeled the way CirCor is (timing/shape/pitch/quality per murmur). Anything the student gets will most likely be diagnosis-labeled, so the student would need to map diagnoses to expected characteristics (for example Still's murmur -> mid-systolic, often vibratory/musical; VSD -> holosystolic, often harsh/blowing at LLSB; MR -> holosystolic blowing at apex). That mapping is textbook-level, not a label from these sources.
- The Hopkins CARD is the best bet for real per-patient cardiologist descriptions, because it was built as a teaching database with an attending's auscultatory assessment for each patient; whether that assessment includes timing/shape/pitch fields is not documented in what I could read.
- The Brazilian/Porto group is the only one known to use exactly the CirCor label scheme. If any annotated DigiScope recordings were left out of the public release, they would be the most directly useful data in this list. I found no evidence either way.

### Gaps
- Could not read the Thompson 2001 CARD paper or the 2019 Pediatr Cardiol full text (Springer redirected to login); exact CARD fields and current size are unconfirmed.
- No pediatric fraction for Eko's 15,000-recording training set.
- Found nothing citable for private pediatric murmur collections at Texas Children's, Cincinnati Children's, Boston Children's (beyond Geggel as a StethAid co-author), SickKids, Great Ormond Street, Stanford, Duke, Fuwai Beijing, AIIMS/IITs, Pakistani/Nigerian/Kenyan screening programs, Sensydia, CardioSignal, Thinklabs or Littmann/Solventum. These were not all searched exhaustively; absence here is not evidence they have no data.
- Did not find a Cambridge CUED (McDonald/Gales/Agarwal) private pediatric dataset; their known murmur work (the 2022 PhysioNet Challenge winning entry, RNN + hidden semi-Markov model) used CirCor — [medRxiv](https://medrxiv.org/content/10.1101/2023.12.26.23300540v1.full.txt). They are a collaboration lead, not a data lead.
- ZCHSound (Zhejiang University Children's Hospital, 1,259 children, authors Weijie Jia ... Qiang Shu, Weize Xu) is public at zchsound.ncrcch.org.cn, so it belongs to the public-data researcher — [ZCHSound paper](https://bohrium.dp.tech/paper/arxiv/2409.00724). Whether the group holds more private recordings was not found.

## Who has shown willingness to share (DUAs, collaborations, "data available on request")?

### Takeaway
The clearest "yes" signals are Yunnan University ("without undue reservation"), the Children's National StethAid paper ("available upon request") and the Sheffield babyPHONO registry ("Yes" to IPD sharing, but only after 2029). Children's National's main Murmur Library is IP-protected but explicitly routes requests to Doroshow. Hopkins has a track record of letting an outside company test against CARD. Eko, Nemours and AusculThing show no sharing signal.

### Cited Findings
- Children's National Murmur Library: "not readily available" because "subject to intellectual property protection"; requests to rdorosho@childrensnational.org — [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)
- StethAid paper: "The data that support the findings of this study are available upon request," addressed to the corresponding author (Raj Shekhar) — [Sensors 2023](https://www.mdpi.com/1424-8220/23/12/5750)
- Shekhar's corresponding email: rshekhar@childrensnational.org — [Front Pediatr 2022](https://www.frontiersin.org/journals/pediatrics/articles/10.3389/fped.2022.923956/full)
- AusculTech Dx was founded in 2015 by Doroshow and Shekhar; NIH STTR R42 HL131081 "Automated point-of-care identification of innocent Still's murmur in children," project period 2016-2024; records disagree on whether Doroshow or Shekhar is PI — [MedCity News](https://medcitynews.com/?p=74531); [grant record](https://api.ai-analytics.org/grant/nih/9903425); [SBIR award](https://www.inknowvation.com/sbir/awards/nih-2016-automated-point-care-identification-innocent-stills-murmur-children)
- Johns Hopkins CARD was used as an independent test set for an outside company's algorithm (CSD Labs had no prior exposure to CARD recordings) — [AHA 2017 abstract](https://emurmur.com/wp-content/uploads/2018/04/AHA_Abstract_2017.pdf); [Thompson et al. 2019 via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s00246-018-2036-z&resultType=core&format=json)
- Yunnan: "The raw data supporting the conclusion of this article will be made available by the authors, without undue reservation"; corresponding author Weilian Wang, wlwang_47@126.com — [Front Physiol 2023](https://www.frontiersin.org/articles/10.3389/fphys.2023.1310434)
- Porto/Brazil/Emory: released CirCor openly and ran the George B. Moody PhysioNet Challenge 2022 (779 algorithms from 87 teams) — [PhysioNet Challenge 2022](https://physionet.org/content/challenge-2022/); [PLOS Digital Health 2023](https://doaj.org/article/f221196e307643cfb149198c0594d848)
- Renna's professional emails listed on Ciência Vitae: francesco.renna@fc.up.pt, frarenna@dcc.fc.up.pt; Coimbra is Full Professor, Computer Science Dept., Faculty of Sciences, University of Porto and coordinates INESC TEC's TEC4Health line; Coimbra's address mcoimbra@fc.up.pt appears on a 2017 workshop abstract (dated; verify) — [Ciência Vitae, Renna](https://www.cienciavitae.pt/portal/en/5311-6747-67B1); [Ciência Vitae, Coimbra](https://www.cienciavitae.pt/portal/en/D01C-339E-4A5D); [MSCDC2017 abstract](https://www.math.tecnico.ulisboa.pt/~jftiago/MSCDC2017/abstracts_workshop/MSCDC2017_Miguel_Coimbra.pdf)
- babyPHONO: IPD sharing "Yes"; pseudonymised data may be shared inside and outside the UK with research, medtech and software organisations, with consent, after study completion; contacts Neil R. Lawrence (neil.lawrence1@nhs.net) and Simon J. Clark (simon.clark4@nhs.net); more at babyphono.org — [ClinicalTrials.gov NCT07976397](https://clinicaltrials.gov/api/v2/studies/NCT07976397)
- DI-SOUND: IPD sharing "Undecided"; central contact Gabriele Egidy Assenza, gabriele.egidyassenza@aosp.bo.it — [ClinicalTrials.gov NCT07542509](https://clinicaltrials.gov/api/v2/studies/NCT07542509)
- Nemours NCT04317521: IPD sharing "No" — [ClinicalTrials.gov NCT04317521](https://clinicaltrials.gov/api/v2/studies/NCT04317521)
- AusculThing Finnish study: data statement "No datasets were generated or analysed during the current study"; corresponding author I. Papunen (no email shown) — [PMC11473634](https://pmc.ncbi.nlm.nih.gov/articles/PMC11473634/)
- Weill Cornell: corresponding author George Zhou, gez4001@med.cornell.edu; no data statement found in the extracted text — [Artif Intell Med 2024 PDF](https://www.binasss.sa.cr/jul24/10.pdf)
- W. Reid Thompson: Johns Hopkins profile lists associate professor of pediatrics, interests include teaching and diagnosing heart disease through cardiac auscultation; Johns Hopkins Children's Center, Baltimore; no public email found — [Hopkins profile](https://profiles.hopkinsmedicine.org/provider/reid-thompson-iii/2705380)

### Inferences
- For a high-school student, the realistic asks differ by group: Yunnan and the StethAid authors invite requests outright; Doroshow/Shekhar would likely need a DUA because of the IP note; Hopkins (Thompson) may be open to "run my model on your data" (model-to-data) given the CSD Labs precedent; Porto/Mattos are the best fit for a collaboration because the student's labels match theirs exactly.
- Requests will usually need an institutional sponsor (a teacher, school, or university mentor) and IRB/ethics coverage on the recipient side; none of the sources say a high-school student alone can sign a DUA. This is an inference, not from a source.
- Eko is unlikely to share raw data; its academic partners (Chorba at UCSF, Norozi at Western, Slamon at Nemours) are the more plausible route, but I found no stated policy.

### Gaps
- No public email found for Thompson, Mattos, Clifford, Marzbanrad, Chorba, Shanghai authors, McDonald/Gales/Agarwal, or AusculThing; their institutional profile pages should be checked directly.
- Coimbra's 2017 email could not be confirmed against a current staff page.
- No ORCID IDs were collected.
- Whether the 2016-2024 R42 grant had a data sharing plan was not checked on NIH RePORTER.

## Which hospitals/labs run high-school or undergraduate research programs that could host a student project?

### Takeaway
Children's National Hospital (home of the Murmur Library and StethAid) runs several high-school research programs, including the METEOR summer internship. I did not confirm any program run by the Sheikh Zayed Institute itself, or programs at Johns Hopkins, Emory, Porto or Cornell; those were not searched in depth.

### Cited Findings
- Children's National METEOR (Mentored Experience to Expand Opportunities in Research): summer program for high school students, described as seven weeks on one page and about eight weeks (June to early August) on another; students do a mentored project in a clinical or translational lab and present at the end — [Children's National research opportunities](https://www.childrensnational.org/about-us/health-equity/investing-in-the-future-of-healthcare/research-opportunities); [METEOR site](https://meteorprogram.squarespace.com)
- Children's National also lists a program for local high school seniors (6-9 months during senior year plus the summer after graduation) and a program for students from underrepresented groups — [Children's National DEI research opportunities](https://childrensnational.org/about-us/dei/investing-in-the-future-of-healthcare/research-opportunities); [Children's National research news](https://research.childrensnational.org/news-and-events/preparing-high-school-students-for-careers-in-research)
- Sheikh Zayed Institute hosted UAE university students in a "Student Innovators Program" in 2013 (visiting, not a recurring high-school program) — [Children's National newsroom 2013](https://childrensnational.org/about-us/newsroom/2013/uae-varsity-students-on-summer-of-discovery-in-usa)
- Children's National has an Emergency Department clinical research undergraduate internship — [Children's National ED externship](https://childrensnational.org/healthcare-providers/healthcare-education/research-education/emergency-department-clinical-research-externship)
- Other high-school programs surfaced but are not tied to murmur work: George Mason AI and medical informatics high-school internship (summer 2026), Seattle Children's Summer Scholars, Nationwide Children's high school programs — [GMU](https://cbsp.schar.gmu.edu/research-internship-summer-2026); [Seattle Children's](https://www.seattlechildrens.org/research/centers-programs/science-education-department/summer-scholars-program/); [Nationwide Children's](https://NationwideChildrens.org/research/office-of-trainee-affairs/high-school-and-undergraduate-students)

### Inferences
- The strongest combined fit (data + student program in one place) is Children's National: Doroshow's library, Shekhar's lab at the Sheikh Zayed Institute, and existing high-school research programs. METEOR's stated focus includes neuroscience lectures, so whether a cardiology-AI placement is possible is unknown.
- The Weill Cornell paper had co-authors from Teachers College and medical students, suggesting that group already works with trainees; this is weak evidence.
- The Monash group runs CinC/arXiv student-led papers (Grooby, Jabbar), so it may welcome remote collaboration, but nothing says it hosts high-school students.

### Gaps
- Not checked: Johns Hopkins high-school research programs, Emory/Georgia Tech (Clifford) student programs, INESC TEC summer internships, Cambridge outreach, NIH summer internship eligibility for this topic.
- No program found that explicitly targets pediatric cardiology AI for high-school students.
