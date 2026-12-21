# Public-health case for automated heart-murmur description in children

Scope: citable facts for a two-paragraph introduction to a 1,000-word extended abstract (DPH 2027, AI4DPH workshop). Searched 2026-12-21. "Opened" means I fetched the page or the PubMed/Europe PMC abstract record and read the quoted text. "Abstract only" means only the abstract was read. Several PMC pages and the arXiv PDF timed out; those gaps are flagged.

Shortlist for the introduction (strongest, verified):
1. CHD birth prevalence 9.41/1000 (2010-17), Africa 2.3/1000 with "severe unmet diagnostic need" — Liu et al. 2019 (abstract only).
2. CHD 261,247 deaths in 2017, most in low and low-middle SDI countries; ~12.0 million living with CHD — GBD 2017 CHD Collaborators 2020 (abstract only).
3. RHD: ~55 million people, ~360,000 deaths/year, "a large proportion ... are not diagnosed" — WHO fact sheet, 24 Jan 2025 (opened).
4. Echo screening found ~10x more RHD than clinical (auscultation-based) screening in schoolchildren — Marijon et al. NEJM 2007 (abstract only; pre-2015 but the standard citation).
5. 90% of children in LMICs lack access to needed cardiac treatment; congenital cardiac surgeons 8.68 vs 0.13 per million under-15s (HIC vs LIC) — Francis et al. 2024 (opened).
6. Murmurs in up to 80% of children; only ~1% of childhood murmurs linked to structural disease needing intervention; physician exam 79.7% sens / 88.5% spec; red flags = holosystolic, diastolic, loud or harsh — Ford et al. AFP 2022 (opened).
7. North-east Brazil: Paraíba had no paediatric cardiology facilities; recorded CHD rate rose 4.09 → 11.62 per 1000 after a telemedicine screening network — Mattos et al. Bull WHO 2015 (opened).
8. CirCor dataset: 1568 subjects, 5272 recordings, four sites, two screening campaigns ("Caravana do Coração") in Northeast Brazil, 2014 and 2015 — PhysioNet + Oliveira et al. JBHI 2022 (opened PhysioNet).

---

## Q1. Burden: CHD and RHD in children, and under-diagnosis in LMICs

### Takeaway
CHD affects about 9 per 1,000 births worldwide, and most CHD deaths fall in low and low-middle SDI countries; Africa's much lower recorded rate is read by the authors as unmet diagnostic need. RHD affects about 55 million people, starts in childhood, and WHO says a large share of cases are never diagnosed; echocardiographic screening finds roughly ten times more RHD than clinical examination.

### Cited Findings
- Liu Y, Chen S, Zühlke L, Black GC, Choy MK, Li N, Keavney BD. Global birth prevalence of congenital heart defects 1970-2017: updated systematic review and meta-analysis of 260 studies. Int J Epidemiol. 2019;48(2):455-463. doi:10.1093/ije/dyz009. PMID 30783674. (Abstract only.)
  - Pooled birth prevalence reached "a maximum in the period 2010-17 of 9.410/1000 [95% CI (confidence interval) 8.602-10.253]."
  - "Two hundred and sixty studies met the inclusion criteria, encompassing 130 758 851 live births."
  - "Africa reporting the lowest prevalence [2.315/1000 (95% CI 0.429-5.696)]" and "Asia the highest [9.342/1000 (95% CI 8.072-10.704)]".
  - Conclusion: "The reported prevalence of CHD globally continues to increase, with evidence of severe unmet diagnostic need in Africa."
  — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1093/ije/dyz009&resultType=core&format=json); [MMU repository](https://e-space.mmu.ac.uk/632794)
- GBD 2017 Congenital Heart Disease Collaborators. Global, regional, and national burden of congenital heart disease, 1990-2017: a systematic analysis for the Global Burden of Disease Study 2017. Lancet Child Adolesc Health. 2020;4(3):185-200. doi:10.1016/S2352-4642(19)30402-X. PMID 31978374 (correction: 2020;4(3):e6). (Abstract only.)
  - "Congenital heart disease caused 261 247 deaths (95% uncertainty interval 216 567-308 159) globally in 2017", "a 34·5% decline from 1990, with 180 624 deaths (146 825-214 178) being among infants (aged <1 years)".
  - "most deaths occurred in countries in the low and low-middle SDI quintiles".
  - "11 998 283 (10 958 658-13 123 888) people living with congenital heart disease globally".
  - "Our findings highlight the large global inequities in congenital heart disease".
  — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:31978374&resultType=core&format=json); [PMC7645774](https://pmc.ncbi.nlm.nih.gov/articles/PMC7645774)
  - Not verified: a search snippet said the corrected discussion gives birth prevalence of "1·8 cases per 100 live births". I did not open the text; do not use.
- WHO. Rheumatic heart disease (fact sheet), 24 January 2025. (Opened.)
  - "Rheumatic heart disease affects an estimated 55 million people worldwide" and "claims approximately 360 000 lives each year", "the large majority in low- or middle-income countries."
  - "the most commonly acquired heart disease in people under age 25"; "most commonly occurs in childhood."
  - "a large proportion of those suffering rheumatic heart disease are not diagnosed", others diagnosed late when damage is severe.
  — [WHO fact sheet](https://www.who.int/news-room/fact-sheets/detail/rheumatic-heart-disease)
- Marijon E, Ou P, Celermajer DS, et al. Prevalence of rheumatic heart disease detected by echocardiographic screening. N Engl J Med. 2007;357(5):470-476. doi:10.1056/NEJMoa065085. PMID 17671255. (Abstract only; 2007, outside the preferred window, but the standard reference.)
  - Clinical screening (confirmed by echo): "2.2 cases per 1000 (95% CI, 0.7 to 3.7) for Cambodia" and "2.3 cases per 1000 (95% CI, 0.3 to 4.3) for Mozambique".
  - Echocardiographic screening: "21.5 cases per 1000 (95% CI, 16.8 to 26.2)" (Cambodia) and "30.4 cases per 1000 (95% CI, 23.2 to 37.6)" (Mozambique), "approximately 10 times as great".
  — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:17671255&resultType=core&format=json); [PubMed](https://www.pubmed.gov/17671255/)
- WHO 2024 guideline on prevention and diagnosis of RF and RHD covers screening for early disease (not opened in full). — [WHO guideline](https://www.who.int/publications/i/item/9789240100077)

### Inferences
- The two burden sentences can be: CHD ~9/1000 births with deaths concentrated in low-SDI settings (Liu; GBD), and RHD starting in childhood and often undiagnosed (WHO). Marijon supports "clinical examination alone misses most early RHD", which motivates better tools at the point of examination, but it also shows the stethoscope is weak for subclinical RHD. Frame the model as supporting description of audible murmurs, not as RHD screening.

### Gaps
- No verified figure for "share of CHD undiagnosed or diagnosed late in LMICs" as a single global number. Liu's Africa figure and the GBD inequity statement are the closest.
- No children-only RHD prevalence number from GBD was opened.

## Q2. Access: specialists and echocardiography in LMICs and in Brazil's North and Northeast

### Takeaway
Paediatric cardiac care is concentrated in high-income settings: 75% of congenital cardiac surgeons serve 16% of the world population, and an estimated 90% of children in LMICs lack access to needed treatment. In Brazil, the North and Northeast are repeatedly described as worse off; Paraíba had no paediatric cardiology facilities before a 2011-era telemedicine network, and recorded CHD detection nearly tripled once screening began.

### Cited Findings
- Francis J, Peng E, Corno AF. Beyond borders: an appraisal of the global congenital cardiac surgery workforce. Transl Pediatr. 2024;13(6):897-907. doi:10.21037/tp-24-38. PMID 38984030. (Opened.)
  - "A total of 4,027 congenital cardiac surgeons were identified from CTSNet" "with 75% residing in high-income countries (HICs) or upper-middle-income countries (UMICs)" "despite these income groups only accounting for 16% of the world population".
  - "On average, HIC have 8.68 congenital cardiac surgeons per million population under 15 years", while "low-income countries (LICs) have 0.13".
  - "90% of children in low-middle-income countries (LMICs) lack access to the required treatment" (a cited background figure inside the paper).
  - Table 1: Brazil, 153 congenital cardiac surgeons, 3.48 per million children under 15.
  - Caveat: workforce comes from a voluntary registry (CTSNet) and likely undercounts.
  — [PMC11228906](https://pmc.ncbi.nlm.nih.gov/articles/PMC11228906/)
- Mattos SS, Hazin SMV, Regis CT, et al. A telemedicine network for remote paediatric cardiology services in north-east Brazil. Bull World Health Organ. 2015;93(12):881-887. doi:10.2471/BLT.14.148874. (Opened.)
  - "In developing countries, diagnoses are often late due to the lack of screening programmes and trained personnel."
  - "Brazil faces all of these challenges, particularly in its poorest areas, the north and north-east parts of the country."
  - "there were no established paediatric cardiology facilities in Paraíba."
  - Partnership "between the Health Secretary of Paraíba and Círculo do Coração, a nongovernmental organization from Recife."
  - Recorded CHD detection "increased from 4.09 to 11.62 per 1000 live births" (P < 0.001) after the network began. 76,374 patients seen 2012-2014 (73,751 neonates); 857 CHD cases; network team of "7 cardiologists, 3 residents and 4 staff".
  — [PMC4669725](https://pmc.ncbi.nlm.nih.gov/articles/PMC4669725/)
- Pinto Júnior VC, Branco KM, Cavalcante RC, et al. Epidemiology of congenital heart disease in Brazil. Rev Bras Cir Cardiovasc. 2015;30(2):219-224. doi:10.5935/1678-9741.20150018. PMID 26107454. (Abstract only.)
  - "The incidence in Brazil is 25,757 new cases/year"; regional estimates "North 2,758; Northeast 7,570"; conclusion: "there is underreporting in the prevalence of congenital heart disease."
  — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=TITLE:%22Epidemiology%20of%20congenital%20heart%20disease%20in%20Brazil%22&resultType=core&format=json); [PMC4462968](https://pmc.ncbi.nlm.nih.gov/articles/PMC4462968/)
- Croti UA, Braile DM. Thoughts regarding the situation of the pediatric cardiovascular surgery in Brazil. Braz J Cardiovasc Surg. 2016;31(3):3-4. doi:10.5935/1678-9741.20160039. (Opened; editorial.) Situation is worse "in North and Northeast States" than in São Paulo; "Commonly, we are faced with delayed, incomplete or even incorrect diagnosis." — [PMC5062712](https://pmc.ncbi.nlm.nih.gov/articles/PMC5062712/)
- Paraíba state network (Rede de Cardiologia Pediátrica, with Círculo do Coração) and the "Caravana do Coração" mobile outreach to remote municipalities for active case finding and local training (state government report and news; not peer-reviewed). — [ENAP/LEGOS report](https://repositorio.enap.gov.br/handle/1/3607); [A União news](https://auniao.pb.gov.br/noticias/caderno_diversidade/governo-da-paraiba-promove-multirao-de-exames-cardiologicos-em-julho)

### Inferences
- A safe sentence: specialist paediatric cardiac care is scarce and concentrated (Francis 2024), and north-east Brazil in particular had no paediatric cardiology service in Paraíba before a telemedicine screening network (Mattos 2015). The jump from 4.09 to 11.62 per 1000 shows how much CHD goes unrecorded without active screening.

### Gaps
- No verified count of paediatric cardiologists (as opposed to surgeons) per population for LMICs or for Brazil's regions. The Brazilian "Demografia Médica" reports may have this; not opened.
- No per-population echocardiography figure for Brazil's North/Northeast opened (a 2000-2015 macroregion study of centres and echo machines exists per search results but I did not open it).

## Q3. Murmurs in practice: frequency, innocent share, referrals, non-specialist accuracy

### Takeaway
Most children have a murmur at some point and almost all are innocent beyond infancy, yet non-specialists separate innocent from pathological murmurs imperfectly, so referrals are frequent and many are unnecessary. Still's murmur is the largest single cause of over-referral.

### Cited Findings
- Ford B, Lara S, Park J. Heart murmurs in children: evaluation and management. Am Fam Physician. 2022;105(3):250-261. PMID 35289571. (Opened.)
  - "Up to 8.6% of infants and 80% of children have a heart murmur during their early years of life."
  - "Beyond infancy, innocent murmurs are more common, occurring in 20% to 80% of children."
  - "Pathologic murmurs beyond infancy are uncommon, with only 1% of childhood murmurs associated with structural heart disease that require intervention."
  - In infants without syndrome signs, 37% of murmurs are diagnosed as CHD.
  - Physician examination "had a 79.7% sensitivity and 88.5% specificity" for pathologic vs innocent murmurs (cites Khalilian et al. 2016, a neonatal-exam study); accuracy "varies based on specialty and training level."
  - "echocardiography is rarely appropriate for patients with an innocent-sounding murmur."
  — [AAFP 2022](https://www.aafp.org/pubs/afp/issues/2022/0300/p250.html)
- Shekhar R, Vanama G, John T, Issac J, Arjoune Y, Doroshow RW. Automated identification of innocent Still's murmur using a convolutional neural network. Front Pediatr. 2022;10:923956. doi:10.3389/fped.2022.923956. (Opened.)
  - "Still's murmur is the most prevalent innocent heart murmur of childhood." "It is ~50 times more common than murmurs of congenital heart disease."
  - Still's murmur is "by far the largest cause of pediatric cardiology over-referrals".
  - Primary-care identification accuracy "is higher (although still poor) for pathological murmurs (41%) and other innocent murmurs (45%)" (citing Roy et al. 2002).
  — [PMC9533723](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533723/)
- Older comparisons (pre-2015, from search snippets, not opened): academic general pediatricians vs cardiologists had similar sensitivity for pathologic murmurs (79% vs 85%) but lower specificity; office-based paediatricians' accuracy described as "suboptimal". — [PMC3275982](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3275982/); [PMC1718138](https://pmc.ncbi.nlm.nih.gov/articles/PMC1718138)

### Inferences
- Use Ford 2022 for prevalence (80%) and the 1% figure, and Shekhar 2022 for over-referral. Avoid quoting the 41%/45% figure without opening Roy et al. 2002.

### Gaps
- No verified share of paediatric cardiology referrals caused by murmurs.
- No LMIC-specific study of primary-care auscultation accuracy found.

## Q4. Why description matters (timing, shape, pitch, quality)

### Takeaway
Clinical reviews separate innocent from pathological murmurs by exactly the descriptors CirCor annotates: innocent murmurs are soft, short, systolic and often vibratory or musical (Still's); holosystolic, diastolic, loud or harsh murmurs call for referral.

### Cited Findings
- Ford et al. 2022 (opened): referral is warranted for "diastolic murmurs, loud or harsh-sounding murmurs, holosystolic murmurs" in older children. Innocent features, the "seven S's": soft, systolic, short, single, small area, sweet ("not harsh"), sensitive to position/respiration. Still's murmur: systolic, grade 1-2, "Low frequency, such as a twanging string, musical." Pathologic table: mitral and tricuspid regurgitation holosystolic or early; aortic stenosis midsystolic, grade 2-3/6; "Precordial thrill indicates turbulent flow and is unlikely to be normal." Use of bell and diaphragm "to allow detection of high- and low-frequency murmurs" (pitch). — [AAFP 2022](https://www.aafp.org/pubs/afp/issues/2022/0300/p250.html)
- CirCor annotates each murmur "in terms of timing, shape, pitch, grading, quality and location." — [PhysioNet](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Penn/Pediatrics in Review piece (snippet only, not opened): innocent murmurs "typically early systolic, short, low-intensity (grade 1 or 2), and vibratory". — [PIR article PDF](https://www.med.upenn.edu/pedsinpractice/assets/user-content/pir-article-heart-murmurs.pdf)

### Inferences
- One sentence can tie the descriptors to the triage rule: a murmur described as holosystolic, harsh or loud supports referral; a short, soft, vibratory mid-systolic murmur supports an innocent label. That is the rationale for predicting descriptors rather than only present/absent.

### Gaps
- Ford 2022 does not discuss "shape" (crescendo/decrescendo, plateau) explicitly in what I read; a cardiology textbook or Pediatrics in Review would be needed for shape-specific rules.

## Q5. Digital stethoscopes and AI auscultation for screening: evidence and limits

### Takeaway
AI murmur algorithms report high sensitivity and specificity in curated or hospital settings (about 83-93% sensitivity), but they miss defects that produce no murmur, are tested mostly in referral populations, and some commercial tools perform worse outside development settings.

### Cited Findings
- Thompson WR, Reinisch AJ, Unterberger MJ, Schriefl AJ. Artificial intelligence-assisted auscultation of heart murmurs: validation by virtual clinical trial. Pediatr Cardiol. 2019;40(3):623-629. doi:10.1007/s00246-018-2036-z. PMID 30542919. (Abstract only.) 3180 recordings from 603 outpatient visits (Johns Hopkins CARD database); "Sensitivity and specificity for detection of pathologic cases were 93% (CI 90-95%) and 81% (CI 75-85%)", accuracy 88%. Note: this is the eMurmur (CSD Labs) algorithm, not Eko; three authors are CSD Labs employees. — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s00246-018-2036-z&resultType=core&format=json); [Springer](https://link.springer.com/10.1007/s00246-018-2036-z)
- Papunen I, Ylänen K, Lundqvist O, et al. Automated analysis of heart sound signals in screening for structural heart disease in children. Eur J Pediatr. 2024;183(11):4951-4958. doi:10.1007/s00431-024-05773-3. PMID 39304593. (Abstract only.) Recordings from 1413 patients at five Finnish university hospitals; prospective phase of 98 children: when a murmur was audible, sensitivity 83% (24/29) and specificity 97%. "The algorithm was unable to identify heart defects that did not cause a murmur." — [Europe PMC record](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.1007/s00431-024-05773-3&resultType=core&format=json)
- Shekhar et al. 2022 (opened): CNN identified Still's murmur with "90.0% sensitivity and 98.3% specificity"; limits: no innocent murmurs other than Still's in the test set, no children under 2, ASDs not identified, possibly "less accurate for cardiac murmurs due to acquired heart disease". — [PMC9533723](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533723/)
- Ford et al. 2022: "Several systems have U.S. Food and Drug Administration approval"; trials to reduce initial consultations "are ongoing." — [AAFP 2022](https://www.aafp.org/pubs/afp/issues/2022/0300/p250.html)
- Eko murmur software in adults with valvular disease (2024 external evaluation; from a search snippet, not opened): sensitivity 39.3%, specificity 82.3%. Adults, so not directly transferable. Not verified; do not cite without opening.
- Mattos 2015 (opened): the Paraíba network used tablets, pulse oximeters and some portable echo machines with online cardiologist supervision; screening relied on clinical exam plus pulse oximetry. — [PMC4669725](https://pmc.ncbi.nlm.nih.gov/articles/PMC4669725/)
- Marijon 2007 (abstract): RHD echo screening finds ~10x more cases than clinical screening (see Q1). Echo, not auscultation, is the reference for RHD screening.

### Inferences
- Honest framing: existing tools mostly detect murmur presence or innocent vs pathologic, in referral cohorts. Describing murmur characteristics is a smaller, interpretable step a non-specialist can check against the clinical rules in Q4. Any screening use still needs echo confirmation and prospective validation.

### Gaps
- Did not open the Eko pediatric validation (company blog) or an RHD auscultation-AI study; not cited.

## Q6. CirCor dataset origin

### Takeaway
CirCor DigiScope (PhysioNet v1.0.3) has 5,272 recordings from four auscultation sites of 1,568 subjects aged 0-21, collected in two mass screening campaigns ("Caravana do Coração") in Northeast Brazil in July-August 2014 and June-July 2015; every murmur is annotated for timing, shape, pitch, grading and quality.

### Cited Findings
- PhysioNet (opened): "The dataset was collected as part of two mass screening campaigns conducted in Northeast Brazil" in "July-August 2014 and June-July 2015"; campaigns named "Caravana do Coração". "A total number of 5272 heart sound recordings were collected" "from the main four auscultation locations of 1568 subjects", "aged between 0 and 21 years (mean ± STD = 6.1 ± 4.3 years)". Each murmur annotated "in terms of timing, shape, pitch, grading, quality and location." Version 1.0.3, published May 10, 2022; DOI 10.13026/tshs-mw03; Open Data Commons Attribution License v1.0.
  - Dataset citation: Oliveira J, Renna F, Costa P, Nogueira M, Oliveira AC, Elola A, Ferreira C, Jorge A, Bahrami Rad A, Reyna M, Sameni R, Clifford G, Coimbra M. The CirCor DigiScope Phonocardiogram Dataset (version 1.0.3). PhysioNet. 2022. doi:10.13026/tshs-mw03. (Author list from my knowledge of the PhysioNet page; the fetch returned "Oliveira, J., et al." Check the full list on the page.)
  — [PhysioNet v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Paper: Oliveira J, Renna F, Costa PD, et al. The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification. IEEE J Biomed Health Inform. 2022;26(6):2524-2535. doi:10.1109/JBHI.2021.3137048. PMCID PMC9253493. PhysioNet's suggested citation dates it 2021 (online early access); the issue is June 2022, so cite 2022 with volume/issue/pages. — [dblp](https://dblp.dagstuhl.de/rec/journals/titb/OliveiraRCNOFJM22.html); [PMC9253493](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9253493/)
- Also used in the George B. Moody PhysioNet Challenge 2022 (heart murmur detection). — [PhysioNet](https://www.physionet.org/content/circor-heart-sound/)

### Inferences
- "Caravana do Coração" is the Paraíba state outreach (Q2 sources), so "screening campaigns in Paraíba, north-east Brazil" is consistent with the state network sources. But see the conflict below.

### Gaps
- Conflict to resolve before writing "Paraíba": a search-engine summary said the PMC version of the Oliveira paper describes the campaigns as in "Pernambuco state". I could not open the paper (PMC and arXiv timed out), and PhysioNet only says "Northeast Brazil". Paraíba state sources tie the "Caravana do Coração" to Paraíba, with the partner NGO (Círculo do Coração) based in Recife, Pernambuco. Safest wording until the paper is checked: "two screening campaigns in north-east Brazil (2014 and 2015)". Check the data-collection paragraph of PMC9253493 or the project's local copy of the paper.
