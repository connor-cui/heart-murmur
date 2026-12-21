# Sourced-fact audit: docs/dph2027/abstract.md

Checked 2026-12-21. Read-only: nothing in the repo was edited.

Sources I opened:
- Full texts via NCBI PMC efetch. The Europe PMC fullTextXML endpoint returned HTTP 500, so I used efetch instead.
- Metadata from Europe PMC search, Crossref (`api.crossref.org/works/<doi>`) and DataCite (dataset DOI).
- The PhysioNet project page and its `training_data.csv` (v1.0.3).
- The arXiv API and arXiv HTML full text for 2611.03654v1 and 2608.21499v1.
- AAFP article page, plus the Europe PMC abstract for PMID 35289571.

Raw downloads are in `C:/Users/cslha/AppData/Local/Temp/claude/s/887860566690/scratchpad/audit/raw/`.

## Evidence table

| # | Claim in abstract | Source opened | What the source says | Verdict |
|---|---|---|---|---|
| B1 | CHD affects about 9.4 per 1,000 births [1] | Liu 2019, PMC6469300 full text | Birth prevalence rose to a peak of "9.410/1000" in **2010–17** (95% CI 8.602–10.253); 1970–74 was 4.547. No single all-years figure is given. | Confirmed. The figure is the 2010–17 period estimate, so add the period. |
| B2 | About 261,000 deaths in 2017, mostly in low- and low-middle-income settings [2] | GBD 2017 CHD, PMC7645774 full text | 261,247 deaths (UI 216,567–308,159) in 2017. "most deaths occurred in countries in the low and low-middle SDI quintiles." | Number confirmed. The paper groups countries by Socio-demographic Index (SDI), not by income, so "income" misstates the grouping. |
| B3 | 0.13 vs 8.68 congenital cardiac surgeons per million children, LIC vs HIC [3] | Francis 2024, PMC11228906 full text | HICs 8.68 and LICs 0.13 surgeons "per million population under 15 years" (UMIC 3.80, LMIC 1.99). | Confirmed. |
| B4 | In one NE Brazilian state without pediatric cardiology facilities, recorded CHD rose from 4.09 to 11.62 per 1,000 live births once a telemedicine screening network began [4] | Mattos 2015, PMC4669725 full text | Paraíba had "no established paediatric cardiology facilities". Detection rose "from 4.09 to 11.62 per 1000 live births" (P < 0.001), comparing 2001–2011 with 2012–2014. The network started in Oct 2011. | Confirmed. |
| B5 | Most childhood murmurs are innocent; referral guidance singles out holosystolic, harsh and diastolic murmurs [5] | Ford 2022, AAFP page and PubMed abstract (PMID 35289571) | "In older children, most murmurs are innocent." Referral findings: diastolic murmurs, loud or harsh murmurs, holosystolic murmurs, murmurs radiating to the back or neck, and cardiac signs or symptoms. Neonatal murmurs have higher pathology rates, and all newborns with a murmur should be referred. | Confirmed, with nuance. "Most are innocent" is stated for older children, not newborns. The referral list is longer than three items; picking three is fine. |
| B6 | The 2022 PhysioNet Challenge scored **only murmur presence** on CirCor, although timing, shape, pitch and quality were annotated [6–8] | Reyna 2023, PMC10495026 full text; Oliveira 2022, PMC9253493 full text | Official phase: teams were asked "to detect murmurs and abnormal cardiac function", i.e. murmur detection plus clinical outcome. The unofficial phase was murmurs only. Timing, shape, pitch, quality and grade were annotated by a single cardiac physiologist and released as training-set variables. | Partly wrong. The Challenge scored murmur presence **and clinical outcome**. The annotation part is confirmed. |
| B7 | One preprint describes them, using a single five-fold run on a 735-patient cohort larger than the public release [9] | arXiv 2611.03654v1 (HTML full text); companion arXiv 2608.21499v1 | 2611.03654 covers five tasks (timing, shape, pitch, quality **and grade**) with "patient-level five-fold stratified cross-validation" on "735 patients … with complete four-spot recordings". It never mentions repeats or seeds, and its Data Availability calls the data "the public CirCor DigiScope Dataset". The companion preprint (2608.21499) says the 735 came "From the total of 1,568 patients in the dataset", i.e. the full dataset. | Partly confirmed. "Single five-fold run" is my inference from the absence of any stated repeats: reasonable, but worded as if the preprint said it. "Larger than the public release" is wrong as written: 735 is fewer than the 942 public patients. It is larger only than the public **four-site** subset (598 records / 568 children). The origin of the 735 is stated in [2608.21499], not in [9], and [9] itself calls the data public. |
| M1 | CirCor came from pediatric screening campaigns in north-east Brazil | Oliveira 2022 (PMC9253493); PhysioNet page | Two "Caravana do Coração" mass screening campaigns, Jul–Aug 2014 and Jun–Jul 2015, in Paraíba. The page says they were "organized to screen a large pediatric population in Northeast Brazil". Participants were under 21. | Confirmed. The source also says "Pernambuco state" once, which is an inconsistency in the source itself. Side note: the four-site subset in training_data.csv includes 54 "Adolescent" and 33 unknown-age records, so "children" is used loosely. |
| M2 | CirCor v1.0.3 [7] has 942 public records | PhysioNet v1.0.3 page and `training_data.csv` | The page says about 60% is public, out of 5,272 recordings from 1,568 subjects. I counted 942 rows (942 unique Patient IDs) in training_data.csv. | Confirmed (by my count; the page itself gives no number). The four-site subset is 598 rows (Present 120 / Absent 465 / Unknown 13), which matches the abstract's 598 records and murmur counts. |
| M3 | Macro recall = the "unweighted mean sensitivity" used in [9] | arXiv 2611.03654 §5.1 | "unweighted mean sensitivity (UMS), also known as macro-average recall", defined as the mean of per-class recall. | Confirmed. |
| M4 | TRIPOD+AI [10] is the right reporting guideline | Collins 2024, PMC11019967 full text | Guidance for prediction models, diagnostic or prognostic, "regardless of whether regression models or machine learning methods have been used". There is a separate TRIPOD+AI for Abstracts checklist. | Confirmed as an appropriate citation. Since the submission is an abstract, you could mention TRIPOD+AI for Abstracts, which is in the same paper. |
| C1 | A published CirCor grading model lost about six points of mean sensitivity on its hidden test [11] | Elola 2023, PMC10482086 full text | Unweighted average of sensitivities was 86.3% in 10-fold CV (3,456 recordings, 1,007 patients) and 80.4% on the hidden test set (1,538 recordings, 442 patients). | Derived by the author: 86.3 − 80.4 = 5.9 points. The arithmetic is right, but the paper never states a drop. Worth knowing: Elola's CV used 1,007 patients, which is more than the public 942, because the authors are the dataset team. |
| C2 | The rest of CirCor is unreleased | PhysioNet v1.0.3 page; project version list | About 40% is kept private and "will be released in this project after the end of the Challenge". The project lists only versions 1.0.0–1.0.3; the latest is still 1.0.3 (May 10, 2022). | Confirmed as of 2026-12-21 for public release on PhysioNet. It is not literally unreleased to everyone, since the dataset team used it in [11]. Suggest "publicly unreleased". |

## References

| Ref | Checked against | Result |
|---|---|---|
| 1 Liu Y, Chen S, Zühlke L. Int J Epidemiol 2019;48(2):455–463, doi:10.1093/ije/dyz009 | Crossref; Europe PMC (PMID 30783674, PMC6469300) | All fields match. |
| 2 GBD 2017 CHD Collaborators. Lancet Child Adolesc Health 2020;4(3):185–200, doi:10.1016/S2352-4642(19)30402-X | Crossref; Europe PMC (PMID 31978374) | Match. PubMed lists the group author; Crossref lists individuals (first: Zimmerman MS). The group author is fine. |
| 3 Francis J, Peng E, Corno AF. Transl Pediatr 2024;13(6):897–907, doi:10.21037/tp-24-38 | Crossref; Europe PMC (PMID 38984030) | Match. |
| 4 Mattos SS, Hazin SMV, Regis CT. Bull World Health Organ 2015;93(12):881–887, doi:10.2471/BLT.14.148874 | Crossref; Europe PMC (PMID 26668441) | Match. PubMed indexes the first author as "Mattos Sda S" and the second as "Hazin SM". Optional. |
| 5 Ford B, Lara S, Park J. Am Fam Physician 2022;105(3):250–261 | AAFP page; Europe PMC (PMID 35289571) | Match. No DOI on the AAFP page; add PMID 35289571 if the style wants an identifier. |
| 6 Oliveira J, Renna F, Costa PD. IEEE J Biomed Health Inform 2022;26(6):2524–2535, doi:10.1109/JBHI.2021.3137048 | Crossref; Europe PMC (PMID 34932490, PMC9253493) | Match. |
| 7 Oliveira J, Renna F, Costa P. CirCor DigiScope Phonocardiogram Dataset v1.0.3, PhysioNet 2022, doi:10.13026/tshs-mw03 | DataCite; PhysioNet page | Match: title, version 1.0.3, 2022, PhysioNet, first authors. PhysioNet's own citation also adds the RRID (SCR_007345), which is optional. |
| 8 Reyna MA, Kiarashi Y, Elola A. PLOS Digit Health 2023;2(9):e0000324, doi:10.1371/journal.pdig.0000324 | Crossref; Europe PMC (PMID 37695769) | Match. |
| 9 Nogueira M, Oliveira JH, Ferreira CG, Coimbra MT, Jorge AM. arXiv:2611.03654, 2026 | arXiv API and abs/HTML | Authors and title match. Only v1 exists (submitted 26 Aug 2026), with no journal-ref field; a web search found no journal version. Could add "v1". |
| 10 Collins GS, Moons KGM, Dhiman P. BMJ 2024;385:e078378, doi:10.1136/bmj-2023-078378 | Crossref; Europe PMC (PMID 38626948) | Match. |
| 11 Elola A, Aramendi E, Oliveira J. IEEE J Biomed Health Inform 2023, doi:10.1109/JBHI.2023.3275039 | Crossref; Europe PMC (PMID 37163396, PMC10482086) | Missing details, now confirmed: **2023;27(8):3856–3866** (Aug 2023 issue). There is also an earlier arXiv version (2209.13385); no need to cite it. |

Every in-text citation [1]–[11] has a reference entry, and every entry is cited.

## Proposed fixes

1. **B6 (needed):** "The 2022 PhysioNet Challenge scored only murmur presence" is wrong; it also scored clinical outcome. Suggested wording: "The 2022 PhysioNet Challenge scored murmur presence and clinical outcome on CirCor, but not the annotated timing, shape, pitch and quality [6–8]."
2. **B7 (needed):** 735 is fewer than the 942 public patients, so "larger than the public release" is wrong. Suggested wording: "...on 735 four-site patients drawn from the full 1,568-patient dataset, more than the 568 four-site children in the public release [9]". Where the 735 came from is stated only in the companion preprint (arXiv 2608.21499), so either cite it too or say "735 four-site patients, more than the public release contains". Change "a single five-fold run" to "one five-fold cross-validation, with no repeats reported" if you want to make clear that "single" is your reading.
3. **B2 (wording):** change "low- and low-middle-income settings" to "low and low-middle Socio-demographic Index countries", which is the source's grouping.
4. **B1 (precision):** add the period: "about 9.4 per 1,000 births in 2010–17 [1]".
5. **C1 (attribution):** make clear the six points is your own subtraction, e.g. "its unweighted mean sensitivity fell from 86.3% in cross-validation to 80.4% on the hidden test [11]". That is also more exact than "about six points".
6. **C2 (precision):** "the rest of CirCor has not been publicly released". The dataset team itself used it in [11].
7. **Ref 11:** add volume, issue and pages: "IEEE J Biomed Health Inform. 2023;27(8):3856–3866."
8. **Optional:** add PMID 35289571 to ref 5; add "v1" to ref 9; mention TRIPOD+AI for Abstracts next to [10]; B5 could say "beyond infancy, most murmurs are innocent" to match the source.

Nothing in my scope was left unchecked. The one workaround: Europe PMC full text returned HTTP 500, so I took full texts from NCBI PMC efetch instead.
