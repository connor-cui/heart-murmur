# Access process and data requests: how a high-school student can obtain non-public pediatric heart sound data

Scope: what a US high-school student (with a teacher, no university affiliation) must do to get de-identified clinical audio + labels from researchers, hospitals and companies, and how to write requests that get answered. Researched 2026-12-11. Primary sources were read directly where possible (ISEF 2026-2027 rule book PDF, Gabelica et al. 2022 full text, LGPD English text from the Brazilian data protection authority ANPD). Several items come from search-result summaries only and are marked as such.

## 1. What data use agreements (DUAs) require, whether a minor can sign, and the usual workarounds

### Takeaway
DUAs are contracts between institutions, signed by an authorized institutional official, not by the individual researcher. A high-school student cannot realistically be the contracting party. The workable routes are: (a) the data owner certifies the data are de-identified and shares under a simple letter or open license, (b) a university or hospital researcher becomes the mentor or co-investigator and holds the data under their own institution's DUA, or (c) the student's code goes to the data (the owner runs it and returns only results).

### Cited Findings
- Universities reserve DUA signature for designated officials: Brown says researchers may not sign agreements on behalf of the university; Harvard says a researcher cannot sign a DUA on behalf of Harvard. (Search-result summaries of the policy pages.) — [Brown Division of Research](https://division-research.brown.edu/research-cycle/conduct-research/research-data-management/data-use-agreements-duas); [Harvard DUA policy guidance](https://research.harvard.edu/files/2024/01/DUA-policy_guidance-07.27.2021_2021.pdf)
- University of Oregon warns that a person who is not an authorized signatory and signs a DUA becomes personally liable. — [U of Oregon DUA page](https://research.uoregon.edu/innovate/initiate-transaction/DUA)
- PIs may sign a separate "read and understood" acknowledgement, but are not contractual parties. — [Northwestern IT: Understanding DUAs](https://www.it.northwestern.edu/departments/it-services-support/research/data-storage/understanding-data-use-agreements.html); [University of Louisville DUAs](https://louisville.edu/research/researchers/non-funded-agreements/data-use-agreements)
- Ohio State's tip sheet lists de-identified data as one category of shared data and still requires authorized signatories (PI line optional). — [OSU CCC DUA tip sheet (2025)](https://ccc.osu.edu/media/cpqpc2lr/data-usage-agreements-tip-sheet_v2-final_9-2025.pdf)
- In a large real-world data-request study, some data holders required an NDA or data transfer agreement or an "official letter of request signed by" an institutional official before sharing; two authors asked for an official letter on school letterhead (one then shared, one did not). Ten requesters got no reply even after signing and sending the NDA/DTA the author asked for. — [Gabelica et al. 2022, J Clin Epidemiol 150:33-41](https://doi.org/10.1016/j.jclinepi.2022.05.019)
- Model-to-data (M2D) is an established pattern for clinical data that cannot leave the owner: participants containerize models, and organizers run them on the sequestered data in a protected environment. The EHR DREAM challenge first ran submissions on synthetic data so logs/errors could be returned without privacy screening. — [Search summary of PMC6737594 and PMC7526463](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526463)
- MedPerf sends models to data owners and returns only metrics; its authors say federated evaluation poses much lower risk to patient data than federated training. Containers add work for participants and organizers. — [MedPerf-related search summary, PMC11068064](https://pmc.ncbi.nlm.nih.gov/articles/PMC11068064)

### Inferences
- Typical DUA contents (from general knowledge of university templates; the pages above were seen only as summaries): named recipient institution and PI, permitted use, no re-identification or linkage, no redistribution, security requirements (encrypted storage, access limited to named people), publication/acknowledgement terms, data destruction at the end. A school district could in principle sign, but most districts have no process for research contracts; expect this to be slow or refused.
- Minors and contracts: under general US contract law a minor's contract is usually voidable by the minor, which is one more reason institutions will not sign with a student. I did not find a source in this session that states this for DUAs specifically (see Gaps).
- Best route for this project, ranked by likely success: (1) ask the owner to run the student's packaged code/model and return metrics ("bring code to data"), which needs no data transfer and often no DUA; (2) find a university/hospital mentor who already holds or can request the data under their DUA, with the student working under that mentor (triggers ISEF Form 2C, see section 2); (3) direct transfer of de-identified files with a one-page certification letter from the provider (enables the ISEF exemption 4 route).

### Gaps
- No source found stating whether any data holder has signed a DUA with a high-school student or a K-12 school. Treat this as unlikely but unverified.
- No source found on minors' contractual capacity specifically for DUAs.

## 2. Does a US high-school project with de-identified data need IRB review? Exact ISEF 2026-2027 rules

### Takeaway
Under the federal Common Rule, analysis of data that the investigator cannot link to individuals is generally "not human subjects research" (OHRP), so no IRB is legally required for the student. For ISEF, the 2026-2027 rules make a de-identified, non-public dataset exempt from IRB pre-approval only if the professional supplying the data certifies in writing that it is de-identified and privacy/HIPAA compliant, and the fair SRC reviews that letter. If any work is mentored (even virtually) by a university or hospital, Form 2C is required. "Form 1C" no longer exists under that number in the 2026-2027 book; the RRI form is now Form 2C.

### Cited Findings
All ISEF quotes below are from the 2026-2027 rule book: *International Rules: Guidelines for Science and Engineering Fairs 2026–2027* (Society for Science), copy hosted at [trine.edu](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf); official web version at [societyforscience.org Human Participants](https://www.societyforscience.org/isef/international-rules/human-participants/).
- Exempt study 2 (p. 8): "Data/record review studies (e.g., baseball statistics, crime statistics) in which the data are taken from preexisting data sets that are publicly available and/or published and do not involve any interaction with humans..." This covers the public CirCor dataset. — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- Exempt study 4 (p. 9), the rule for non-public de-identified data: exempt when the student "receives pre-existing/retrospective data in a de-identified/anonymous format" and both (a) "the professional providing the data certifies in writing that the data have been appropriately de-identified before being given to the student researcher and are in compliance with all privacy and HIPAA laws," and (b) "the affiliated fair SRC ensures that the data were appropriately de-identified by review of the written documentation provided by the supervising adult(s)." — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- The web page lists "Data studies that include data that are not de-identified/anonymous" as human participant studies that need IRB review. — [ISEF Human Participants page](https://www.societyforscience.org/isef/international-rules/human-participants/)
- Non-exempt human participant projects: must be IRB-approved before any interaction; projects not affiliated with an RRI go to the School IRB, which documents risk on Form 4; projects conducted at an RRI (university, hospital, medical center, government lab) need that RRI's IRB approval and a copy of it; "A letter from an adult mentor and/or Qualified Scientist is not sufficient documentation of the RRI IRB review." (p. 8) — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- Required forms for human participant studies (p. 8): Checklist for Adult Sponsor (1), Student Checklist (1A), Research Plan/Project Addendum, Approval Form (1B), Student Support Disclosure Form (2A), Human Participants Form (4) or RRI IRB documentation, consents when applicable, Regulated Research Institution Form (2C) when applicable, Qualified Scientist Form (2B) when applicable, Risk Assessment (3) when applicable. — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- RRI rule for all projects (p. 5, item 10): "If work was conducted or mentored either virtually or on site at a regulated research institution, industrial setting, or any work site other than home, school or field at any time during the current ISEF project year, the Regulated Research Institutional/Industrial Setting Form (2C) must be completed and displayed at the project booth." Display rules add that only minimal reference to a mentor's work is allowed on the board. — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- Contrast with the animal-data rule (p. 17): data/images from vertebrate studies are exempt only if published or in a public database; data from another scientist that is "not yet published (not publicly available)" requires IACUC approval of the original study. There is no equivalent "ethics approval of the original study" requirement written into the human exempt-4 rule; the certification letter is the mechanism. — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- Independent/private labs set up for student researchers are not RRIs and are treated like high-school labs (p. 23). — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- Correspondence with an external expert can be attached to Form 4 in lieu of that expert's signature (p. 23). — [ISEF Rules 2026-2027](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)
- OHRP (2018 guidance): private information is individually identifiable when investigators can link it to individuals directly or through a coding system; research with coded data can be "not human subjects" under limited conditions; merely providing coded data does not make the provider an investigator; institutions should designate who makes this determination; "exempt" and "not human subjects" are different categories. — [OHRP coded private information guidance](https://www.hhs.gov/ohrp/regulations-and-policy/guidance/research-involving-coded-private-information/index.html) (seen via search summary)

### Inferences
- A one-page certification letter template should be part of every data request: "These recordings were de-identified before transfer, contain no direct identifiers, and their sharing complies with applicable privacy law (HIPAA/LGPD/other)", signed by the providing researcher. Without it, ISEF exempt-4 does not apply and the project needs School IRB review on Form 4.
- ISEF's wording says "HIPAA laws" even for foreign data. For Brazil/China data, the certification should name the local law too; the SRC may ask questions. Uncertain how SRCs treat non-US data in practice.
- If the owner runs the student's code and returns only aggregate metrics, the student never receives participant data; this is closest to exempt study 2/4 and likely the lightest paperwork, but the collaborator's institution likely makes it "mentored virtually at an RRI" and so Form 2C applies. Confirm with the affiliated fair SRC.
- The Common Rule applies to federally funded research and institutions with assurances; a public high school project using de-identified data is very unlikely to be covered, but fair rules apply regardless.

### Gaps
- I could not confirm in this session when "Form 1C" was renumbered to "Form 2C" (older rule books used 1C for the RRI form; the 2026-2027 book uses 2C). The ISEF web page as fetched also names 2C.
- No ISEF FAQ found that addresses foreign de-identified clinical datasets specifically. Society for Science's SRC can be asked directly (SRC@societyforscience.org, per search summary).

## 3. PhysioNet credentialed access and whether a high-school student can get it

### Takeaway
CirCor itself is open access (no credentialing needed). Credentialed PhysioNet datasets require CITI "Data or Specimens Only Research" training plus an application naming a reference; students must list their supervisor. No source says high-school students are barred, but none says they are accepted; treat it as uncertain and expect delays.

### Cited Findings
- CirCor v1.0.3 access policy: "Anyone can access the files, as long as they conform to the terms of the specified license"; license is Open Data Commons Attribution v1.0. Collected in Northeast Brazil in screening campaigns (Caravana do Coração, 2014 and 2015); approved by the 5192-Complexo Hospitalar HUOC/PROCAPE IRB. The page does not describe how data were de-identified. — [PhysioNet CirCor page](https://physionet.org/content/circor-heart-sound/1.0.3/)
- Required training: CITI "Data or Specimens Only Research" course (with the Conflicts of Interest module); affiliate with "Massachusetts Institute of Technology Affiliates" in CITI rather than registering as an independent learner (avoids fees); upload the completion report, not the certificate. — [PhysioNet CITI instructions](https://physionet.org/about/citi-course/)
- Students (including graduate students) and postdocs must give their supervisor's name and contact as the reference; do not list yourself; the reference may be emailed to confirm. — [MIMIC: how to get access](https://mimic.mit.edu/docs/faq/how-to-get-access.html); [eICU access](https://eicu-crd.mit.edu/gettingstarted/access) (seen via search summary)
- A 2026 PhysioNet notice warned credentialed-access applications are likely to face significant delays (search summary; exact date unverified). — [PhysioNet news](https://physionet.org/news/post/397/)

### Inferences
- A high-school applicant would need a reference who can verify the affiliation (the teacher), and the reviewers may reject it. Credentialed access also comes with a DUA the individual signs; if the applicant is a minor, a parent/teacher-supervised application is the cautious path. Unverified.
- For this project, PhysioNet credentialing matters only if a target dataset is credentialed; CirCor and the PhysioNet/CinC 2016 data are open.

### Gaps
- PhysioNet's credentialing settings page returned HTTP 502; I could not read the current form text or any age rule. No source found on minimum age or high-school eligibility.

## 4. Cross-border law in plain terms: LGPD (Brazil), GDPR (EU), HIPAA (US), China

### Takeaway
All three regimes treat truly anonymized data as outside their scope, so de-identified audio + labels can usually move if the provider is confident it cannot be re-identified. The legal burden sits with the data holder, not the student. Heart sound audio is low-identifiability compared with voice, but the provider still decides. China is the strictest and least likely to share.

### Cited Findings
- LGPD Art. 5 III: anonymized data is "data related to a data subject who cannot be identified, considering the use of reasonable technical means available at the time of the processing." Health data is sensitive personal data (Art. 5 II). — [LGPD English text, ANPD (updated 2026)](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/outros-documentos-e-publicacoes-institucionais/lei-lgpd-em-ingles-atualizada-pos-lei-no-15-352-2026.pdf/@@display-file/file)
- LGPD Art. 12: "Anonymized data shall not be deemed personal data for purposes of this Law, except when the anonymization process ... is reversed ... or when it may be reversed applying reasonable efforts." Reasonableness considers cost and time. — [LGPD English text, ANPD](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/outros-documentos-e-publicacoes-institucionais/lei-lgpd-em-ingles-atualizada-pos-lei-no-15-352-2026.pdf/@@display-file/file)
- LGPD Art. 13: research bodies doing public health studies may access personal databases only within the body, and §2 says it is "forbidden, under any circumstances, to transfer said data to third parties." So identifiable (not anonymized) Brazilian health research data cannot be passed to the student. — [LGPD English text, ANPD](https://www.gov.br/anpd/pt-br/centrais-de-conteudo/outros-documentos-e-publicacoes-institucionais/lei-lgpd-em-ingles-atualizada-pos-lei-no-15-352-2026.pdf/@@display-file/file)
- International transfers of personal data need an Art. 7/11 legal basis plus a transfer mechanism under ANPD Resolution CD/ANPD 19/2024 (standard contractual clauses etc.). — [ANPD international transfer regulation](https://www.gov.br/anpd/pt-br/acesso-a-informacao/institucional/atos-normativos/regulamentacoes_anpd/regulation-on-international-transfer-of-personal-data.pdf/@@display-file/file) (search summary)
- GDPR Recital 26: pseudonymised data is still personal data; data protection principles "should therefore not apply to anonymous information," including for statistical or research purposes. — [GDPR Recital 26](https://gdpr-info.eu/recitals/no-26/)
- China: anonymized information is excluded from personal information under PIPL; health and genetic data are sensitive personal information; coded subject IDs leave data merely de-identified, not anonymized; there are no legal standards for anonymizing health data; human genetic resources rules require filing before export (heart sounds are not genetic data). — [Zhonglun](https://en.zhonglun.com/research/articles/52449.html); [Morgan Lewis, May 2026](https://www.morganlewis.com/pubs/2026/05/strategic-compliance-navigating-hgr-and-data-risks-in-china-life-sciences-transactions); [Chambers Data Protection & Privacy 2026: China](https://chambers.com/practice-guides/guides/data-protection-privacy-2026/china/law-and-practice) (all via search summaries)
- In the Gabelica study, privacy reasons and consent/ethics limits were stated reasons for refusal: 14 of 132 said consent did not cover sharing or the ethics committee prohibited external sharing; 4 refused de-identified patient data on privacy/third-party storage grounds. — [Gabelica et al. 2022](https://doi.org/10.1016/j.jclinepi.2022.05.019)

### Inferences
- HIPAA (from background knowledge; the HHS de-identification page returned 403 in this session): de-identified data under Safe Harbor (18 identifiers removed, including full dates other than year and ages over 89) or Expert Determination is not PHI. Audio of heart sounds is not a listed identifier, but recordings can carry background speech, which would be a problem. The request should mention that the student only needs heart-sound segments and can accept files with speech removed.
- In plain terms: the provider must be confident the files cannot reasonably be traced back to a child. The student should offer to receive only audio + age group + sex + label + recording location, no dates or IDs, which makes that decision easier.
- Original patient consent is the most common hard blocker; no amount of student paperwork fixes it. Model-to-data avoids it.

### Gaps
- HHS de-identification guidance not read this session (403). Verify at https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html.
- No authoritative source found on whether heart sound audio is considered biometric or re-identifiable under any of these laws.

## 5. Evidence on response rates and what makes requests work

### Takeaway
Expect most requests to go unanswered: in the largest study, only 6.8% of authors who promised data "on reasonable request" actually provided it, and 81% never replied. The levers with evidence are: write to recent papers (data and email addresses decay with article age), keep the email short (about 50-125 words), follow up once, make the ask small and concrete, and pre-empt the common refusal reasons (consent, effort, what's in it for them).

### Cited Findings
- Gabelica et al. 2022 (J Clin Epidemiol 150:33-41): 3556 BMC articles from Jan 2019; 42% of data availability statements said "available on reasonable request". Of 1792 authors emailed (Jan-May 2021, personalized email from an official hospital account, one reminder), 77 (4.3%) bounced, 1461 (81%) never replied, 254 (14%) replied, and 123 (6.8%) provided data. Compliance was the same as for authors with no statement. — [Gabelica et al. 2022](https://doi.org/10.1016/j.jclinepi.2022.05.019)
- Top refusal/failure reasons (n=132): asked for more information then went silent after clarification (23, 17%); consent or ethics committee prohibited sharing (14, 11%); no longer has access/left institution (12, 9%); unwilling without explanation (11, 8%); no reply after the requester signed the requested NDA/DTA (10, 8%); redirected to a web portal (8, 6%); data not theirs (6, 5%). Single cases included "What advantage will I get from sharing?", file too large (8 GB), time zone scheduling failure. — [Gabelica et al. 2022](https://doi.org/10.1016/j.jclinepi.2022.05.019)
- Of 17 out-of-office auto-replies, only one researcher answered the follow-up sent after the away period. Of 38 redirected to a data manager, 29 of those contacts did not respond. — [Gabelica et al. 2022](https://doi.org/10.1016/j.jclinepi.2022.05.019)
- Tedersoo et al. 2021 (Sci Data 8:192): 875 Nature/Science articles across nine disciplines (2000-2009 and 2010-2019); when data were missing, requests to authors yielded data in about 39% of cases on average (range by field roughly 28-56%), declines about 19%; more complex data made a decline more likely. Authors argue "available upon request" statements are ineffective. — [Tedersoo et al. 2021](https://doi.org/10.1038/s41597-021-00981-0) (search summary; full text at [PMC8381906](https://pmc.ncbi.nlm.nih.gov/articles/PMC8381906))
- Vines et al. 2014 (Curr Biol): requests for 516 datasets from articles 2-22 years old; odds a dataset still existed fell 17% per year, and odds of finding a working email for the first, last or corresponding author fell 7% per year. — [PubMed 24361065](https://pubmed.ncbi.nlm.nih.gov/24361065/); [arXiv 1312.5670](https://arxiv.org/pdf/1312.5670)
- Milkman, Akinola & Chugh 2015 (J Appl Psychol 100(6)): 6,500 emails to US professors from fictional prospective students; responses roughly 60-80% depending on discipline; names signaling white men were ignored less often. Shows short, specific meeting requests to academics get replies at much higher rates than data requests, and that sender identity biases response. — [APA press release](https://www.apa.org/news/press/releases/2015/04/doctoral-white-male) (search summary)
- Boomerang analysis of about 40 million emails (2016): 50-125 word emails had response rates above 50% (peak about 51% at 75-100 words; about 44% at 500 words). Business email, not academic; figures via secondary reports. — [Boomerang blog](https://blog.boomerangapp.com/2016/02/7-tips-for-getting-more-responses-to-your-emails-with-data/)

### Inferences
- Practice derived from the refusal reasons above (inference, not tested in a study): put in the first email everything the 17% "asked for more info then went silent" group needed: what data, why, how it is stored, who the supervising teacher is, that the ISEF certification letter is one page, and that a "run my code on your data" option exists.
- Offer acknowledgement in any write-up and, where the contribution is substantial, co-authorship; also offer the trained model and results back. The Gabelica "What advantage will I get?" refusal suggests a stated benefit matters. No controlled study found that measures the effect of co-authorship offers on data-request success.
- Make the smallest useful ask first: a handful of recordings, summary statistics of murmur grades/timing, or a metric run of the student's model. Small asks avoid the consent and size objections.
- Send from a school email with the teacher cc'd; Gabelica used an institutional account and some holders asked for an official letter on letterhead. One reminder after about 1-2 weeks matches the study protocol.
- Prefer authors of recent (last ~5 years) papers and active challenge organizers over old papers, per Vines et al.

### Gaps
- No study found on response rates to requests from high-school students specifically, or on the effect of offering co-authorship, small subsets, or model-to-data alternatives. No reliable study found on best day/time to email academics (claims online are marketing data).

## 6. Alternatives when raw data cannot be shared

### Takeaway
Model-to-data evaluation, feature-only sharing, synthetic data, challenges, and co-authored collaboration all exist as recognized patterns. For a student, model-to-data (send a container or script, get metrics back) and joining an existing challenge are the most practical.

### Cited Findings
- Model-to-data challenges run containerized submissions on sequestered clinical data in protected cloud environments (DREAM Digital Mammography, EHR DREAM); EHR DREAM used synthetic data for debugging so error logs could be returned safely. — [PMC7526463](https://pmc.ncbi.nlm.nih.gov/articles/PMC7526463); [PMC6737594](https://pmc.ncbi.nlm.nih.gov/articles/PMC6737594)
- Federated evaluation (MedPerf): models go to data owners, only metrics return; lower risk than federated training. — [PMC11068064](https://pmc.ncbi.nlm.nih.gov/articles/PMC11068064)
- Container-based evaluation prevents test-set overfitting and manual test labeling, but adds work for participants and organizers. — [MICCAI ROBUST-MIS 2019 challenge paper](https://arxiv.org/pdf/2003.10299) (search summary)
- CirCor itself was released through the George B. Moody PhysioNet Challenge route as open data under ODC-By. — [PhysioNet CirCor page](https://physionet.org/content/circor-heart-sound/1.0.3/)

### Inferences
- A request can offer a ladder: (1) run this script and send back the metrics table; (2) share extracted features (e.g., spectrogram statistics or envelope descriptors) instead of audio; (3) share a small de-identified subset; (4) full subset under a mentor's DUA. Each step down is easier for the owner.
- Feature-only sharing is still "data" for consent purposes but is easier to argue as non-identifiable; synthetic data is useful for debugging only, not for evaluating real-world accuracy.
- To make model-to-data easy, package the model as one Python script or Docker image with a fixed input format (WAV + CSV) and a printed metrics table; owners will not debug a student's environment.

### Gaps
- No source found quantifying how often individual researchers (outside formal challenges) agree to run outside code on their data.
