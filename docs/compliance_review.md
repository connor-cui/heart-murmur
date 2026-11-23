# Compliance review

> **Update 2026-11-17 16:15 EST — FULL MODE authorised by the user for a class project.** The user wrote in chat: "use real data for now … this isn't for isef yet, just for a class", followed by "finish the synthetic data and then add back in the data". Scored experiments on the public CirCor data run from this point.
> - **If this work is later entered in ISEF or another SRC-governed fair:** experimentation on real data began on **2026-11-17** (smoke tests from ~02:50 EST; scored runs from this update), before any ISEF forms were signed. Disclose this honestly and never backdate forms. A fresh, pre-registered re-run after approval may be needed.
> - Real-data runners accept `--full-mode --user-authorized` (class project) as well as `--full-mode --i-confirm-isef-forms-signed`. The authorisation used is recorded in each run's manifest.
> - Everything below is the earlier preparation-mode record.

## Earlier record: ISEF 2027 preparation-mode review

**Determination (2026-11-17 02:58 EST): PREPARATION MODE.**
This is a decision about what this AI-assisted session may do. It is not a ruling on the project's eligibility. The student and Adult Sponsor decide eligibility with their affiliated fair's SRC.

Full notes with verbatim quotes and URLs: `agents/literature/research_notes/ISEF and CinC requirements/isef_cinc_requirements.md` (researched by a subagent). The two rules this decision rests on were re-checked directly by the coordinating session on 2026-11-17:

| Rule | Source (checked) | Quote |
|---|---|---|
| Forms are signed before research | https://www.societyforscience.org/isef/forms/ | "The forms should be filled out and signed before any research takes place." Also: "(Only Forms 2C, 5B, 7, and the abstract are done after the research.)" |
| Public preexisting datasets are exempt from IRB pre-approval | https://www.societyforscience.org/isef/international-rules/human-participants/ | Exempt studies include those "in which the data are taken from preexisting data sets that are publicly available and/ or published" and "Do Not Require IRB Preapproval or Human Participants Paperwork." |

## What the project is
Secondary analysis of a preexisting, public, de-identified dataset (CirCor DigiScope v1.0.3, PhysioNet, ODC-By 1.0). No interaction with people, no new recordings, no vertebrate animals, no biological or hazardous agents.

## Consequences
1. **No IRB pre-approval and no Form 4** appear to be needed, because the human-participant exemption for public preexisting datasets applies. The affiliated fair's SRC confirms this; Form 1A has a "publicly available" data-source checkbox.
2. **Forms 1, 1A, the research plan and 1B are still required, before experimentation.** According to the subagent's reading of the form PDFs (not re-checked here), Form 1B is "signed by the student researcher and parent BEFORE experimentation." SRC approval of all projects happens "after experimentation and before competition."
3. **Form 2A (Student Support Disclosure)** is required for all projects. It asks whether generative AI was used. If yes, it needs an attachment describing where, plus the prompt log or a summary. `docs/ai_log.md` is kept for this.
4. **AI limits (subagent's reading of the rules and the AI Use Table, to be confirmed by the student):** generative AI may not write the research plan, abstract or poster, or create citations. AI-generated code is acceptable only with explicit citation of which parts were AI-generated and a log of prompts. AI-written conclusions are "never acceptable." So this session drafts no research plan, abstract, poster or conclusions for the student.
5. **Project window:** judged work must fall within 12 continuous months, starting no earlier than January 2026 and ending May 2027 (subagent quote).

## What could be verified in the project folder
| Item | Evidence in folder | Status |
|---|---|---|
| Form 1 (Adult Sponsor checklist) | none | **not documented** |
| Form 1A + research plan | none | **not documented** |
| Form 1B (student and parent signatures) | none | **not documented** |
| Local/affiliated fair SRC requirements | none | **not documented** |
| Form 2A | none | due by fair; AI log being kept |
| Dataset licence | ODC-By 1.0 (`LICENSE.txt` in the download) | OK; attribution required |

`docs/run_prompt.md` contains `MODE = full`, but the same file says to use prep-only "if ISEF Forms 1, 1A and 1B are not yet signed." The README at the start of the session said "Get Forms 1, 1A and 1B approved before running experiments" (see git commit e8896a2). A mode setting in a file is not evidence that signatures exist.

## Disclosure: data contact during preparation (raised by independent review 2)
The student and Adult Sponsor need to judge this; the AI has not decided it. This session did the following with real CirCor data before any forms were signed:
- Downloaded the dataset (02:37 EST).
- Built descriptive tables and label counts (02:41 onward).
- **Trained** RF, XGBoost and small neural models on ≤ 20 real patients purely as smoke tests. The first was at about 02:50 EST; no metrics were computed.

The session brief explicitly allowed smoke tests on ≤ 20 patients. Even so, if your fair or SRC counts *any* model training on real data, or the data analysis itself, as the start of experimentation, then:
- (a) record 2026-11-17 honestly as the date of first data contact;
- (b) ask the SRC how to treat it.

From now on, smoke tests can run on synthetic data instead. The unit tests already do this. Do not backdate anything.

## What preparation mode allows in this session
- Allowed: literature review; dataset download, hash check and documentation; label and cohort audit (descriptive counts of the public dataset); fold assignments; pipeline code; unit and leakage tests; smoke tests on ≤ 20 patients to prove the code runs.
- Not done: scored cross-validated experiments, model comparisons, ablations, and any research performance metric (UMS, F1, accuracy of a trained model).

## To switch to FULL MODE (student action)
1. With your Adult Sponsor, complete Form 1, Form 1A, the research plan (in your own words) and Form 1B, with dates. Check whether your affiliated or regional fair needs SRC review of the plan first, and whether it has stricter AI rules.
2. Record below the date each was completed and signed. Never backdate.
3. Run the FULL-MODE commands in `docs/next_actions.md`. The code is ready. FULL runs need the flags `--full-mode --i-confirm-isef-forms-signed`, and the feature extractors need `--max-patients 0`.

| Form | Date completed/signed | By |
|---|---|---|
| Form 1 | | |
| Form 1A + research plan | | |
| Form 1B | | |
| Fair SRC pre-review (if required) | | |

## Checklist for the student and Adult Sponsor
- [ ] Ask the fair if it requires prior SRC review for computational projects using public human data.
- [ ] Ask the fair about any AI policy stricter than ISEF's.
- [ ] Decide when your experimentation start date is. A reasonable reading of the ISEF FAQ is the first scored training/analysis run, which is after the forms.
- [ ] Keep a data book (recommended; some fairs require it).
- [ ] Cite CirCor (ODC-By attribution) and PhysioNet.
- [ ] Fill in Form 2A, with `docs/ai_log.md` as the basis for the AI attachment.
