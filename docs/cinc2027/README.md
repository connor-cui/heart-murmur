# Computing in Cardiology (CinC) 2027: plan

Updated 2026-12-15. Nothing here has been submitted or sent.

## What it is
CinC is a yearly research conference on computing for heart signals, running since 1974. It is the home of the PhysioNet Challenge, and the 2022 challenge used the same CirCor recordings as this project. The 2027 meeting is in Auckland, New Zealand, September 19 to 22 ([cinc2027.org](https://www.cinc2027.org/), read 2026-12-15).

## Dates
| Step | Date | Status |
|---|---|---|
| Abstract opens | "To be announced" | cinc2027.org, 2026-12-15 |
| Abstract due | April 15, 2027 expected | CinC's standing rule is "no later than April 15"; the 2027 date is not posted |
| Decision | First half of June | 2026 pattern |
| 4-page paper | About September 1, final about October 10 | 2026 pattern |
| Register and present | Before September 19 | A paper nobody presents is not published |

## What it asks for (2026 rules, to re-check when 2027 opens)
- Abstract of at most 300 words, with real results, plus an optional one-page figure or table.
- Review by at least two experts.
- Paper of at most 4 pages.
- Fees in 2026: $870 in person, $450 remote. The $435 reduced rate needs a senior co-author who attends.
- No age or degree rule found. No AI-use policy found. Both need to be asked.

cinc.org shows a bot check to automated tools, so open [the abstract instructions](https://cinc.org/cinc-conference-program-abstracts/) and [author information](https://cinc.org/inf_authors/) yourself to confirm these.

## Technical bar
Judged from the abstracts of five accepted heart-sound papers (2023 to 2025).

| Reviewers usually see | This project | Gap |
|---|---|---|
| Patient-level test split | Grouped by child, nested, six splits | None |
| A fair baseline | Published recipe rebuilt on the same folds | None |
| A gain, even about 1% | B4 over C-simple: +0.042 to +0.070 on five splits, then +0.063 on a fresh sixth (D62) | None |
| Intervals | Child bootstrap on every contrast | Add refit variance for the main table |
| More than one dataset | Only CirCor has these labels | Biggest gap. No public second dataset found |
| Works without hand-made beat marks | C-simple does; B4 not tested yet | Rerun B4 with the trained beat finder |

## Work left, in order
1. Done: D62 confirmed B4 on rep6.
2. Running: B4 with the trained beat finder (D63). Without this the paper cannot say the final model is automatic.
3. Protocol audit: score C-simple under the shortcuts other papers use (recording-level split, tuning on the test fold) to show how much they inflate results.
4. Make two figures: a pipeline diagram, and per-class recall for C-simple and B4.
5. Find a mentor or senior co-author by the end of January.
6. Freeze results by March 1. Submit by April 1, two weeks early.

## Decisions only I can make
- Whether I can attend or present remotely, and who pays.
- Who the mentor or co-author is.
- Whether the same project also goes to ISEF or JSHS. Their rules want the abstract in my own words, so the AI-assisted drafts here should not be reused there. CinC may also ask for AI help to be disclosed.

## If I want something sooner
These are general biomedical venues, with dates confirmed on official pages: IEEE CBMS (January 20, 6 pages, Rome), IEEE EMBC (January 24, 4 pages, Singapore). They do not allow the same paper to be under review elsewhere, so I can only pick one route. Details: `agents/literature/research_notes/Heart murmur paper venues 2027/`.
