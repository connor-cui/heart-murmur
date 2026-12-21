# DPH 2027 extended abstract (AI4DPH workshop)

Workshop: "AI & Advanced Computational Methods for Digital Public Health (AI4DPH)", DPH 2027, London, 15–17 June 2027.
Deadline: 23 December 2026, no time zone given. Treat it as Tuesday 22 December, 11:59 PM ET. Submit through EasyChair: https://easychair.org/conferences/?conf=dph2027. Nothing has been submitted, and no account was made.

## Files
| File | What it is |
|---|---|
| `abstract.md` | the source text: five sections, Table 1, Figure 1 caption, GenAI disclosure, 12 references |
| `abstract.pdf` | the file to upload: A4, Times New Roman 12 pt, justified, 3 pages, no author metadata |
| `abstract.docx` | the same text in Word, for your own rewrite |
| `easychair_fields.md` | track, title, keywords and the abstract-box text to paste |
| `numbers.md` | every number in the abstract, with the file and value it came from |
| `table1.csv` | Table 1 at full precision |
| `audit/computed_results.md` | independent recomputation of every project number (no mismatches) |
| `audit/sourced_facts.md` | check of every cited claim against the primary source |

Rebuild after editing `abstract.md`: `.venv/Scripts/python.exe code/analysis/round4/dph_build.py` (PDF and DOCX), then `code/analysis/round4/dph_wordcount.py` (word count).

## Word count
980 words counting the title, headings, Table 1 cells, captions and the GenAI note. The References section is not counted. The limit is 1,000 words excluding references. The Introduction (143 words) is also the EasyChair abstract box.

## Rules checked (live dphconf.org pages, 21 December 2026)
- At most 1,000 words excluding references, which are compulsory. At most 2 figures or tables. Times New Roman 12 pt, justified. Anonymized PDF.
- GenAI is allowed if you disclose which tool and exactly what for. Submissions "generated solely by AI tools" can be excluded.
- No simultaneous submission to another journal or conference. Accepted, presented abstracts go into a Frontiers abstract book that has a book-level DOI. The main-track call offers an opt-out (email support@dphconf.org); the AI4DPH page does not repeat it.
- One author must register and present in person in London. Student early bird is £320 until 31 March 2027, £420 after.
- EasyChair needs an institutional email and affiliation for every author.

## Audit summary
- **Numbers:** an independent recomputation from the saved predictions matched every number to the last digit (`audit/computed_results.md`). Two rounding errors found earlier were fixed before that: the rep6 AUROC lower bound is 0.949, and specificity is 0.88.
- **Sources:** two errors were fixed. The 2022 Challenge also scored clinical outcome, and the preprint's 735 patients exceed only the public four-site subset; the companion preprint [12] is now cited for this. Smaller fixes:
  - birth prevalence given with its period;
  - deaths given by Socio-demographic Index, as the source groups them;
  - "beyond infancy" added to the innocent-murmur claim;
  - Elola's own percentages stated instead of my subtraction;
  - volume and pages added to ref 11.
- **Rule wording:** the five-partition rule was committed before the results, but the fresh-partition test was declared afterwards (D62), so the Methods now say exactly that.
- **D63 (finished 21 December):** without expert heartbeat marks the gain was +0.026 to +0.051, and one lower bound was −0.0005. It is Inconclusive and is reported as such.

## Left for you
1. Decide go or no-go: can you attend in London on 15–17 June 2027 (with a parent), and can you cover £320 plus travel?
2. Rewrite the text in your own words. DPH can exclude work "generated solely by AI tools". The GenAI note must say truthfully what Claude did and what you did, so edit it to match.
3. Check the CinC 2027 rule on prior publication in a browser (cinc.org blocked automated reading). If it counts a DOI-registered abstract as prior publication, plan to use the DPH opt-out.
4. Create your EasyChair account, add your institutional email and affiliation, paste the fields from `easychair_fields.md`, upload `abstract.pdf`, and submit.
5. The repository is public on GitHub. Keep `docs/dph2027/` unpushed until reviews are done (28 January or 31 March 2027; the page gives both), or reviewers could find the author by searching the text.
