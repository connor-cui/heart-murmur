# PHANet and citing-paper check (17 Nov 2026)

Narrow novelty check for the idea: "predict the annotated most-audible auscultation location from four-spot PCGs, and test whether attention weights agree with it."

Pages opened:
- MICCAI 2026 paper page with reviews: https://papers.miccai.org/miccai-2026/0784-Paper1443.html
- Full paper PDF (open access): https://papers.miccai.org/miccai-2026/paper/1443_paper.pdf
- Springer volume page (listed on the MICCAI page, not opened): https://link.springer.com/book/10.1007/978-3-032-38059-3
- arXiv abstract for Nogueira et al.: https://arxiv.org/abs/2611.03654
- arXiv search: https://arxiv.org/search/?query=murmur+auscultation+location&searchtype=all&order=-announced_date_first&size=50
- Semantic Scholar citations API: https://api.semanticscholar.org/graph/v1/paper/arXiv:2611.03654/citations

## 1. PHANet / PAHNet (MICCAI 2026)

**(d) Bibliographic facts (verified)**
- Title: "Physiology-Aligned Hierarchical Network for Heart Murmur Detection"
- Authors: Wenjun Lin, Rui Guan, Ren Jun Soon, Dapeng Lei, Chee Kong Chui (NUS; Qilu Hospital / Shandong University)
- Venue: MICCAI 2026, LNCS. Full text is open on papers.miccai.org. No Springer chapter DOI was shown on the page.
- Acronym: the MICCAI page abstract says PHANet. The PDF uses **PAHNet** throughout, and so do the reviews.
- Code: the MICCAI page lists code as "N/A". Web search found no GitHub repository.

**Mechanism (verified, PDF Sec. 2.3)**: the site-aware prediction fusion (SAPF) module computes `Ws = σ(FC(Fs))` and patient logits as the sum of site logits weighted by Ws. The paper says: "Zero-padding and binary masking are applied to missing cycles or sites." Training uses only patient-level labels plus a phase-constrained (PPC) loss, and the paper says there is no explicit site-level loss.

**(a) Does it predict or evaluate most-audible location? YES (verified).**
- Sec. 3.1 says CirCor includes "the site where the murmur is most audible."
- Sec. 3.3 says the ablations cover four tasks, among them "most audible auscultation site prediction."
- Table 2 reports most-audible-site prediction for config 1 (full model): Accuracy 0.849, Precision 0.521, Recall 0.472, F1 0.478, AUC 0.796, AUPRC 0.439. Values are also given for the ablation variants.
- It also evaluates "murmur localization" against the annotated murmur-present sites: F1 0.721, Hit rate 0.667. A site counts as positive when its site-level confidence is >0.5 and the patient-level prediction is murmur-present.
- It also evaluates phase-level classification, reduced to binary systolic-murmur detection.

**(b) Does it compare its site weights with the annotated most-audible location?**
- Verified: the model is never trained on site labels, and the most-audible location is scored as a downstream output of the weakly supervised site branch.
- Not stated: the paper does not say exactly how the most-audible prediction is derived, for example argmax of Ws, argmax of site logits, or Ws × logit. Metrics appear to be macro-averaged, but that is not stated for this task specifically.
- Inference: in practice this is a quantitative test of whether the site branch's attention or logits pick out the annotated most-audible site. It is the core of the proposed idea, carried out as a weakly supervised readout rather than a supervised target.
- Not done: no confusion matrix by site, no per-site breakdown, no calibration or rank-agreement analysis, no figure showing weights against annotations, and no supervised most-audible baseline. Reviewers pushed on this. Review #1 said no quantitative validation backed the interpretability claims. Review #2 stayed at "Reject" after the rebuttal on explainability.

**(c) Systolic murmur attributes (timing, shape, grading, pitch, quality)? NO (verified).** It does only binary systolic-murmur detection at phase level ("simplified to binary detection of systolic murmurs"). It predicts no shape, grade, pitch or quality. Timing is covered only as systole versus diastole relevance.

## 2. Papers citing Nogueira et al. (arXiv 2611.03654), 26 Aug – 17 Nov 2026

- Verified: the arXiv abs page shows v1 only, "Submitted on 26 Aug 2026", by Nogueira, Oliveira, Ferreira, Coimbra and Jorge. The abstract describes five attribute tasks (timing, shape, pitch, quality, grade) with max-severity late fusion, a multi-input CNN and a multi-input multi-output CNN, on 735 patients. The abstract does not mention predicting the most-audible location.
- Semantic Scholar citations API returned `{"offset": 0, "data": []}`, meaning zero indexed citations. A second metadata call got HTTP 429.
- arXiv full-text search ("murmur auscultation location") returned 3 results. 2611.03654 was the only one from 2026, so no citing or extending preprint showed up.
- Google Scholar redirected to a bot-check (sgsync), so it was **not accessed**.
- Web searches for 2026 work that predicts the CirCor most-audible location found only PAHNet (above). Searches on attention matching the most-audible location found nothing beyond it. The closest other items were a CinC 2026 graph-attention paper on the Yaseen dataset and an ENIAC leave-one-site-out audit, and neither uses CirCor most-audible labels. I read their search snippets only.
- Inference: there is no evidence of a paper citing 2611.03654 yet. That is expected less than 3 months after posting, and indexing lag is likely.

## 3. Verdict

**The idea as phrased is NOT unpublished.** PAHNet (MICCAI 2026) already uses four-site PCG on CirCor with sigmoid site-attention fusion, and it reports "most audible auscultation site prediction" metrics (F1 0.478, AUC 0.796) derived from the weakly supervised site branch. That amounts to testing whether learned site weighting recovers the annotated most-audible location. Confidence that PAHNet overlaps the core idea: high (read directly from the PDF).

**What still looks open (inference, moderate confidence):**
- Training a model with the most-audible location as an explicit supervised target, and comparing it with PAHNet-style weak attention readout.
- A rigorous agreement analysis: per-site confusion, rank correlation between weights and annotation, chance and prior baselines (PV/TV dominate in CirCor), behaviour with missing sites, and agreement split by murmur grade or timing.
- Linking the most-audible location to Nogueira-style attribute prediction (grade, pitch, quality, shape). Neither paper does this.
- PAHNet released no code, and its derivation of most-audible prediction is not specified. Reproducing and auditing it is a legitimate contribution, but it must cite PAHNet as prior work.

**Could not access**: Google Scholar "cited by" (bot gate); the Semantic Scholar metadata call (429); Springer chapter page (not opened); Scopus and Web of Science (not tried, need login).
