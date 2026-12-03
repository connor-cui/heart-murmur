# Label-based (hard-prediction) metrics for imbalanced multiclass and ordinal murmur classifiers

Context used throughout: pediatric murmur tasks, ~570 children, 5-fold outer nested CV grouped by child. Grading example: Normal 465 / Soft 73 / Loud 46 (n = 584 recordings-level labels in the example; ordinal Normal < Soft < Loud). Attribute tasks (timing, shape, pitch, quality) have a large "no murmur" class plus small murmur subclasses (~10-40 cases). Main project score = macro recall (UMS).

Worked numbers marked "[computed]" were calculated in this session with the project's own scikit-learn (`.venv`) on invented confusion matrices shaped like the grading task. They illustrate the metric behaviour; they are not project results.

Invented matrices used below (rows = true Normal/Soft/Loud, columns = predicted Normal/Soft/Loud):
- **All-Normal**: predicts Normal for everyone.
- **A (adjacent errors)**: `[[420,40,5],[25,35,13],[5,15,26]]`
- **B (far errors)**: same as A except Loud row is `[20,0,26]` (Loud mistaken for Normal instead of Soft).
- **C (over-predicting rare classes, typical of strong class weights)**: `[[330,90,45],[15,45,13],[4,10,32]]`

---

## 1. Macro vs weighted vs micro averaging of precision, recall, F1 (and why weighted recall = accuracy)

### Takeaway
Weighted recall is mathematically identical to accuracy, and micro P = micro R = micro F1 = accuracy in single-label multiclass, so neither tells you anything about minority classes; only macro averaging (or the per-class vector, `average=None`) exposes a rare class that is being ignored. The student's requested "weighted recall" should be reported, if at all, only as a synonym for accuracy.

### Cited Findings
- Definitions in scikit-learn's `average` parameter: `'micro'` = "Calculate metrics globally by counting the total true positives, false negatives and false positives"; `'macro'` = "Calculate metrics for each label, and find their unweighted mean. This does not take label imbalance into account"; `'weighted'` = "find their average weighted by support (the number of true instances for each label) ... it can result in an F-score that is not between precision and recall"; `None` returns per-class scores. — [sklearn precision_recall_fscore_support](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)
- scikit-learn's `recall_score` docs state outright: "Weighted recall is equal to accuracy." — [sklearn recall_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html)
- User guide: "If all labels are included, 'micro'-averaging in a multiclass setting will produce precision, recall and F that are all identical to accuracy." — [sklearn User Guide, model_evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- User guide on macro: it gives equal weight to each class, and "macro-averaging will over-emphasize the typically low performance on an infrequent class" (presented as a caveat when classes are not equally important; for this project that emphasis is the point). — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Two incompatible "macro F1" definitions exist. scikit-learn: macro F "is calculated as the arithmetic mean over per-label/class F-measures, not the harmonic mean over the arithmetic precision and recall means. Both calculations can be seen in the literature but are not equivalent." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html). Grandini et al. 2020 use the other one (harmonic mean of macro-P and macro-R) and also state "Micro-Average F1-Score is just equal to Accuracy." — [Grandini, Bagli, Visani 2020, arXiv:2008.05756](https://ar5iv.labs.arxiv.org/html/2008.05756)
- Grandini et al. warn accuracy "tends to hide strong classification errors for classes with few units." — [Grandini et al. 2020](https://ar5iv.labs.arxiv.org/html/2008.05756)
- A 2018 scikit-learn mailing-list thread asked why micro P/R/F1 in `classification_report` were identical; maintainers pointed to issue #12334 as confusing behaviour (reason `classification_report` now prints "accuracy" instead of a micro row in multiclass). — [scikit-learn mailing list, Oct 2018](https://www.python.org/pipermail/scikit-learn/2018-October/002684.html)
- [computed] All-Normal classifier on 465/73/46: accuracy = weighted recall = 0.796; weighted F1 = 0.706; macro F1 = 0.296; macro recall (UMS) = 0.333.

### Inferences
- Why weighted recall = accuracy (one line): weighted recall = sum_k (n_k / N) * (TP_k / n_k) = sum_k TP_k / N = accuracy. Support weights cancel the per-class denominators exactly. So weighted recall has accuracy's full imbalance blindness: the do-nothing All-Normal model scores 0.80.
- Weighted precision and weighted F1 are not identical to accuracy but are dominated by the majority class (weight 465/584 = 0.80 for Normal in grading; even higher for "no murmur" in attribute tasks). Weighted F1 = 0.71 for All-Normal [computed] is the same trap.
- Failure mode exposed: macro recall/macro F1 drop sharply when one minority class is ignored; weighted/micro metrics barely move. A large gap between accuracy (or weighted recall) and macro recall is itself the diagnostic for "majority-class dominance."
- Fix it points to: if macro << accuracy, the model is leaning on the prior; try class weights / balanced sample weights, threshold (decision-rule) adjustment on predicted probabilities, or resampling inside the training folds only.
- Always state which macro-F1 definition is used (sklearn = mean of per-class F1). Note sklearn macro recall over classes that never appear in a test fold: with grouped 5-fold CV and ~10 cases in a subclass, a fold could contain very few of them; per-class recall should be pooled over folds (or computed on concatenated out-of-fold predictions) rather than averaged across folds when counts are tiny.
- `zero_division`: when a rare class is never predicted, its precision is 0/0; sklearn sets it to 0 by default with a warning, or excludes it from the average if set to `np.nan` (version 1.3+). — [sklearn precision_recall_fscore_support](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html). This choice changes macro precision/F1; fix it explicitly and report it.

### Gaps
- Did not retrieve Sokolova & Lapalme 2009 ("A systematic analysis of performance measures for classification tasks", Information Processing & Management 45:427-437) full text, so its invariance tables are not quoted here.
- Did not confirm the final status of scikit-learn issue #12334.

---

## 2. Balanced accuracy (= macro recall), chance level, adjusted version

### Takeaway
Balanced accuracy in scikit-learn is exactly macro recall (the project's UMS). Its chance level is 1/K (0.50 for 2 classes, 0.333 for 3), not 0; `adjusted=True` rescales so that chance = 0 and perfect = 1, which makes 2-class and 3-class tasks comparable.

### Cited Findings
- "It is the macro-average of recall scores per class or, equivalently, raw accuracy where each sample is weighted according to the inverse prevalence of its true class. Thus for balanced datasets, the score is equal to accuracy." — [sklearn User Guide, balanced accuracy](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Chance: "if the conventional accuracy is above chance only because the classifier takes advantage of an imbalanced test set, then the balanced accuracy, as appropriate, will drop to 1/n_classes." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Adjusted: "The score ranges from 0 to 1, or when adjusted=True is used, it is rescaled to the range 1/(1 - n_classes) to 1, inclusive, with performance at random scoring 0." In the binary case the adjusted score is Youden's J / informedness. — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Binary form: BA = (TPR + TNR)/2, "or the area under the ROC curve with binary predictions rather than scores." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Caveat: "The multiclass definition here seems the most reasonable extension of the metric used in binary classification, though there is no certain consensus in the literature." Alternatives exist (Mosley 2013; Urbanowicz 2015). — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Brodersen, Ong, Stephan, Buhmann (ICPR 2010, pp. 3121-3124, doi:10.1109/ICPR.2010.764) proposed replacing the point estimate of accuracy with a posterior distribution over balanced accuracy (mean of sensitivity and specificity); under a flat prior the posterior is a convolution of two Beta distributions. — [IEEE record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_ieee_primary_5597285/Details); [authors' talk slides](https://kaybrodersen.github.io/talks/Brodersen_2010_06_21.pdf); [MATLAB implementation](https://www.mathworks.com/matlabcentral/fileexchange/29244-computing-the-posterior-balanced-accuracy)
- Grandini et al. define balanced accuracy as "the arithmetic mean of the recall of each class" and a "weighted balanced accuracy" variant that re-weights recalls by class frequency (which brings large classes back in). — [Grandini et al. 2020](https://ar5iv.labs.arxiv.org/html/2008.05756)
- [computed] All-Normal: BA = 0.333, adjusted BA = 0.000. Matrix A: BA 0.649, adjusted 0.474. Matrix C: BA 0.674, adjusted 0.511.

### Inferences
- Reading UMS: for a 3-class grading task, 0.33 = no skill, and a raw UMS of 0.50 is only adjusted BA = (0.50 - 0.333)/(1 - 0.333) = 0.25, i.e. a quarter of the way from chance to perfect. For 2-class attribute tasks chance is 0.50, so a UMS of 0.60 on a 2-class task is weaker than 0.60 on a 3-class task. Report adjusted BA (or state K) when comparing tasks with different numbers of classes.
- What it hides: BA ignores precision entirely. Matrix C beats A on BA (0.674 vs 0.649) while having far worse precision on Soft/Loud (0.31/0.36 vs 0.39/0.59) and worse accuracy (0.70 vs 0.82) [computed]. Optimising UMS alone rewards over-predicting rare classes; pair it with per-class precision or MCC.
- The "weighted balanced accuracy" of Grandini is not sklearn's `average='weighted'` recall; avoid the name collision in the report.

### Gaps
- Could not retrieve the Brodersen 2010 full text (PDF mirror returned no text), so their exact worked example is not quoted.

---

## 3. Per-class precision vs recall trade-off on a rare class

### Takeaway
For a rare class, recall answers "of the true Loud murmurs, how many did we catch?" and precision answers "of the children we called Loud, how many really were?" High recall + low precision on a rare class means the model over-predicts it (classic side effect of class weights or a lowered threshold); low recall + high precision means the model under-predicts it and only fires on the clearest cases (classic sign of majority-class pull).

### Cited Findings
- Precision is undefined when TP + FP = 0 (class never predicted) and recall is undefined when TP + FN = 0 (class absent); sklearn sets these to 0 with `UndefinedMetricWarning` unless `zero_division` is set. — [sklearn precision_recall_fscore_support](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)
- Chicco & Jurman's binary use case C2 (TP=2, FN=9, TN=88, FP=1): accuracy 0.90 but only 2 of 11 positives found; F1 0.29, MCC +0.31. This is the "low recall, high precision on the rare class" pattern hidden by accuracy. — [Chicco & Jurman 2020, BMC Genomics 21:6](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941312/)
- [computed] Matrix C (aggressive rare-class prediction): per-class recall Normal/Soft/Loud = 0.71/0.62/0.70, precision = 0.95/0.31/0.36. Matrix A: recall 0.90/0.48/0.57, precision 0.93/0.39/0.59.

### Inferences
- Precision of a rare class is mechanically limited by prevalence: with 465 Normals and 46 Louds, even a 10% false-positive rate on Normal (~47 cases) produces about as many false Louds as there are true Louds, capping Loud precision near 0.5 regardless of recall. So low precision on a rare class is expected and is not automatically a bug; compare it with the class prevalence (precision of random guessing = prevalence, e.g. 46/584 = 0.08 for Loud).
- Diagnostic reading:
  - Rare-class recall high, precision low, majority recall noticeably below its usual level: over-correction (class weights too strong, or threshold moved too far). Fix: soften weights (e.g. sqrt of inverse frequency), tune a decision threshold on inner-CV, or calibrate probabilities and pick the argmax of re-weighted posteriors.
  - Rare-class recall low, precision high: under-prediction. Fix: class weights / balanced sampling, threshold moving toward the rare class.
  - Both low: the features do not separate the class (or labels are noisy). Fix: better features, merging subclasses, more data; reweighting will only trade one error for another.
- Because UMS is recall-only, the project's main score will drift toward the "high recall, low precision" regime when tuned; report per-class precision alongside so a reader sees the cost.

### Gaps
- He & Garcia 2009 (IEEE TKDE 21(9):1263-1284) is the standard review linking imbalance to class weighting, resampling and cost-sensitive learning; full text not retrieved here, so no direct quotes. — bibliographic record: [Bibbase](https://bibbase.org/network/publication/he-garcia-learningfromimbalanceddata)
- No primary source fetched for the prevalence ceiling on precision; the arithmetic above is my own.

---

## 4. Reading the confusion matrix (row- vs column-normalized; diagnostic patterns)

### Takeaway
Use the row-normalized matrix (`normalize='true'`) as the primary diagnostic: its diagonal is per-class recall (the UMS components) and each row shows where a class's cases leak to. Use the column-normalized matrix (`normalize='pred'`) to see precision: what each prediction is actually made of.

### Cited Findings
- sklearn convention: entry (i, j) = number of observations actually in group i but predicted as group j (rows = truth). — [sklearn User Guide, confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html)
- "The confusion matrix can be normalized in 3 different ways: 'pred', 'true', and 'all' which will divide the counts by the sum of each columns, rows, or the entire matrix, respectively." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

### Inferences
- Row-normalized (`'true'`): diagonal = recall per class; mean of the diagonal = UMS. Column-normalized (`'pred'`): diagonal = precision per class. `'all'` mostly reflects prevalence and is least useful under imbalance.
- Pattern (a), collapse to the majority class: the first column (Normal / no murmur) is heavy in every row; minority rows put most mass in column 1; columns for rare classes are near-empty (precision undefined or based on a handful of predictions). Fix: class weights, threshold moving, resampling.
- Pattern (b), adjacent ordinal confusion: in grading, Soft row leaks mainly into Normal and Loud; Loud row leaks into Soft, not Normal (mass is concentrated on the band next to the diagonal). This is the "least bad" error type for an ordinal task and is what weighted kappa / MAE reward (Matrix A vs B below). Fix: ordinal-aware models or loss (e.g. cumulative-link / two binary "> Normal", "> Soft" classifiers), features targeting intensity/loudness; also check whether the Soft/Loud boundary is itself noisy in the labels.
- Pattern (c), murmur-vs-no-murmur errors propagating into attribute tasks: in timing/shape/pitch/quality tasks, read the matrix as two blocks. Errors in row "no murmur" -> any murmur subclass (and murmur subclasses -> "no murmur" column) are detection errors, the same mistakes the murmur-presence model makes. Errors between murmur subclasses (e.g. holosystolic vs early-systolic) are the true attribute-characterization errors. Diagnostic: compute subclass recall conditional on the murmur being detected (drop the "no murmur" row and column, or compute recall on the subset of true-murmur cases predicted as any murmur). If subclass recall is poor mainly because of the "no murmur" column, improving detection (or a two-stage detect-then-characterize design) is the fix; if confusion is between subclasses, better attribute features are needed.
- Always show raw counts next to normalized values: with 10-40 cases in a row, one child moves a row-normalized cell by 2.5-10 percentage points.

### Gaps
- No primary methodological source retrieved specifically on hierarchical/two-block reading of confusion matrices for attribute tasks; the pattern (c) advice is my inference.

---

## 5. Cohen's kappa, linear and quadratic weighted kappa, and MAE for ordinal grading

### Takeaway
Plain kappa is chance-corrected accuracy (0 = chance, 1 = perfect) and treats all errors equally. For Normal < Soft < Loud, linear and especially quadratic weighted kappa penalize Normal<->Loud errors more than adjacent errors, so they distinguish "near misses" from gross errors that UMS and accuracy cannot see. Report weighted kappa alongside MAE (and macro-averaged MAE for imbalance), and treat the verbal interpretation bands as rough.

### Cited Findings
- sklearn: kappa = (p_o - p_e)/(1 - p_e), p_e "estimated using a per-annotator empirical prior over the class labels"; `weights` in {None, 'linear', 'quadratic'}. — [sklearn cohen_kappa_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
- sklearn does not document how labels are ordered for weighting; only that `labels` indexes the matrix. — [sklearn cohen_kappa_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) (Inference: encode grades as 0/1/2 or pass `labels=[Normal, Soft, Loud]` explicitly so the order is correct.)
- sklearn User Guide: kappa "is intended to compare labelings by different human annotators, not a classifier versus a ground truth"; range -1 to 1; "Scores above .8 are generally considered good agreement; zero or lower means no agreement." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Grandini et al.: multiclass kappa = (c*s - sum_k p_k t_k)/(s^2 - sum_k p_k t_k); it equals multiclass MCC except for the denominator. They give the common bands (<0 worse than chance; 0.01-0.20 slight; 0.21-0.40 fair; 0.41-0.60 moderate; 0.61-0.80 substantial; 0.81-0.99 near perfect) and say the scale is "interpreted somewhat arbitrarily." — [Grandini et al. 2020](https://ar5iv.labs.arxiv.org/html/2008.05756)
- McHugh 2012 (Biochemia Medica 22(3):276-282) argues these bands are "too lenient for health related studies" and proposes stricter ones: 0-0.20 none; 0.21-0.39 minimal; 0.40-0.59 weak; 0.60-0.79 moderate; 0.80-0.90 strong; >0.90 almost perfect; kappa < 0.60 indicates inadequate agreement. She also notes that "The greater the expected chance agreement, the lower the resulting value of the kappa" and gives an example where kappa = 0.555 coexisted with 94.2% raw agreement. — [McHugh 2012, PMC3900052](https://pmc.ncbi.nlm.nih.gov/articles/PMC3900052/)
- Note on attribution: McHugh labels the slight/fair/moderate/substantial bands as Cohen's; they are widely known as the Landis & Koch (1977) bands. — [McHugh 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3900052/) (attribution not verified against Landis & Koch directly; see Gaps)
- Delgado & Tibau 2019 (PLOS ONE 14(9):e0222916): kappa and MCC agree on balanced data but can diverge on imbalanced data, where a worse classifier can get a higher kappa; they conclude kappa should not be used generally to compare classifiers. — [Delgado & Tibau 2019, PMC6762152](https://pmc.ncbi.nlm.nih.gov/articles/PMC6762152)
- Ordinal practice: disease-grading papers commonly report quadratic weighted kappa (QWK) and MAE together; MAE assumes equal spacing between classes; accuracy does not distinguish adjacent-grade errors from multi-grade errors; QWK and MAE can rank models differently (Alzheimer staging example: an ordinal model had higher QWK 0.549 vs 0.477 but also higher MAE 0.363 vs 0.340). — [Multimodal ordinal modeling of Alzheimer's severity, arXiv:2606.11794](https://arxiv.org/pdf/2606.11794); [Ulcerative colitis severity, arXiv:2109.14685](https://arxiv.org/pdf/2109.14685)
- Macro-averaged MAE (MAE^M), proposed by Baccianella, Esuli & Sebastiani (ISDA 2009, doi:10.1109/ISDA.2009.230), computes MAE per true class and averages across classes, as an imbalance-robust ordinal measure (lower is better); it was the official measure for ordinal subtasks in SemEval-2016/2017 Task 4. — [SemEval-2017 Task 4 paper, arXiv:1912.00741](https://arxiv.org/pdf/1912.00741); [bibliographic record](https://researchr.org/publication/BaccianellaES09-0/bibtex)
- A 2014 paper on ordinal metrics argues plain MAE is insufficient under imbalance and proposes maximum per-class MAE. — [Cruz-Ramirez et al. 2014, Cardiff ORCA](https://orca.cardiff.ac.uk/112884/1/2014-Metrics%20to%20guide%20a%20multi-objective%20evolutionary%20algorithm%20for%20ordinal%20classification.pdf)
- [computed] Matrices A and B have identical accuracy (0.824), BA (0.649) and per-class recall; they differ only in whether 20 Loud murmurs are called Soft (A) or Normal (B). Results: kappa 0.512 vs 0.487; linear weighted kappa 0.599 vs 0.530; quadratic weighted kappa 0.685 vs 0.572; MAE 0.193 vs 0.219; macro-MAE 0.391 vs 0.499.
- [computed] All-Normal: kappa 0, MAE = (73*1 + 46*2)/584 = 0.283 (looks "small"), macro-MAE = (0 + 1 + 2)/3 = 1.0.

### Inferences
- Use plain kappa as a chance-corrected companion to accuracy; use QWK (or linear) for grading because it reacts to the A-vs-B difference that UMS ignores entirely. Linear weights treat Normal->Loud as 2x an adjacent error; quadratic as 4x (disagreement weight proportional to |i-j| or (i-j)^2; exact weight matrix not quoted from a primary source here).
- Plain MAE is imbalance-blind like accuracy (All-Normal gets 0.28); macro-MAE fixes that (All-Normal = 1.0). For this project, macro-MAE is the ordinal analogue of UMS.
- Interpretation: kappa/QWK of 0 = chance; for a clinical grading claim, McHugh's stricter view (< 0.60 inadequate) is the safer framing; avoid presenting bands as established thresholds.
- Which failure mode: a gap QWK >> plain kappa means errors are mostly adjacent (good ordinal behaviour); QWK close to plain kappa with large Normal<->Loud counts means gross errors, worth inspecting those specific recordings (label noise, recording quality, wrong auscultation site).

### Gaps
- Cohen 1968 ("Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit", Psychological Bulletin 70(4):213-220) was not retrieved; the exact weight formulas are therefore not quoted from it.
- Landis & Koch 1977 (Biometrics 33:159-174) not retrieved directly.
- Baccianella 2009 full text could not be parsed (PDF returned no text), so their trivial-classifier argument is described via secondary sources only.
- No source found on known prevalence sensitivity specific to QWK; the "kappa paradox" literature (prevalence/bias effects) was only referenced indirectly via Delgado & Tibau.

---

## 6. Matthews correlation coefficient (binary and multiclass): case for and criticisms

### Takeaway
MCC is a correlation between predicted and true labels that is 0 for a trivial/random predictor and is high only if the classifier is good on all cells of the confusion matrix (both recall and precision of every class). It is a strong single-number complement to UMS because it punishes the over-prediction that UMS rewards. Criticisms: its multiclass lower bound is not -1, it fluctuates with small counts, and one paper argues it degrades under heavy imbalance.

### Cited Findings
- Binary MCC = (tp*tn - fp*fn)/sqrt((tp+fp)(tp+fn)(tn+fp)(tn+fn)); multiclass MCC = (c*s - sum_k p_k t_k)/sqrt((s^2 - sum_k p_k^2)(s^2 - sum_k t_k^2)), with t_k true counts, p_k predicted counts, c correct, s total. — [sklearn User Guide, MCC](https://scikit-learn.org/stable/modules/model_evaluation.html)
- "When there are more than two labels, the value of the MCC will no longer range between -1 and +1. Instead the minimum value will be somewhere between -1 and 0 depending on the number and distribution of ground truth labels. The maximum value is always +1." — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- Chicco & Jurman 2020 (BMC Genomics 21:6, doi:10.1186/s12864-019-6413-7): accuracy and F1 can be overoptimistic on imbalanced data; MCC gives a high score only if the prediction does well on all four confusion-matrix categories; MCC is invariant to swapping positive/negative classes, while F1 is not and ignores TN. Examples: TP=90, FN=1, TN=0, FP=9 gives accuracy 0.90, F1 0.95, MCC -0.03; TP=47, FN=3, TN=5, FP=45 gives accuracy 0.52, F1 0.66, MCC +0.07. They define nMCC = (MCC+1)/2; MCC is undefined if a whole row or column is zero, and they argue the trivial majority classifier should get MCC = 0 by a limit argument. Multiclass extension cited to Gorodkin 2004; their experiments are binary only; they did not compare with kappa. — [Chicco & Jurman 2020, PMC6941312](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941312/)
- Grandini et al.: multiclass MCC lower bound "changes every time between -1 and 0" depending on class distribution and it "shows very wide fluctuations" when predictions are unbalanced; they describe it as a good indicator of totally unbalanced prediction models. — [Grandini et al. 2020](https://ar5iv.labs.arxiv.org/html/2008.05756)
- Criticism: Zhu 2020 ("On the performance of Matthews correlation coefficient (MCC) for imbalanced dataset", Pattern Recognition Letters 136:71-80, doi:10.1016/j.patrec.2020.03.030) reports MCC deteriorates seriously under class imbalance and concludes it is not suitable for imbalanced datasets; also that kappa behaves like MCC on balanced data but diverges on imbalanced data. This directly contradicts Chicco & Jurman's recommendation. — [Zhu 2020, ADS abstract](https://ui.adsabs.harvard.edu/abs/2020PaReL.136...71Z); contradicted by [Chicco & Jurman 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941312/)
- Delgado & Tibau 2019 prefer MCC over kappa for comparing classifiers under imbalance. — [Delgado & Tibau 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6762152)
- [computed] All-Normal: MCC = 0.000 (sklearn returns 0 for the undefined case). Matrix A 0.513, B 0.487, C 0.406. C has the best UMS (0.674) but the worst MCC, because MCC penalizes its many false Soft/Loud calls.

### Inferences
- How to read MCC: 0 = no better than chance/trivial; for a 2-class attribute task the scale is -1..+1; for 3-class tasks the floor is above -1. Values are not directly comparable across tasks with different class balance; compare models within a task.
- Failure mode exposed: UMS up but MCC down (as in C vs A) = the model is buying recall on rare classes with many false positives, typically from strong class weights or a lowered threshold. Fix: soften weights, tune the threshold for a joint criterion, or accept the trade-off explicitly if missing a murmur is clinically costlier than a false alarm.
- On the Zhu vs Chicco disagreement: for this project MCC is best used as a companion check, not the headline metric; its value with 46 Loud and ~10-40 attribute cases will move noticeably with a few children, so give it a bootstrap CI.

### Gaps
- Did not read Zhu 2020 full text (paywalled), so the exact mechanism of the claimed deterioration is not described here.
- Gorodkin 2004 (multiclass MCC / R_K statistic) not retrieved.

---

## 7. Small-sample uncertainty: confidence intervals for per-class recall with ~10-40 positives

### Takeaway
Per-class recall on 10-46 cases is a binomial proportion with a 95% interval roughly 0.25-0.50 wide, so differences of 5-10 points in a rare-class recall (or in UMS driven by it) between models are usually within noise. Use Wilson (or Jeffreys) intervals for per-class recall, and a child-level (cluster) bootstrap for macro metrics, MCC and kappa.

### Cited Findings
- Brown, Cai & DasGupta 2001 (Statistical Science 16:101-133): the standard Wald interval has erratic coverage and textbook rules for its safety "cannot be trusted"; for small n (40 or less) they recommend the Wilson or the equal-tailed Jeffreys interval; for larger n, Wilson, Jeffreys and Agresti-Coull are similar. — [Brown, Cai, DasGupta 2001, Project Euclid](https://projecteuclid.org/euclid.ss/1009213286)
- Brodersen et al. 2010 give a Bayesian alternative: a posterior for balanced accuracy formed from Beta posteriors of each class's recall. — [Brodersen et al. 2010 slides](https://kaybrodersen.github.io/talks/Brodersen_2010_06_21.pdf); [MATLAB code](https://www.mathworks.com/matlabcentral/fileexchange/29244-computing-the-posterior-balanced-accuracy)
- [computed] Wilson 95% intervals (formula: centre (p + z^2/2n)/(1 + z^2/n), half-width z*sqrt(p(1-p)/n + z^2/4n^2)/(1 + z^2/n)):
  - n = 10, recall 0.50: 0.24-0.76 (width 0.53); recall 0.70: 0.40-0.89
  - n = 20, recall 0.50: 0.30-0.70 (width 0.40)
  - n = 30, recall 0.50: 0.33-0.67 (width 0.34)
  - n = 40, recall 0.50: 0.35-0.65 (width 0.30); recall 0.70: 0.55-0.82
  - n = 46 (Loud), recall 0.57: about 0.42-0.70 (recall 0.50 gives 0.36-0.64, width 0.28)
  - n = 73 (Soft), recall 0.49: 0.38-0.61 (width 0.22)
  - n = 465 (Normal), recall 0.50: 0.45-0.54 (width 0.09)

### Inferences
- Macro recall averages one precise number (Normal, width ~0.08) with two or more imprecise ones, so its uncertainty is dominated by the rarest class. A 3-class UMS with Loud n = 46 will typically have a CI of roughly +/-0.05 to 0.08; with an attribute subclass of n = 10 it is wider. A bootstrap is needed to get the actual width; resample children (not recordings) to respect the grouping used in CV.
- Precision on a rare class has an even smaller effective n when the class is rarely predicted (denominator = number of predictions), so rare-class precision and F1 are noisier than recall.
- Fold-to-fold variation: with 5 outer folds, a class of 10 children puts ~2 children per test fold; per-fold recall is then 0, 0.5 or 1. Pool out-of-fold predictions across the 5 outer folds before computing per-class metrics, and report the fold spread separately if wanted.
- Model comparison: two models evaluated on the same children are paired; a paired bootstrap of the difference (or McNemar-type test on per-child correctness within the class) is more sensitive than comparing two separate CIs.
- Practical reading rule: treat a rare-class recall difference smaller than about half the Wilson width (e.g. < 0.15 at n ~ 40, < 0.25 at n ~ 10) as not established.

### Gaps
- No primary source fetched on cluster (child-level) bootstrap for classification metrics or on CIs for macro-averaged metrics specifically; recommendation is my inference from standard practice.
- The Jeffreys interval values were not computed here.

---

## 8. Which metric set to report together

### Takeaway
No single number covers all failure modes. A compact, defensible set for each task: confusion matrix (counts + row-normalized) -> per-class precision/recall/F1 with support and Wilson CIs -> macro recall (UMS, plus adjusted BA or stated chance level) with bootstrap CI -> macro F1 -> MCC -> accuracy (labelled as such, never as "weighted recall"); for the ordinal grading task add quadratic (and/or linear) weighted kappa and macro-averaged MAE.

### Cited Findings
- Chicco & Jurman recommend MCC over F1 and accuracy for binary evaluation whenever a confusion matrix is available. — [Chicco & Jurman 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941312/)
- Grandini et al. position accuracy as suitable only when individual units matter more than classes, balanced accuracy and macro F1 for rare-class-sensitive evaluation, MCC as a check on unbalanced predictions, and kappa for cross-dataset comparison. — [Grandini et al. 2020](https://ar5iv.labs.arxiv.org/html/2008.05756)
- Ordinal-grading literature routinely pairs QWK with MAE because they capture different aspects and can disagree. — [arXiv:2606.11794](https://arxiv.org/pdf/2606.11794); macro-MAE recommended under imbalance — [SemEval-2017 Task 4, arXiv:1912.00741](https://arxiv.org/pdf/1912.00741)
- sklearn warns kappa was designed for annotator agreement, not classifier-vs-truth. — [sklearn User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html); Delgado & Tibau argue for MCC over kappa when comparing classifiers. — [Delgado & Tibau 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6762152)

### Inferences
- Diagnostic map (symptom -> likely cause -> fix):
  - Accuracy (= weighted recall) high, UMS near 1/K, MCC ~0: collapse to majority -> class weights, threshold moving, resampling within training folds.
  - UMS rises, MCC / macro precision fall, majority recall drops: over-correction -> softer weights, tune threshold on inner CV, consider cost of false alarms.
  - UMS moderate, QWK much higher than plain kappa: errors mostly adjacent grades -> ordinal modelling, intensity features, check Soft/Loud label reliability.
  - B-type matrix (Loud -> Normal): gross errors -> inspect those recordings; detection features failing for some loud murmurs (e.g. recording location/quality).
  - Attribute tasks: errors concentrated in the "no murmur" row/column -> detection problem upstream; errors among subclasses -> attribute features insufficient.
  - Per-class recall differences inside the Wilson width -> not evidence of improvement; collect more data or merge subclasses before drawing conclusions.
- Drop "weighted recall" from the headline table (it duplicates accuracy) and explain why in one sentence; this directly answers the student's request.
- Keep UMS as the primary score (consistent with the project), but always show per-class precision and MCC next to it so a reviewer can see what the recall gains cost.

### Gaps
- No single authoritative guideline (e.g. a TRIPOD-AI style checklist item) was retrieved that prescribes this exact metric bundle for imbalanced multiclass medical classifiers; the bundle is a synthesis.
- He & Garcia 2009 and Sokolova & Lapalme 2009 were not read in full; their recommendations (e.g. G-mean, ROC-based measures) are not covered here.
