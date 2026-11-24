# Course methods used in the project (CS4320 topics)

This guide maps the course topics to where the project uses them, why each one suits this data, and which saved file holds the result. It is a technical record, not the student's conclusions. Every number comes from the file named next to it.

The main model is **C** (D34, `docs/decisions.md`): the project's own heartbeat-cycle features, with one scikit-learn pipeline chosen per murmur attribute. The earlier model **M** (pretrained AST transformer + attention) is kept as the reference.

## Why this data suits these methods
- **Shape of the data:** each child is one row of 3,340 numbers. That is 835 cycle features (energy in 8 frequency bands across the S1, systole, S2 and diastole phases of a heartbeat) for each of the 4 chest spots. Each training fit sees only about 350 to 470 children.
- **Many more features than examples:** overfitting is the central risk, so regularisation, dimensionality reduction and honest validation matter more here than model complexity.
- **Imbalanced classes:** for example, 465 Normal, 53 Blowing and 65 Harsh for quality. Accuracy would reward always predicting "Normal", so every result uses macro recall instead.

## The three focused comparisons
The course document asks for "a focused comparison of three meaningful methods" rather than many unrelated ones. All 13 families run on identical features and folds, so any difference between them comes from the method alone. The comparisons are grouped into three questions.

### 1. Linear vs nonlinear classifiers
- **Linear:** logistic regression, LDA, linear SVM.
- **Nonlinear:** RBF-kernel SVM, KNN, decision tree, random forest, gradient boosting, MLP.
- **Why it fits:** with about 400 children and 3,340 features, a flexible model can memorise the training set. The comparison tests whether the extra flexibility pays off.
- **Result** (primary endpoint, outer test folds; `results/tables/course_arms/families.csv`):

  | Group | Families and scores |
  |---|---|
  | Linear | LDA 0.635, L1 LR 0.614, PCA→LR 0.610, PLS-DA→LR 0.601, linear SVM 0.599, L2 LR 0.597 |
  | Nonlinear | MLP 0.568, RBF SVM 0.561, RF 0.548, NB 0.545, GB 0.497, tree 0.486, KNN 0.470 |
- **Figure:** `results/figures/course_arms/families.png`.

### 2. Dimensionality reduction: none vs PCA vs PLS-DA vs LDA
- **The options:**
  - logistic regression on all 3,340 features;
  - PCA (unsupervised) to k components, then logistic regression;
  - PLS-DA (supervised: components chosen to covary with the labels), then logistic regression;
  - LDA (supervised projection plus classifier).
- **Why it fits:** neighbouring frequency bands and time bins are strongly correlated, so a few components can carry most of the signal.
- **Result:**
  - Primary-endpoint scores: L2 LR on all features 0.597, PCA→LR 0.610, PLS-DA→LR 0.601, LDA 0.635.
  - For pitch, the inner cross-validation chose PLS-DA in 12 of 15 outer folds (`selection.csv`).
  - The best PLS-DA setting used only 2 to 4 components.
- **Figures:** `pca_components.png` (validation score against PCA k) and `hyperparameter_curves.png` (PLS-DA panel).

### 3. Regularisation: L1 vs L2, and how strong
- **The options:** L2 logistic regression (C from 0.0003 to 0.1), L1 logistic regression (sparse weights, C from 0.01 to 0.3), the MLP's L2 penalty alpha (0.01 to 10), and shrinkage in LDA.
- **Why it fits:** the penalty is the main overfitting control when features far outnumber children.
- **Result:**
  - L1 LR 0.614 vs L2 LR 0.597.
  - L1 was chosen most often for timing and shape (5 to 6 of 15 folds).
  - In `hyperparameter_curves.png`, training recall approaches 1.0 for weak penalties while validation recall stays at 0.5 to 0.6.
  - For L2 LR, the strongest penalty in the grid (C = 0.0003) validated best. That value sits at the edge of the grid, so an even stronger penalty was not tried.

### Supporting comparisons (same run, no extra cost)
- **Naive Bayes vs discriminative models:** PCA → Gaussian NB scores 0.545, below every linear discriminative family.
- **Trees vs random forest vs gradient boosting:**
  - Scores: tree 0.486, RF 0.548, GB 0.497.
  - Averaging many trees (bagging) helps over a single tree; boosting on 64 PCA components does not.
- **Logistic regression vs MLP:** MLP 0.568 vs L2 LR 0.597.
- **Computational cost** (mean seconds per inner fit; `results/tables/course_arms/cost.csv`):
  - most families: under 1 s;
  - RF, GB, MLP: 4 to 7 s;
  - RBF SVM: 85 s;
  - shrinkage LDA: 258 s, because scikit-learn builds a 3,340 × 3,340 covariance matrix (these timings were taken while the laptop was paging).
  - Since D35 the project solves the same LDA from a ~360 × 360 matrix with the Woodbury identity. Its predictions are identical and it takes 0.1 s instead of about 12 s. A full C run now takes 49 min.

## Validation (course topic H)
- **Nested cross-validation** (`code/src/hm/run_course.py`, `nested_select`):
  - The children are split into 5 outer folds, grouped by child so a child's repeat visits (598 records, 568 children) never straddle a split.
  - Inside each outer fold's training children, 4 inner folds are used to choose the method and its hyperparameter.
  - The chosen pipeline is refitted on all outer-training children and predicts the held-out outer fold once.
  - The outer test fold is never used for choosing anything. It plays the role of the test set, and the inner folds play the role of the validation set.
- **Repeated partitions:** the whole procedure was rerun on two more fold partitions (seeds 6 and 45). The adoption rule had to pass on all three.
- **Uncertainty:** a 95% confidence interval for every score and every difference, from a 2,000-resample bootstrap over children.
  - Per-fold scores are in each run's `metrics.json` (`per_fold_ums`).
  - Example: C's grading score ranges from 0.791 to 0.831 across the 5 outer folds; shape ranges from 0.465 to 0.729.
- **Rules fixed before results:** the adoption rule, the grids and the metric were written in `docs/decisions.md` (D34) before any C score was seen.

## Preventing leakage (course topics B and H)
- **Inside the pipeline:** every pipeline starts with `StandardScaler`, and PCA, PLS and LDA are steps inside the same pipeline. Each fit therefore learns its scaling and projections from its own training rows only.
- **Tests that check this** (`code/tests/test_course_methods.py`):
  - the scaler's mean equals the training-row mean, even when test rows are shifted by +100;
  - scrambling the labels of one test fold leaves that fold's predictions unchanged;
  - a planted-signal positive control checks that the pipelines can learn at all.
- **Features:** the cycle features have no fitted parts (fixed signal processing), so computing them for every recording leaks nothing.

## Overfitting checks (course topics D, J, Y)
- **Training vs validation scores:** recorded for every pipeline and plotted in `hyperparameter_curves.png`. The gap is the overfitting measure.
- **Controls used:**
  - L1 and L2 penalties;
  - PCA and PLS component counts;
  - LDA shrinkage;
  - tree depth;
  - random-forest minimum leaf size;
  - the MLP's L2 alpha.
- **Dropout and early stopping:** in model M, which keeps them. M's network uses dropout 0.3 plus early stopping on an inner validation fold (`code/src/hm/models/multispot.py`, `run_multispot.py`). scikit-learn's MLP in C has no dropout, so C relies on the L2 penalty instead.

## Class imbalance and metrics (course topic I)
- **Metric:** UMS, the mean recall over classes (balanced accuracy for multi-class). It is used for selection and for every reported score.
- **Weighting:** families that accept weights use inverse-frequency ("balanced") class weights. LDA and naive Bayes use equal class priors.
- **Confusion matrices:** `results/tables/course_arms/<partition>/vs_m/confusion_c_cycle.png`. These show, for example, the Blowing/Harsh confusion behind C's weaker quality score.

## Baselines (course section 6)
| Baseline | Primary endpoint |
|---|---|
| B0-cw: the published paper's method (MFCC + random forest per spot, max-severity fusion) | 0.456 |
| M: pretrained AST + attention | 0.590 |
| **C** | **0.635** |

- C − B0-cw = +0.179 [+0.144, +0.213].
- C − M = +0.045 [−0.003, +0.090], so C is non-inferior to M but not shown to be better.
- For location, the baselines are training-fold majority and RMS energy (`REPORT.md` §4).

## Course topics not used, and why
- **Linear and polynomial regression:** every target is a category, so logistic regression takes their place.
- **Dropout in C:** not available in scikit-learn's MLP. Dropout is used in M.
- **ROC curves and AUC:** most tasks have three or four classes, so the project uses per-class recall and confusion matrices instead of a single threshold curve.
- **GPU computing:** everything ran on a CPU laptop. C needs no GPU.

## One limit relevant to controlled experimentation
C differs from M in two ways at once: the features (cycle features vs pretrained AST) and the classifiers (scikit-learn pipelines vs an attention network). The planned control that would separate them, C-ast (the same pipelines on AST features), was dropped to save time (D34 scope note). So C − M cannot say which of the two changes matters. The family comparisons above are fully controlled, since they share the same features and folds.
