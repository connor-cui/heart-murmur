# Method plan

Written 2026-11-17, before any scored experiment, in preparation mode. Sources: `agents/literature/reports/Multi spot murmur characterization.md` and the notes in `agents/literature/research_notes/`. Local counts come from `data/processed/label_audit.json`.

## 0. Novelty status (read this first)
The original idea, a single model that predicts all five systolic attributes from four spots, **has already been published**. Nogueira et al. (arXiv 2611.03654, v1 26 Aug 2026) do it with late fusion and with a single multi-output CNN. The project therefore cannot claim "first unified four-spot attribute model."

The literature search through 17 Nov 2026 found these angles still apparently open:
1. Attention across auscultation spots *for attribute prediction*. Published spot attention (PAHNet, MICCAI 2026; a 2026 patient-level QA paper) does murmur presence only.
2. ~~Most-audible location as a target~~ **Revised 03:29 after verification.** PAHNet (Lin et al., MICCAI 2026; https://papers.miccai.org/miccai-2026/0784-Paper1443.html; full PDF text checked locally) already evaluates "most audible auscultation site prediction" on CirCor. It reads the prediction out of a weakly supervised site-weight branch in a presence-only model. What remains apparently open (moderate confidence):
   - a **supervised** location head compared head-to-head with the attention readout on the same patients;
   - a rigorous agreement analysis against majority (TV) and energy baselines, with per-site confusion;
   - doing this **jointly with attribute characterization**.
   PAHNet must be cited as prior work for location readout.
3. A **presence → attribute hierarchy** with missing-label masking, evaluated so it remains comparable with the flat "Normal + subclasses" formulation.
4. **Frozen pretrained encoders for attributes.** Published CirCor encoder work covers presence only; one audio-LLM attribute paper reports plain accuracy.
5. **A reproducible public-data benchmark** for the attribute tasks. The paper's 735-patient cohort cannot be rebuilt from public data (see §2), its folds and code are unreleased, and one headline number does not match its own table.

## 1. The four questions

**Existing research establishes:** On a 735-patient cohort drawn from all 1,568 CirCor patients (including non-public Challenge data), per-spot MFCC classifiers with max-severity late fusion score 85.6–93.8 UMS on the five attributes. Jointly trained CNNs score 72.6–80.0. Selection details suggest these numbers are optimistic (model and n_mfcc chosen on the reported folds). Separately, frozen general-audio encoders reach about 0.74 weighted accuracy for CirCor murmur *presence* (M2D), below fine-tuned systems.

**Our project would establish:** On the public CirCor v1.0.3 four-spot cohort (598 patients; 568 distinct children), under one pre-declared, child-grouped, nested cross-validation protocol:
- (H1) whether a single shared multi-spot model with masked attention pooling over frozen encoder embeddings is **superior or non-inferior (δ = 3 UMS points, provisional)** to class-weighted late fusion (B0-cw), on identical children and folds. The primary endpoint is defined in `evaluation_protocol.md` §1 (proposed default; the student confirms it);
- (H2) whether a supervised location head, and separately the attention readout used by prior work (PAHNet), identify the annotated most-audible location better than majority (TV) and energy baselines on the same patients;
- (H3) whether a presence → attribute hierarchy improves the rare attribute classes compared with the flat formulation.

**Why the difference matters:** One model instead of 5 tasks × 4 spots = 20 classifiers gives a structured report whose location is predicted, not assumed. Consistency (no grade without a murmur) is enforced by the deterministic report rules and the B→A mapping, **not** by the network itself. If it does *not* beat late fusion, that negative result is also informative. The paper itself found joint CNNs lose. B1 (the same frozen embeddings with per-spot probes and late fusion) vs M gives one piece of evidence on whether pretrained representation or joint multi-spot modelling accounts for any gap. It does not fully separate the two, because B1 and M also differ in classifier type and fusion rule.

**How we will test it:** See `docs/evaluation_protocol.md`. In brief: same outer folds, same eligible patients per task, pooled out-of-fold UMS as the primary metric, stratified bootstrap 95% CIs, paired bootstrap differences against the baseline, and inner-fold-only model selection.

## 2. Cohort decision
- The paper's 735 cannot be reproduced. The companion paper (arXiv 2608.21499, checked) says "From the total of 1,568 patients in the dataset, 735 met the inclusion criterion", and public v1.0.3 has 942 patients.
- **Primary cohort:** the 598 public patients with all four spots. Per-task eligible counts are 583–584 (`label_audit.json`).
- **Secondary cohort (robustness):** all 942 public patients with spot masking. Only the unified model and the late-fusion baseline (max over available spots) can use it.
- The paper's published numbers are **context only**, never a matched comparison.

## 3. Label decisions (code: `code/src/hm/data/labels.py`)
- Formulation A (comparable to the paper): Normal = Murmur Absent; murmur classes as in the paper's Table 1. Grading Soft = I–II/VI, Loud = III/VI.
  - Not eligible, and never relabelled Normal: Murmur Unknown (13 four-spot patients), Present without a systolic label (1), and values the paper does not model (1 Late-systolic, 1 Crescendo, 1 Musical).
- Formulation B (conditional): Present patients only, with murmur classes only.
- Most-audible location: Present patients only, AV/PV/TV/MV. Four-spot counts: TV 50, PV 47, MV 14, AV 9.
- Known label caveats: a single annotator; attributes describe the murmur at its most-audible spot, not at every recording; grade is largely a proxy for how many spots the murmur was heard at (four-spot cohort: all 46 I/VI heard at < 4 spots, all 46 III/VI at 4; see data_card); III/VI means "III or louder."

## 4. Chosen methods

### Baseline B0 — late fusion (faithful re-implementation)
- Per recording, one representative 3 s S1-aligned segment, found by k-means plus silhouette with the largest cluster's medoid. S1 positions come from the CirCor `.tsv` annotations (**annotation-assisted**, as in the paper).
- Preprocessing: 20–750 Hz Butterworth band-pass and peak normalisation.
- Features: MFCC matrix, 25 ms window / 10 ms hop / 300 frames, n_mfcc ∈ {2,3,4,6}, flattened.
- Classifiers: per spot and per task, RF (400 trees, ≤50 leaves, mtry=65) and XGBoost (≤100 rounds). The recording label is the patient label (paper assumption).
- Fusion: max-severity. Choice of RF vs XGB and of n_mfcc is made **in inner folds**, unlike the paper.
- Nominal-task fusion rule, declared in advance because the paper gives none: Normal only if every spot predicts Normal; otherwise the murmur class with the highest mean predicted probability across the spots that predicted a murmur.

### Baseline B1 — same frozen embeddings, per-spot logistic probes, same fusion
Separates the effect of the representation from the effect of joint multi-spot modelling.

### Proposed model M — unified multi-spot multitask network (`code/src/hm/models/multispot.py`)
- Frozen encoder → one embedding per 10.24 s chunk (at most 2 chunks, starting at the first S1) → mean over chunks → recording embedding. Repeated spots are averaged; missing spots are masked.
- Per-feature z-score of the embeddings, with statistics fitted on the training patients of each fold (D20).
- Add a learned location embedding, then a 2-layer MLP projector (d = 64, dropout).
- Gated attention pooling (Ilse et al. 2018) over the available spots gives the patient vector.
- Heads:
  - presence (Absent / Present / Unknown)
  - five attribute heads (A: Normal + subclasses; B: subclasses with masked loss)
  - most-audible-location head: one score per spot, softmax over recorded spots
- Losses: class-weighted cross-entropy (weights from training-fold counts only), masked for missing labels, equal task weights. Focal loss and uncertainty weighting are optional ablations.
- Training: AdamW, early stopping on an inner validation fold, at most 200 epochs, 3 seeds.
- Size: 63,607 trainable parameters with AST inputs and 153,207 with CNN14 inputs (counted from the code; deliberately small: 568 children).

### Encoder choice
- **Chosen: frozen AST** (BSD-3; D9). M2D, the originally preferred encoder with the best published frozen CirCor presence result, was rejected because of its evaluation-only licence.
  - Its licence (`LICENSE.pdf`) must be read before use. If it is restrictive or the loader fails, fall back to AST (BSD-3, `transformers`).
- **Cheap comparator:** PANNs CNN14 at 8 kHz, which has the least empty spectrum when upsampling 4 kHz audio.
- **Rejected for now:**
  - HeAR: gated, TF-first, no heart-sound evidence.
  - wav2vec2/HuBERT: speech domain.
  - CLAP: 48 kHz input, with only preliminary evidence.
  - OPERA: non-commercial weights, respiratory-only pretraining; possible secondary comparator.
  - CardioPHON: weights not confirmed downloadable, and PhysioNet-2016 pretraining.
- Fine-tuning is rejected: CPU only, and 568 children.

### Rejected alternatives
- End-to-end CNN from scratch: the paper already shows it trails late fusion, and there is no GPU.
- A large transformer over spots: too many parameters for 568 children.
- Treating attention as an explanation: rejected a priori. Attention is only compared quantitatively against the annotation.
- Converting missing labels to Normal: rejected (D4).

## 5. Ranked experiments (run only in FULL MODE)
1. B0 late fusion on the primary cohort, all five tasks (priority order: grading, timing, shape, pitch, quality).
2. Extract AST embeddings (and CNN14-8k for ablation 4) for all recordings; cache with hashes.
3. M (Formulation A), 3 seeds, compared with B0 by paired bootstrap per task.
4. Location: M's location head vs majority vs energy baseline vs attention argmax.
5. Ablation 1: attention vs mean pooling.
6. Ablation 2: multitask vs single-task heads.
7. Ablation 3: with vs without the location auxiliary loss.
8. B1 (embeddings + per-spot probes + fusion), the representation control.
9. Formulation B hierarchical model, evaluated conditionally and mapped back to the A label space.
10. Secondary cohort (all 942, masked spots).
11. Second encoder: PANNs CNN14-8k (`m_cnn14_8k`). Implemented and verified bit-exact against the authors' code (D17).
12. Fully automatic system: `b0_auto_s1` and `m_auto_s1`, plus detector agreement with the expert segmentation (D18).

## 6. Approaches considered
The chosen approach (frozen encoder + spot attention + multitask) was preferred over:
- an end-to-end CNN, which the paper already showed trails late fusion and which needs a GPU;
- a fine-tuned encoder, which risks overfitting with 568 children and is infeasible on CPU;
- improved late fusion alone, which is a low-risk fallback contribution if M does not win.

An earlier self-rated scoring table was removed in critique round 1 as unsupported.

## 7. Expected precision (planning aid; label counts only, no model outputs)
`results/tables/precision_analysis_label_counts_only.csv` (`python -m hm.eval.precision_analysis`):
- One patient in the rarest class moves UMS by 0.6–2.1 points. The largest effect is timing, where Mid has n = 12 and one patient is worth 2.1 points.
- For a *hypothetical* classifier with per-class recall 0.6–0.8, the child-level bootstrap gives 95% CI half-widths of about 4.7–8.5 UMS points.
- **Implication:** a single model's UMS will carry roughly ±5–9 point uncertainty. Claims of improvement must rest on the *paired* bootstrap difference, which is narrower because shared patients cancel. Differences of 1–3 UMS points should be expected to be inconclusive, and the report must say so.
