# How the pipeline works (a guide for defending it)

This file explains *what the code does and why*, in the order the data flows. It is documentation of AI-written code (see `docs/ai_log.md`), not a research plan; the plan, abstract and poster must be your own words.

## 1. From download to tables
- `hm.data.download` fetches the PhysioNet zip and checks **every file's SHA-256 fingerprint** against PhysioNet's official list. If one byte differed, the check would fail. That is how you can say "I used exactly the published dataset."
- `hm.data.build_tables` reads each patient's `.txt` file and each recording.
  - It **opens every .wav** to check its length, sample rate, NaNs, flat signal and clipping.
  - It checks the CSV copy of the metadata against the `.txt` copy.
  - It found 0 disagreements and 0 broken files.
- `hm.data.make_patients` turns raw labels into task labels:
  - **Formulation A** (the paper's style): every task has a `Normal` class meaning "no murmur", plus the murmur sub-types.
  - **Formulation B**: only patients who have a murmur; "which sub-type is it?"
  - **Missing is not Normal.** A child whose murmur status is Unknown is *left out* of the attribute tasks, not counted as Normal. Ask yourself why: a classifier that learns "noisy recording → Normal" would look accurate for the wrong reason.

## 2. Why "children", not "patients"
140 public records are the same child recorded in 2014 *and* 2015 (CirCor's `Additional ID`). If one record were in training and the other in testing, the model could partly *recognise the child* rather than the murmur. That is leakage. `group_id` joins the two records, and every split keeps a child on one side. A judge may ask about this. The Nogueira et al. paper does not mention it (`docs/literature/research_notes/.../nogueira_2026_extraction.md`).

## 3. Cross-validation, inside and out
- **Outer 5 folds** (`data/splits/outer_folds.csv`): each child is tested exactly once. All reported numbers come from these out-of-fold predictions, pooled.
- **Inner folds** (`inner_folds.csv`): made *only from the training part* of each outer fold. Every choice (RF or XGBoost, how many MFCCs, when to stop training) is made here. The outer test fold is never used to choose anything.
- The fold seed (76) was picked so every rare class appears in every test fold. It was chosen by looking at **label counts only**, never at model results.

## 4. Turning sound into numbers
- **Filter** 20–750 Hz (removes rumble and hiss), and scale each recording to a peak of 1. Both use only that one recording, so nothing leaks between patients.
- **Segment**: the expert segmentation files mark each heartbeat's S1 sound.
  - The baseline takes every 3-second window that starts at an S1.
  - It groups the windows with k-means and keeps the most typical one.
  - Because this uses expert annotations, results are labelled **annotation-assisted**. The `alignment: none` configs repeat everything without them.
- **MFCC** (baseline): a compact description of the sound's spectrum, 25 ms at a time, 300 frames per segment.
- **AST embedding** (proposed model): a pretrained audio transformer turns each 10.24-second chunk into 768 numbers. It is **frozen**: never trained on CirCor, so it cannot memorise CirCor labels.

## 5. The two models
- **Baseline (late fusion)**:
  - One classifier per chest spot, per task. That is 4 spots × 5 tasks.
  - Each spot votes. For grading, the most severe vote wins (Loud > Soft > Normal). For the other tasks, the declared rule in `evaluation_protocol.md` applies.
- **Unified model** (`multispot.py`):
  - The four spot embeddings, each tagged with *which* spot it is, go through a small shared network.
  - **Attention** decides how much each spot counts. Missing spots get zero weight.
  - One shared patient summary feeds all task heads.
  - A separate **location head** guesses the most-audible spot.
  - Losses ignore missing labels, and rare classes are up-weighted using training-fold counts only.

## 6. Scoring
- **UMS** is the average of per-class recall. Every class counts equally, so you can't score well by always guessing "Normal". The code refuses to compute it if a class has no examples, rather than quietly averaging over fewer classes.
- **Confidence intervals** come from bootstrap resampling of *children*.
- **Comparing two models** uses a *paired* bootstrap on the same children. Patients that are hard for both models cancel out.
- **Expected precision** (from label counts alone): about ±5–9 UMS points per model. A 2-point "win" is not a win.

## 7. Questions a judge might ask, and where the answer is
| Question | Where |
|---|---|
| Why not 735 patients like the paper? | `data_card.md` → Discrepancies |
| How do you know there's no leakage? | `tests/test_leakage.py` (each test's docstring); `review/` |
| Did you tune on the test set? | `evaluation_protocol.md` → Inner CV; `run_*` code |
| Is attention an explanation? | No. It is *compared* with the annotated spot and with simple baselines (`run_location_analysis.py`) |
| What did the AI do vs you? | `ai_log.md` |
| What is new compared with Nogueira and PAHNet? | `method_plan.md` §0 |
