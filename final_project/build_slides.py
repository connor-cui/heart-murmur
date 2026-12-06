"""Builds final_project/Final_Presentation.pptx (16:9) from the report figures. Run from the project root:
    .venv/Scripts/python.exe final_project/build_slides.py
"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

os.chdir("D:/Connor's_Drive/heart-murmur/final_project")
F = "figures/"
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x1F, 0x5A, 0xA6)
GREY = RGBColor(0x55, 0x55, 0x55)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def title_bar(slide, text, sub=None):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, NAVY
    if sub:
        p2 = tb.text_frame.add_paragraph()
        p2.text = sub
        p2.font.size, p2.font.color.rgb = Pt(15), GREY
    line = slide.shapes.add_shape(1, Inches(0.5), Inches(1.25 if not sub else 1.55), Inches(12.3), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = BLUE
    line.line.fill.background()


def bullets(slide, items, left=0.6, top=1.75, width=12.0, height=5.3, size=19):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, it in enumerate(items):
        level = 1 if it.startswith("  ") else 0
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.text = ("• " if level == 0 else "– ") + it.strip()
        p.level = level
        p.font.size = Pt(size - 3 * level)
        p.space_after = Pt(8)
    return tb


def picture(slide, path, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)


def table(slide, rows, left, top, width, col_w=None, size=14):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width),
                                 Inches(0.4 * len(rows)))
    t = shp.table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = v
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = i == 0
    if col_w:
        for j, w in enumerate(col_w):
            t.columns[j].width = Inches(w)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def slide(title, sub=None):
    s = prs.slides.add_slide(BLANK)
    title_bar(s, title, sub)
    return s


# 1. title
s = prs.slides.add_slide(BLANK)
tb = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(3))
p = tb.text_frame.paragraphs[0]
p.text = "Describing Children's Heart Murmurs\nfrom Four-Spot Stethoscope Recordings"
p.font.size, p.font.bold, p.font.color.rgb = Pt(40), True, NAVY
p2 = tb.text_frame.add_paragraph()
p2.text = "CS4320 Final Project · [Your name] · December 2026"
p2.font.size, p2.font.color.rgb = Pt(20), GREY
notes(s, "Title slide.")

# 2. problem
s = slide("The problem", "Finding a murmur is studied a lot. Describing it is not.")
bullets(s, ["A murmur is the sound of turbulent blood flow. Most in children are harmless; some signal a heart defect.",
            "Doctors describe a murmur by timing, shape, pitch, quality and loudness. That description decides who gets an echocardiogram.",
            "Most published machine learning on children's heart sounds only answers 'murmur or not'.",
            "Goal: from 4 stethoscope recordings per child, predict the full description, the way a cardiologist would."])
notes(s, "Motivation: in places without a pediatric cardiologist, an automatic description could help a general clinician decide who to refer.")

# 3. objective & metric
s = slide("Objective and metric", "Five multi-class classification tasks per child")
table(s, [["Task", "Classes"], ["Timing", "Normal · Early · Mid · Holosystolic"], ["Shape", "Normal · Decrescendo · Diamond · Plateau"],
          ["Pitch", "Normal · Low · Medium · High"], ["Quality", "Normal · Blowing · Harsh"],
          ["Grading", "Normal · Soft (I–II) · Loud (III)"]], 0.6, 1.8, 6.6, [1.6, 5.0], 15)
bullets(s, ["~80% of children are Normal; rarest class (Mid timing) has 12 children",
            "Accuracy rewards 'always Normal', so the metric is macro recall (mean per-class recall)",
            "Main score = mean macro recall over timing, shape, pitch, quality (chance 0.271)",
            "Grading reported separately: loudness is tied to how many spots hear the murmur"], left=7.5, top=1.8, width=5.4, size=16)
notes(s, "Macro recall = balanced accuracy = UMS. Chance is 1/K per task.")

# 4. dataset
s = slide("Dataset: CirCor DigiScope v1.0.3 (PhysioNet)")
bullets(s, ["942 patient records, 3,163 recordings at 4 kHz, two screening campaigns in Brazil (2014, 2015)",
            "Each recording has an expert segmentation: every S1, systole, S2, diastole",
            "Cohort: the 598 records with all four chest spots (AV, PV, TV, MV) = 568 distinct children",
            "Input: audio only. Age, sex, height and weight are used only to break down errors",
            "Labels from one annotator; missing labels are never turned into 'Normal'"], width=6.6, size=17)
table(s, [["Task", "Normal", "Murmur classes"], ["Grading", "465", "Soft 73, Loud 46"], ["Timing", "465", "Early 41, Mid 12, Holo 65"],
          ["Shape", "465", "Decresc. 24, Diamond 22, Plateau 72"], ["Pitch", "465", "Low 55, Medium 33, High 31"],
          ["Quality", "465", "Blowing 53, Harsh 65"]], 7.4, 1.8, 5.5, [1.1, 0.9, 3.5], 13)
notes(s, "Thirty children were recorded in both campaigns; they are linked by Additional ID and always kept in the same fold.")

# 5. splits
s = slide("Splits: no child is ever in training and test", "Nested cross-validation, grouped by child")
bullets(s, ["Outer: 5 folds (StratifiedGroupKFold on child ID). Each fold is tested once by a model trained on the other 4",
            "Inner: 4 grouped folds inside each training set. Every choice (family, hyperparameters, epochs) is made here",
            "Three different fold partitions of the same children check that results don't depend on one split",
            "Unit tests: no child in two folds; scrambling test labels does not change test predictions",
            "Every child predicted exactly once; 95% CIs from a child-level bootstrap (2,000 resamples), paired for differences"], size=18)
notes(s, "The fold seed was picked from label counts only so every class appears in every test fold.")

# 6. models compared
s = slide("Models compared")
table(s, [["Model", "Input", "Classifier"],
          ["B0-cw (baseline)", "MFCC of a 3 s S1-aligned window", "Random forest / XGBoost per spot, 'most severe wins'"],
          ["B1", "Pretrained AST transformer embeddings", "Logistic regression per spot"],
          ["M", "Pretrained AST embeddings", "Multi-task attention network over 4 spots"],
          ["C-simple (final)", "Heartbeat-cycle features (3,340)", "4 regularised linear families, nested CV"]],
      0.6, 1.8, 12.1, [2.6, 4.4, 5.1], 15)
bullets(s, ["B0 re-implements the latest published CirCor attribute model (Nogueira et al. 2026), with class weights for a fair comparison"],
        top=4.4, size=16)
notes(s, "B1 and M show where gains come from: representation vs joint multi-spot modelling.")

# 7. features
s = slide("Feature engineering: follow the heartbeat", "Where in systole the sound is, and how it changes")
picture(s, F + "fig1_pipeline.png", 0.5, 1.8, width=12.3)
bullets(s, ["Cut every beat at S1 / systole / S2 / diastole; stretch each phase to 3 / 12 / 3 / 8 bins",
            "Bin 6 of systole means 'mid-systole' for a fast or a slow heart alike",
            "Energy in 8 bands (25–2,000 Hz), absolute dB and dB relative to the beat's own S1/S2",
            "Median beat + IQR over beats + 3 scalars = 835 per recording; 4 spots → 3,340 per child"], top=5.0, size=16)
notes(s, "Averaging a whole recording throws away where in systole the murmur is, which is exactly what timing and shape describe.")
s = slide("What the features look like")
picture(s, F + "fig2_features.png", 1.4, 1.5, height=5.6)
notes(s, "Each beat is cut at S1/systole/S2/diastole, each phase stretched to fixed bins (3/12/3/8). Energy in 8 bands per bin, "
         "absolute and relative to the beat's own S1/S2. Median + IQR over beats + 3 scalars = 835 per recording; 4 spots = 3,340.")

# 8. classifiers
s = slide("Algorithms and hyperparameter tuning")
table(s, [["Family", "Why it is there", "Grid"],
          ["L2 logistic regression", "plain baseline, small weights", "C: 0.0003 – 0.1 (6)"],
          ["L1 logistic regression", "murmur sits in a few bins", "C: 0.01 – 0.3 (4)"],
          ["PLS-DA → logistic regr.", "compress correlated bins toward labels", "k: 2, 4, 8, 16"],
          ["PCA → LDA (equal priors)", "class clouds around centres", "k: 16, 32, 64"]], 0.6, 1.8, 12.1, [3.4, 5.4, 3.3], 15)
bullets(s, ["Per task and outer fold, inner CV scores all 17 setups by macro recall; ties go to the more regularised one",
            "Balanced class weights / equal priors handle the 80% Normal imbalance",
            "A 13-family version (SVMs, KNN, trees, forests, boosting, MLP) scored the same; flexible models were never chosen"],
        top=4.2, size=16)
notes(s, "Pitch chose PLS-DA in all 5 folds; timing and shape mostly L1.")

# 9. results
s = slide("Results: C-simple beats the published method", "Main score with 95% bootstrap CI, primary folds")
picture(s, F + "fig3_main_scores.png", 0.4, 1.8, width=12.5)
bullets(s, ["C-simple − B0-cw = +0.188 [+0.147, +0.229]     C-simple − M = +0.054 [+0.004, +0.103]",
            "Trained heartbeat finder − expert marks = +0.003 [−0.030, +0.038]: fully automatic, no loss"], top=6.1, size=15)
notes(s, "On the two other partitions C-simple − M was +0.044 and +0.039 with CIs including 0, so: at least as good as M, not shown better.")

# 10. ROC
s = slide("ROC: ranking children, independent of the threshold")
picture(s, F + "fig4_roc.png", 0.4, 1.6, width=12.5)
bullets(s, ["Murmur vs no murmur AUC: C-simple 0.927 · M 0.902 · B1 0.868 · B0 0.795",
            "Pitch 'High' almost perfectly separated (0.994); 'Low' hardest (0.820)"], top=5.9, size=16)
notes(s, "M ranks slightly better on timing (0.869 vs 0.843) and quality (0.858 vs 0.818).")

# 11. robustness
s = slide("Robustness: segmentation and fold splits")
picture(s, F + "fig9_segmentation_partitions.png", 0.4, 1.6, width=12.5)
bullets(s, ["Rule-based heartbeat finder costs 0.108; the trained finder (S1 F1 0.89) recovers all of it",
            "B0 < M < C-simple on all three fold partitions"], top=6.0, size=16)
notes(s, "The neural network M barely depends on segmentation (−0.002), so this is a real design trade-off.")

# 12. learning curve + importance
s = slide("What limits the model: a learning curve")
picture(s, F + "fig5_learning_curve.png", 0.6, 1.6, height=5.0)
bullets(s, ["Held-out score 0.545 → 0.589 → 0.613 → 0.635 as training children grow 116 → 467",
            "Still rising at full size (+0.022 from 75% to 100%, draw spread 0.010)",
            "Train–test gap 0.22 → variance-limited: more labelled children would help more than a bigger model"],
        left=7.4, top=2.0, width=5.5, size=17)
notes(s, "Learning curve was run on model C (13-family parent of C-simple).")
s = slide("What the model listens to: feature importance", "Share of absolute coefficient weight, band x phase bin")
picture(s, F + "fig6_feature_importance.png", 0.4, 1.9, width=12.5)
bullets(s, ["Systole is 46% of the bins but carries 68% of the weight for timing, 51–56% for shape, pitch, quality",
            "Timing reads narrow regions just after S1 and near S2; pitch and quality use early systole at 80–400 Hz"],
        top=5.6, size=16)
notes(s, "Most-chosen setup per task refitted on all children; |coefficients| summed over spots, views and statistics.")

# 13. negative control
s = slide("Did my model search fool me?", "Labels shuffled: any 'skill' is selection luck")
picture(s, F + "fig10_null_control.png", 0.6, 1.8, height=4.5)
bullets(s, ["C-simple on shuffled labels: 0.268 and 0.281 (chance 0.271)",
            "Honest nested estimate of the whole search: 0.275",
            "Best of 1,452 settings picked after the fact: 0.319 → a +0.044 fake gain",
            "Nested evaluation keeps that luck out of the reported score"],
        left=7.0, top=2.0, width=5.9, size=16)
notes(s, "About 243 effectively independent configurations, from the correlation of their errors.")

# 13b. real-label search result on four partitions
s = slide("Real labels: did the search beat C-simple?", "Rule fixed before any result · same 568 children, four fold partitions")
table(s, [["Partition", "Search (nested)", "C-simple", "Difference [95% CI]"],
          ["Primary", "0.665", "0.647", "+0.018 [−0.013, +0.050]"],
          ["Rep1", "0.691", "0.643", "+0.048 [+0.019, +0.079]"],
          ["Rep2", "0.686", "0.636", "+0.050 [+0.022, +0.080]"],
          ["Rep3", "0.660", "0.673", "−0.013 [−0.046, +0.020]"]], 0.8, 1.9, 11.7, size=16)
bullets(s, ["Better needed the lower bound above 0 on all four; Equivalent needed every 90% CI within ±0.03",
            "Verdict: Inconclusive (same with expert heartbeat marks)",
            "Swing from −0.013 to +0.050 comes from fold assignment alone, about one CI wide",
            "Shape gained on every partition; timing, pitch and quality moved both ways"],
        top=4.6, size=16)
notes(s, "Source: results/tables/overnight/d46_verdict.json. Deployable search uses only segmenters available for a new patient.")

# 14. misclassifications
s = slide("Inspecting the mistakes", "It finds the murmur; it gets the type wrong")
picture(s, F + "fig8_errors.png", 0.4, 1.8, width=12.5)
bullets(s, ["Shape: 48 wrong-type vs 16 missed. Soft murmurs: shape correct 34% vs 64% for loud",
            "Plateau 25/72 · Blowing 16/53 · Mid 3/12 recalled. Some children are wrong for every model",
            "Same child, two visits a year apart: label agreement κ only 0.55–0.64 → part of the error is label noise"],
        top=5.3, size=15)
notes(s, "Confusion matrices are in the report (Figure 7).")

# 15. limitations
s = slide("Limitations and trade-offs")
bullets(s, ["568 children; smallest detectable difference ≈ 0.04–0.06, so several comparisons sit at the edge",
            "No public external dataset has attribute labels: partitions are re-splits, not replication",
            "One annotator, moderate label stability",
            "Hand-built features are accurate but depend on segmentation; the neural network is not",
            "Class-weighted probabilities are shifted (mean P(Normal) 0.64 vs true 0.80): recalibrate before reading as risk",
            "Chose a simple, explainable linear model over flexible ones that lost at this sample size"], size=18)
notes(s, "Grading partly measures spread; within murmurs heard at all four spots C-simple's Soft/Loud macro recall is 0.807 (> 0.5).")

# 16. conclusion
s = slide("Conclusion and next steps")
bullets(s, ["Phase-aligned heartbeat features + regularised linear models describe murmurs better than the published method (+0.188) and match a transformer network",
            "A trained heartbeat finder makes it fully automatic with no loss",
            "Errors concentrate in soft murmurs and rare or ambiguous classes; some is label noise",
            "Next: more labelled children (incl. the 344 with fewer spots), soft-murmur features, second-annotator review, calibrated probabilities, a new hospital's data",
            "Follow-ups already run (rules fixed first): envelope descriptors helped murmur type on all 4 splits; choosing timing + shape together added +0.03 to +0.05; a pretrained TabICL head improved timing. None is reliable yet, so C-simple stays"],
        size=17)
notes(s, "")

# 17. AI credit
s = slide("AI credit")
bullets(s, ["[To be added by the author.]"], size=20)
notes(s, "")

prs.save("Final_Presentation.pptx")
print("saved Final_Presentation.pptx,", len(prs.slides), "slides")
