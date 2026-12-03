"""D43 readout: did the neural-network fixes work? Same method as d42_fixes_readout.py.

Main score = average macro recall over timing, shape, pitch and quality.
Each difference comes with a paired bootstrap over children (2,000 draws, seed 0): the same children are
drawn for both runs, so the interval shows how much the difference could change with other children.
Reading rules (declared in docs/decisions.md, D43): a fix worked if its lower bound vs the broken
version is above 0.

Run from the project root:  python code/analysis/d43_fixes_readout.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

os.chdir("D:/Connor's_Drive/heart-murmur")
EXP = "results/experiments"
MAIN = ["timing", "shape", "pitch", "quality"]

# The broken versions and the references (all on the primary fold partition)
SAVED = {"M": "20261117-215827_m_attention_mtl_full",
         "M-cnn14 (D27)": "20261118-011214_m_cnn14_8k_full",
         "M-cnn (D31)": "20261119-011218_m_cnn_full",
         "M-cycle-auto (D29)": "20261118-225057_m_cycle_auto_full",
         "M-cycle (D29, experts' marks)": "20261118-224750_m_cycle_full"}
# The D43 fixes: newest finished run of each config
NEW = {"M-cnn14 + AdaBN, band 1950": "m_cnn14_8k_adabn",
       "M-cnn14 + AdaBN, band 750": "m_cnn14_8k_adabn_750",
       "M-cnn ensemble": "m_cnn_ensemble",
       "M-cycle, trained finder": "m_cycle_trained"}


def macro_recall(y_true, y_pred):
    return np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)])


def load(folder):
    p = pd.read_csv(f"{EXP}/{folder}/predictions.csv")
    return p[["patient_id", "task", "y_true", "y_pred"]]


def main_score(preds):
    return np.mean([macro_recall(preds[preds.task == t].y_true.to_numpy(), preds[preds.task == t].y_pred.to_numpy())
                    for t in MAIN])


def paired_difference(a, b, draws=2000):
    """Main score of a minus b, with a 95% paired bootstrap interval over children."""
    both = a.merge(b, on=["patient_id", "task", "y_true"], suffixes=("_a", "_b"))
    children = np.array(sorted(both.patient_id.unique()))
    by_task = {t: both[both.task == t] for t in MAIN}
    index = {t: {pid: np.where(by_task[t].patient_id.to_numpy() == pid)[0] for pid in children} for t in MAIN}
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(draws):
        pick = rng.choice(children, size=len(children), replace=True)
        scores = []
        for t in MAIN:
            rows = np.concatenate([index[t][pid] for pid in pick])
            d = by_task[t].iloc[rows]
            y = d.y_true.to_numpy()
            if len(np.unique(y)) < len(np.unique(by_task[t].y_true)):
                break  # a class went missing in this draw; skip it
            scores.append(macro_recall(y, d.y_pred_a.to_numpy()) - macro_recall(y, d.y_pred_b.to_numpy()))
        if len(scores) == len(MAIN):
            diffs.append(np.mean(scores))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"difference": round(main_score(a) - main_score(b), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "draws_used": len(diffs)}


runs = {name: load(folder) for name, folder in SAVED.items()}
used = dict(SAVED)
for name, config in NEW.items():
    done = sorted(f for f in glob.glob(f"{EXP}/2026*_{config}_full") if os.path.exists(f"{f}/metrics.json"))
    if done:
        used[name] = os.path.basename(done[-1])
        runs[name] = load(used[name])
    else:
        print(f"(not finished yet: {config})")

print("Main score per run:")
for name, p in runs.items():
    per_task = {t: float(round(macro_recall(p[p.task == t].y_true.to_numpy(), p[p.task == t].y_pred.to_numpy()), 3))
                for t in ["grading"] + MAIN}
    print(f"  {name:32s} {main_score(p):.3f}  {per_task}")

comparisons = [("M-cnn14 + AdaBN, band 1950", "M-cnn14 (D27)", "Fix A: AdaBN + wider band vs broken CNN14"),
               ("M-cnn14 + AdaBN, band 750", "M-cnn14 (D27)", "Fix A: AdaBN only vs broken CNN14"),
               ("M-cnn14 + AdaBN, band 1950", "M", "Fix A (band 1950) vs model M"),
               ("M-cnn14 + AdaBN, band 750", "M", "Fix A (band 750) vs model M"),
               ("M-cnn ensemble", "M-cnn (D31)", "Fix B: 5-CNN ensemble vs single CNN"),
               ("M-cnn ensemble", "M", "Fix B vs model M"),
               ("M-cycle, trained finder", "M-cycle-auto (D29)", "Fix C: trained finder vs old automatic finder"),
               ("M-cycle, trained finder", "M-cycle (D29, experts' marks)", "Fix C vs experts' marks"),
               ("M-cycle, trained finder", "M", "Fix C vs model M")]
out = {"runs": used, "comparisons": {}}
print("\nPaired differences (main score):")
for a, b, label in comparisons:
    if a in runs and b in runs:
        r = paired_difference(runs[a], runs[b])
        out["comparisons"][label] = r
        print(f"  {label}: {r['difference']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
os.makedirs("results/tables/diagnostics/primary", exist_ok=True)
with open("results/tables/diagnostics/primary/d43_fixes.json", "w") as f:
    json.dump(out, f, indent=1)
