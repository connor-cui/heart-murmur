"""Figures for the CS4320 final report and slides. Every number is read from a saved result file (paths below).

Run from the project root:  .venv/Scripts/python.exe final_project/make_figures.py
Out: final_project/figures/*.png and final_project/figures/numbers.json (the numbers quoted in the report)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, "code/src")
sys.path.insert(0, "code/analysis/overnight/diag")
import registry  # noqa: E402
from heart_murmur.methods.features.heartbeat_cycle_features import (  # noqa: E402
    CycleConfig, band_energy_db, beat_matrices, beats_from_tsv)

OUT = "final_project/figures"
DIAG = "results/tables/diagnostics/overnight"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
TASKS = ["grading", "timing", "shape", "pitch", "quality"]
MAIN = ["timing", "shape", "pitch", "quality"]
CLASSES = {"grading": ["Normal", "Soft", "Loud"], "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"], "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}
MODELS = [("B0-cw", "B0 baseline\n(MFCC + forest)", "#9e9e9e"),
          ("B1 (AST + LR)", "B1\n(AST + LR)", "#bdbdbd"),
          ("M (AST attention)", "M (AST +\nattention NN)", "#6a9fd4"),
          ("C-simple (expert marks)", "C-simple\n(expert marks)", "#1f5aa6"),
          ("C-simple (trained finder)", "C-simple\n(trained finder)", "#e07b39")]
numbers = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 1. pipeline diagram
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.axis("off")
    steps = [("4 recordings per child\n(AV, PV, TV, MV)\n4 kHz audio", "#eeeeee"),
             ("Heartbeat\nsegmentation\n(S1, systole, S2,\ndiastole)", "#dbe8f6"),
             ("Per beat: energy in\n8 bands x 26 phase bins\n(absolute + relative dB)", "#dbe8f6"),
             ("Per recording:\nmedian + IQR over beats\n+ 3 scalars = 835", "#dbe8f6"),
             ("Concatenate 4 spots\n= 3,340 features\nper child", "#dbe8f6"),
             ("Nested CV picks 1 of 17\nlinear setups per task\n(L2-LR, L1-LR, PLS-DA,\nPCA-LDA)", "#fde3cf"),
             ("5 outputs: grading,\ntiming, shape,\npitch, quality", "#eeeeee")]
    w, gap = 1.35, 0.25
    for i, (txt, col) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 0), w, 1, facecolor=col, edgecolor="#555555", lw=1))
        ax.text(x + w / 2, 0.5, txt, ha="center", va="center", fontsize=7.6)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap, 0.5), xytext=(x + w, 0.5), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_xlim(-0.1, len(steps) * (w + gap))
    ax.set_ylim(-0.1, 1.1)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ 2. what the features look like
def fig_features():
    rec = pd.read_csv("data/processed/recordings.csv")
    pat = pd.read_csv("data/processed/patients.csv")
    # examples: the clearest of the first 25 candidates of each kind (largest / smallest systolic energy relative to
    # S1/S2 in the median MV beat), chosen only to illustrate the features
    cfg0 = CycleConfig()

    def systolic_level(pid):
        r = rec[(rec.patient_id == pid) & (rec.location == "MV") & rec.is_primary_spot].iloc[0]
        x, fs = sf.read(r.wav_relpath, dtype="float32")
        seg = pd.read_csv(r.tsv_relpath, sep="	", header=None, names=["start", "end", "label"])
        b = beats_from_tsv(seg)
        if len(b) < 6:
            return np.nan
        t, E = band_energy_db(x, fs, cfg0)
        mats = beat_matrices(t, E, b, cfg0)
        return float(np.median(mats[:, 1], axis=0)[:, 3:15].mean()) if len(mats) else np.nan
    holo_c = pat[(pat.has_all_four_spots) & (pat.y_timing_A == "Holo") & (pat.y_grading_A == "Loud")].patient_id.head(25)
    norm_c = pat[(pat.has_all_four_spots) & (pat.y_timing_A == "Normal")].patient_id.head(25)
    hl = {p: systolic_level(p) for p in holo_c}
    nl = {p: systolic_level(p) for p in norm_c}
    holo = pd.Series([max(hl, key=lambda k: -np.inf if np.isnan(hl[k]) else hl[k])])
    normal = pd.Series([min(nl, key=lambda k: np.inf if np.isnan(nl[k]) else nl[k])])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    cfg = CycleConfig()
    for row, (pid, title) in enumerate([(normal.iloc[0], "no murmur"), (holo.iloc[0], "loud holosystolic murmur")]):
        r = rec[(rec.patient_id == pid) & (rec.location == "MV") & rec.is_primary_spot].iloc[0]
        x, fs = sf.read(r.wav_relpath, dtype="float32")
        seg = pd.read_csv(r.tsv_relpath, sep="\t", header=None, names=["start", "end", "label"])
        beats = beats_from_tsv(seg)
        t, E = band_energy_db(x, fs, cfg)
        a0 = beats[1]["S1"][0]
        a1 = beats[4]["diastole"][1]
        m = (t >= a0) & (t <= a1)
        ax = axes[row, 0]
        ax.imshow(E[:, m], aspect="auto", origin="lower", cmap="magma", extent=[t[m][0], t[m][-1], 0, 8],
                  vmin=E.max() - 70, vmax=E.max())
        for b in beats[1:5]:
            ax.axvspan(*b["systole"], color="cyan", alpha=0.12)
        ax.set_yticks(np.arange(8) + 0.5)
        ax.set_yticklabels([f"{lo}-{hi}" for lo, hi in cfg.bands], fontsize=7)
        ax.set_ylabel("band (Hz)")
        ax.set_title(f"MV recording, child with {title}: band energy (systole shaded)", fontsize=9)
        ax.set_xlabel("time (s)")
        mats = beat_matrices(t, E, beats, cfg)
        med = np.median(mats[:, 1], axis=0)                     # relative view, median beat
        ax = axes[row, 1]
        im = ax.imshow(med, aspect="auto", origin="lower", cmap="viridis", vmin=-40, vmax=5)
        for xb in [2.5, 14.5, 17.5]:
            ax.axvline(xb, color="w", lw=0.8)
        ax.set_xticks([1, 8.5, 16, 21.5])
        ax.set_xticklabels(["S1", "systole", "S2", "diastole"], fontsize=8)
        ax.set_yticks([])
        ax.set_title("median beat, dB relative to S1/S2 (8 x 26)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.05)
    save(fig, "fig2_features")


# ------------------------------------------------------------------ 3. main scores
def fig_main_scores():
    me = pd.read_csv(f"{DIAG}/primary/main_endpoint.csv").set_index("model")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    names = [m for m, _, _ in MODELS]
    vals = [me.loc[n, "main_endpoint"] for n in names]
    lo = [me.loc[n, "main_endpoint"] - me.loc[n, "ci_lo"] for n in names]
    hi = [me.loc[n, "ci_hi"] - me.loc[n, "main_endpoint"] for n in names]
    ax.bar(range(len(names)), vals, yerr=[lo, hi], color=[c for _, _, c in MODELS], capsize=4)
    ax.axhline(np.mean([1 / 4, 1 / 4, 1 / 4, 1 / 3]), ls="--", color="k", lw=0.8)
    ax.text(4.4, 0.283, "chance", fontsize=8, ha="right")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([lab for _, lab, _ in MODELS], fontsize=7, rotation=0)
    ax.set_ylabel("main score: mean macro recall\n(timing, shape, pitch, quality)")
    ax.set_ylim(0, 0.75)
    ax.set_title("Main score with 95% bootstrap CI (primary folds)", fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + hi[i] + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    w = 0.16
    for j, (n, lab, c) in enumerate(MODELS):
        ax2.bar(np.arange(5) + (j - 2) * w, [me.loc[n, f"ums_{t}"] for t in TASKS], w, color=c, label=lab.replace("\n", " "))
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(TASKS)
    ax2.set_ylabel("macro recall (UMS)")
    ax2.set_title("Per task", fontsize=10)
    ax2.legend(fontsize=6.5, ncol=2, loc="upper right")
    ax2.set_ylim(0, 1.0)
    save(fig, "fig3_main_scores")
    numbers["main_scores"] = {n: {"main": float(me.loc[n, "main_endpoint"]), "ci": [float(me.loc[n, "ci_lo"]), float(me.loc[n, "ci_hi"])],
                                  **{t: float(me.loc[n, f"ums_{t}"]) for t in TASKS}} for n in names}
    cs = me.loc["C-simple (expert marks)"]
    numbers["csimple_vs"] = {"M": [float(cs["diff_vs_M (AST attention)"]), float(cs["diff_vs_M (AST attention)_lo"]), float(cs["diff_vs_M (AST attention)_hi"])],
                             "B0-cw": [float(cs["diff_vs_B0-cw"]), float(cs["diff_vs_B0-cw_lo"]), float(cs["diff_vs_B0-cw_hi"])]}


# ------------------------------------------------------------------ 4. ROC curves
def fig_roc():
    models, _ = registry.model_list("primary")
    by = {m["name"]: m for m in models}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    auc_rows = []
    for name, lab, col in MODELS:
        info = {}
        preds = registry.load_model(by[name], "primary", info)
        for t in TASKS:
            sub = preds[preds.task == t]
            p = registry.prob_matrix(sub, t)
            if p is None:
                continue
            y = sub.y_true.map({c: i for i, c in enumerate(CLASSES[t])}).to_numpy()
            aucs = [roc_auc_score(y == c, p[:, c]) for c in range(len(CLASSES[t]))]
            auc_rows.append({"model": name, "task": t, "macro_auc": float(np.mean(aucs)),
                             "murmur_auc": float(roc_auc_score(y > 0, 1 - p[:, 0]))})
            if t == "grading":
                fpr, tpr, _ = roc_curve(y > 0, 1 - p[:, 0])
                axes[0].plot(fpr, tpr, color=col, lw=1.6, label=f"{lab.replace(chr(10), chr(32))} (AUC {roc_auc_score(y > 0, 1 - p[:, 0]):.3f})")
            if t == "pitch" and name == "C-simple (expert marks)":
                for c in range(1, 4):
                    fpr, tpr, _ = roc_curve(y == c, p[:, c])
                    axes[1].plot(fpr, tpr, lw=1.6, label=f"{CLASSES[t][c]} vs rest (AUC {aucs[c]:.3f})")
    for a in axes[:2]:
        a.plot([0, 1], [0, 1], "k--", lw=0.7)
        a.set_xlabel("false positive rate")
        a.set_ylabel("true positive rate")
        a.legend(fontsize=7, loc="lower right")
    axes[0].set_title("Murmur vs no murmur (score = 1 - P(Normal))", fontsize=9.5)
    axes[1].set_title("C-simple, pitch classes (one vs rest)", fontsize=9.5)
    a = pd.DataFrame(auc_rows)
    w = 0.16
    for j, (n, lab, c) in enumerate(MODELS):
        s = a[a.model == n].set_index("task")
        axes[2].bar(np.arange(5) + (j - 2) * w, [s.loc[t, "macro_auc"] if t in s.index else np.nan for t in TASKS], w, color=c)
    axes[2].set_xticks(range(5))
    axes[2].set_xticklabels(TASKS)
    axes[2].set_ylim(0.5, 1.0)
    axes[2].set_ylabel("macro one-vs-rest ROC AUC")
    axes[2].set_title("ROC AUC per task", fontsize=9.5)
    save(fig, "fig4_roc")
    a.to_csv(f"{OUT}/roc_auc.csv", index=False)
    numbers["roc_auc"] = a.round(4).to_dict(orient="records")


# ------------------------------------------------------------------ 5. learning curve
def fig_learning_curve():
    lc = pd.read_csv(f"{DIAG}/primary/learning_curve_d36/learning_curve.csv")
    lc = lc[lc.task.isin(MAIN)]
    g = lc.groupby(["fraction", "draw"]).agg(test=("test_ums", "mean"), train=("train_ums", "mean"),
                                              n=("n_train_mean", "mean")).reset_index()
    s = g.groupby("fraction").agg(test=("test", "mean"), test_sd=("test", "std"), train=("train", "mean"),
                                  n=("n", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(s.n, s.train, fmt="o-", color="#e07b39", label="training set")
    ax.errorbar(s.n, s.test, yerr=s.test_sd.fillna(0), fmt="o-", color="#1f5aa6", capsize=3, label="held-out outer test")
    ax.set_xlabel("training children per fold")
    ax.set_ylabel("main score (mean macro recall)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Learning curve (model C, selected pipeline per fold)", fontsize=10)
    ax.legend()
    save(fig, "fig5_learning_curve")
    numbers["learning_curve"] = s.round(4).to_dict(orient="records")


# ------------------------------------------------------------------ 6. feature importance
def fig_importance():
    w = pd.read_csv(f"{DIAG}/primary/coefficient_maps/coef_weights_long.csv")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    bands = [f"{lo}-{hi}" for lo, hi in CycleConfig().bands]
    shares = {}
    for ax, t in zip(axes, MAIN):
        s = w[w.task == t].groupby(["band", "bin"]).importance.sum().unstack().reindex(index=range(8), columns=range(26))
        s = s / s.to_numpy().sum()
        im = ax.imshow(s.to_numpy(), aspect="auto", origin="lower", cmap="Blues")
        for xb in [2.5, 14.5, 17.5]:
            ax.axvline(xb, color="k", lw=0.6)
        ax.set_xticks([1, 8.5, 16, 21.5])
        ax.set_xticklabels(["S1", "systole", "S2", "diast."], fontsize=7)
        ax.set_yticks(range(8))
        ax.set_yticklabels(bands if t == "timing" else [], fontsize=6.5)
        ax.set_title(f"{t} ({w[w.task == t].config.iloc[0]})", fontsize=8.5)
        ph = w[w.task == t].groupby("phase").importance.sum()
        shares[t] = (ph / ph.sum()).round(3).to_dict()
    axes[0].set_ylabel("band (Hz)")
    fig.colorbar(im, ax=axes, fraction=0.02, label="share of |weight|")
    fig.savefig(f"{OUT}/fig6_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    numbers["importance_phase_share"] = shares


# ------------------------------------------------------------------ 7. confusion matrices
def fig_confusion():
    c = pd.read_csv(f"{DIAG}/primary/confusion_long.csv")
    c = c[c.model == "C-simple (expert marks)"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
    for ax, t in zip(axes, TASKS):
        cl = CLASSES[t]
        M = c[c.task == t].pivot_table(index="true", columns="pred", values="n", aggfunc="sum").reindex(index=cl, columns=cl).fillna(0)
        R = M.div(M.sum(1), axis=0)
        ax.imshow(R.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cl)):
            for j in range(len(cl)):
                ax.text(j, i, f"{int(M.iloc[i, j])}", ha="center", va="center", fontsize=7.5,
                        color="w" if R.iloc[i, j] > 0.5 else "k")
        ax.set_xticks(range(len(cl)))
        ax.set_xticklabels(cl, rotation=40, fontsize=7)
        ax.set_yticks(range(len(cl)))
        ax.set_yticklabels(cl, fontsize=7)
        ax.set_title(t, fontsize=9)
        ax.set_xlabel("predicted", fontsize=8)
    axes[0].set_ylabel("true", fontsize=8)
    save(fig, "fig7_confusion")


# ------------------------------------------------------------------ 8. error analysis
def fig_errors():
    mv = pd.read_csv(f"{DIAG}/primary/murmur_views.csv")
    mv = mv[mv.model == "C-simple (expert marks)"].set_index("task")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 3.8))
    a.bar(np.arange(5) - 0.2, [mv.loc[t, "murmur_errors_called_normal"] for t in TASKS], 0.4, label="murmur missed (called Normal)", color="#9e9e9e")
    a.bar(np.arange(5) + 0.2, [mv.loc[t, "murmur_errors_wrong_type"] for t in TASKS], 0.4, label="murmur found, wrong type", color="#1f5aa6")
    a.set_xticks(range(5))
    a.set_xticklabels(TASKS)
    a.set_ylabel("children (primary folds)")
    a.set_title("Where murmur errors come from", fontsize=9.5)
    a.legend(fontsize=7.5)
    x = np.arange(5)
    b.bar(x - 0.2, [mv.loc[t, "correct_Soft_murmurs"] for t in TASKS], 0.4, label="soft murmurs (grade I-II)", color="#e07b39")
    b.bar(x + 0.2, [mv.loc[t, "correct_Loud_murmurs"] for t in TASKS], 0.4, label="loud murmurs (grade III)", color="#1f5aa6")
    b.set_xticks(x)
    b.set_xticklabels(TASKS)
    b.set_ylim(0, 1.05)
    b.set_ylabel("share fully correct")
    b.set_title("Soft murmurs are where type errors pile up", fontsize=9.5)
    b.legend(fontsize=7.5)
    sl = pd.read_csv(f"{DIAG}/primary/suspected_label_errors_counts.csv")
    sl = sl[sl.y_true != "Normal"].sort_values("share_of_class", ascending=True)
    c.barh([f"{r.task}: {r.y_true}" for r in sl.itertuples()], sl.share_of_class, color="#6a9fd4")
    c.set_xlabel("share of class wrong for EVERY core model")
    c.set_title("Children no model gets right", fontsize=9.5)
    c.tick_params(axis="y", labelsize=7)
    save(fig, "fig8_errors")
    numbers["murmur_views"] = mv[["murmur_errors_called_normal", "murmur_errors_wrong_type", "presence_sensitivity",
                                  "false_alarm_rate", "correct_Soft_murmurs", "correct_Loud_murmurs",
                                  "detected_Soft_murmurs"]].round(3).to_dict(orient="index")
    numbers["all_wrong"] = sl.round(3).to_dict(orient="records")


# ------------------------------------------------------------------ 9. segmentation and partitions
def fig_segmentation_partitions():
    me = pd.read_csv(f"{DIAG}/primary/main_endpoint.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    segs = [("C-simple (expert marks)", "expert marks\n(not available\nin practice)"),
            ("C-simple (old automatic finder)", "rule-based finder\n(S1 F1 0.60)"),
            ("C-simple (trained finder)", "trained finder\n(S1 F1 0.89)")]
    v = [me.loc[s, "main_endpoint"] for s, _ in segs]
    lo = [me.loc[s, "main_endpoint"] - me.loc[s, "ci_lo"] for s, _ in segs]
    hi = [me.loc[s, "ci_hi"] - me.loc[s, "main_endpoint"] for s, _ in segs]
    a.bar(range(3), v, yerr=[lo, hi], capsize=4, color=["#1f5aa6", "#9e9e9e", "#e07b39"])
    a.set_xticks(range(3))
    a.set_xticklabels([l for _, l in segs], fontsize=8)
    a.set_ylim(0, 0.75)
    a.set_ylabel("main score")
    a.set_title("C-simple depends on where the heartbeats are", fontsize=9.5)
    for i, x in enumerate(v):
        a.text(i, x + hi[i] + 0.01, f"{x:.3f}", ha="center", fontsize=8)
    parts = ["primary", "rep1", "rep2"]
    rows = {}
    for p in parts:
        m = pd.read_csv(f"{DIAG}/{p}/main_endpoint.csv").set_index("model")
        rows[p] = {n: float(m.loc[n, "main_endpoint"]) for n in ["C-simple (expert marks)", "C-simple (trained finder)", "M (AST attention)", "B0-cw"] if n in m.index}
    w = 0.2
    for j, (n, col) in enumerate([("B0-cw", "#9e9e9e"), ("M (AST attention)", "#6a9fd4"), ("C-simple (expert marks)", "#1f5aa6"), ("C-simple (trained finder)", "#e07b39")]):
        b.bar(np.arange(3) + (j - 1.5) * w, [rows[p].get(n, np.nan) for p in parts], w, color=col, label=n)
    b.set_xticks(range(3))
    b.set_xticklabels(["primary folds", "re-shuffled folds 1", "re-shuffled folds 2"])
    b.set_ylim(0, 0.75)
    b.set_ylabel("main score")
    b.set_title("Same children, three different fold splits", fontsize=9.5)
    b.legend(fontsize=7, loc="lower right")
    save(fig, "fig9_segmentation_partitions")
    numbers["partitions"] = rows


# ------------------------------------------------------------------ 10. winner's curse (null control)
def fig_null():
    pn = json.load(open("results/tables/overnight/perm_null_csimple.json"))
    wc = json.load(open("results/tables/overnight/primary_null1/winners_curse.json"))
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = [("C-simple on\nshuffled labels", pn["main_score_mean"], "#1f5aa6"),
            ("whole search,\nnested (honest)", wc["nested_oracle"], "#1f5aa6"),
            ("best of 1,452 settings\npicked after the fact", wc["best_fixed_main"], "#c0392b")]
    ax.bar(range(3), [b[1] for b in bars], color=[b[2] for b in bars])
    ax.axhline(pn["chance_main"], ls="--", color="k", lw=0.8)
    ax.text(2.45, pn["chance_main"] + 0.005, "chance 0.271", ha="right", fontsize=8)
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.005, f"{b[1]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylim(0, 0.4)
    ax.set_ylabel("main score")
    ax.set_title("Negative control: labels shuffled, no real signal", fontsize=9.5)
    save(fig, "fig10_null_control")
    numbers["null"] = {"perm_null_csimple": pn, "grid_null": wc}


if __name__ == "__main__":
    for f in [fig_pipeline, fig_features, fig_main_scores, fig_roc, fig_learning_curve, fig_importance,
              fig_confusion, fig_errors, fig_segmentation_partitions, fig_null]:
        try:
            f()
            print("ok", f.__name__, flush=True)
        except Exception as e:
            print("FAILED", f.__name__, repr(e), flush=True)
    json.dump(numbers, open(f"{OUT}/numbers.json", "w"), indent=1, default=float)
