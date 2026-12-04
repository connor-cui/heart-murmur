"""Which models exist on which fold partition, and how to load their saved out-of-fold predictions.

Every loader returns one long table with one row per (child visit, task):
    patient_id, task, fold, y_true, y_pred, and p_<class> columns (the task's classes; NaN when the
    run saved no probabilities), plus optional selection columns (method, setting, inner_score).
Nothing is retrained here; the files are read as saved by each run.

Sources:
- C-simple (expert marks): results/experiments/simple_c/<partition>/predictions.csv (labels) with
  choices.csv (family/config/inner score per task x fold). Probabilities are attached from
  c_probabilities/expert_<partition>/predictions.csv only if that rerun's labels equal the saved labels
  on every row (checked; the agreement is written to run_info.json).
- C-simple reruns: c_probabilities/<kind>_<partition>/predictions.csv (kind = trained, auto; the
  "+ Normal offset" variant uses column y_pred_offset).
- Run folders: predictions.csv (labels), probabilities from predictions_wide.csv (<task>_p_<class>,
  M-type runs: mean of 3 seeds, y_pred is their argmax) or p_<class> columns in predictions.csv
  (B0 / B1: averaged over spots; y_pred there comes from the declared fusion rule, not the argmax).
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = "D:/Connor's_Drive/heart-murmur"
EXP = f"{ROOT}/results/experiments"
TASKS = ["grading", "timing", "shape", "pitch", "quality"]
MAIN_TASKS = ["timing", "shape", "pitch", "quality"]
CLASSES = {"grading": ["Normal", "Soft", "Loud"],
           "timing": ["Normal", "Early", "Mid", "Holo"],
           "shape": ["Normal", "Decrescendo", "Diamond", "Plateau"],
           "pitch": ["Normal", "Low", "Medium", "High"],
           "quality": ["Normal", "Blowing", "Harsh"]}
ALL_CLASSES = sorted({c for v in CLASSES.values() for c in v})
PARTITIONS = ["primary", "rep1", "rep2"]

# Run folders of the confirmatory / reference models on each partition (from the task brief).
RUN_FOLDERS = {
    "primary": {"C (13 families)": "20261123-003546_c_cycle_full",
                "M (AST attention)": "20261117-215827_m_attention_mtl_full",
                "B0-cw": "20261117-164557_b0_class_weighted_full",
                "B1 (AST + LR)": "20261117-230106_b1_ast_probe_full"},
    "rep1": {"C (13 families)": "20261123-123223_c_cycle_full_split-rep1",
             "M (AST attention)": "20261118-102941_m_attention_mtl_full_split-rep1",
             "B0-cw": "20261118-103150_b0_class_weighted_full_split-rep1",
             "B1 (AST + LR)": "20261118-102706_b1_ast_probe_full_split-rep1"},
    "rep2": {"C (13 families)": "20261123-153411_c_cycle_full_split-rep2",
             "M (AST attention)": "20261118-121449_m_attention_mtl_full_split-rep2",
             "B0-cw": "20261118-132402_b0_class_weighted_full_split-rep2",
             "B1 (AST + LR)": "20261118-121037_b1_ast_probe_full_split-rep2"},
}
# Other explanatory arms that were also run on the repeated partitions.
REP_EXTRA = {
    "rep1": {"M-cycle+AST (D29)": "20261118-230915_m_cycle_ast_full_split-rep1",
             "M-aud (D30)": "20261118-235719_m_aud_full_split-rep1",
             "M-cnn+AST (D31)": "20261119-012617_m_cnn_ast_full_split-rep1",
             "M-out (D32)": "20261122-205539_m_out_full_split-rep1"},
    "rep2": {"M-cycle+AST (D29)": "20261118-231633_m_cycle_ast_full_split-rep2",
             "M-aud (D30)": "20261119-000624_m_aud_full_split-rep2",
             "M-cnn+AST (D31)": "20261119-013956_m_cnn_ast_full_split-rep2",
             "M-out (D32)": "20261122-210515_m_out_full_split-rep2"},
}
# The rest of diagnostic_metrics.py's RUNS list (primary only), plus four primary ablations it left out.
PRIMARY_OTHER = [
    ("B0 (paper)", "baseline", "20261117-185319_b0_late_fusion_full"),
    ("C-auto (D36)", "failed: automatic heartbeats", "20261125-114414_c_cycle_auto_full"),
    ("M-cycle-auto (D29)", "failed: automatic heartbeats", "20261118-225057_m_cycle_auto_full"),
    ("M-cycle+AST-auto (D29)", "failed: automatic heartbeats", "20261118-225404_m_cycle_ast_auto_full"),
    ("M-auto-S1", "failed: automatic heartbeats", "20261118-011513_m_auto_s1_full"),
    ("M-audio-only", "failed: automatic heartbeats", "20261118-033407_m_audio_only_full"),
    ("B0-auto-S1", "failed: automatic heartbeats", "20261117-230346_b0_auto_s1_full"),
    ("B0-audio-only", "failed: automatic heartbeats", "20261118-052957_b0_audio_only_full"),
    ("C-ast (D36)", "failed: other features", "20261125-001627_c_ast_full"),
    ("M-cnn14 (D27)", "failed: other features", "20261118-011214_m_cnn14_8k_full"),
    ("M-cnn (D31)", "failed: other features", "20261119-011218_m_cnn_full"),
    ("M-cnn+AST (D31)", "failed: other features", "20261119-005556_m_cnn_ast_full"),
    ("M-cycle (D29)", "failed: other features", "20261118-224750_m_cycle_full"),
    ("M-cycle+AST (D29)", "failed: other features", "20261118-224429_m_cycle_ast_full"),
    ("M-aud (D30)", "failed: extra supervision", "20261118-233937_m_aud_full"),
    ("M-cycle-aud (D30)", "failed: extra supervision", "20261118-234315_m_cycle_aud_full"),
    ("M-out (D32)", "failed: extra supervision", "20261122-211532_m_out_full"),
    ("M-mean (ablation)", "ablation", "20261117-220657_m_mean_pool_full"),
    ("M-noloc (ablation)", "ablation", "20261117-224942_m_no_loc_aux_full"),
    ("M-single grading (ablation)", "ablation", "20261117-223602_m_single_task_grading_full"),
    ("B0-heard (robustness)", "ablation", "20261117-210442_b0_heard_at_spot_full"),
]
D43 = [("m_cnn14_8k_adabn", "M-cnn14 + AdaBN 1950 Hz (D43 A)"),
       ("m_cnn14_8k_adabn_750", "M-cnn14 + AdaBN 750 Hz (D43 A)"),
       ("m_cnn_ensemble", "M-cnn 5-CNN ensemble (D43 B)"),
       ("m_cycle_trained", "M-cycle trained finder (D43 C)")]
# The models compared head-to-head in the between-model tables.
CORE = ["C-simple (expert marks)", "C-simple (trained finder)", "C (13 families)", "M (AST attention)",
        "B0-cw", "B1 (AST + LR)"]
ORACLE_SMALL = ["C-simple (expert marks)", "C (13 families)", "M (AST attention)", "B0-cw"]


def model_list(partition):
    """List of dicts: name, group, kind, source, core flag. Missing sources are reported, not loaded."""
    models, pending = [], []
    models.append(dict(name="C-simple (expert marks)", group="presented", kind="csimple",
                       source=f"simple_c/{partition}"))
    for kind, label in [("trained", "C-simple (trained finder)"), ("auto", "C-simple (old automatic finder)")]:
        f = f"c_probabilities/{kind}_{partition}/predictions.csv"
        if os.path.exists(f"{EXP}/{f}"):
            models.append(dict(name=label, group="D42 reruns", kind="cprob", source=f))
            models.append(dict(name=label + " + Normal offset", group="D42 reruns", kind="cprob_offset",
                               source=f))
        elif kind == "trained" or partition == "primary":
            pending.append((label, f))
    f = f"c_probabilities/expert_{partition}/predictions.csv"
    if os.path.exists(f"{EXP}/{f}"):
        models.append(dict(name="C-simple (expert marks) + Normal offset", group="D42 reruns",
                           kind="cprob_offset", source=f))
    else:
        pending.append(("C-simple (expert marks) probabilities and + Normal offset", f))
    for name, folder in RUN_FOLDERS[partition].items():
        models.append(dict(name=name, group="reference", kind="run", source=folder))
    if partition == "primary":
        models.append(dict(name="C-lda (D38)", group="failed: simpler menu", kind="run",
                           source="20261123-003546_c_cycle_full/families/lda"))
        for name, group, folder in PRIMARY_OTHER:
            models.append(dict(name=name, group=group, kind="run", source=folder))
        for stem, label in D43:
            done = sorted(d for d in glob.glob(f"{EXP}/2026*_{stem}_full")
                          if os.path.exists(f"{d}/metrics.json"))
            if done:
                models.append(dict(name=label, group="D43 fixes", kind="run", source=os.path.basename(done[-1])))
            else:
                pending.append((label, f"{EXP}/2026*_{stem}_full (no finished run with metrics.json)"))
    else:
        for name, folder in REP_EXTRA[partition].items():
            models.append(dict(name=name, group="explanatory", kind="run", source=folder))
    for m in models:
        m["core"] = m["name"] in CORE
    return models, pending


def _attach_wide_probs(preds, wide):
    for t in TASKS:
        cols = [f"{t}_p_{c}" for c in CLASSES[t]]
        if not all(c in wide.columns for c in cols):
            continue
        sub = wide[["patient_id"] + cols].rename(columns={f"{t}_p_{c}": f"p_{c}" for c in CLASSES[t]})
        pick = preds["task"] == t
        merged = preds.loc[pick, ["patient_id"]].merge(sub, on="patient_id", how="left")
        for c in CLASSES[t]:
            preds.loc[pick, f"p_{c}"] = merged[f"p_{c}"].to_numpy()
    return preds


def is_class_weighted(model):
    """True if the run trained with balanced class weights (config 'class_weight: balanced' or
    'loss: weighted_ce'). All C-simple versions use balanced weights (LDA: equal priors)."""
    if model["kind"] != "run":
        return True
    cfg = f"{EXP}/{model['source']}/config.yaml"
    if not os.path.exists(cfg):
        return None
    text = open(cfg, encoding="utf-8").read()
    return ("class_weight: balanced" in text) or ("loss: weighted_ce" in text)


def load_model(model, partition, info):
    """Returns the long prediction table for one model (see module docstring). info: dict to note issues."""
    kind, src = model["kind"], model["source"]
    if kind == "csimple":
        preds = pd.read_csv(f"{EXP}/{src}/predictions.csv")
        ch = pd.read_csv(f"{EXP}/{src}/choices.csv")
        ch = ch.rename(columns={"outer_fold": "fold", "inner_val_score": "inner_score"})
        preds = preds.merge(ch[["task", "fold", "family", "config", "inner_score"]], on=["task", "fold"], how="left")
        probf = f"{EXP}/c_probabilities/expert_{partition}/predictions.csv"
        if os.path.exists(probf):
            pr = pd.read_csv(probf)
            m = preds[["patient_id", "task", "y_pred"]].merge(
                pr[["patient_id", "task", "y_pred"] + [c for c in pr.columns if c.startswith("p_")]],
                on=["patient_id", "task"], how="left", suffixes=("", "_rerun"))
            agree = float((m["y_pred"] == m["y_pred_rerun"]).mean())
            info["csimple_expert_prob_label_agreement"] = agree
            if agree == 1.0:
                for c in [c for c in pr.columns if c.startswith("p_")]:
                    preds[c] = m[c].to_numpy()
            else:
                info["csimple_expert_probs_not_attached"] = "rerun labels differ from saved labels"
        else:
            info["csimple_expert_probs"] = f"pending: {probf} not found"
    elif kind in ("cprob", "cprob_offset"):
        preds = pd.read_csv(f"{EXP}/{src}")
        if kind == "cprob_offset":
            preds["y_pred"] = preds["y_pred_offset"]
            preds["inner_score"] = preds["inner_score_offset"]
        fam = {"L2 LR": "lr_l2", "L1 LR": "lr_l1", "PLS-DA + LR": "pls_lr", "PCA + LDA": "lda"}
        key = {"lr_l2": "C", "lr_l1": "C", "pls_lr": "k", "lda": "k"}
        preds["family"] = preds["method"].map(fam)
        preds["config"] = [f"{f}[{key[f]}={_fmt(s, f)}]" for f, s in zip(preds["family"], preds["setting"])]
        if kind == "cprob_offset":
            preds["config"] = preds["config"] + " b=" + preds["offset_b"].astype(str)
    else:
        folder = f"{EXP}/{src}"
        preds = pd.read_csv(f"{folder}/predictions.csv")
        preds = preds[preds["task"].isin(TASKS)].copy()
        if not any(c.startswith("p_") for c in preds.columns) and os.path.exists(f"{folder}/predictions_wide.csv"):
            wide = pd.read_csv(f"{folder}/predictions_wide.csv")
            preds = _attach_wide_probs(preds, wide)
    keep = ["patient_id", "task", "fold", "y_true", "y_pred"] + \
           [c for c in ["family", "config", "inner_score"] if c in preds.columns] + \
           [f"p_{c}" for c in ALL_CLASSES if f"p_{c}" in preds.columns]
    preds = preds[keep].copy()
    preds = preds[preds["task"].isin(TASKS)].reset_index(drop=True)
    preds["fold"] = preds["fold"].astype(int)
    return preds


def _fmt(setting, family):
    if family in ("pls_lr", "lda"):
        return str(int(float(setting)))
    s = float(setting)
    return f"{s:g}"


def prob_matrix(sub, task):
    """(rows x classes) probabilities for the task in the fixed class order, renormalised to sum 1;
    None if missing for any row."""
    cols = [f"p_{c}" for c in CLASSES[task]]
    if not all(c in sub.columns for c in cols):
        return None
    p = sub[cols].to_numpy(dtype=float)
    if np.isnan(p).any():
        return None
    return p / p.sum(axis=1, keepdims=True)


def load_common(partition):
    """Patients (four-spot cohort), outer folds of this partition, child id lookup."""
    pat = pd.read_csv(f"{ROOT}/data/processed/patients.csv")
    folder = "data/splits" if partition == "primary" else f"data/splits_{partition}"
    folds = pd.read_csv(f"{ROOT}/{folder}/outer_folds.csv")
    return pat, folds
