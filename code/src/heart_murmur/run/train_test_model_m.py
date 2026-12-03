"""Train/evaluate the unified multi-spot model (M) and its ablations under the nested CV protocol.

PREPARATION MODE (default): <= 20 patients, smoke test, no metrics.
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.run.train_test_model_m --config code/configs/model_m/m_attention_mtl.yaml
FULL MODE (after ISEF forms are signed): add --full-mode --i-confirm-isef-forms-signed

Leakage guards (tested in tests/test_leakage.py):
  - class weights come from the training patients of the current outer fold only
  - early stopping uses an inner validation fold drawn from the outer-training patients only
  - the outer test fold is predicted once, after training ends
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from heart_murmur.support.data.labels import CLASSES_A, CLASSES_B, LOCATION_CLASSES, NORMAL, PRESENCE_CLASSES, TASKS
from heart_murmur.support.evaluation.report import evaluate_predictions
from heart_murmur.methods.features.ast_embeddings import load_or_build as load_emb, recording_embeddings
from heart_murmur.methods.features.mfcc_features import select_recordings
from heart_murmur.methods.models.model_m_attention import MultiSpotNet, focal_ce, masked_bce, masked_ce
from heart_murmur.support.paths_and_helpers import DATASET_NAME, SPLIT_TAG, EXPERIMENTS, IS_SYNTHETIC, PROCESSED, SPLITS, SPOTS, assert_synthetic_workspace, code_hash, git_commit, git_dirty, set_seed

SMOKE_MAX_PATIENTS = 20


# ----------------------------------------------------------------------------- data assembly
def patient_tensors(meta: pd.DataFrame, rec_emb: np.ndarray, pids: list[int]):
    """(P, 4, D) embeddings in AV/PV/TV/MV order + (P, 4) bool mask. Repeats at a spot are averaged."""
    D = rec_emb.shape[1]
    X = np.zeros((len(pids), len(SPOTS), D), dtype="float32")
    M = np.zeros((len(pids), len(SPOTS)), dtype=bool)
    pos = {p: i for i, p in enumerate(pids)}
    df = meta.assign(row=np.arange(len(meta)))
    df = df[df["location"].isin(SPOTS) & df["patient_id"].isin(pos)]
    for (pid, loc), g in df.groupby(["patient_id", "location"]):
        X[pos[pid], SPOTS.index(loc)] = rec_emb[g["row"].to_numpy()].mean(0)
        M[pos[pid], SPOTS.index(loc)] = True
    return X, M


def targets(pat: pd.DataFrame, formulation: str):
    """Integer targets per task; -1 = label missing / not eligible (masked out of the loss)."""
    T = {}
    T["presence"] = pat["Murmur"].map({c: i for i, c in enumerate(PRESENCE_CLASSES)}).fillna(-1).astype(int).to_numpy()
    classes = CLASSES_A if formulation == "A" else CLASSES_B
    for t in TASKS:
        col = pat[f"y_{t}_{formulation}"]
        T[t] = col.map({c: i for i, c in enumerate(classes[t])}).fillna(-1).astype(int).to_numpy()
    loc = pat["y_most_audible"].where(pat["most_audible_recorded"])
    T["location"] = loc.map({c: i for i, c in enumerate(LOCATION_CLASSES)}).fillna(-1).astype(int).to_numpy()
    T["audible"] = audibility_targets(pat)
    if "y_outcome_A" in pat:  # D32: clinical outcome target
        T["outcome"] = pat["y_outcome_A"].map({c: i for i, c in enumerate(classes["outcome"])}).fillna(-1).astype(int).to_numpy()
    return T


def audibility_targets(pat: pd.DataFrame) -> np.ndarray:
    """(P, 4) per-spot targets from "Murmur locations" (D30): Present -> 1 if listed else 0; Absent -> 0;
    Unknown or unlisted -> -1 (masked). Used only as a TRAINING target, never as a model input."""
    A = np.full((len(pat), len(SPOTS)), -1, dtype=int)
    for i, (mur, locs) in enumerate(zip(pat["Murmur"], pat["Murmur locations"])):
        if mur == "Absent":
            A[i] = 0
        elif mur == "Present" and isinstance(locs, str):
            heard = set(locs.split("+"))
            A[i] = [int(s in heard) for s in SPOTS]
    return A


def class_weights(y: np.ndarray, k: int) -> torch.Tensor:
    """Inverse-frequency weights from TRAINING labels only; a class absent from training gets 0."""
    y = y[y >= 0]
    counts = np.bincount(y, minlength=k).astype(float)
    w = np.where(counts > 0, len(y) / (k * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def zscore_inputs(X: np.ndarray, M: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    """Standardise every embedding feature with mean/std of the RECORDED spots of `fit_idx` patients only.

    Why (D20): CNN14 embeddings are sparse post-ReLU vectors with tiny variance; the model's per-vector
    LayerNorm alone left it near chance on the synthetic positive control, while per-feature
    standardisation recovered most of the signal and did not hurt AST. Missing spots stay exactly 0.
    """
    v = X[fit_idx][M[fit_idx]]
    mu, sd = v.mean(0), v.std(0) + 1e-6
    return (((X - mu) / sd) * M[..., None]).astype("float32")


def split_indices(folds: np.ndarray, pids: list, inner: pd.DataFrame, k: int, val_inner_fold: int = 0):
    """Row indices for outer fold k: (inner-train, inner-validation, outer-test, all outer-training).

    Validation patients come from this outer fold's inner split only, so they are always outer-training
    patients; the outer test fold is never used for early stopping or refitting.
    """
    te = np.flatnonzero(folds == k)
    tr_all = np.flatnonzero(folds != k)
    inner_k = inner[(inner["outer_fold"] == k) & (inner["inner_fold"] == val_inner_fold)]
    va_mask = np.isin(np.array(pids)[tr_all], inner_k["patient_id"].to_numpy())
    return tr_all[~va_mask], tr_all[va_mask], te, tr_all


# ----------------------------------------------------------------------------- training
def train_one(cfg, X, M, T, tr_idx, va_idx, task_sizes, seed):
    set_seed(seed)
    net = MultiSpotNet(X.shape[2], task_sizes, d=cfg["d"], dropout=cfg["dropout"], pooling=cfg["pooling"],
                       location_head=cfg["location_aux"], audibility_head=cfg.get("audibility_aux", False))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    weights = {t: class_weights(T[t][tr_idx], k) for t, k in task_sizes.items()}
    if cfg["location_aux"]:
        weights["location"] = None  # location softmax is over recorded spots; unweighted
    loss_fn = focal_ce if cfg["loss"] == "focal" else masked_ce
    Xt, Mt = torch.tensor(X), torch.tensor(M)
    Tt = {k: torch.tensor(v) for k, v in T.items()}
    aud_pw = audibility_pos_weight(T, M, tr_idx) if cfg.get("audibility_aux", False) else None

    def total_loss(idx, train: bool):
        net.train(train)
        out = net(Xt[idx], Mt[idx])
        loss = 0.0
        for t in task_sizes:
            loss = loss + loss_fn(out[t], Tt[t][idx], weights[t])
        if cfg["location_aux"]:
            loss = loss + cfg["location_weight"] * masked_ce(out["location"], Tt["location"][idx])
        if cfg.get("audibility_aux", False):
            loss = loss + cfg.get("audibility_weight", 0.5) * masked_bce(out["audible"], Tt["audible"][idx], Mt[idx], aud_pw)
        return loss

    best, best_state, bad, best_epoch = np.inf, copy.deepcopy(net.state_dict()), 0, 0
    rng = np.random.default_rng(seed)
    for epoch in range(cfg["max_epochs"]):
        perm = rng.permutation(tr_idx)
        for b in range(0, len(perm), cfg["batch_size"]):
            opt.zero_grad()
            l = total_loss(perm[b : b + cfg["batch_size"]], True)
            l.backward()
            opt.step()
        with torch.no_grad():
            v = float(total_loss(va_idx, False))
        if np.isfinite(v) and v < best - 1e-4:
            best, best_state, bad, best_epoch = v, copy.deepcopy(net.state_dict()), 0, epoch + 1
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    return net.eval(), best_epoch

def refit_fixed_epochs(cfg, X, M, T, idx, task_sizes, seed, epochs):
    """Retrain on ALL outer-training patients for the epoch count chosen by inner early stopping,
    so the unified model sees as many training patients as the baseline. Never touches the test fold."""
    set_seed(seed)
    net = MultiSpotNet(X.shape[2], task_sizes, d=cfg["d"], dropout=cfg["dropout"], pooling=cfg["pooling"],
                       location_head=cfg["location_aux"], audibility_head=cfg.get("audibility_aux", False))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    weights = {t: class_weights(T[t][idx], k) for t, k in task_sizes.items()}
    loss_fn = focal_ce if cfg["loss"] == "focal" else masked_ce
    Xt, Mt = torch.tensor(X), torch.tensor(M)
    Tt = {k: torch.tensor(v) for k, v in T.items()}
    aud_pw = audibility_pos_weight(T, M, idx) if cfg.get("audibility_aux", False) else None
    rng = np.random.default_rng(seed)
    for _ in range(max(1, epochs)):
        net.train()
        perm = rng.permutation(idx)
        for b in range(0, len(perm), cfg["batch_size"]):
            bi = perm[b : b + cfg["batch_size"]]
            out = net(Xt[bi], Mt[bi])
            loss = sum(loss_fn(out[t], Tt[t][bi], weights[t]) for t in task_sizes)
            if cfg["location_aux"]:
                loss = loss + cfg["location_weight"] * masked_ce(out["location"], Tt["location"][bi])
            if cfg.get("audibility_aux", False):
                loss = loss + cfg.get("audibility_weight", 0.5) * masked_bce(out["audible"], Tt["audible"][bi], Mt[bi], aud_pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def audibility_pos_weight(T, M, idx):
    """negatives/positives among known, recorded (patient, spot) TRAINING entries (D30)."""
    a = T["audible"][idx][M[idx]]
    a = a[a >= 0]
    return torch.tensor(float((a == 0).sum()) / max(1, int((a == 1).sum())))


@torch.no_grad()
def predict(net, X, M, idx):
    out = net(torch.tensor(X[idx]), torch.tensor(M[idx]))
    conv = {"attention": lambda v: v, "audible": torch.sigmoid}
    return {k: conv.get(k, lambda v: torch.softmax(v, -1))(v).numpy() for k, v in out.items()}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--full-mode", action="store_true")
    ap.add_argument("--i-confirm-isef-forms-signed", action="store_true")
    ap.add_argument("--user-authorized", action="store_true",
                    help="class project: real-data runs authorised by the user (docs/compliance_review.md)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    full = args.full_mode and (args.i_confirm_isef_forms_signed or args.user_authorized)
    if args.full_mode and not full:
        raise SystemExit("FULL MODE needs --user-authorized or --i-confirm-isef-forms-signed (docs/compliance_review.md).")
    mode = "full" if full else "prep-smoke"
    assert_synthetic_workspace()
    if IS_SYNTHETIC:
        # Synthetic data (no patients): run the complete path, metrics included, as a positive control.
        full, mode = True, "synthetic"
    torch.set_num_threads(cfg.get("threads", 8))

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{cfg['name']}_{mode}" + (f"_split-{SPLIT_TAG}" if SPLIT_TAG else "")
    out_dir = EXPERIMENTS / run_id
    out_dir.mkdir(parents=True)
    logf = open(out_dir / "log.txt", "w")

    def say(*a):
        s = " ".join(map(str, a))
        print(s)
        logf.write(s + "\n")
        logf.flush()

    pat = pd.read_csv(PROCESSED / "patients.csv")
    if cfg["cohort"] == "four_spot":
        pat = pat[pat["has_all_four_spots"]]
    if not full:
        pat = pat[pat["patient_id"].isin(sorted(pat["patient_id"])[:SMOKE_MAX_PATIENTS])]
    pat = pat.sort_values("patient_id").reset_index(drop=True)
    pat["y_outcome_A"] = pat["y_outcome_B"] = pat["Outcome"]  # D32 (used only if 'outcome' is in tasks)
    pids = pat["patient_id"].tolist()
    folds = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id").loc[pids, "fold"].to_numpy()
    inner = pd.read_csv(SPLITS / "inner_folds.csv")

    rec = select_recordings(0)
    if not full:  # smoke: never read audio of more than the <=20 smoke patients
        rec = rec[rec["patient_id"].isin(pids)]
    from heart_murmur.methods.features.audio_cleaning import AudioConfig

    from heart_murmur.methods.features.ast_embeddings import EmbConfig

    feats = cfg.get("features", "ast")  # "ast" (default) | "cycle" | "ast+cycle" (D29) | "cnn" | "cnn+ast" (D31)
    if feats not in ("ast", "cycle", "ast+cycle", "cnn", "cnn+ast"):
        raise SystemExit(f"unknown features: {feats}")
    keys = []
    if "ast" in feats:
        enc = cfg.get("encoder", "ast")
        ecfg = EmbConfig(encoder=enc, encoder_fs=8000) if enc.startswith("panns_cnn14_8k") else EmbConfig()
        # encoder_band_hi (D43): upper edge of the encoder-input filter; 750 Hz everywhere before D43
        acfg_e = AudioConfig(alignment=cfg.get("alignment", "s1"), band_hi=cfg.get("encoder_band_hi", 750.0))
        meta, emb, counts, key_e = load_emb(rec, acfg=acfg_e, cfg=ecfg,
                                            threads=cfg.get("threads", 8))
        rec_emb = recording_embeddings(meta, emb, counts)
        keys.append(key_e)
    if "cycle" in feats:
        from heart_murmur.methods.features.heartbeat_cycle_features import CycleConfig, load_or_build as load_cycle

        if cfg.get("cycle_segmentation") == "trained":
            # D43: cycle features from the heartbeat finder trained on the experts' marks (D42), cross-fitted
            # per partition by code/analysis/trained_heartbeat_finder.py (no child segmented by a finder that saw it)
            from heart_murmur.support.paths_and_helpers import INTERIM, SPLIT_TAG as split_tag

            base = INTERIM / "cycle" / f"cycle_trained_{split_tag or 'primary'}"
            cmeta = pd.read_csv(base.with_suffix(".meta.csv"))
            cX = np.load(base.with_suffix(".npz"))["X"]
            key_c = f"cycle_trained_{split_tag or 'primary'}"
        else:
            cmeta, cX, key_c = load_cycle(rec, CycleConfig(segmentation=cfg.get("cycle_segmentation", "expert")),
                                          workers=cfg.get("cycle_workers", 2))
        keys.append(key_c)
        say(f"cycle features: dim={cX.shape[1]} recordings_without_beats={int((cmeta['n_beats'] == 0).sum())}")
        if feats == "cycle":
            meta, rec_emb = cmeta, cX
        else:  # concatenate per recording, matched by recording_id
            pos = pd.Series(np.arange(len(cmeta)), index=cmeta["recording_id"])
            rec_emb = np.concatenate([rec_emb, cX[pos.loc[meta["recording_id"]].to_numpy()]], axis=1).astype("float32")
    fold_X = None  # D31: per-outer-fold inputs (CNN trained without that fold's children)
    if "cnn" in feats:
        from heart_murmur.methods.features.small_cnn import CNNConfig, fold_embeddings

        # D43: optional ensemble of small CNNs trained from different random starts, their embeddings side by
        # side, with a longer early-stopping patience. Defaults (one seed, patience 5, 30 epochs) = D31 exactly.
        Es = []
        for seed in cfg.get("cnn_seeds", [0]):
            ccfg = CNNConfig(seed=seed, patience=cfg.get("cnn_patience", 5), max_epochs=cfg.get("cnn_max_epochs", 30))
            nmeta, E_s, key_n = fold_embeddings(rec, ccfg, log=say)
            Es.append(E_s)
            keys.append(key_n)
        E = np.concatenate(Es, axis=2)
        base_meta = meta if "ast" in feats else nmeta
        pos = pd.Series(np.arange(len(nmeta)), index=nmeta["recording_id"])
        rows_n = pos.loc[base_meta["recording_id"]].to_numpy()
        keep = base_meta["patient_id"].isin(pids).to_numpy()
        fold_X = {}
        for k_ in range(E.shape[0]):
            r_k = E[k_][rows_n] if feats == "cnn" else np.concatenate([rec_emb, E[k_][rows_n]], axis=1).astype("float32")
            fold_X[k_], M = patient_tensors(base_meta[keep].reset_index(drop=True), r_k[keep], pids)
        meta, rec_emb = base_meta, (E[0][rows_n] if feats == "cnn" else rec_emb)
    key = "+".join(keys)
    keep = meta["patient_id"].isin(pids).to_numpy()
    meta, rec_emb = meta[keep].reset_index(drop=True), rec_emb[keep]
    X, M = patient_tensors(meta, rec_emb, pids)
    if fold_X is not None:
        X = fold_X[0]  # shape for logging; every fold uses its own fold_X[k] below
    T = targets(pat, cfg["formulation"])
    tasks = cfg.get("tasks", TASKS)
    classes = CLASSES_A if cfg["formulation"] == "A" else CLASSES_B
    task_sizes = {"presence": len(PRESENCE_CLASSES), **{t: len(classes[t]) for t in tasks}}
    if not cfg.get("presence_head", True):
        task_sizes.pop("presence")
    say(f"mode={mode} patients={len(pids)} emb_cache={key} X={X.shape} tasks={list(task_sizes)}")

    rows, seed_rows = [], []
    for k in sorted(set(folds)):
        tr, va, te, tr_all = split_indices(folds, pids, inner, k, cfg.get("val_inner_fold", 0))
        if len(va) == 0 or len(tr) == 0:
            continue
        probs = []
        if fold_X is not None:
            X = fold_X[int(k)]  # D31: embeddings from the CNN trained without fold k's children
        for s in cfg["seeds"]:
            # Per-feature standardisation fitted on the patients each model is trained on (D20).
            X_tr = zscore_inputs(X, M, tr) if cfg.get("input_norm", "zscore") == "zscore" else X
            net, ep = train_one(cfg, X_tr, M, T, tr, va, task_sizes, seed=s)
            X_used = X_tr
            refit = cfg.get("refit_on_all_training", True)
            if refit and ep > 0:
                X_used = zscore_inputs(X, M, tr_all) if cfg.get("input_norm", "zscore") == "zscore" else X
                net = refit_fixed_epochs(cfg, X_used, M, T, tr_all, task_sizes, s, ep)
            probs.append(predict(net, X_used, M, te))
            for t_ in tasks:  # per-seed predictions, for seed mean +- SD
                for j, i in enumerate(te):
                    seed_rows.append({"patient_id": pids[i], "fold": int(k), "seed": s, "task": t_,
                                      "y_pred": classes[t_][int(probs[-1][t_][j].argmax())]})
            say(f"fold={k} seed={s} n_train={len(tr)} n_val={len(va)} n_test={len(te)} best_epoch={ep} refit_n={len(tr_all) if refit else len(tr)}")
        ens = {key_: np.mean([p[key_] for p in probs], 0) for key_ in probs[0]}  # pre-declared seed ensemble
        for j, i in enumerate(te):
            r = {"patient_id": pids[i], "fold": int(k)}
            if "presence" in task_sizes:
                r["presence_pred"] = PRESENCE_CLASSES[int(ens["presence"][j].argmax())]
                r["presence_true"] = pat.loc[i, "Murmur"]
            for t in tasks:
                r[f"{t}_pred"] = classes[t][int(ens[t][j].argmax())]
                for c, pv in zip(classes[t], ens[t][j]):
                    r[f"{t}_p_{c}"] = float(pv)
            if "location" in ens:
                r["location_pred"] = SPOTS[int(ens["location"][j].argmax())]
            r["attention_argmax"] = SPOTS[int(ens["attention"][j].argmax())] if cfg["pooling"] == "attention" else None
            for s_i, s_name in enumerate(SPOTS):
                r[f"att_{s_name}"] = float(ens["attention"][j][s_i])
            if "audible" in ens:
                pa = ens["audible"][j] * M[i]  # unrecorded spots count as not heard
                for s_i, s_name in enumerate(SPOTS):
                    r[f"aud_p_{s_name}"] = float(pa[s_i])
                r["audibility_argmax"] = SPOTS[int(pa.argmax())]
                if "grading" in tasks:  # D30 secondary readout: CirCor grade definition
                    g, gc = ens["grading"][j], classes["grading"]
                    if gc[int(g.argmax())] == NORMAL:
                        r["grading_rule_pred"] = NORMAL
                    elif int((pa > 0.5).sum()) < len(SPOTS):
                        r["grading_rule_pred"] = "Soft"
                    else:
                        r["grading_rule_pred"] = "Soft" if g[gc.index("Soft")] >= g[gc.index("Loud")] else "Loud"
            rows.append(r)
    wide = pd.DataFrame(rows)
    wide.to_csv(out_dir / "predictions_wide.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(out_dir / "predictions_per_seed.csv", index=False)

    # Long table in the same format as the baseline, eligible patients only.
    long = []
    for t in tasks:
        lab = pat.set_index("patient_id")[f"y_{t}_{cfg['formulation']}"]
        w = wide[wide["patient_id"].map(lab).notna()]
        pred = w[f"{t}_pred"]
        long.append(pd.DataFrame({"patient_id": w["patient_id"], "task": t, "fold": w["fold"],
                                  "y_true": w["patient_id"].map(lab), "y_pred": pred}))
    preds = pd.concat(long, ignore_index=True) if long else pd.DataFrame()
    preds.to_csv(out_dir / "predictions.csv", index=False)
    preds_b2a = None
    if cfg["formulation"] == "B" and "presence" in task_sizes:
        # B->A (declared in evaluation_protocol.md): a patient gets the attribute class only if the
        # presence head says Present; Absent or Unknown predictions map to Normal. Scored on the
        # Formulation-A eligible patients with A labels, and kept in a separate file.
        b2a = []
        for t in tasks:
            labA = pat.set_index("patient_id")[f"y_{t}_A"]
            w = wide[wide["patient_id"].map(labA).notna()]
            yp = np.where(w["presence_pred"] == "Present", w[f"{t}_pred"], NORMAL)
            b2a.append(pd.DataFrame({"patient_id": w["patient_id"], "task": t, "fold": w["fold"],
                                     "y_true": w["patient_id"].map(labA), "y_pred": yp}))
        preds_b2a = pd.concat(b2a, ignore_index=True)
        preds_b2a.to_csv(out_dir / "predictions_BtoA.csv", index=False)
    (out_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "mode": mode}))
    (out_dir / "manifest.json").write_text(json.dumps({"run_id": run_id, "mode": mode, "authorization": ("user-authorized (class project)" if args.user_authorized else "isef-forms-signed" if args.i_confirm_isef_forms_signed else "none"), "dataset": DATASET_NAME, "split_tag": SPLIT_TAG or "primary", "git_commit": git_commit(), "src_dirty": git_dirty(), "code_hash": code_hash(),
                                                       "embedding_cache": key, "n_patients": len(pids),
                                                       "created": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    if full:
        metrics = evaluate_predictions(preds, classes)
        if preds_b2a is not None:
            metrics = {"formulation_B_conditional": metrics,
                       "B_to_A": evaluate_predictions(preds_b2a, CLASSES_A)}
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        flat = metrics.get("B_to_A", metrics)  # B runs nest their metrics one level deeper
        say(json.dumps({t: m.get("ums") for t, m in flat.items()}))
    else:
        (out_dir / "metrics.json").write_text(json.dumps({"mode": "prep-smoke", "note":
            "Preparation mode: smoke test on <=20 patients. No research metrics computed."}, indent=2))
        say(f"smoke test OK: {len(wide)} patients predicted; no metrics computed (prep mode)")
    logf.close()


if __name__ == "__main__":
    main()
