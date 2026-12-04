"""(Claude, overnight run) Tier 2 and the nested search procedure of D46.

Tier 2 = levels computed from saved probabilities, no refit:
  calibration : one temperature per (cell, task, outer fold), fitted on that fold's pooled inner out-of-fold
                probabilities (class-balanced log loss, grid of 41 temperatures 0.1-10); applied before any tau or vote
  total tau   : score_c = log p_c + (1 - tau) log pi_c, pi = class frequencies of the outer-training children.
                Balanced weights / equal priors already remove the prior once, so tau = 1 is the cell as fitted;
                tau = 0 puts the prior back; tau = 1.5 over-corrects. tau in {0, 0.5, 1, 1.5}.
  gate        : none | soft (P(Normal) replaced by the same cell's presence model's P(no murmur); murmur classes
                renormalised) | hard (Normal if P(murmur) < 0.5, else the best murmur class)
  vote        : soft vote = mean of calibrated probabilities of the four C-simple families (l2lr, l1lr, plslr,
                pcalda) on the same front end and reduction
  fusion      : per-spot cells: mean of the 4 spots' probabilities ("mean") or of their logs ("geo"), then the
                fused probabilities are calibrated like any cell (audit 0: fusion happens before calibration)

The procedure, per task and outer fold k (outer-test labels never enter):
  1. score every candidate (cell x Tier-2 level) by pooled inner out-of-fold UMS over the fixed class list;
  2. shortlist the top 20; re-score them on 2 extra inner repeats (new inner splits of the same outer-training
     children; every member cell is refitted there); final inner score = mean over the 3 inner runs;
  3. pick the best; ties -> fewest features, then simplest family, then simplest Tier-2 level (tie counts logged);
  4. its outer-test predictions for fold k enter the nested estimate.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as md  # noqa: E402
from common import CLASSES, MAIN, TASKS  # noqa: E402

TAUS = [1.0, 0.5, 0.0, 1.5]          # tau = 1 (as fitted) first: simplest
GATES = ["none", "soft", "hard"]
TEMPS = np.exp(np.linspace(np.log(0.1), np.log(10), 41))
VOTE_MEMBERS = ["l2lr", "l1lr", "plslr", "pcalda"]


def load_cell(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    d = {k: z[k] for k in z.files if k != "meta"}
    return meta, d


def front_key(cell):
    keys = ["seg", "clean", "layout", "agg", "family", "spot", "reduce", "imb", "aug", "ens"]
    return json.dumps({k: cell.get(k) for k in keys}, sort_keys=True)


def fit_temperature(logp, y):
    """Temperature minimising class-balanced log loss of softmax(logp / T) on (inner OOF) rows."""
    w = md.balanced_weights(y)
    best, bt = np.inf, 1.0
    for T in TEMPS:
        lp = log_softmax(logp / T, axis=1)
        loss = -np.sum(w * lp[np.arange(len(y)), y]) / w.sum()
        if loss < best - 1e-12:
            best, bt = loss, T
    return bt


def crossfit_temperature(logp, y, parts):
    """Per-row temperatures: rows of inner fold j get the temperature fitted on the other inner folds' rows."""
    T = np.ones((len(y), 1))
    for j in np.unique(parts):
        m = parts == j
        T[m] = fit_temperature(logp[~m], y[~m])
    return T


def safe_log(p):
    return np.log(np.clip(p, 1e-12, 1.0))


class Candidate:
    """A Tier-1 cell (or a vote of cells) plus Tier-2 levels. Stores per-fold inner and outer score matrices."""

    def __init__(self, name, members, fusion, tau, gate, nfeat, family_rank, tier2_rank):
        self.name, self.members, self.fusion, self.tau, self.gate = name, members, fusion, tau, gate
        self.nfeat, self.family_rank, self.tier2_rank = nfeat, family_rank, tier2_rank

    def key(self):
        return (self.nfeat, self.family_rank, self.tier2_rank, self.name)


def member_logp(arr, fusion):
    """arr: (..., K) or (..., 4, K) probabilities -> log probabilities after spot fusion."""
    if arr.ndim == 3 and arr.shape[-2] == 4 and fusion is not None:
        if fusion == "mean":
            return safe_log(arr.mean(-2))
        return log_softmax(safe_log(arr).mean(-2), axis=-1)
    return safe_log(arr)


def transform(logps, temps, y_train, n_classes, tau, gate, gate_logp=None, gate_temp=None, prior=None):
    """Calibrate each member, vote, apply tau and the gate. Returns class scores (argmax = prediction)."""
    probs = [softmax(lp / T, axis=1) for lp, T in zip(logps, temps)]
    p = np.mean(probs, axis=0)
    s = safe_log(p)
    if tau != 1.0:
        s = s + (1.0 - tau) * safe_log(prior)
    if gate == "none" or gate_logp is None:
        return s
    pg = softmax(gate_logp / gate_temp, axis=1)          # [P(no murmur), P(murmur)]
    murmur = log_softmax(s[:, 1:], axis=1)
    if gate == "soft":
        out = np.empty_like(s)
        out[:, 0] = safe_log(pg[:, 0])
        out[:, 1:] = safe_log(pg[:, 1:2]) + murmur
        return out
    out = np.full_like(s, -1e9)
    is_m = pg[:, 1] >= 0.5
    out[~is_m, 0] = 0.0
    out[is_m, 1:] = murmur[is_m]
    return out


def ums_fixed(y, pred, K):
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(K)]))


class Procedure:
    """Holds all cells of one (partition, label mode) and evaluates every candidate per task and outer fold."""

    def __init__(self, cell_paths, folds, labels):
        self.folds, self.labels = folds, labels
        self.cells = {}
        for p in cell_paths:
            meta, d = load_cell(p)
            cid = os.path.basename(p).replace(".npz", "")
            # audit 0: any failure row (crash, all grid points non-converged, non-converged refit) excludes that
            # task of the cell from the procedure, by rule
            ok_tasks = {t for t in TASKS + ["presence"] if not any(f["task"] == t for f in meta["failures"])}
            self.cells[cid] = {"meta": meta, "d": d, "ok": ok_tasks}
        self._cache = {}

    def _calibrated(self, cid, task, k, fusion, repeat, inner_override, want_test, y_task):
        """Member log-probabilities and temperatures (cross-fitted for inner rows, full for test), cached: they are
        the same for every tau / gate / vote candidate that uses this member (speed only; same numbers)."""
        key = (cid, task, k, fusion, repeat, inner_override is not None, want_test)
        if key not in self._cache:
            tr = np.flatnonzero((self.folds.outer != k) & (y_task >= 0))
            te = np.flatnonzero(self.folds.outer == k)
            parts = self.folds.inner_split(k, repeat)[tr]
            oof, test = self._member_arrays(cid, task, k, inner_override)
            lin = member_logp(oof[tr], fusion)
            out = {"lin": lin, "T_in": crossfit_temperature(lin, y_task[tr], parts)}
            if want_test:
                out["lte"] = member_logp(test[te], fusion)
                out["T_te"] = fit_temperature(lin, y_task[tr])
            if len(self._cache) > 200000:
                self._cache.clear()
            self._cache[key] = out
        return self._cache[key]

    def candidates(self, task):
        out = []
        byfront = {}
        for cid, c in self.cells.items():
            if task not in c["ok"]:
                continue
            cell = c["meta"]["cell"]
            nf = int(np.median(c["d"][f"{task}__nfeat"]))
            fr = md.FAMILY_RANK.index(cell["clf"]) if cell["clf"] in md.FAMILY_RANK else -1  # csimple = -1
            fusions = ["mean", "geo"] if cell.get("spot") == "perspot" else [None]
            gates = GATES if (task != "presence" and "presence" in c["ok"]) else ["none"]
            for fu in fusions:
                for ti, tau in enumerate(TAUS):
                    for gi, gate in enumerate(gates):
                        name = f"{cid}|{fu}|tau{tau}|{gate}"
                        out.append(Candidate(name, [cid], fu, tau, gate, nf, fr, (gi, ti, 0 if fu in (None, "mean") else 1)))
            if cell["clf"] in VOTE_MEMBERS and cell.get("spot") != "perspot":
                byfront.setdefault(front_key(cell), {})[cell["clf"]] = cid
        for fk, members in byfront.items():
            if len(members) == len(VOTE_MEMBERS):
                mids = [members[m] for m in VOTE_MEMBERS]
                nf = int(np.median([np.median(self.cells[m]["d"][f"{task}__nfeat"]) for m in mids]))
                gates = GATES if (task != "presence" and all("presence" in self.cells[m]["ok"] for m in mids)) else ["none"]
                for ti, tau in enumerate(TAUS):
                    for gi, gate in enumerate(gates):
                        out.append(Candidate(f"vote[{','.join(mids)}]|None|tau{tau}|{gate}", mids, None, tau, gate,
                                             nf, len(md.FAMILY_RANK), (gi, ti, 2)))
        return out

    def _member_arrays(self, cid, task, k, inner_override=None):
        """(inner OOF probs on the outer-training rows, outer-test probs) for member cell cid."""
        d = self.cells[cid]["d"]
        if inner_override is not None:
            return inner_override[(cid, task, k)]
        return d[f"{task}__oof"][k], d[f"{task}__test"]

    def evaluate(self, cand, task, k, inner_override=None, want_test=True, repeat=0):
        """Inner score and (optionally) outer-test predictions of a candidate for task, fold k. Temperatures for the
        inner score are cross-fitted over the inner folds (audit 0); the outer test uses the temperature fitted
        on all inner out-of-fold rows."""
        y = self.labels[task]
        parts = self.folds.inner_split(k, repeat)[(self.folds.outer != k) & (y >= 0)]
        K = len(CLASSES[task])
        tr = np.flatnonzero((self.folds.outer != k) & (y >= 0))
        te = np.flatnonzero(self.folds.outer == k)
        prior = np.bincount(y[tr], minlength=K) / len(tr)
        lps_in, lps_te, temps, temps_te = [], [], [], []
        for cid in cand.members:
            c = self._calibrated(cid, task, k, cand.fusion, repeat, inner_override, want_test, y)
            lps_in.append(c["lin"])
            temps.append(c["T_in"])
            if want_test:
                lps_te.append(c["lte"])
                temps_te.append(c["T_te"])
        g_in = g_te = gT = None
        if cand.gate != "none":
            glps_in, glps_te, gts, gts_te = [], [], [], []
            yp = self.labels["presence"]
            for cid in cand.members:
                # the gate's rows are the TASK's outer-training rows (presence is labelled wherever the task is)
                c = self._calibrated(cid, "presence", k, cand.fusion, repeat, inner_override, want_test, yp)
                pr_rows = np.flatnonzero((self.folds.outer != k) & (yp >= 0))
                sel = np.searchsorted(pr_rows, tr)
                gts.append(c["T_in"][sel])
                glps_in.append(c["lin"][sel])
                if want_test:
                    glps_te.append(c["lte"])
                    gts_te.append(c["T_te"])
            g_in = safe_log(np.mean([softmax(a / t, axis=1) for a, t in zip(glps_in, gts)], 0))
            gT = 1.0
            if want_test:
                g_te = safe_log(np.mean([softmax(a / t, axis=1) for a, t in zip(glps_te, gts_te)], 0))
        s_in = transform(lps_in, temps, y[tr], K, cand.tau, cand.gate, g_in, gT, prior)
        score = ums_fixed(y[tr], s_in.argmax(1), K)
        if not want_test:
            return score, None
        s_te = transform(lps_te, temps_te, y[tr], K, cand.tau, cand.gate, g_te, gT, prior)
        return score, (te, s_te.argmax(1))


def select(proc, task, k, rescore=None, shortlist=20):
    """Steps 1-3 of the procedure for one task and outer fold. rescore(cands, task, k) -> {name: [score_rep1,
    score_rep2]} re-scores shortlisted candidates on the 2 extra inner repeats (None = single inner run)."""
    cands = proc.candidates(task)
    scored = [(proc.evaluate(c, task, k, want_test=False)[0], c) for c in cands]
    scored.sort(key=lambda t: (-t[0], t[1].key()))
    short = scored[:shortlist]
    final = {c.name: s for s, c in short}
    if rescore is not None:
        extra = rescore([c for _, c in short], task, k)
        final = {c.name: np.mean([s] + list(extra[c.name])) for s, c in short}
    best_score = max(final.values())
    tied = [c for _, c in short if np.isclose(final[c.name], best_score, rtol=0, atol=1e-12)]
    winner = min(tied, key=lambda c: c.key())
    return winner, {"inner_first_run": dict((c.name, s) for s, c in short), "final": final,
                    "n_candidates": len(cands), "ties": len(tied) - 1, "best_inner": best_score}


def nested_predictions(proc, tasks=TASKS, rescore=None):
    """The headline: per task, each outer fold's own winner predicts that fold's test children."""
    preds, log = {}, []
    for task in tasks:
        y = proc.labels[task]
        pred = np.full(len(y), -1)
        for k in range(5):
            win, info = select(proc, task, k, rescore)
            _, (te, p) = proc.evaluate(win, task, k)
            pred[te] = p
            log.append({"task": task, "fold": k, "winner": win.name, "inner": info["best_inner"],
                        "ties": info["ties"], "n_candidates": info["n_candidates"]})
        preds[task] = pred
    return preds, pd.DataFrame(log)


def all_candidate_outer(proc, tasks=TASKS):
    """Outer predictions of every candidate as a FIXED configuration (the same in every fold): the non-nested view
    (specification curve, best cell, winner's curse). Never used for selection."""
    out = {}
    for task in tasks:
        y = proc.labels[task]
        for c in proc.candidates(task):
            pred = np.full(len(y), -1)
            for k in range(5):
                _, (te, p) = proc.evaluate(c, task, k)
                pred[te] = p
            out[(task, c.name)] = pred
    return out


def main_score(preds, labels, tasks=MAIN):
    vals = {}
    for t in tasks:
        y = labels[t]
        m = y >= 0
        vals[t] = ums_fixed(y[m], preds[t][m], len(CLASSES[t]))
    return float(np.mean([vals[t] for t in tasks])), vals


# ------------------------------------------------------------------------------------------- bootstrap
class StratifiedChildBootstrap:
    """Protocol section 5: resample children (group_id) within the true class of each child's first record,
    one seed-0 resample matrix per task (2,000 draws), shared by every comparison."""

    def __init__(self, labels, groups, tasks=TASKS, n_boot=2000, seed=0):
        self.rows = {}
        for t in tasks:
            y = labels[t]
            lab = np.flatnonzero(y >= 0)
            g = groups[lab]
            uniq, first, inv = np.unique(g, return_index=True, return_inverse=True)
            members = [lab[inv == i] for i in range(len(uniq))]
            yfirst = y[lab][first]
            strata = [np.flatnonzero(yfirst == c) for c in np.unique(yfirst)]
            rng = np.random.default_rng(seed)
            draws = []
            for _ in range(n_boot):
                pick = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
                draws.append(np.concatenate([members[i] for i in pick]))
            self.rows[t] = draws
        self.n_boot = n_boot

    @classmethod
    def shared(cls, labels, groups, tasks=TASKS, n_boot=2000, seed=0):
        """Sensitivity version (D46 amendment 1): ONE child-level resample per draw, shared by every task, stratified
        on murmur presence of the child's first record; each task keeps its labelled rows of the drawn children."""
        self = cls.__new__(cls)
        pres = labels["presence"]
        uniq, first, inv = np.unique(groups, return_index=True, return_inverse=True)
        members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
        strat = pres[first]
        strata = [np.flatnonzero(strat == c) for c in np.unique(strat)]
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            pick = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
            draws.append(np.concatenate([members[i] for i in pick]))
        self.rows = {t: [d[labels[t][d] >= 0] for d in draws] for t in tasks}
        self.n_boot = n_boot
        return self

    def diff(self, pred_a, pred_b, labels, tasks=MAIN, alphas=(0.05, 0.10)):
        """Main-score difference A - B with percentile intervals (95% and 90%)."""
        point = main_score(pred_a, labels, tasks)[0] - main_score(pred_b, labels, tasks)[0]
        d = np.zeros(self.n_boot)
        for t in tasks:
            y, K = labels[t], len(CLASSES[t])
            for b, rows in enumerate(self.rows[t]):
                d[b] += (ums_fixed(y[rows], pred_a[t][rows], K) - ums_fixed(y[rows], pred_b[t][rows], K)) / len(tasks)
        out = {"diff": float(point), "n_boot": self.n_boot}
        for a in alphas:
            lo, hi = np.quantile(d, [a / 2, 1 - a / 2])
            out[f"ci{int(round((1 - a) * 100))}"] = [float(lo), float(hi)]
        return out


def effective_number(correct):
    """Effective number of independent configurations from the correlation of per-child correctness
    (rows = configurations). Li & Ji (2005) eigenvalue rule and Nyholt (2004)."""
    C = np.corrcoef(correct.astype(float))
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    lam = np.round(np.clip(np.linalg.eigvalsh(C), 0, None), 8)   # audit 0: duplicates give exact integers
    M = len(lam)
    li_ji = float(np.sum((lam >= 1).astype(float) + (lam - np.floor(lam))))
    nyholt = float(1 + (M - 1) * (1 - np.var(lam, ddof=1) / M)) if M > 1 else 1.0
    return {"n_configs": M, "li_ji": li_ji, "nyholt": nyholt}
