"""Leakage tests.

Each test fails if information from the outer test fold (patients, labels or features) can reach
training, normalisation, class weighting or model selection.
Data-dependent tests skip automatically if data/processed or data/splits do not exist yet.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from heart_murmur.support.data.labels import CLASSES_A, TASKS
from heart_murmur.methods.models import baseline_b0_random_forest as LF
from heart_murmur.support.paths_and_helpers import PROCESSED, SPLITS, SPOTS

HAVE_SPLITS = (SPLITS / "outer_folds.csv").exists() and (PROCESSED / "patients.csv").exists()
needs_data = pytest.mark.skipif(not HAVE_SPLITS, reason="run heart_murmur.support.data.make_patients and heart_murmur.support.data.splits first")


# ----------------------------------------------------------------------------- split integrity
@needs_data
def test_every_patient_has_exactly_one_outer_fold():
    f = pd.read_csv(SPLITS / "outer_folds.csv")
    pat = pd.read_csv(PROCESSED / "patients.csv")
    assert f["patient_id"].is_unique
    assert set(f["patient_id"]) == set(pat["patient_id"])
    assert f["fold"].between(0, 4).all()


@needs_data
def test_no_child_in_two_outer_folds():
    f = pd.read_csv(SPLITS / "outer_folds.csv")
    assert (f.groupby("group_id")["fold"].nunique() == 1).all()


@needs_data
def test_additional_id_pairs_share_a_fold():
    pat = pd.read_csv(PROCESSED / "patients.csv")
    fold = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]
    pairs = pat[pat["Additional ID"].notna()]
    assert len(pairs) > 0
    for p, a in zip(pairs["patient_id"], pairs["Additional ID"]):
        a = int(float(a))
        if a in fold.index:
            assert fold[p] == fold[a], f"child {p}/{a} split across folds"


@needs_data
def test_recordings_follow_their_patient():
    rec = pd.read_csv(PROCESSED / "recordings.csv")
    fold = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]
    rec["fold"] = rec["patient_id"].map(fold)
    assert rec["fold"].notna().all()
    assert (rec.groupby("patient_id")["fold"].nunique() == 1).all()
    # recording ids are prefixed by their patient id, so a recording cannot belong to another patient
    assert (rec["recording_id"].str.split("_").str[0].astype(int) == rec["patient_id"]).all()


@needs_data
def test_inner_folds_live_inside_outer_training_and_are_grouped():
    outer = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    inner["outer_of_patient"] = inner["patient_id"].map(outer["fold"])
    assert (inner["outer_of_patient"] != inner["outer_fold"]).all(), "an inner fold contains outer-test patients"
    inner["group_id"] = inner["patient_id"].map(outer["group_id"])
    assert (inner.groupby(["outer_fold", "group_id"])["inner_fold"].nunique() == 1).all()
    for k, g in inner.groupby("outer_fold"):
        assert set(g["patient_id"]) == set(outer.index[outer["fold"] != k])


@needs_data
def test_every_class_present_in_every_four_spot_test_fold():
    pat = pd.read_csv(PROCESSED / "patients.csv")
    fold = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")["fold"]
    four = pat[pat["has_all_four_spots"]].copy()
    four["fold"] = four["patient_id"].map(fold)
    for t in TASKS:
        for c in CLASSES_A[t]:
            n = four[four[f"y_{t}_A"] == c].groupby("fold").size().reindex(range(5), fill_value=0)
            assert (n > 0).all(), f"{t}/{c} missing from a test fold: {n.to_dict()}"


# ----------------------------------------------------------------------------- labels
@needs_data
def test_missing_labels_are_not_normal():
    pat = pd.read_csv(PROCESSED / "patients.csv")
    for t in TASKS:
        normal = pat[pat[f"y_{t}_A"] == "Normal"]
        assert (normal["Murmur"] == "Absent").all(), "only Murmur=Absent may be Normal"
        unk = pat[pat["Murmur"] == "Unknown"]
        assert unk[f"y_{t}_A"].isna().all(), "Unknown murmur status must be ineligible, not Normal"
        assert pat[f"y_{t}_B"].dropna().isin(CLASSES_A[t][1:]).all()


@needs_data
def test_no_label_columns_in_feature_inputs():
    """Feature extractors take only audio/segmentation paths; label metadata must never be inputs."""
    import inspect

    from heart_murmur.methods.features import ast_embeddings as embeddings, mfcc_features as mfcc

    for fn in (mfcc._one, embeddings.windows_for):
        src = inspect.getsource(fn)
        for banned in ["Murmur", "Systolic", "Most audible", "Outcome", "y_"]:
            assert banned not in src, f"{fn.__name__} references label field {banned!r}"


# ----------------------------------------------------------------------------- baseline invariance
def _synthetic(n_pat=40, seed=0):
    rng = np.random.default_rng(seed)
    rows, mats = [], []
    for p in range(n_pat):
        for s in SPOTS:
            rows.append({"patient_id": p, "recording_id": f"{p}_{s}", "location": s, "repeat_index": 0})
            mats.append(rng.normal(size=(6, 300)).astype("float32"))
    meta = pd.DataFrame(rows)
    classes = CLASSES_A["grading"]
    labels = pd.Series(rng.choice(classes, n_pat, p=[0.6, 0.2, 0.2]), index=range(n_pat))
    return meta, np.stack(mats), labels, classes


def test_late_fusion_rejects_overlap():
    meta, mats, labels, classes = _synthetic()
    with pytest.raises(AssertionError):
        LF.fit_and_predict(meta, mats, labels, range(0, 30), range(25, 40), classes, LF.SpotModelConfig("rf", 2))


def test_late_fusion_ignores_test_labels_and_test_features_of_others():
    meta, mats, labels, classes = _synthetic()
    train, test = list(range(30)), list(range(30, 40))
    cfg = LF.SpotModelConfig("rf", 2, seed=0)
    a = LF.fit_and_predict(meta, mats, labels, train, test, classes, cfg)
    labels2 = labels.copy()
    labels2.loc[test] = "Loud"                                      # change every test label
    mats2 = mats.copy()
    other = meta["patient_id"].isin(test[1:]).to_numpy()
    mats2[other] = 999.0                                           # corrupt features of other test patients
    b = LF.fit_and_predict(meta, mats2, labels2, train, test, classes, cfg)
    first = a["patient_id"] == test[0]
    np.testing.assert_allclose(a.loc[first, classes].to_numpy(), b.loc[first, classes].to_numpy())


def test_model_selection_ignores_outer_test_labels():
    meta, mats, labels, classes = _synthetic(n_pat=40)
    train = list(range(32))
    inner = pd.DataFrame({"outer_fold": 0, "inner_fold": [p % 2 for p in train], "patient_id": train})
    grid = [LF.SpotModelConfig("rf", n, 0) for n in (2, 3)]
    best1, s1 = LF.select_config(meta, mats, labels, train, inner, classes, "grading", grid)
    labels2 = labels.copy()
    labels2.loc[32:] = "Soft"
    best2, s2 = LF.select_config(meta, mats, labels2, train, inner, classes, "grading", grid)
    assert best1 == best2 and s1 == s2


def test_grading_fusion_is_max_severity_and_nominal_normal_needs_all_spots():
    classes = CLASSES_A["grading"]
    sp = pd.DataFrame({"patient_id": [1, 1, 1, 1], "Normal": [.9, .9, .2, .9], "Soft": [.05, .05, .7, .05],
                       "Loud": [.05, .05, .1, .05]})
    assert LF.fuse(sp, classes, "grading")[1] == "Soft"
    sp2 = sp.copy()
    sp2.loc[3, ["Normal", "Loud"]] = [.1, .85]
    assert LF.fuse(sp2, classes, "grading")[1] == "Loud"
    sh = CLASSES_A["shape"]
    s = pd.DataFrame({"patient_id": [2] * 4, "Normal": [.9, .9, .9, .3], "Decrescendo": [.03, .03, .03, .45],
                      "Diamond": [.03, .03, .03, .05], "Plateau": [.04, .04, .04, .2]})
    assert LF.fuse(s, sh, "shape")[2] == "Decrescendo"
    s.loc[3, ["Normal", "Decrescendo"]] = [.6, .15]
    assert LF.fuse(s, sh, "shape")[2] == "Normal"


# ----------------------------------------------------------------------------- unified model invariance
def test_class_weights_use_training_labels_only():
    from heart_murmur.run.train_test_model_m import class_weights

    y = np.array([0, 0, 0, 1, 2, -1, 2, 2])
    tr = np.array([0, 1, 2, 3, 4])
    w1 = class_weights(y[tr], 3)
    y2 = y.copy()
    y2[5:] = 1
    assert torch.equal(w1, class_weights(y2[tr], 3))
    assert class_weights(np.array([0, 0, 1]), 3)[2] == 0  # class absent from training -> weight 0


def test_masked_loss_ignores_missing_labels():
    from heart_murmur.methods.models.model_m_attention import masked_ce

    logits = torch.randn(4, 3)
    t = torch.tensor([0, -1, 2, -1])
    full = masked_ce(logits, t)
    ref = torch.nn.functional.cross_entropy(logits[[0, 2]], torch.tensor([0, 2]))
    assert torch.allclose(full, ref)
    assert masked_ce(logits, torch.full((4,), -1)).item() == 0.0


def test_attention_never_weights_missing_spots():
    from heart_murmur.methods.models.model_m_attention import MultiSpotNet

    net = MultiSpotNet(16, {"presence": 3}, d=8).eval()
    X = torch.randn(2, 4, 16)
    M = torch.tensor([[True, False, True, True], [False, False, False, True]])
    out = net(X, M)
    assert torch.all(out["attention"][~M] < 1e-6)
    assert torch.allclose(out["attention"].sum(1), torch.ones(2))
    loc = torch.softmax(out["location"], -1)
    assert torch.all(loc[~M] < 1e-6)


def test_unified_training_ignores_test_patient_labels():
    from heart_murmur.run.train_test_model_m import predict, train_one

    rng = np.random.default_rng(0)
    P = 30
    X = rng.normal(size=(P, 4, 16)).astype("float32")
    M = np.ones((P, 4), dtype=bool)
    T = {"presence": rng.integers(0, 3, P), "grading": rng.integers(0, 3, P), "location": rng.integers(0, 4, P)}
    cfg = {"d": 8, "dropout": 0.1, "pooling": "attention", "location_aux": True, "location_weight": 0.5,
           "lr": 1e-2, "weight_decay": 0.0, "loss": "weighted_ce", "max_epochs": 5, "patience": 3, "batch_size": 8}
    tr, va, te = np.arange(0, 20), np.arange(20, 25), np.arange(25, 30)
    sizes = {"presence": 3, "grading": 3}
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    n1, _ = train_one(cfg, X, M, T, tr, va, sizes, seed=0)
    T2 = {k: v.copy() for k, v in T.items()}
    for k in T2:
        T2[k][te] = 0
    X2 = X.copy()
    X2[te[1:]] = 100.0
    n2, _ = train_one(cfg, X2, M, T2, tr, va, sizes, seed=0)
    p1, p2 = predict(n1, X, M, te[:1]), predict(n2, X, M, te[:1])
    torch.use_deterministic_algorithms(prev)
    np.testing.assert_allclose(p1["grading"], p2["grading"], rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------- caches
def test_feature_cache_key_changes_with_config():
    from heart_murmur.methods.features.audio_cleaning import AudioConfig
    from heart_murmur.methods.features.mfcc_features import MFCCConfig, cache_key

    ids = ["1_AV", "1_PV"]
    k0 = cache_key(ids, AudioConfig(), MFCCConfig())
    assert k0 != cache_key(ids, AudioConfig(band_hi=400.0), MFCCConfig())
    assert k0 != cache_key(ids, AudioConfig(), MFCCConfig(n_mels=64))
    assert k0 != cache_key(ids + ["2_AV"], AudioConfig(), MFCCConfig())
    assert k0 == cache_key(list(reversed(ids)), AudioConfig(), MFCCConfig())


def test_heard_at_spot_only_relabels_training_targets_of_murmur_patients():
    meta = pd.DataFrame({"patient_id": [1, 1, 2, 2], "location": ["AV", "MV", "AV", "MV"]})
    labels = pd.Series({1: "Loud", 2: "Normal"})
    heard = pd.Series({1: "MV", 2: float("nan")})
    y = LF.recording_labels(meta, labels, heard)
    assert list(y) == ["Normal", "Loud", "Normal", "Normal"]
    assert list(LF.recording_labels(meta, labels, None)) == ["Loud", "Loud", "Normal", "Normal"]


# ----------------------------------------------------------------------------- added after independent review 1
@needs_data
def test_unified_runner_split_indices_on_real_folds():
    """The exact function run_multispot.main() uses to build train/val/test (review issue 10)."""
    from heart_murmur.run.train_test_model_m import split_indices

    pat = pd.read_csv(PROCESSED / "patients.csv").sort_values("patient_id")
    pids = pat["patient_id"].tolist()
    outer = pd.read_csv(SPLITS / "outer_folds.csv").set_index("patient_id")
    folds = outer.loc[pids, "fold"].to_numpy()
    groups = outer.loc[pids, "group_id"].to_numpy()
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    for k in range(5):
        tr, va, te, tr_all = split_indices(folds, pids, inner, k, 0)
        assert len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0 and len(set(tr) & set(va)) == 0
        assert set(tr) | set(va) == set(tr_all)
        assert set(groups[te]).isdisjoint(set(groups[tr_all]))
        assert set(groups[va]).isdisjoint(set(groups[tr]))
        assert 0.15 < len(va) / len(tr_all) < 0.35


@needs_data
def test_baseline_selection_rejects_whole_inner_table():
    """Review issue 2: passing inner folds of every outer fold must fail loudly."""
    meta, mats, labels, classes = _synthetic(n_pat=40)
    inner = pd.read_csv(SPLITS / "inner_folds.csv")
    with pytest.raises(AssertionError):
        LF.select_config(meta, mats, labels, list(range(32)), inner, classes, "grading",
                         [LF.SpotModelConfig("rf", 2, 0)])


@needs_data
def test_baseline_runner_passes_only_current_outer_fold():
    src = Path(__file__).resolve().parents[1].joinpath("src/heart_murmur/run/train_test_baseline_b0.py").read_text()
    assert 'inner[inner["outer_fold"] == k]' in src


def test_runners_compile_without_syntax_warnings():
    """Review issue 1: a missing '+' made a str call a str. Compile with warnings as errors."""
    import py_compile
    import warnings

    root = Path(__file__).resolve().parents[1] / "src" / "heart_murmur"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f in root.rglob("*.py"):
            py_compile.compile(str(f), doraise=True)


def test_group_bootstrap_keeps_children_together():
    from heart_murmur.support.evaluation import metrics as M

    rng = np.random.default_rng(0)
    y = np.array(["a", "a", "b", "b", "a", "b"], dtype=object)
    groups = np.array([1, 1, 2, 2, 3, 4])
    for _ in range(50):
        idx = M._group_stratified_indices(y, groups, rng)
        picked = groups[idx]
        for g in (1, 2):  # a two-record child is drawn as a pair, never alone
            assert np.sum(picked == g) % 2 == 0


def test_class_weighted_baseline_weights_from_training_targets():
    w = LF.balanced_sample_weight(np.array(["Normal"] * 6 + ["Soft"] * 2))
    assert w[0] * 6 == pytest.approx(w[-1] * 2)


def test_audio_only_windows_use_no_annotation(tmp_path):
    from heart_murmur.methods.features.audio_cleaning import AudioConfig, windows_for_recording

    x = np.zeros(4000 * 10, dtype="float32")
    w = windows_for_recording(x, 4000, "this/file/does/not/exist.tsv", AudioConfig(alignment="none"))
    assert w[0] == (0, 12000) and len(w) == 8  # never opened the (missing) .tsv
    from heart_murmur.methods.features.mfcc_features import MFCCConfig, cache_key
    assert cache_key(["1_AV"], AudioConfig(alignment="none"), MFCCConfig()) != cache_key(["1_AV"], AudioConfig(), MFCCConfig())


def test_parallel_selection_equals_sequential():
    meta, mats, labels, classes = _synthetic(n_pat=32)
    train = list(range(28))
    inner = pd.DataFrame({"outer_fold": 0, "inner_fold": [p % 2 for p in train], "patient_id": train})
    grid = [LF.SpotModelConfig("rf", n, 0) for n in (2, 3)]
    a = LF.select_config(meta, mats, labels, train, inner, classes, "grading", grid, n_parallel=1)
    b = LF.select_config(meta, mats, labels, train, inner, classes, "grading", grid, n_parallel=2)
    assert a == b


def test_b1_logreg_scaler_is_fitted_inside_training():
    """B1's StandardScaler lives inside the estimator: test-fold embeddings cannot shift it."""
    rng = np.random.default_rng(0)
    meta = pd.DataFrame([{"patient_id": p, "recording_id": f"{p}_{s}", "location": s, "repeat_index": 0}
                         for p in range(30) for s in SPOTS])
    emb = rng.normal(size=(len(meta), 16)).astype("float32")
    classes = CLASSES_A["grading"]
    labels = pd.Series(rng.choice(classes, 30, p=[0.6, 0.2, 0.2]), index=range(30))
    cfg = LF.SpotModelConfig("logreg", 0, 0)
    a = LF.fit_and_predict(meta, emb, labels, range(24), range(24, 30), classes, cfg, class_weight="balanced")
    emb2 = emb.copy()
    emb2[meta["patient_id"].isin(range(25, 30)).to_numpy()] *= 1000
    b = LF.fit_and_predict(meta, emb2, labels, range(24), range(24, 30), classes, cfg, class_weight="balanced")
    first = a["patient_id"] == 24
    np.testing.assert_allclose(a.loc[first, classes].to_numpy(), b.loc[first, classes].to_numpy(), rtol=1e-6)


def test_compare_maps_formulation_b_runs_to_btoa(tmp_path):
    import yaml

    from heart_murmur.run import compare_models as run_compare

    d = tmp_path / "hb"
    d.mkdir()
    (d / "config.yaml").write_text(yaml.safe_dump({"name": "hb", "mode": "full", "formulation": "B"}))
    pd.DataFrame({"patient_id": [1], "task": ["grading"], "fold": [0], "y_true": ["Normal"], "y_pred": ["Normal"]}
                 ).to_csv(d / "predictions_BtoA.csv", index=False)
    name, df = run_compare.load_run(d)
    assert name == "hb_BtoA" and df["y_true"].iloc[0] == "Normal"


@needs_data
def test_compare_refuses_real_smoke_runs_even_with_allow_smoke():
    from heart_murmur.run import compare_models as run_compare
    from heart_murmur.support.paths_and_helpers import EXPERIMENTS

    smoke = sorted(EXPERIMENTS.glob("*_prep-smoke"))
    if not smoke:
        pytest.skip("no smoke runs present")
    with pytest.raises(SystemExit):
        run_compare.load_run(smoke[0], allow_smoke=True)


def test_input_zscore_uses_only_fit_patients():
    """D20: per-feature statistics must come from the training patients of the fold only."""
    from heart_murmur.run.train_test_model_m import zscore_inputs

    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 4, 5)).astype("float32")
    M = np.ones((10, 4), bool)
    M[3, 2] = False
    fit = np.arange(6)
    a = zscore_inputs(X, M, fit)
    X2 = X.copy()
    X2[6:] *= 1000  # change only non-fit (test) patients
    b = zscore_inputs(X2, M, fit)
    np.testing.assert_allclose(a[:6], b[:6], rtol=1e-6)
    assert np.all(a[3, 2] == 0)  # missing spot stays zero


def test_audibility_head_ignores_test_patient_labels():
    """D30: per-spot audibility targets of test patients must not influence training."""
    from heart_murmur.run.train_test_model_m import predict, train_one

    rng = np.random.default_rng(1)
    P = 30
    X = rng.normal(size=(P, 4, 16)).astype("float32")
    M = np.ones((P, 4), dtype=bool)
    T = {"presence": rng.integers(0, 3, P), "grading": rng.integers(0, 3, P), "location": rng.integers(0, 4, P),
         "audible": rng.integers(0, 2, (P, 4))}
    cfg = {"d": 8, "dropout": 0.1, "pooling": "attention", "location_aux": True, "location_weight": 0.5,
           "audibility_aux": True, "audibility_weight": 0.5,
           "lr": 1e-2, "weight_decay": 0.0, "loss": "weighted_ce", "max_epochs": 5, "patience": 3, "batch_size": 8}
    tr, va, te = np.arange(0, 20), np.arange(20, 25), np.arange(25, 30)
    sizes = {"presence": 3, "grading": 3}
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    n1, _ = train_one(cfg, X, M, T, tr, va, sizes, seed=0)
    T2 = {k: v.copy() for k, v in T.items()}
    T2["audible"][te] = 1 - T2["audible"][te]  # flip every test patient's per-spot labels
    n2, _ = train_one(cfg, X, M, T2, tr, va, sizes, seed=0)
    p1, p2 = predict(n1, X, M, te), predict(n2, X, M, te)
    torch.use_deterministic_algorithms(prev)
    np.testing.assert_allclose(p1["audible"], p2["audible"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(p1["grading"], p2["grading"], rtol=1e-5, atol=1e-6)
