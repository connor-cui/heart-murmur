"""Frozen pretrained-encoder embeddings per recording, with a hash-keyed cache.

Encoder: AST, MIT/ast-finetuned-audioset-10-10-0.4593 (BSD-3, Hugging Face, not gated).
Never fine-tuned here, so no CirCor label (train or test) ever touches the encoder weights.

Per recording:
  - recording-level preprocessing (band-pass 20-750 Hz, peak normalise) at 4 kHz
  - up to `max_windows` contiguous chunks of `chunk_s` (10.24 s = AST's native input length) starting
    at the first annotated S1 onset (ANNOTATION-ASSISTED alignment); recording start if none.
    Why chunks and not 3 s windows: AST pads every input to 10.24 s, so a 3 s window costs a full
    forward pass (measured in the first smoke test: far too slow on CPU for 3,163 recordings).
  - polyphase upsample 4 kHz -> 16 kHz (the band above 2 kHz is empty; documented limitation)
  - AST forward pass; embedding = mean of the last hidden states (patch tokens) -> 768-d
  - store every window embedding (n_windows x 768) so pooling choices can change without re-encoding

Smoke test (PREPARATION MODE, <= 20 patients):
    PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.methods.features.ast_embeddings --max-patients 20
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from heart_murmur.methods.features.audio_cleaning import AudioConfig, load_wav, preprocess, s1_onsets
from heart_murmur.methods.features.mfcc_features import select_recordings
from heart_murmur.support.paths_and_helpers import DATASET_VERSION, INTERIM, MODELS_CACHE, sha256_json

EMB_CODE_VERSION = "emb-v2-chunks"


@dataclass(frozen=True)
class EmbConfig:
    encoder: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    revision: str = "main"        # pinned to the resolved commit hash in the manifest
    encoder_fs: int = 16000
    max_windows: int = 2
    chunk_s: float = 10.24
    pooling: str = "mean_tokens"  # mean over last-layer tokens (incl. CLS/distill tokens)

    def as_dict(self):
        return asdict(self)


PANNS = "panns_cnn14_8k"
PANNS_ADABN = "panns_cnn14_8k_adabn"  # D43: CNN14 with BatchNorm statistics re-measured on heart sounds


def adabn_on_untested_children(model, acfg: AudioConfig, cfg: EmbConfig):
    """Re-measure CNN14's BatchNorm statistics (AdaBN) on the CirCor children outside the four-spot cohort.

    Those children are never in any test fold, so no test recording is used. Same windows and audio
    preprocessing as the embeddings themselves."""
    from heart_murmur.methods.features.pretrained_cnn14 import adapt_batchnorm
    from heart_murmur.support.paths_and_helpers import PROCESSED

    patients = pd.read_csv(PROCESSED / "patients.csv")
    outside = set(patients.loc[~patients["has_all_four_spots"], "patient_id"])
    recs = pd.read_csv(PROCESSED / "recordings.csv")
    recs = recs[recs["patient_id"].isin(outside) & recs["signal_valid"]]
    waves = []
    for r in recs.to_dict("records"):
        waves.extend(windows_for(r, acfg, cfg)[0])
    return adapt_batchnorm(model, waves)


def load_encoder(cfg: EmbConfig):
    if cfg.encoder.startswith(PANNS):
        # Second encoder (D17): PANNs CNN14 trained at 8 kHz; CC-BY-4.0 weights checked by md5.
        from heart_murmur.methods.features.pretrained_cnn14 import CKPT_MD5, load_cnn14_8k

        return None, load_cnn14_8k(), f"zenodo3987831-md5-{CKPT_MD5}"
    from transformers import ASTFeatureExtractor, ASTModel

    cache = MODELS_CACHE
    fe = ASTFeatureExtractor.from_pretrained(cfg.encoder, revision=cfg.revision, cache_dir=cache)
    model = ASTModel.from_pretrained(cfg.encoder, revision=cfg.revision, cache_dir=cache).eval()
    commit = getattr(model.config, "_commit_hash", None)
    if not commit:  # fall back to the snapshot folder name in the local HF cache (= exact weights revision)
        snaps = sorted((cache / f"models--{cfg.encoder.replace('/', '--')}" / "snapshots").glob("*"))
        commit = snaps[-1].name if snaps else "unknown"
    return fe, model, commit


def windows_for(rec_row, acfg: AudioConfig, cfg: EmbConfig):
    x, fs = load_wav(rec_row["wav_relpath"])
    x, fs = preprocess(x, fs, acfg)
    if acfg.alignment == "s1":
        on = s1_onsets(rec_row["tsv_relpath"])
    elif acfg.alignment == "auto":
        from heart_murmur.methods.features.heartbeat_detector import auto_s1_onsets

        on = auto_s1_onsets(x, fs)
    else:
        on = np.array([])
    fallback = acfg.alignment in ("s1", "auto") and len(on) == 0
    start = int(round(on[0] * fs)) if len(on) else 0
    L = int(round(cfg.chunk_s * fs))
    cands = []
    a = start
    while len(cands) < cfg.max_windows and a < len(x):
        b = min(a + L, len(x))
        if b - a >= int(3.0 * fs) or not cands:  # keep a short tail only if it is >= 3 s or the only chunk
            cands.append((a, b))
        a += L
    segs = [resample_poly(x[a:b], cfg.encoder_fs // fs, 1).astype("float32") for a, b in cands]
    return segs, cands, fallback


@torch.no_grad()
def embed_segments(segs, fe, model, cfg: EmbConfig) -> np.ndarray:
    if cfg.encoder.startswith(PANNS):
        # Clip-level CNN14 embedding (2048-d) per chunk; chunks may differ in length, so one at a time.
        return np.stack([model(torch.tensor(s)[None])["embedding"][0].numpy() for s in segs]).astype("float32")
    inp = fe(segs, sampling_rate=cfg.encoder_fs, return_tensors="pt")
    h = model(**inp).last_hidden_state  # (n, tokens, 768)
    return h.mean(1).numpy().astype("float32")


def cache_key(rec_ids, acfg, cfg, commit) -> str:
    from heart_murmur.methods.features.pretrained_cnn14 import CNN14_CODE_VERSION
    from heart_murmur.methods.features.heartbeat_detector import SEG_CODE_VERSION

    return sha256_json({"dataset": DATASET_VERSION, "audio": acfg.as_dict(), "emb": cfg.as_dict(),
                        "commit": commit, "code": EMB_CODE_VERSION,
                        "seg": SEG_CODE_VERSION if acfg.alignment == "auto" else None,
                        "cnn14": CNN14_CODE_VERSION if cfg.encoder.startswith(PANNS) else None,
                        "recordings": sorted(rec_ids)})[:16]


def load_or_build(recordings: pd.DataFrame, acfg=AudioConfig(), cfg=EmbConfig(), threads: int = 12):
    torch.set_num_threads(threads)
    fe, model, commit = load_encoder(cfg)
    key = cache_key(recordings["recording_id"].tolist(), acfg, cfg, commit)
    base = INTERIM / "emb" / f"emb_{key}"
    if base.with_suffix(".npz").exists():
        z = np.load(base.with_suffix(".npz"))
        return pd.read_csv(base.with_suffix(".meta.csv")), z["emb"], z["win_counts"], key
    if cfg.encoder == PANNS_ADABN:
        model = adabn_on_untested_children(model, acfg, cfg)
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metas, embs, counts = [], [], []
    for r in recordings.to_dict("records"):
        segs, cands, fb = windows_for(r, acfg, cfg)
        e = embed_segments(segs, fe, model, cfg)
        embs.append(e)
        counts.append(len(e))
        metas.append({"recording_id": r["recording_id"], "patient_id": r["patient_id"], "location": r["location"],
                      "repeat_index": r["repeat_index"], "n_windows": len(e), "fallback_segment": fb})
    meta = pd.DataFrame(metas)
    np.savez_compressed(base.with_suffix(".npz"), emb=np.concatenate(embs), win_counts=np.array(counts))
    meta.to_csv(base.with_suffix(".meta.csv"), index=False)
    manifest = {"cache_key": key, "dataset_version": DATASET_VERSION, "code_version": EMB_CODE_VERSION,
                "encoder": cfg.encoder, "encoder_commit": commit, "emb_config": cfg.as_dict(),
                "audio_config": acfg.as_dict(), "n_recordings": len(meta), "n_windows": int(sum(counts)),
                "seconds": round(time.time() - t0, 1), "sec_per_window": round((time.time() - t0) / max(1, sum(counts)), 3),
                "torch_threads": threads, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    base.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return meta, np.concatenate(embs), np.array(counts), key


def recording_embeddings(meta: pd.DataFrame, emb: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean over each recording's windows -> (n_recordings, 768)."""
    out, i = [], 0
    for c in counts:
        out.append(emb[i : i + c].mean(0))
        i += c
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-patients", type=int, default=20, help="PREPARATION MODE: keep <= 20. 0 = all (FULL MODE).")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--encoder", default="ast", choices=["ast", "panns_cnn14_8k", "panns_cnn14_8k_adabn"])
    args = ap.parse_args()
    rec = select_recordings(args.max_patients)
    ecfg = EmbConfig(encoder="panns_cnn14_8k", encoder_fs=8000) if args.encoder == "panns_cnn14_8k" else EmbConfig()
    meta, emb, counts, key = load_or_build(rec, cfg=ecfg, threads=args.threads)
    print("cache", key, "windows", emb.shape, "recordings", len(meta))


if __name__ == "__main__":
    main()
