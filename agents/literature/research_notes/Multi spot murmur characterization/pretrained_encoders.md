# Pretrained audio / heart-sound encoders for frozen CirCor PCG embeddings (CPU-only)

Accessed: 2026-11-17. Target machine: Windows, Ryzen 12 threads, ~58 GB RAM, Python 3.12, PyTorch CPU, no CUDA.
"Verified" = checked on the live page or via the Hugging Face / Zenodo / PyPI API on the access date. "Inference" = my reasoning or recall, not checked.

## Q1. Availability, hosting, size, gating and licence for each candidate

### Takeaway
Everything except Google HeAR downloads without an account. HeAR is gated behind the Health AI Developer Foundations terms. BEATs' official OneDrive links returned HTTP 403 to a script, but an ungated MIT mirror on Hugging Face exists. OPERA weights are CC-BY-NC-4.0, which rules out commercial use. The M2D licence sits in a PDF I could not read.

### Cited Findings

Verified comparison table (sizes from HF/Zenodo APIs):

| Encoder | Where (exact id / URL) | Main file, size | Gated? | Code licence | Weights licence |
|---|---|---|---|---|---|
| BEATs (iter3, iter3+ AS2M, etc.) | Official: OneDrive links in github.com/microsoft/unilm/tree/master/beats. Mirror: HF `lpepino/beats_ckpts` | `BEATs_iter3_plus_AS2M.pt` 361.5 MB (mirror) | No (mirror). Official OneDrive link returned HTTP 403 to curl | MIT (unilm LICENSE) | MIT on the mirror card. Official weights fall under the repo LICENSE |
| PANNs CNN14 | Zenodo record 3987831; pip `panns-inference` 0.1.1 | `Cnn14_mAP=0.431.pth` 327.4 MB; `Cnn14_16k_mAP=0.438.pth` 358.7 MB; `Cnn14_8k_mAP=0.416.pth` 357.8 MB | No | panns_inference: no licence string on PyPI | CC-BY-4.0 (Zenodo) |
| AST | HF `MIT/ast-finetuned-audioset-10-10-0.4593` | `model.safetensors` 346.4 MB | No | — | BSD-3-Clause |
| CLAP (LAION) | HF `laion/clap-htsat-unfused`, `laion/larger_clap_general` | 614.5 MB / 776.4 MB | No | — | Apache-2.0 |
| CLAP (Microsoft) | HF `microsoft/msclap` (pip `msclap`) | `CLAP_weights_2023.pth` 690 MB | No | — | MS-PL |
| OPERA (CT/CE/GT) | HF `evelyn0414/OPERA` (also Zenodo); code github.com/evelyn0414/OPERA | `encoder-operaCT.ckpt` 355.6 MB; `encoder-operaCE.ckpt` 59.6 MB; `encoder-operaGT.ckpt` 413.1 MB | No | MIT | CC-BY-NC-4.0 (non-commercial) |
| Google HeAR | HF `google/hear` (TF SavedModel), `google/hear-pytorch` | 1212.6 MB / 1212.9 MB | Yes: HF login plus acceptance of the Health AI Developer Foundations terms ("auto" gate) | — | "health-ai-developer-foundations" (custom terms) |
| wav2vec2-base | HF `facebook/wav2vec2-base` | 380.3 MB | No | — | Apache-2.0 |
| HuBERT-base | HF `facebook/hubert-base-ls960` | 377.6 MB | No | — | Apache-2.0 |
| M2D (not on the brief's list; added because it is the strongest frozen model on CirCor in published work) | GitHub Releases, github.com/nttcslab/m2d/releases (e.g. `m2d_vit_base-80x608p16x16-221006-mr7_enconly`, `m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025`) | Size not checked | No | LICENSE.pdf (contents not read) | Same LICENSE.pdf |
| CardioPHON (heart-specific, BYOL-A) | git.lih.lu/vdespotovic/cardiophon (stated in the paper) | Not checked | URL returned HTTP 200, but I did not confirm a weights file or anonymous access | Not stated | Not stated |

Sources:
- HF API metadata for google/hear, google/hear-pytorch, evelyn0414/OPERA, MIT/ast-…, laion/*, microsoft/msclap, facebook/*, lpepino/beats_ckpts — [HF API](https://huggingface.co/api/models/evelyn0414/OPERA)
- HeAR model card: access requires being logged in and agreeing to the HAI-DEF terms. Licence is "health-ai-developer-foundations". Intended use is research and development of health acoustic biomarkers — [HF google/hear](https://huggingface.co/google/hear)
- BEATs checkpoints are hosted on OneDrive (1drv.ms) — [unilm/beats](https://github.com/microsoft/unilm/tree/master/beats). unilm repo licence is MIT — [LICENSE](https://raw.githubusercontent.com/microsoft/unilm/master/LICENSE)
- PANNs Zenodo record: CC-BY-4.0, includes CNN14 variants at 8 kHz and 16 kHz — [Zenodo 3987831](https://zenodo.org/records/3987831). panns-inference 0.1.1 needs matplotlib, librosa and torchlibrosa — [PyPI](https://pypi.org/project/panns-inference/)
- OPERA code is MIT; weights on HF/Zenodo — [OPERA GitHub](https://github.com/evelyn0414/OPERA)
- M2D weights are on GitHub Releases. Licence is LICENSE.pdf — [nttcslab/m2d](https://github.com/nttcslab/m2d)
- CardioPHON weights, labels and code are released at git.lih.lu/vdespotovic/cardiophon — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1)

### Inferences
- The OneDrive 403 may only block non-browser clients (inference). Use the HF mirror for a scripted download. It is a third-party re-upload, so check that its file sizes match the official checkpoints.
- I recall NTT's M2D licence as research-use-only, but I did not verify this. Read LICENSE.pdf before any non-research use.

### Gaps
- M2D licence terms, and M2D/CardioPHON file sizes, were not read.
- CardioPHON: I did not confirm that the weights download anonymously; the HTTP 200 may be a sign-in page.

## Q2. Pretraining data, sample rate, input length, embedding dimension, parameter count

### Takeaway
Most candidates are AudioSet-pretrained general audio models running at 16 kHz with 768-dim (transformer) or 2048-dim (CNN14) embeddings. OPERA is respiratory-only. HeAR is trained on YouTube health sounds. CardioPHON is the only heart-sound-pretrained candidate.

### Cited Findings
- **OPERA**: input resampled to 16 kHz mono; 64 mel bins, 64 ms window, 32 ms hop. Pretraining data are COVID-19 Sounds, UK COVID-19, COUGHVID, ICBHI and HF Lung (135,944 samples, ~404 h). The GitHub README lists 11 respiratory sources (~136K samples, 440 h); none are heart sounds. OPERA-CT is a transformer with 31M parameters; OPERA-CE is EfficientNet-B0 with ~4M; OPERA-GT is a ViT MAE encoder with 21M — [OPERA paper](https://arxiv.org/html/2406.16148); [GitHub](https://github.com/evelyn0414/OPERA)
- OPERA loader: `SR = 16000`, `extract_opera_feature(..., pretrain="operaCE", input_sec=8, dim=1280)` by default; the README example uses operaCT with `dim=768`; weights are fetched with `hf_hub_download` — [model_util.py](https://raw.githubusercontent.com/evelyn0414/OPERA/main/src/benchmark/model_util.py)
- **HeAR**: 2 s clips, 16 kHz mono; 512-dim embedding; ViT-L masked autoencoder. Pretraining data are YT-NS, ~313.3M two-second clips (~174k h) of health-related sounds from YouTube. The card shows no heart-sound evaluation — [HF google/hear](https://huggingface.co/google/hear)
- **BEATs**: 16 kHz input (`audio_input_16khz`); AS20K/AS2M (AudioSet) variants — [unilm/beats](https://github.com/microsoft/unilm/tree/master/beats)
- **M2D**: 16 kHz examples (10 s = 160,000 samples); 32 kHz variants also exist. M2D-CLAP gives a 3840-dim clip embedding (frames `[B,63,3840]`) — [nttcslab/m2d](https://github.com/nttcslab/m2d)
- **CardioPHON**: BYOL-A backbone, 96×64 log-mel input, 3072-dim features. Self-supervised pretraining on six public heart datasets (Pascal, HSCT11, CDHS, EPHNOGRAM, Open Heart, CinC16). Downstream use at 4 kHz beat 1 kHz — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1)
- **PANNs**: AudioSet-trained CNN14 at 32 kHz (default), 16 kHz and 8 kHz — [Zenodo 3987831](https://zenodo.org/records/3987831)

### Inferences (from recall, not verified this session)
- BEATs base: ~90M params, 768-dim frame features.
- AST: ~87M params, 768-dim, 16 kHz, 10.24 s (1024 frames × 128 mel).
- CNN14: ~80M params, 2048-dim embedding.
- LAION CLAP: 48 kHz, 512-dim joint embedding.
- MS-CLAP 2023: 44.1 kHz, 1024-dim.
- wav2vec2-base and HuBERT-base: ~95M params, 768-dim, 16 kHz, trained on LibriSpeech speech only (poor domain fit).
- M2D ViT-Base: ~86M params; the non-CLAP checkpoints give a 3840-dim concatenated-layer embedding.

### Gaps
- Exact parameter counts and dimensions for BEATs, AST, CLAP, PANNs, wav2vec2 and HuBERT were not re-read from their model cards.
- OPERA-GT embedding dimension was not confirmed.

## Q3. CRITICAL: Was CirCor (PhysioNet 2022) or PhysioNet 2016 used in pretraining or fine-tuning?

### Takeaway
No candidate encoder was pretrained on CirCor. CardioPHON is the one exception that needs a caveat: it was pretrained on PhysioNet/CinC 2016 heart sounds, but not on CirCor. Separately, published M2D work fine-tuned on CirCor; the released general-purpose M2D checkpoints are AudioSet-based.

### Cited Findings
- CardioPHON: CinC16 (PhysioNet 2016) is one of its six pretraining sets. CirCor22 was not used for pretraining and was kept for downstream evaluation — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1)
- OPERA: pretraining is respiratory only; no heart datasets are listed — [OPERA GitHub](https://github.com/evelyn0414/OPERA); "trained exclusively on its curated respiratory sound dataset" — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- HeAR: YouTube-derived health sounds (YT-NS); no CirCor mentioned — [HF google/hear](https://huggingface.co/google/hear)
- M2D: the repo has a CirCor sub-repository for the EMBC 2024 heart-murmur paper (transfer learning on CirCor). The README does not say any released checkpoint was further pretrained or fine-tuned on CirCor. `m2d_x_icbhi` is a respiratory (ICBHI) checkpoint — [nttcslab/m2d](https://github.com/nttcslab/m2d); [app/circor README](https://raw.githubusercontent.com/nttcslab/m2d/master/app/circor/README.md)

### Inferences
- AudioSet (BEATs, AST, PANNs, M2D, CLAP training), LibriSpeech (wav2vec2, HuBERT) and LAION-Audio/WavCaps (CLAP) are not expected to contain CirCor recordings. This is inference; I did not audit those corpora.
- CardioPHON saw no CirCor data, but it has seen heart sounds, including PhysioNet 2016, which contains some adult recordings. It is independent of CirCor labels, yet it is not "general audio". Report it as a domain-pretrained encoder, not a CirCor-naive general one.
- Do not use any third-party "CirCor fine-tuned" checkpoint (e.g. from challenge entries) as a frozen encoder for CirCor evaluation.

### Gaps
- The YT-NS contents behind HeAR cannot be audited; it is unlikely, but not provable, that they include CirCor-like clinic auscultation.

## Q4. CPU inference cost for ~3,100 recordings × ~20 s

### Takeaway
All candidates except HeAR (ViT-L, 1.2 GB) should finish well within an hour on 12 CPU threads. This is an estimate, not a benchmark.

### Cited Findings
- OPERA-CE is described as a lightweight EfficientNet-B0 suited to efficient, on-device use; the transformers need more compute — [OPERA paper](https://arxiv.org/html/2406.16148)
- HeAR is ViT-L and takes 2 s windows — [HF google/hear](https://huggingface.co/google/hear)

### Inferences (estimate; benchmark 20 clips before the full run)
- Total audio is ~3,100 × 20 s ≈ 62,000 s ≈ 17 h, i.e. ~6,200 ten-second windows.
- A ViT-Base or CNN14-size model on 12 Ryzen threads typically takes ~0.05–0.3 s per 10 s window. That puts BEATs, AST, M2D, CNN14 and OPERA-CT at roughly 5–30 min, and OPERA-CE and CardioPHON (BYOL-A) at a few minutes.
- HeAR: ~31,000 two-second windows through ViT-L, perhaps 30–90 min. The TF SavedModel route adds dependency weight on Python 3.12/Windows.
- Memory is not a constraint at 58 GB.

### Gaps
- No timings were measured on this machine.

## Q5. Python loading paths without exotic dependencies

### Takeaway
AST, CLAP, wav2vec2 and HuBERT load through `transformers`. PANNs installs with pip. BEATs and M2D each need one copied model file from their repos. OPERA wants a conda environment, but its encoder can probably be imported directly. HeAR is TF-first, and the gate blocks it anyway.

### Cited Findings
- **BEATs**: copy `BEATs.py`, `backbone.py` and `modules.py` from unilm/beats, then:
  `ckpt=torch.load(path); cfg=BEATsConfig(ckpt['cfg']); m=BEATs(cfg); m.load_state_dict(ckpt['model']); rep=m.extract_features(wav16k, padding_mask=mask)[0]` — [unilm/beats](https://github.com/microsoft/unilm/tree/master/beats).
  Download with `huggingface_hub.hf_hub_download("lpepino/beats_ckpts","BEATs_iter3_plus_AS2M.pt")` — [HF mirror](https://huggingface.co/lpepino/beats_ckpts)
- **M2D**: download a release zip from GitHub Releases, then `from examples.portable_m2d import PortableM2D; model=PortableM2D('<ckpt dir>/checkpoint-XXX.pth'); frames=model(wav16k_batch); clip=frames.mean(1)` — [nttcslab/m2d](https://github.com/nttcslab/m2d)
- **OPERA**: official route is `conda env create --file environment.yml` + `prepare_env.sh` + `prepare_code.sh`, then `from src.benchmark.model_util import extract_opera_feature; extract_opera_feature(files, pretrain="operaCT", input_sec=8, dim=768)`. The checkpoint downloads from HF automatically — [OPERA GitHub](https://github.com/evelyn0414/OPERA)
- **HeAR**: `from_pretrained_keras("google/hear")` needs `huggingface_hub<1.0` and `tf_keras`; call the `serving_default` signature with input `x`, read `output_0`. No PyTorch code on the card, although a `google/hear-pytorch` repo exists — [HF google/hear](https://huggingface.co/google/hear)
- **PANNs**: `pip install panns-inference` (deps: matplotlib, librosa, torchlibrosa) — [PyPI](https://pypi.org/project/panns-inference/)

### Inferences
- AST: `ASTFeatureExtractor` + `ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")`, mean-pool `last_hidden_state` or use `pooler_output`.
- LAION CLAP: `ClapModel.get_audio_features`.
- wav2vec2/HuBERT: `AutoModel` with `output_hidden_states=True`, then pick a layer.
- `panns_inference.AudioTagging(checkpoint_path=..., device='cpu')` returns a 2048-dim embedding and fetches the 32 kHz CNN14 by default. For `Cnn14_16k`/`Cnn14_8k`, build the model from the PANNs repo `models.py` with the matching sr/window/mel arguments (inference).
- OPERA on Windows without conda: vendor `code/src/model/models_cola.py` and the spectrogram pre-processing. This is plausible but untested (inference).

### Gaps
- Not test-installed on Python 3.12/Windows. torchlibrosa and the OPERA env pins are the most likely friction points.

## Q6. Published evidence on heart sounds / CirCor (frozen vs fine-tuned)

### Takeaway
The best frozen-encoder evidence on CirCor favours M2D. AST comes second. BEATs was unstable on CirCor (yet best on the cleaner BMD-HS). OPERA-CT was evaluated alongside them in the same benchmark. Frozen general encoders fall short of fine-tuned SOTA (W.acc > 0.8).

### Cited Findings
- Frozen encoders + trained task head on CirCor murmur (Present/Unknown/Absent), from arXiv 2504.18004 Table III (W.acc, UAR) — [arXiv 2504.18004](https://arxiv.org/html/2504.18004):
  - M2D: 0.737 / 0.693
  - AST: 0.604 / 0.631
  - BYOL-A: 0.618 / 0.566
  - BEATs: 0.381±0.126 / 0.493 (high variance)
  - "None reach SOTA W.acc (>0.8)". The paper states "No heart sound foundation model is publicly available."
  - Eval code: github.com/nttcslab/eval-audio-repr
- Same paper, BMD-HS (cleaner data), frozen accuracy: BEATs 0.952, M2D 0.933, AST 0.924, BYOL-A 0.870 — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- M2D transfer learning on CirCor reached W.acc 0.832 and UAR 0.713, beating previous methods; ensembling helped further — [arXiv 2404.17107 (EMBC 2024)](https://arxiv.org/abs/2404.17107)
- CardioPHON on the CirCor test subset, audio-only, 4 kHz: frozen features + MLP gave cost 12,173, acc 0.595, F1 0.588, AUROC 0.658; fine-tuning gave cost 11,788, acc 0.593. Best multimodal (audio + demographics) cost 11,107 — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1)
- Layer-wise foundation-model representations were benchmarked on CirCor for heart-rate estimation (Apple authors) — [arXiv 2505.20745](https://arxiv.org/pdf/2505.20745v2). PDF text could not be extracted, so models, layers and numbers are unverified.
- A CinC 2025 preprint reportedly finds linear probing of general audio models insufficient and continues pretraining on pooled heart datasets — search snippet only; the [PDF](https://cinc.org/2025/Program/accepted/253_Preprint.pdf) returned 403.
- No heart-sound evaluation appears on the HeAR card — [HF google/hear](https://huggingface.co/google/hear)

### Inferences
- CNN14 and CLAP have no CirCor frozen-probe numbers in what I reviewed.
- The CardioPHON frozen numbers use a different metric set (challenge cost) and are not directly comparable with 2504.18004.

### Gaps
- No verified frozen CirCor numbers for PANNs, CLAP, wav2vec2/HuBERT or HeAR. OPERA-CT's CirCor row was not captured in my extraction of 2504.18004.

## Q7. Upsampling 4 kHz PCG to 16/32/48 kHz

### Takeaway
Upsampling adds no information. Everything above 2 kHz (the Nyquist limit of the 4 kHz source) is empty, which leaves roughly half or more of a model's mel bins silent: an input distribution the model never saw in pretraining. Prefer models with a lower native rate (CNN14_8k, CardioPHON at 4 kHz), or accept the shift and rely on the probe.

### Cited Findings
- OPERA resamples all inputs to 16 kHz mono before 64-bin mel features — [OPERA paper](https://arxiv.org/html/2406.16148)
- CardioPHON ran downstream classification at 1 kHz and 4 kHz; 4 kHz (CirCor native) performed better — [arXiv 2511.04533](https://arxiv.org/html/2511.04533v1)
- PANNs provides CNN14 checkpoints trained natively at 8 kHz and 16 kHz — [Zenodo 3987831](https://zenodo.org/records/3987831)
- The 2504.18004 benchmark does not discuss how it handled the sample-rate mismatch — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)

### Inferences (my calculation, HTK mel formula mel = 2595·log10(1+f/700))
- 16 kHz model with mel range 0–8 kHz (AST/BEATs/M2D style): 2 kHz ≈ 1521 mel of 2840, so ~54% of bins carry signal and ~46% are empty.
- 32 kHz CNN14 (50 Hz–14 kHz): only ~43% of bins carry signal.
- CNN14_8k (fmax 4 kHz): ~70% of bins carry signal, the least distribution shift among AudioSet models.
- In practice, resample with a proper polyphase filter (`torchaudio.functional.resample` / `scipy.signal.resample_poly`). Do not zero-stuff: zero-stuffing creates spectral images above 2 kHz.
- Optionally add tiny noise or just accept the empty band. Mean-pooled embeddings will still be dominated by the 20–2000 Hz content where murmurs live.
- Report the resampling choice; it is a confound when comparing encoders.

### Gaps
- No ablation found comparing native-low-rate vs upsampled inputs for frozen general audio encoders on CirCor.

## Q8. Ranked recommendation

### Takeaway
1st choice: **M2D (general AudioSet checkpoint, frozen)**. It has the strongest published frozen CirCor result (W.acc 0.737, UAR 0.693), no CirCor in pretraining, an ungated GitHub download and a one-file PyTorch loader, and it should be CPU-feasible. Read its LICENSE.pdf first.

Fallback, if you want a permissive licence or one of the originally listed models: **AST via transformers** (BSD-3; frozen CirCor W.acc 0.604 / UAR 0.631) or **BEATs iter3+ AS2M** (MIT; strong on BMD-HS, unstable on CirCor). Add **PANNs CNN14_8k/16k** (CC-BY-4.0) as a cheap CNN baseline with the least upsampling shift.

Secondary comparators:
- OPERA-CT/CE: body-sound domain, CC-BY-NC weights, non-commercial only.
- CardioPHON: heart-domain; flag that it saw PhysioNet 2016 but not CirCor, and its weights are not yet confirmed downloadable.

Not recommended first:
- HeAR: gated terms, TF-first, 1.2 GB ViT-L, no heart evidence.
- wav2vec2/HuBERT: speech domain.
- CLAP: 48/44.1 kHz with large empty bands, no CirCor evidence.

### Cited Findings
- M2D frozen CirCor results, and its lead over AST/BYOL-A/BEATs — [arXiv 2504.18004](https://arxiv.org/html/2504.18004)
- M2D transfer to CirCor, W.acc 0.832 / UAR 0.713 — [arXiv 2404.17107](https://arxiv.org/abs/2404.17107)
- M2D distribution and loader — [nttcslab/m2d](https://github.com/nttcslab/m2d)
- AST BSD-3 / ungated; BEATs MIT mirror ungated; PANNs CC-BY-4.0 — [HF API](https://huggingface.co/api/models/MIT/ast-finetuned-audioset-10-10-0.4593), [HF mirror](https://huggingface.co/lpepino/beats_ckpts), [Zenodo](https://zenodo.org/records/3987831)
- OPERA weights CC-BY-NC-4.0 — [HF evelyn0414/OPERA](https://huggingface.co/evelyn0414/OPERA)
- HeAR gating — [HF google/hear](https://huggingface.co/google/hear)

### Inferences
- A sensible plan is to extract M2D, AST and CNN14_8k embeddings once (all three under an hour total on CPU, estimated), then compare linear probes under patient-grouped CV. That separates encoder choice from probe noise.
- For M2D, use the general `m2d_vit_base-80x608p16x16-221006-mr7_enconly` (pure self-supervised, 16 kHz) rather than an AudioSet-fine-tuned or CLAP variant if you want the least label-biased representation. Which variant 2504.18004 used is not stated, so this is a choice to report.

### Gaps
- M2D licence terms, a verified M2D-checkpoint/CirCor-result pairing, and actual CPU timings remain unverified.
