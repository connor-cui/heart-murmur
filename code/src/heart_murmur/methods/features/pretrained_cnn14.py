"""PANNs CNN14 (8 kHz variant) as a frozen embedding extractor.

Architecture re-implemented from Kong et al., "PANNs: Large-Scale Pretrained Audio Neural Networks for
Audio Pattern Recognition" (IEEE/ACM TASLP 2020; code MIT-licensed at github.com/qiuqiangkong/
audioset_tagging_cnn). Weights: Zenodo 10.5281/zenodo.3987831, file Cnn14_8k_mAP=0.416.pth (CC-BY 4.0),
md5 8960dff76bce262a9253183015ad171e. The checkpoint is loaded with strict=True, so any mismatch
between this code and the published architecture fails loudly.

Why this encoder: it was trained at 8 kHz, so 4 kHz heart sounds upsampled x2 leave the 2-4 kHz band
empty (vs 2-8 kHz for 16 kHz models like AST). NOTE: the pipeline band-passes 20-750 Hz before
resampling, so in practice nothing above 750 Hz reaches either encoder.
STFT and mel weights are taken from the checkpoint itself (the torchlibrosa conv-STFT kernels), so the
front end matches the published model exactly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from heart_murmur.support.paths_and_helpers import MODELS_CACHE

CKPT = MODELS_CACHE / "panns" / "Cnn14_8k_mAP=0.416.pth"
CKPT_MD5 = "8960dff76bce262a9253183015ad171e"
CNN14_CODE_VERSION = "cnn14-v2-clip-level"
SR, N_FFT, HOP, N_MELS = 8000, 256, 80, 64


class _STFT(nn.Module):
    """torchlibrosa-style STFT: reflect-pad n_fft//2, then conv1d with the DFT*hann kernels."""

    def __init__(self):
        super().__init__()
        self.conv_real = nn.Conv1d(1, N_FFT // 2 + 1, N_FFT, stride=HOP, bias=False)
        self.conv_imag = nn.Conv1d(1, N_FFT // 2 + 1, N_FFT, stride=HOP, bias=False)

    def forward(self, x):  # x: (B, samples)
        x = F.pad(x[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        re, im = self.conv_real(x), self.conv_imag(x)  # (B, freq, time)
        return (re ** 2 + im ** 2).transpose(1, 2)[:, None]  # (B, 1, time, freq) power spectrogram


class _Spectrogram(nn.Module):
    def __init__(self):
        super().__init__()
        self.stft = _STFT()

    def forward(self, x):
        return self.stft(x)


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.melW = nn.Parameter(torch.zeros(N_FFT // 2 + 1, N_MELS), requires_grad=False)

    def forward(self, spec):
        mel = torch.matmul(spec, self.melW)
        return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))  # ref=1.0, amin=1e-10, top_db=None


class _ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, pool):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14_8k(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = _Spectrogram()
        self.logmel_extractor = _LogMel()
        self.bn0 = nn.BatchNorm2d(N_MELS)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", _ConvBlock(chans[i], chans[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, 527)

    def forward(self, wav):  # wav: (B, samples) at 8 kHz, float in [-1, 1]
        x = self.logmel_extractor(self.spectrogram_extractor(wav))  # (B, 1, T, mel)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i + 1}")(x, (2, 2) if i < 5 else (1, 1))
        x = x.mean(dim=3)  # over frequency
        x = x.max(dim=2).values + x.mean(dim=2)  # over time (clip-level Cnn14; no 1-D smoothing)
        emb = F.relu(self.fc1(x))
        return {"embedding": emb, "clipwise": torch.sigmoid(self.fc_audioset(emb))}


def _safe_load(path):
    """weights_only load; the checkpoint also pickles numpy arrays, so allowlist ONLY numpy array types."""
    from numpy._core.multiarray import _reconstruct

    # Exactly the globals this checkpoint pickles (listed in review 3): nothing that can run code.
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype]
    allowed += [type(np.dtype("float64")), type(np.dtype("int64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def adapt_batchnorm(net: Cnn14_8k, waves, var_floor: float = 1.0) -> Cnn14_8k:
    """(Claude) AdaBN (Li et al., 2016, "Revisiting batch normalization for practical domain adaptation").

    Why (D27, D43): CNN14 learned its normalisation statistics on AudioSet, where most mel bands are
    around -35 dB. Heart sounds recorded at 4 kHz leave the upper bands near -100 dB, so after bn0 more
    than half of the input is far outside anything the network saw, and its embedding is mostly zeros.
    AdaBN re-measures every BatchNorm layer's mean and variance on heart sounds (no labels, no weights
    change), so each layer again receives inputs on the scale it expects.
    `waves` must come from children who are never tested (the caller passes CirCor children outside the
    four-spot cohort), so this uses no test data. bn0's variance is floored at `var_floor` (dB^2) so the
    empty bands above 2 kHz, which are nearly constant, are not blown up into noise.
    """
    bns = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
        m.train()
    for w in waves:
        net(torch.tensor(w)[None])
    for m in bns:
        m.eval()
    net.bn0.running_var.clamp_(min=var_floor)
    return net.eval()


def load_cnn14_8k(path=CKPT) -> Cnn14_8k:
    import hashlib

    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != CKPT_MD5:
        raise RuntimeError(f"checkpoint md5 {md5} != published {CKPT_MD5}")
    net = Cnn14_8k()
    net.load_state_dict(_safe_load(path)["model"], strict=True)
    return net.eval()
