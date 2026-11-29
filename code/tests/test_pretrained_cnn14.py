"""CNN14-8k re-implementation must reproduce the authors' reference implementation exactly.

The fixture was produced by PANNs' own models.Cnn14 (panns-inference 0.1.1 / torchlibrosa 0.1.0) with the
same checkpoint on a fixed noise input (see docs/decisions.md D17)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from heart_murmur.methods.features.pretrained_cnn14 import CKPT

FIX = Path(__file__).parent / "fixtures" / "cnn14_8k_reference.npz"


@pytest.mark.skipif(not CKPT.exists(), reason="CNN14-8k checkpoint not downloaded")
def test_cnn14_8k_matches_reference_implementation():
    from heart_murmur.methods.features.pretrained_cnn14 import load_cnn14_8k

    z = np.load(FIX)
    with torch.no_grad():
        e = load_cnn14_8k()(torch.tensor(z["x"])[None])["embedding"][0].numpy()
    np.testing.assert_allclose(e, z["embedding"], rtol=1e-4, atol=1e-5)
