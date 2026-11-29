"""D30 per-spot audibility head: targets, masking and output shape."""
import numpy as np
import pandas as pd
import torch

from heart_murmur.methods.models.model_m_attention import MultiSpotNet, masked_bce
from heart_murmur.run.train_test_model_m import audibility_targets


def test_targets_from_murmur_locations():
    pat = pd.DataFrame({"Murmur": ["Present", "Absent", "Unknown", "Present", "Present"],
                        "Murmur locations": ["AV+MV+PV+TV", np.nan, np.nan, "TV+Phc", np.nan]})
    A = audibility_targets(pat)  # spot order AV, PV, TV, MV
    assert A[0].tolist() == [1, 1, 1, 1]
    assert A[1].tolist() == [0, 0, 0, 0]        # no murmur -> not heard anywhere
    assert A[2].tolist() == [-1, -1, -1, -1]    # Unknown -> masked, never guessed
    assert A[3].tolist() == [0, 0, 1, 0]        # Phc is not one of the four spots
    assert A[4].tolist() == [-1, -1, -1, -1]    # Present without locations -> masked


def test_masked_bce_ignores_unknown_and_unrecorded():
    logits = torch.tensor([[5.0, -5.0, 0.0, 0.0]])
    target = torch.tensor([[1, 0, -1, 1]])
    mask = torch.tensor([[True, True, True, False]])
    # only the first two entries count, and both are predicted confidently correct
    assert float(masked_bce(logits, target, mask)) < 0.01
    assert float(masked_bce(logits, torch.full((1, 4), -1), mask)) == 0.0


def test_audibility_head_is_optional_and_per_spot():
    X, M = torch.randn(3, 4, 16), torch.ones(3, 4, dtype=torch.bool)
    off = MultiSpotNet(16, {"grading": 3})(X, M)
    on = MultiSpotNet(16, {"grading": 3}, audibility_head=True)(X, M)
    assert "audible" not in off and on["audible"].shape == (3, 4)
