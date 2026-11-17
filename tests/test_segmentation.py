"""Automatic S1 detector vs the exact segmentation of synthetic recordings (no real data)."""
import numpy as np
import pytest

from hm.data.synthetic import make_recording
from hm.features.segmentation import auto_s1_onsets, onset_agreement

MURMUR = {"timing": "Holosystolic", "shape": "Plateau", "pitch": "Medium", "quality": "Harsh", "grade": "II/VI"}


LOUD_LOW = {"timing": "Holosystolic", "shape": "Plateau", "pitch": "Low", "quality": "Harsh", "grade": "III/VI"}


@pytest.mark.parametrize("hr,murmur,amp", [
    (75, None, 0.0), (110, None, 0.0), (140, None, 0.0), (90, MURMUR, 0.3), (125, MURMUR, 0.5),
    pytest.param(100, LOUD_LOW, 0.8, marks=pytest.mark.xfail(
        reason="KNOWN LIMITATION: a loud low-pitched murmur fills the 25-150 Hz band used for S1/S2", strict=True)),
])
def test_auto_s1_matches_synthetic_reference(hr, murmur, amp):
    rng = np.random.default_rng(int(hr))
    x, rows = make_recording(10.0, hr, murmur, amp, 0.05, rng)
    ref = np.array([s for s, e, lab in rows if lab == 1])
    pred = auto_s1_onsets(x, 4000)
    agr = onset_agreement(pred, ref, tol=0.06)
    assert agr["f1"] > 0.8, agr


def test_onset_agreement_counts():
    a = onset_agreement(np.array([0.0, 1.0, 2.5]), np.array([0.02, 1.1, 2.0]), tol=0.05)
    assert a["tp"] == 1 and a["n_pred"] == 3 and a["n_ref"] == 3
