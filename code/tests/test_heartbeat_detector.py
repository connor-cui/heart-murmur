"""Automatic S1 detector vs the exact segmentation of synthetic recordings (no real data)."""
import numpy as np
import pytest

from heart_murmur.support.data.synthetic import make_recording
from heart_murmur.methods.features.heartbeat_detector import auto_s1_onsets, onset_agreement

MED = {"timing": "Holosystolic", "shape": "Plateau", "pitch": "Medium", "quality": "Harsh", "grade": "II/VI"}
LOW = {"timing": "Holosystolic", "shape": "Plateau", "pitch": "Low", "quality": "Harsh", "grade": "II/VI"}


def _f1(hr, murmur, amp, drop_s2=False, seed=None):
    rng = np.random.default_rng(int(hr) if seed is None else seed)
    x, rows = make_recording(10.0, hr, murmur, amp, 0.05, rng)
    if drop_s2:  # silence one S2 in the middle: a missed heart sound
        s2 = [(s, e) for s, e, lab in rows if lab == 3]
        s, e = s2[len(s2) // 2]
        x[int(s * 4000):int(e * 4000) + 40] = 0
    ref = np.array([s for s, e, lab in rows if lab == 1])
    return onset_agreement(auto_s1_onsets(x, 4000), ref, tol=0.06)


@pytest.mark.parametrize("hr,murmur,amp", [
    (75, None, 0.0), (110, None, 0.0), (140, None, 0.0), (170, None, 0.0), (60, MED, 0.4),
    (90, MED, 0.3), (125, MED, 0.5),
    pytest.param(100, LOW, 0.8, marks=pytest.mark.xfail(
        reason="KNOWN LIMITATION: a loud low-pitched murmur fills the 25-150 Hz band used for S1/S2", strict=True)),
    pytest.param(100, LOW, 0.3, marks=pytest.mark.xfail(
        reason="KNOWN LIMITATION: even moderate low-pitched murmurs degrade detection (F1 ~0.6-0.8)", strict=False)),
])
def test_auto_s1_matches_synthetic_reference(hr, murmur, amp):
    agr = _f1(hr, murmur, amp)
    assert agr["f1"] > 0.85, agr


@pytest.mark.parametrize("hr,murmur,amp", [(80, None, 0.0), (110, None, 0.0), (95, MED, 0.3)])
def test_one_missed_sound_does_not_flip_the_rest(hr, murmur, amp):
    """Review 3: global parity turned one missed S2 into F1 ~0.5 for the whole recording."""
    assert _f1(hr, murmur, amp, drop_s2=True)["f1"] > 0.85


def test_onset_agreement_counts():
    a = onset_agreement(np.array([0.0, 1.0, 2.5]), np.array([0.02, 1.1, 2.0]), tol=0.05)
    assert a["tp"] == 1 and a["n_pred"] == 3 and a["n_ref"] == 3
