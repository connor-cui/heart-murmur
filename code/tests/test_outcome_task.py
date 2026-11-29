"""D32: CirCor Outcome as an extra task."""
import pandas as pd

from heart_murmur.support.data.labels import CLASSES_A, OUTCOME_CLASSES, TASKS
from heart_murmur.run.train_test_model_m import targets


def test_outcome_is_extra_task_not_a_murmur_task():
    assert "outcome" not in TASKS and CLASSES_A["outcome"] == OUTCOME_CLASSES == ["Normal", "Abnormal"]


def test_outcome_targets():
    pat = pd.DataFrame({"Murmur": ["Absent", "Present", "Unknown"], "Murmur locations": [None, "TV", None],
                        "y_most_audible": [None, "TV", None], "most_audible_recorded": [False, True, False],
                        **{f"y_{t}_A": ["Normal", None, None] for t in TASKS},
                        "y_outcome_A": ["Abnormal", "Normal", None]})
    T = targets(pat, "A")
    assert T["outcome"].tolist() == [1, 0, -1]
