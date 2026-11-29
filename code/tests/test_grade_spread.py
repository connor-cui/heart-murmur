import pandas as pd

from heart_murmur.support.evaluation.grade_spread import grade_spread_table


def test_grade_spread_groups_and_reference_rule():
    pat = pd.DataFrame({"patient_id": [1, 2, 3, 4],
                        "Murmur locations": [float("nan"), "AV+PV", "AV+PV+TV+MV", "AV+PV+TV+MV+Phc"]})
    preds = pd.DataFrame({"patient_id": [1, 2, 3, 4], "task": "grading",
                          "y_true": ["Normal", "Soft", "Loud", "Loud"], "y_pred": ["Normal", "Loud", "Loud", "Soft"]})
    t = grade_spread_table(preds, pat)
    ref = t[t.spread == "REFERENCE RULE"].set_index("true_class")["recall"]
    assert ref["Normal"] == 1 and ref["Soft"] == 1 and ref["Loud"] == 1   # Phc does not count as a primary spot
    loud4 = t[(t.true_class == "Loud") & (t.spread == "all 4")]
    assert int(loud4["n"].iloc[0]) == 2 and loud4["recall"].iloc[0] == 0.5
