from heart_murmur.support.evaluation.structured_report import make_report


def test_no_grade_without_murmur():
    r = make_report({"Absent": .8, "Present": .15, "Unknown": .05}, {"grading": "Loud"}, "TV")
    assert r["murmur"] == "Absent" and r["grading"].startswith("not applicable") and r["most_audible_location"] is None


def test_low_confidence_becomes_unknown():
    r = make_report({"Absent": .4, "Present": .35, "Unknown": .25}, {"grading": "Soft"}, "PV")
    assert r["murmur"] == "Unknown" and r["grading"] == "not assessed"


def test_present_with_normal_attribute_is_uncertain():
    r = make_report({"Absent": .1, "Present": .85, "Unknown": .05}, {"grading": "Normal", "timing": "Holo"}, "MV")
    assert r["grading"] == "uncertain" and r["timing"] == "Holo" and r["most_audible_location"] == "MV"
