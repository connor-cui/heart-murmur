"""The synthetic generator must give independent attributes and valid CirCor-format files."""
import numpy as np
import pandas as pd

from heart_murmur.support.data.synthetic import generate


def test_attributes_are_not_collinear(tmp_path):
    d = generate(tmp_path, 90, 1)
    pr = d[d["Murmur"] == "Present"]
    for a, b in [("Systolic murmur timing", "Systolic murmur shape"), ("Systolic murmur pitch", "Systolic murmur grading")]:
        ct = pd.crosstab(pr[a], pr[b])
        # collinear attributes would put every row's mass in one column
        assert (ct.gt(0).sum(axis=1) > 1).all(), ct


def test_files_follow_circor_layout(tmp_path):
    generate(tmp_path, 12, 2)
    tdir = tmp_path / "data/raw/extracted/the-circor-digiscope-phonocardiogram-dataset-1.0.3/training_data"
    txts = list(tdir.glob("*.txt"))
    assert len(txts) == 12
    first = txts[0].read_text().splitlines()[0].split()
    assert first[2] == "4000" and int(first[1]) == len(list(tdir.glob(f"{first[0]}_*.wav")))
