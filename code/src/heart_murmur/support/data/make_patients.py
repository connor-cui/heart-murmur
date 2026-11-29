"""Add task labels, eligibility and a leakage-safe grouping id to the patient table.

`group_id` joins a patient with the other record of the same child (CirCor 'Additional ID':
children examined in both the 2014 and 2015 campaigns). Splits group on `group_id`, so the same
child can never be in both training and test folds.

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.make_patients
"""
import json

import pandas as pd

from heart_murmur.support.data.labels import CLASSES_A, CLASSES_B, TASKS, add_task_columns
from heart_murmur.support.paths_and_helpers import PROCESSED


def union_find_groups(pat: pd.DataFrame) -> pd.Series:
    parent = {p: p for p in pat["patient_id"]}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p, extra in zip(pat["patient_id"], pat["Additional ID"]):
        if pd.notna(extra) and int(float(extra)) in parent:
            ra, rb = find(p), find(int(float(extra)))
            parent[max(ra, rb)] = min(ra, rb)
    return pat["patient_id"].map(find)


def main():
    pat = pd.read_csv(PROCESSED / "patients_raw.csv")
    pat = add_task_columns(pat)
    pat["group_id"] = union_find_groups(pat)
    pat["additional_id_in_public_set"] = pat["Additional ID"].apply(
        lambda v: pd.notna(v) and int(float(v)) in set(pat["patient_id"]))
    pat.to_csv(PROCESSED / "patients.csv", index=False)

    four = pat[pat["has_all_four_spots"]]
    audit = {"n_patients": len(pat), "n_groups": int(pat["group_id"].nunique()),
             "n_with_additional_id": int(pat["Additional ID"].notna().sum()),
             "n_additional_id_in_public_set": int(pat["additional_id_in_public_set"].sum()),
             "n_four_spot": len(four), "n_four_spot_groups": int(four["group_id"].nunique()),
             "tasks": {}}
    for coh_name, coh in [("all", pat), ("four_spot", four)]:
        for t in TASKS:
            for f, classes in [("A", CLASSES_A[t]), ("B", CLASSES_B[t])]:
                y = coh[f"y_{t}_{f}"].dropna()
                audit["tasks"][f"{coh_name}/{t}/{f}"] = {"n": int(len(y)),
                                                         "counts": {c: int((y == c).sum()) for c in classes}}
            audit["tasks"][f"{coh_name}/{t}/ineligible"] = coh[f"inelig_{t}"].replace("", pd.NA).dropna().value_counts().to_dict()
        ma = coh["y_most_audible"].dropna()
        audit["tasks"][f"{coh_name}/most_audible"] = ma.value_counts().to_dict()
        audit["tasks"][f"{coh_name}/presence"] = coh["Murmur"].value_counts().to_dict()
    (PROCESSED / "label_audit.json").write_text(json.dumps(audit, indent=1, default=int))
    print(json.dumps(audit, indent=1, default=int))


if __name__ == "__main__":
    main()
