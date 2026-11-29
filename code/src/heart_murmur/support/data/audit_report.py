"""Descriptive dataset audit tables for docs/data_card.md (counts only; no models).

Run: PYTHONPATH=code/src .venv/Scripts/python.exe -m heart_murmur.support.data.audit_report
"""
import json

import pandas as pd

from heart_murmur.support.paths_and_helpers import PROCESSED, RESULTS


def main():
    pat = pd.read_csv(PROCESSED / "patients.csv")
    rec = pd.read_csv(PROCESSED / "recordings.csv")
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    s = {}
    s["recordings_by_location"] = rec["location"].value_counts().to_dict()
    s["repeated_recordings"] = int((rec["repeat_index"] > 0).sum())
    s["patients_with_repeats"] = int(pat["has_repeated_spot"].sum())
    s["patients_with_Phc"] = int((pat["n_Phc"] > 0).sum())
    s["sample_rates"] = rec["fs"].value_counts().to_dict()
    d = rec["duration_s"]
    s["duration_s"] = {"min": round(d.min(), 2), "median": round(d.median(), 2), "mean": round(d.mean(), 2),
                       "max": round(d.max(), 2)}
    s["duration_by_campaign_mean"] = rec.merge(pat[["patient_id", "Campaign"]]).groupby("Campaign")["duration_s"].mean().round(2).to_dict()
    s["recordings_lt_3s"] = int((d < 3).sum())
    s["recordings_lt_10_24s"] = int((d < 10.24).sum())
    s["tsv_missing"] = int((~rec["tsv_exists"]).sum())
    s["tsv_no_s1"] = int((rec["tsv_n_s1"] == 0).sum())
    # Recordings where no full 3 s window starts at an annotated S1 -> centre-window fallback in the
    # S1-aligned pipeline (heart_murmur.methods.features.audio_cleaning.fallback_segment).
    from heart_murmur.methods.features.audio_cleaning import s1_onsets

    def no_window(r):
        on = s1_onsets(r.tsv_relpath)
        return not any(t >= 0 and t + 3.0 <= r.duration_s for t in on)

    fb = rec[rec.apply(no_window, axis=1)]
    four_ids = set(pat.loc[pat["has_all_four_spots"], "patient_id"])
    s["s1_window_fallback_recordings"] = {"all": int(len(fb)),
                                          "four_spot_primary": int((fb["patient_id"].isin(four_ids) & fb["is_primary_spot"]).sum())}
    four_present = pat[pat["has_all_four_spots"] & (pat["Murmur"] == "Present")]
    n_primary = four_present["Murmur locations"].str.split("+").apply(lambda l: sum(x in ["AV", "PV", "TV", "MV"] for x in l))
    s["four_spot_present_heard_at_lt4_primary_spots"] = int((n_primary < 4).sum())
    s["grade_vs_heard_at_all_four"] = pd.crosstab(n_primary == 4, four_present["Systolic murmur grading"].fillna("missing")).rename(index={True: "heard_at_all_4", False: "heard_at_lt4"}).to_dict()
    s["tsv_labelled_frac"] = {"min": round(rec["tsv_labelled_frac"].min(), 3), "median": round(rec["tsv_labelled_frac"].median(), 3)}
    s["clip_frac_gt_1pct"] = int((rec["clip_frac"] > 0.01).sum())
    s["signal_invalid"] = int((~rec["signal_valid"]).sum())
    s["age_groups"] = pat["Age"].fillna("missing").value_counts().to_dict()
    s["pregnant"] = int((pat["Pregnancy status"].astype(str) == "True").sum())
    s["campaign"] = pat["Campaign"].value_counts().to_dict()
    s["outcome_by_murmur"] = pd.crosstab(pat["Murmur"], pat["Outcome"]).to_dict()
    s["n_spots_by_murmur"] = pd.crosstab((pat[["n_AV", "n_PV", "n_TV", "n_MV"]] > 0).sum(axis=1), pat["Murmur"]).to_dict()
    s["diastolic_murmur_patients"] = int(pat["Diastolic murmur timing"].notna().sum())
    s["present_without_systolic"] = int(((pat["Murmur"] == "Present") & pat["Systolic murmur timing"].isna()).sum())
    four = pat[pat["has_all_four_spots"]]
    s["four_spot_most_audible_vs_murmur_locations"] = {
        "present": int((four["Murmur"] == "Present").sum()),
        "most_audible_in_murmur_locations": int(four.apply(lambda r: isinstance(r["Murmur locations"], str) and isinstance(r["Most audible location"], str) and r["Most audible location"] in r["Murmur locations"].split("+"), axis=1).sum())}
    s["four_spot_murmur_heard_at_n_spots"] = four.loc[four["Murmur"] == "Present", "Murmur locations"].str.split("+").str.len().value_counts().sort_index().to_dict()
    (out / "data_audit_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))


if __name__ == "__main__":
    main()
