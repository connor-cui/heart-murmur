"""Deterministic structured murmur report from model outputs (separate from measured performance).

Consistency rules (applied after prediction, never during scoring):
  1. If presence = Absent  -> all attributes reported as "not applicable (no murmur)"; no grade is shown.
  2. If presence = Unknown -> attributes "not assessed (recording quality / uncertain)".
  3. If presence = Present but an attribute head predicts Normal -> that attribute "uncertain".
  4. If the top presence probability < `min_conf` -> presence reported as Unknown.
  5. The most-audible location is only reported when presence = Present.
This is a research prototype, NOT a clinical diagnostic output.
"""
from __future__ import annotations

from heart_murmur.support.data.labels import NORMAL, TASKS

DISCLAIMER = "Research prototype output. Not a medical device; not for diagnosis."


def make_report(presence_probs: dict, attr_preds: dict, location: str | None, min_conf: float = 0.5) -> dict:
    presence = max(presence_probs, key=presence_probs.get)
    if presence_probs[presence] < min_conf:
        presence = "Unknown"
    rep = {"murmur": presence, "disclaimer": DISCLAIMER}
    for t in TASKS:
        if presence == "Absent":
            rep[t] = "not applicable (no murmur)"
        elif presence == "Unknown":
            rep[t] = "not assessed"
        else:
            v = attr_preds.get(t)
            rep[t] = "uncertain" if v in (None, NORMAL) else v
    rep["most_audible_location"] = location if presence == "Present" else None
    return rep
