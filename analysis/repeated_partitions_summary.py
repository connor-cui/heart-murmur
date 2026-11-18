"""D28: collect the primary-endpoint verdicts across the primary partition and the two replicates.

Rule (fixed in D28 before replicate results): a comparison is "robust" only if it is superior (paired
child-bootstrap lower bound > 0) in all three partitions; otherwise "partition-dependent".
Reads endpoints.json files only; outside the hashed package. Writes results/tables/repeated_partitions/summary.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
sources = {
    "primary (seed 76)": {"M - B0-cw": (T / "main_comparison_prelim/endpoints.json", "m_attention_mtl", "b0_class_weighted"),
                          "B1 - B0-cw": (T / "b1_vs_b0cw_primary/endpoints.json", "b1_ast_probe", "b0_class_weighted"),
                          "M - B1": (T / "m_vs_b1_prelim/endpoints.json", "m_attention_mtl", "b1_ast_probe")},
}
for tag, seed in [("rep1", 6), ("rep2", 45)]:
    d = T / "repeated_partitions" / tag
    sources[f"{tag} (seed {seed})"] = {"M - B0-cw": (d / "vs_b0cw/endpoints.json", "m_attention_mtl", "b0_class_weighted"),
                                       "B1 - B0-cw": (d / "vs_b0cw/endpoints.json", "b1_ast_probe", "b0_class_weighted"),
                                       "M - B1": (d / "vs_b1/endpoints.json", "m_attention_mtl", "b1_ast_probe")}
rows = {}
for part, comps in sources.items():
    for comp, (f, run, ref) in comps.items():
        if not f.exists():
            rows.setdefault(comp, {})[part] = None
            continue
        p = json.loads(f.read_text())[run][f"primary_macro_ums_4tasks_vs_{ref}"]
        rows.setdefault(comp, {})[part] = {k: p[k] for k in ("diff", "lo", "hi", "n_boot", "n_failed")} | {"superior": p["lo"] > 0}
out = {}
for comp, parts in rows.items():
    vals = [v for v in parts.values() if v is not None]
    complete = len(vals) == len(parts) and len(parts) >= 3
    out[comp] = {"partitions": parts,
                 "verdict": ("robust" if all(v["superior"] for v in vals) else "partition-dependent") if complete else "incomplete"}
    print(comp, out[comp]["verdict"])
    for part, v in parts.items():
        print(f"   {part:18s}", "missing" if v is None else f"{v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
dest = T / "repeated_partitions" / "summary.json"
dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote", dest)
