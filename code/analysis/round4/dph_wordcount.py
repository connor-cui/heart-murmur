"""Word count for docs/dph2027/abstract.md: everything before '## References', split into prose, table and title."""
import re
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "docs/dph2027/abstract.md"
text = open(path, encoding="utf-8").read().split("## References")[0]
lines = text.splitlines()
title = sum(len(l.split()) for l in lines if l.startswith("# "))
table = sum(len([w for w in re.split(r"[|\s]+", l) if w and set(w) - set("-")]) for l in lines if l.startswith("|"))
heads = sum(len(l.split()) - 1 for l in lines if l.startswith("## "))
prose = sum(len(l.split()) for l in lines if l.strip() and not l.startswith(("#", "|")))
sections = {}
current = None
for l in lines:
    if l.startswith("## "):
        current = l[3:]
        sections[current] = 0
    elif current and l.strip() and not l.startswith("|"):
        sections[current] += len(l.split())
for k, v in sections.items():
    print(f"  {k}: {v}")
print(f"title {title}, headings {heads}, prose incl. captions {prose}, table cells {table}")
print(f"total without title {heads + prose + table}; with title {title + heads + prose + table}")
