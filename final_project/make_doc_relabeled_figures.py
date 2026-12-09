"""Redraws fig4_roc and fig5_learning_curve from make_figures.py with the doc's model names (Figures 3 and 5).

Run from the project root:  PYTHONPATH=code/src .venv/Scripts/python.exe final_project/make_doc_relabeled_figures.py final_project/figures/doc
fig5_padded.png in that folder is fig5_learning_curve.png padded with white sides to the doc's 0.33 height/width shape.
"""
import os
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
BS = chr(92)
src = open("D:/Connor's_Drive/heart-murmur/final_project/make_figures.py", encoding="utf-8").read()
src = src.split('if __name__ == "__main__":')[0]
for a, b in [('"C-simple' + BS + 'n(expert marks)"', '"Final model' + BS + 'n(expert marks)"'),
             ('"C-simple' + BS + 'n(trained finder)"', '"Final model' + BS + 'n(trained finder)"'),
             ('"C-simple, pitch classes (one vs rest)"', '"Final model, pitch classes (one vs rest)"'),
             ('"Learning curve (model C, selected pipeline per fold)"',
              '"Learning curve (13-family model, selected pipeline per fold)"'),
             ('OUT = "final_project/figures"', f'OUT = {out!r}')]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
g = {"__name__": "relabel"}
exec(compile(src, "make_figures_relabel", "exec"), g)
g["fig_roc"]()
print("ok roc")
g["fig_learning_curve"]()
print("ok lc")
