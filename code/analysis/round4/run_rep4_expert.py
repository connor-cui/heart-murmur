"""Fits the C-simple reference cell with expert marks on partition rep4 (same code as every other partition)."""
import os
import sys

ROOT = "D:/Connor's_Drive/heart-murmur"
os.chdir(ROOT)
sys.path.insert(0, f"{ROOT}/code/analysis/overnight/grid")
import csimple_ref as cref  # noqa: E402

print(cref.run_ref("expert", "rep4"), flush=True)
