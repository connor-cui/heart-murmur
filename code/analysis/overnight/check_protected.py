"""Protected-file hash check for the overnight run.

  record:  python code/analysis/overnight/check_protected.py record
  check:   python code/analysis/overnight/check_protected.py check   (exit 1 if anything changed)

Protected: the student's C-simple file and everything it reads (patients/recordings tables, the three
original fold partitions, the CirCor .wav/.tsv files, the expert feature cache). Hashes are SHA-256.
"""
import glob
import hashlib
import os
import sys

ROOT = "D:/Connor's_Drive/heart-murmur"
OUT = f"{ROOT}/results/run_logs/overnight/protected_hashes.txt"


def protected_files():
    files = ["code/model_c_simple/model_c_simple.py", "data/processed/patients.csv",
             "data/processed/recordings.csv"]
    for d in ["data/splits", "data/splits_rep1", "data/splits_rep2"]:
        files += sorted(glob.glob(f"{d}/*", root_dir=ROOT))
    files += sorted(glob.glob("data/interim/cycle/cycle_fefd1bf6d6e44cff.*", root_dir=ROOT))
    raw = [p for p in glob.glob("data/raw/**/*", root_dir=ROOT, recursive=True)
           if p.endswith((".wav", ".tsv"))]
    files += sorted(raw)
    return [f.replace("\\", "/") for f in files]


def sha(path):
    h = hashlib.sha256()
    with open(f"{ROOT}/{path}", "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(mode):
    if mode == "record":
        if os.path.exists(OUT):
            sys.exit("hashes already recorded; refusing to overwrite")
        with open(OUT, "w", newline="\n") as f:
            for p in protected_files():
                f.write(f"{sha(p)}  {p}\n")
        print(f"recorded {len(protected_files())} files")
        return
    saved = {}
    for line in open(OUT):
        h, p = line.rstrip("\n").split("  ", 1)
        saved[p] = h
    now = set(protected_files())
    bad = [p for p, h in saved.items() if not os.path.exists(f"{ROOT}/{p}") or sha(p) != h]
    extra = [p for p in now if p not in saved]
    if bad or extra:
        print("PROTECTED FILES CHANGED:", bad[:20], "NEW:", extra[:20])
        sys.exit(1)
    print(f"protected hashes OK ({len(saved)} files)")


if __name__ == "__main__":
    main(sys.argv[1])
