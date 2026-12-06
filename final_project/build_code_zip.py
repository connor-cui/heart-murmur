"""Builds final_project/Code_Submission.zip: all code used for the final project, no data or results.

Contents: every git-tracked .py / .sh / .yaml / .yml / .toml / .cfg / .md file under code/ (the archive and
past-runs folders included, so earlier experiments the report cites can be traced), the small test fixture,
the final_project build scripts, requirements.txt, and final_project/CODE_README.md saved as README.md.
code/model_c_simple/model_c_simple.py is copied as it is on disk now (the author's working version), not from git.

Run from the project root:  .venv/Scripts/python.exe final_project/build_code_zip.py
"""
import os
import subprocess
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "final_project", "Code_Submission.zip")
EXT = (".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".md")
EXTRA = ["code/tests/fixtures/cnn14_8k_reference.npz", "requirements.txt",
         "final_project/make_figures.py", "final_project/build_report_docx.py",
         "final_project/build_slides.py", "final_project/build_code_zip.py"]


def main():
    tracked = subprocess.run(["git", "ls-files", "code"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split("\n")
    files = sorted({f for f in tracked if f.endswith(EXT)} | set(EXTRA) | {"code/model_c_simple/model_c_simple.py"})
    files = [f for f in files if os.path.isfile(os.path.join(ROOT, f)) and "__pycache__" not in f]
    tmp = OUT + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(ROOT, f), f)
        z.write(os.path.join(ROOT, "final_project", "CODE_README.md"), "README.md")
    os.replace(tmp, OUT)
    print(f"wrote {OUT}: {len(files) + 1} files, {os.path.getsize(OUT) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
