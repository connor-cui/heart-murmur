"""Original entry point, kept for compatibility. Now delegates to the package downloader, which also
verifies every file against PhysioNet's SHA256SUMS. Equivalent to:
    PYTHONPATH=code/src python -m heart_murmur.support.data.download
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # code/src

from heart_murmur.support.data.download import main  # noqa: E402

if __name__ == "__main__":
    main()
