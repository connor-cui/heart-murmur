"""(Claude, overnight run) Run ONE grid cell in its own process:  python cell_cli.py '<spec json>' <partition> <labels>
Used by grid_run.py (one fresh subprocess per cell; replaces ProcessPoolExecutor(max_tasks_per_child=1), which hung
in Python 3.12 on 2026-12-04: submitted cells never started)."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    spec, partition, labels = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
    if spec["clf"] == "csimple":
        import csimple_ref
        print(csimple_ref.run_ref(spec["seg"], partition, labels), flush=True)
    else:
        import runner
        print(runner.run_cell(spec, partition, labels), flush=True)
