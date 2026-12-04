"""(Claude, overnight run) Run the D46 grid's Tier-1 cells: resumable, one fresh process per cell, RAM- and disk-aware.

  python code/analysis/overnight/grid/grid_run.py --partition primary --labels real --workers 4
  (rerunning the same command resumes: finished cells are skipped; a killed run loses at most the cells in flight)

Each cell's result is one .npz written atomically (runner.run_cell / csimple_ref.run_ref), named by a content hash of
(cell spec, partition, label mode, code version). The manifest (done / pending / failed / waiting for a front end)
is rewritten after every finished cell. Cells whose front-end file does not exist yet are skipped and retried.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # audit 0: before numpy
    os.environ[_v] = "1"
import argparse
import json
import os
import shutil
import sys
import time
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GRID_OUT, INTERIM, free_ram_gb  # noqa: E402

GRID = "code/configs/grid/grid.yaml"


def load_cells(path=GRID):
    """Cells of the declared grid, minus cells cut by a logged amendment ('cut' field)."""
    return [c for c in yaml.safe_load(open(path))["cells"] if not c.get("cut")]


def source_ready(spec, partition):
    import features as fe
    src = fe.source_name(spec, partition)
    if os.path.exists(f"{INTERIM}/frontend/{src}.npz"):
        return True
    base = (spec.get("layout"), spec.get("agg"), spec.get("family")) == ("b8_26", "mediqr", "none")
    cache = {"expert__none": "data/interim/cycle/cycle_fefd1bf6d6e44cff.npz",
             f"plain_{partition}__none": f"data/interim/cycle/cycle_trained_{partition}.npz"}.get(src)
    return base and cache is not None and os.path.exists(cache)


def _pid_alive(pid):
    import ctypes
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259     # STILL_ACTIVE


def _run(spec, partition, labels):
    """One fresh subprocess per cell (a crash or a kill loses only this cell). A '.running' marker with the child's
    pid lets a second runner skip cells that are being computed."""
    import runner
    cli = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cell_cli.py")
    marker = runner.cell_path(spec, partition, labels).replace(".npz", ".running")
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    p = subprocess.Popen([sys.executable, "-u", cli, json.dumps(spec), partition, labels],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    open(marker, "w").write(str(p.pid))
    out, err = p.communicate()
    try:
        os.remove(marker)
    except OSError:
        pass
    r = subprocess.CompletedProcess(p.args, p.returncode, out, err)
    if r.returncode != 0:
        raise RuntimeError(f"exit {r.returncode}: {r.stderr[-600:]}")
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "ok"


def manifest(cells, partition, labels):
    import runner
    rows = []
    for i, c in enumerate(cells):
        path = runner.cell_path(c["spec"], partition, labels)
        row = {"index": i, "job_id": runner.job_id(c["spec"], partition, labels), "block": c["block"],
               "priority": c["priority"], "est_min": c["est_min"], "spec": json.dumps(c["spec"], sort_keys=True)}
        if os.path.exists(path):
            import numpy as np
            meta = json.loads(str(np.load(path)["meta"]))
            row.update(status="failed" if any("trace" in f for f in meta["failures"]) else "done",
                       seconds=meta["seconds"], n_failure_rows=len(meta["failures"]))
        elif os.path.exists(path.replace(".npz", ".running")) and                 _pid_alive(open(path.replace(".npz", ".running")).read().strip() or 0):
            row.update(status="running")
        elif os.path.exists(path.replace(".npz", ".failed.json")):
            row.update(status="failed", n_failure_rows=-1)    # the worker process crashed twice: failure row
        else:
            row.update(status="pending" if source_ready(c["spec"], partition) else "waiting_front_end")
        rows.append(row)
    out = f"{GRID_OUT}/{partition}_{labels}/manifest.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.{os.getpid()}.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    for _ in range(10):          # Windows: another runner or a reader may hold the file for a moment
        try:
            os.replace(tmp, out)
            break
        except PermissionError:
            time.sleep(1)
    else:
        os.remove(tmp)           # the manifest is only a view; the cell files are the record
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="primary")
    ap.add_argument("--labels", default="real")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=0.35)
    ap.add_argument("--grid", default=GRID)
    ap.add_argument("--only", default="", help="comma-separated priorities to run (default all)")
    ap.add_argument("--resume", action="store_true", help="(default behaviour) skip finished cells")
    ap.add_argument("--reverse", action="store_true", help="take pending cells from the end of the list (a second "
                                                           "runner on the same grid; results are atomic per cell)")
    a = ap.parse_args()
    import runner
    cells = load_cells(a.grid)
    if a.only:
        keep = set(a.only.split(","))
        cells = [c for c in cells if c["priority"] in keep]
    t0 = time.time()
    running = {}
    attempts = {}
    with ThreadPoolExecutor(a.workers) as pool:
        while True:
            m = manifest(cells, a.partition, a.labels)
            in_flight = {runner.job_id(c["spec"], a.partition, a.labels) for c in running.values()}
            in_flight |= set(filter(None, os.environ.get("GRID_SKIP_JOBS", "").split(",")))  # computed elsewhere
            todo = [cells[i] for i in m.index[m.status == "pending"]
                    if runner.job_id(cells[i]["spec"], a.partition, a.labels) not in in_flight]
            if a.reverse:
                todo = todo[::-1]
            waiting = int((m.status == "waiting_front_end").sum())
            if not todo and not running:
                if waiting == 0:
                    break
                time.sleep(60)
                continue
            while todo and len(running) < a.workers:
                free = free_ram_gb()
                disk = shutil.disk_usage("D:/").free / 2 ** 30
                if disk < 20:
                    print("STOP: less than 20 GB free on D:", flush=True)
                    todo = []
                    break
                if free < a.min_free_gb and running:
                    break
                c = todo.pop(0)
                fut = pool.submit(_run, c["spec"], a.partition, a.labels)
                running[fut] = c
                print(time.strftime("%H:%M:%S"), "start", c["block"], json.dumps(c["spec"], sort_keys=True),
                      f"free RAM {free:.2f} GB", flush=True)
            if not running:
                time.sleep(30)
                continue
            done, _ = wait(list(running), timeout=60, return_when=FIRST_COMPLETED)
            for fut in done:
                c = running.pop(fut)
                try:
                    res = fut.result()
                except Exception as e:  # a crashed worker: retried once, then recorded as a failure row
                    res = ("-", f"crashed: {e!r}")
                    jid = runner.job_id(c["spec"], a.partition, a.labels)
                    attempts[jid] = attempts.get(jid, 0) + 1
                    if attempts[jid] >= 2:
                        fp = runner.cell_path(c["spec"], a.partition, a.labels).replace(".npz", ".failed.json")
                        os.makedirs(os.path.dirname(fp), exist_ok=True)
                        json.dump({"spec": c["spec"], "error": repr(e)}, open(fp, "w"))
                print(time.strftime("%H:%M:%S"), "end", res, flush=True)
    m = manifest(cells, a.partition, a.labels)
    print("finished:", m.status.value_counts().to_dict(), f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
