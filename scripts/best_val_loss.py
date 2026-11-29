#!/usr/bin/env python3
"""Print the learning rate whose run reached the lowest validation loss.

Usage: best_val_loss.py RUN_DIR [RUN_DIR ...]; each RUN_DIR holds one <stem>.metrics.json written
at the best epoch (monitor_metric val_loss). Ties go to the smaller learning rate. Prints
"<lr> <run_dir> <val_loss> <best_epoch>".
"""
import json
import math
import sys
from pathlib import Path


def main(argv):
    best = None
    for run_dir in argv:
        files = [p for p in Path(run_dir).rglob("*.metrics.json") if not p.name.endswith(("_last.metrics.json", "_valauroc.metrics.json"))]
        if len(files) != 1:
            raise SystemExit(f"{run_dir}: expected one best-epoch metrics file, found {len(files)}")
        payload = json.loads(files[0].read_text())
        if payload.get("monitor_metric") not in ("val_loss", "loss"):
            raise SystemExit(f"{files[0]}: monitor_metric is {payload.get('monitor_metric')}")
        loss = float(payload["monitor_value"])
        lr = float((payload.get("run") or {}).get("lr"))
        if not math.isfinite(loss):
            continue
        key = (loss, lr)
        if best is None or key < best[0]:
            best = (key, run_dir, payload.get("epoch"))
    if best is None:
        raise SystemExit("no finite validation loss")
    (loss, lr), run_dir, epoch = best
    print(f"{lr:g} {run_dir} {loss:.6f} {epoch}")


if __name__ == "__main__":
    main(sys.argv[1:])
