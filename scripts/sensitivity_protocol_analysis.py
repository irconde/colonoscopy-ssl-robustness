#!/usr/bin/env python3
"""Fine-tuning protocol sensitivity analysis (docs/revision/sensitivity_protocol.md, deviation 17).

For the primary grid (--primary, as reference) and each sensitivity arm (--arm NAME=DIR) it reads the
per-frame outputs of the geo-regime evaluations of the encoders of the primary contrasts, computes
the per-cell AUROC of every condition, and repeats the pre-specified domain contrasts with the
primary tests: occlusion and blur (Holm over the 4 tests of each run combination) and the extended
families (Holm over 8), for the best-validation-loss and the best-validation-AUROC checkpoints.
Writes to --out:

  selection.csv      selected rate and epoch per arm, encoder and cell
  selection_summary.csv  counts per rate, boundary rule (>= 10 of 15 cells at an end of the grid)
  descriptive.csv    clean AUROC and mean degradation per arm, checkpoint, encoder and family
  contrasts.csv      every pairing, with Holm-adjusted p values and outcome
  claimed.csv        claimed outcome per arm, checkpoint, contrast and family (all-pairings rule)

An arm whose s1 runs selected their own rate (run_sensitivity_protocol.sh with S1_SELF=1) holds only the
two s1 encoders: pass it with --arm NAME=DIR and --fallback NAME=BASE, where BASE is an arm given before it
(e.g. --arm sa=... --arm sa_s1self=... --fallback sa_s1self=sa); the encoders missing from DIR are read from
BASE, and in that arm the s1 runs are counted as self-selecting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_analysis as p3  # noqa: E402

# Encoders of the primary contrasts for the pretraining runs p3.RUNS (default s0, s1; --runs, deviation 20).
# The first run of each arm selects its own rate; the later runs ("s1 models") inherit it unless S1_SELF.
MODELS: list = []
SELF_SELECTING: list = []
S1_MODELS: list = []


def configure(runs) -> None:
    global MODELS, SELF_SELECTING, S1_MODELS
    p3.set_runs(runs)
    MODELS = ["sup_in1k"] + p3.runs_of("ssl_imnet_99k") + p3.runs_of("ssl_colon")
    SELF_SELECTING = ["sup_in1k", f"ssl_imnet_99k_{runs[0]}", f"ssl_colon_{runs[0]}"]
    S1_MODELS = [f"{arm}_{run}" for run in runs[1:] for arm in ("ssl_imnet_99k", "ssl_colon")]


configure(("s0", "s1"))
PRIMARY_FAMILIES = ["occlusion", "blur"]
KINDS = {"phase3": "best validation loss", "phase3_valauroc": "best validation AUROC"}


def best_metrics(run_dir: Path) -> dict:
    files = [p for p in run_dir.rglob("*.metrics.json")
             if not p.name.endswith(("_last.metrics.json", "_valauroc.metrics.json"))]
    if len(files) != 1:
        raise SystemExit(f"{run_dir}: expected one best-epoch metrics file, found {len(files)}")
    return json.loads(files[0].read_text())



def self_selecting(arm: str, s1self: set) -> list[str]:
    return SELF_SELECTING + (S1_MODELS if arm in s1self else [])


def model_roots(cv: Path, fallback: Path | None) -> dict:
    roots = {}
    for model in MODELS:
        if (cv / "geo" / "r0" / "f0" / model).exists() or fallback is None:
            roots[model] = cv
        else:
            roots[model] = fallback
    return roots


def selection(arm: str, roots: dict, repo: Path, primary: Path, selfsel: list[str]) -> list[dict]:
    rows = []
    for model in MODELS:
        cv = roots[model]
        for r, k in p3.CELLS:
            base = cv / "geo" / f"r{r}" / f"f{k}" / model
            run = Path((base / "selected_run").read_text().strip())
            run = run if run.is_absolute() else repo / run
            m = best_metrics(run)
            dirs = list(base.glob("lr*"))
            if arm == "sa" and not any(base.glob("lr0.00025")):  # primary candidates reused (unmasked runs)
                dirs += list((primary / "geo" / f"r{r}" / f"f{k}" / model).glob("lr*"))
            cands = [float(d.name[2:]) for d in dirs if (d / "DONE").exists()] if model in selfsel else []
            rows.append({"arm": arm, "model": model, "source": str(cv), "rep": r, "fold": k, "selected_lr": float((base / "selected_lr").read_text()),
                         "epoch": m.get("epoch"), "val_loss": m.get("monitor_value"), "candidates": " ".join(f"{c:g}" for c in sorted(set(cands)))})
    return rows


def selection_summary(sel: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (arm, model), g in sel.groupby(["arm", "model"], sort=False):
        lrs = sorted({float(x) for c in g.candidates for x in c.split()})
        counts = g.selected_lr.value_counts().sort_index()
        row = {"arm": arm, "model": model, "counts": ", ".join(f"{lr:g}: {n}" for lr, n in counts.items()),
               "epoch_median": float(g.epoch.median()), "epoch_le4": int((g.epoch <= 4).sum())}
        if lrs:
            low, high = (g.selected_lr == lrs[0]).sum(), (g.selected_lr == lrs[-1]).sum()
            row.update({"grid": " ".join(f"{x:g}" for x in lrs), "at_lowest": int(low), "at_highest": int(high),
                        "boundary_rule_triggered": bool(low >= 10 or high >= 10)})
        out.append(row)
    return pd.DataFrame(out)


def values_for(roots: dict) -> dict:
    vals = {kind: {} for kind in KINDS}
    for kind in KINDS:
        for model in MODELS:
            cv = roots[model]
            for r, k in p3.CELLS:
                frames = p3.load_frames(cv, "geo", model, r, k, kind)
                if frames is None:
                    raise SystemExit(f"{cv}: {model} r{r} f{k} has no finished {kind} evaluation")
                vals[kind][("geo", model, r, k)] = p3.cell_auroc(frames)
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--primary", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    parser.add_argument("--arm", action="append", default=[], help="NAME=DIR, e.g. sa=checkpoints/classification/cv_sensitivity/sa")
    parser.add_argument("--fallback", action="append", default=[],
                        help="NAME=BASE: arm NAME (s1 self-selected) takes its other encoders from arm BASE")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", default="s0,s1", help="pretraining runs of the SSL arms (default s0,s1)")
    args = parser.parse_args()
    configure(p3.parse_runs(args.runs))
    args.out.mkdir(parents=True, exist_ok=True)
    arms = [("primary", args.primary)] + [(a.split("=", 1)[0], Path(a.split("=", 1)[1])) for a in args.arm]
    paths = dict(arms)
    fallback = {}
    for f in args.fallback:
        name, base = f.split("=", 1)
        if name not in paths or base not in paths:
            raise SystemExit(f"--fallback {f}: both arms must be given with --arm")
        fallback[name] = paths[base]

    sel, desc, tests = [], [], []
    for arm, cv in arms:
        roots = model_roots(cv, fallback.get(arm))
        sel += selection(arm, roots, ROOT, args.primary, self_selecting(arm, set(fallback)))
        vals = values_for(roots)
        for kind, label in KINDS.items():
            v = vals[kind]
            for model in MODELS:
                row = {"arm": arm, "checkpoint": label, "model": model,
                       "clean_auroc": float(np.mean([v[("geo", model, r, k)]["clean"] for r, k in p3.CELLS]))}
                for fam in PRIMARY_FAMILIES + p3.NEW:
                    row[f"{fam}_degradation"] = float(p3.deg(v, "geo", model, p3.FAMILIES[fam]).mean())
                desc.append(row)
            for fams, analysis in ((PRIMARY_FAMILIES, "occlusion and blur (Holm over 4)"), (p3.NEW, "extended families (Holm over 8)")):
                t = p3.h3d(v, "geo", analysis, fams)
                t.insert(0, "checkpoint", label)
                t.insert(0, "arm", arm)
                tests.append(t)
    sel = pd.DataFrame(sel)
    sel.to_csv(args.out / "selection.csv", index=False)
    selection_summary(sel).to_csv(args.out / "selection_summary.csv", index=False)
    pd.DataFrame(desc).to_csv(args.out / "descriptive.csv", index=False)
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(args.out / "contrasts.csv", index=False)
    claimed = p3.agreement(tests, ["arm", "checkpoint", "contrast", "family"])
    claimed.to_csv(args.out / "claimed.csv", index=False)
    print(selection_summary(sel).to_string(index=False))
    print(claimed.pivot_table(index=["checkpoint", "contrast", "family"], columns="arm", values="claimed", aggfunc="first").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
