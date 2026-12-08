#!/usr/bin/env python3
"""s1 self-selection for the SSL4GIE-recipe runs (scripts/run_rcp_s1self.sh), unmasked primary grid.

Compares, for ssl_imnet_99k_rcp and ssl_colon_rcp, the s1 run at the rate inherited from s0 (primary
grid) with the s1 run at its own selected rate (--s1self). Writes to --out:

  selection.csv          inherited and self-selected rate, epoch and validation loss per encoder and cell
  selection_summary.csv  counts per rate and number of cells where the s1 rate differs from the s0 rate
  descriptive.csv        clean AUROC and mean degradation per family, s0 and s1 (inherited, self)
  run_to_run.csv         s0 - s1 mean degradation per family, with the inherited and the self-selected s1
  h3b1_domain.csv        H3-B1 domain contrasts (recipe_analysis.py) with either set of s1 runs
  h3b1_claimed.csv       claimed outcome per s1 setting, analysis and family (all-pairings rule)
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_analysis as P  # noqa: E402

PAIRS = [("ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_rcp_s1"), ("ssl_colon_rcp_s0", "ssl_colon_rcp_s1")]
S1 = [b for _, b in PAIRS]
RCP = ["ssl_colon_rcp_s0", "ssl_colon_rcp_s1", "ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_rcp_s1"]
FAMS = ["occlusion", "blur"] + P.NEW
KINDS = {"phase3": "best validation loss", "phase3_valauroc": "best validation AUROC"}


def best_metrics(run_dir: Path) -> dict:
    files = [p for p in run_dir.rglob("*.metrics.json")
             if not p.name.endswith(("_last.metrics.json", "_valauroc.metrics.json"))]
    if len(files) != 1:
        raise SystemExit(f"{run_dir}: expected one best-epoch metrics file, found {len(files)}")
    return json.loads(files[0].read_text())


def run_path(base: Path) -> Path:
    run = Path((base / "selected_run").read_text().strip())
    return run if run.is_absolute() else ROOT / run


def values(cv: Path, models, kind) -> dict:
    v = {}
    for m in models:
        for r, k in P.CELLS:
            f = P.load_frames(cv, "geo", m, r, k, kind)
            if f is None:
                raise SystemExit(f"{cv}: missing {kind} for {m} r{r} f{k}")
            v[("geo", m, r, k)] = P.cell_auroc(f)
    return v


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    parser.add_argument("--s1self", type=Path, default=ROOT / "checkpoints" / "classification" / "cv_rcp_s1self")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sel = []
    for s0, s1 in PAIRS:
        for r, k in P.CELLS:
            prim, own = args.cv / "geo" / f"r{r}" / f"f{k}" / s1, args.s1self / "geo" / f"r{r}" / f"f{k}" / s1
            mi, ms = best_metrics(run_path(prim)), best_metrics(run_path(own))
            sel.append({"model": s1, "rep": r, "fold": k,
                        "s0_lr": float((args.cv / "geo" / f"r{r}" / f"f{k}" / s0 / "selected_lr").read_text()),
                        "inherited_lr": float((prim / "selected_lr").read_text()), "inherited_epoch": mi.get("epoch"),
                        "inherited_val_loss": mi.get("monitor_value"),
                        "self_lr": float((own / "selected_lr").read_text()), "self_epoch": ms.get("epoch"),
                        "self_val_loss": ms.get("monitor_value")})
    sel = pd.DataFrame(sel)
    sel.to_csv(args.out / "selection.csv", index=False)
    summ = []
    for m, g in sel.groupby("model", sort=False):
        summ.append({"model": m, "self_counts": ", ".join(f"{lr:g}: {n}" for lr, n in g.self_lr.value_counts().sort_index().items()),
                     "inherited_counts": ", ".join(f"{lr:g}: {n}" for lr, n in g.inherited_lr.value_counts().sort_index().items()),
                     "cells_self_differs_from_s0": int((g.self_lr != g.s0_lr).sum()), "cells": len(g)})
    summ = pd.DataFrame(summ)
    summ.to_csv(args.out / "selection_summary.csv", index=False)

    desc, r2r, tests = [], [], []
    for kind, label in KINDS.items():
        inh = values(args.cv, RCP, kind)
        own = values(args.s1self, S1, kind)
        setting_vals = {"inherited": inh, "self-selected": {**inh, **own}}
        for setting, v in setting_vals.items():
            deg = lambda m, fam, vals=v: P.deg(vals, "geo", m, P.FAMILIES[fam])  # noqa: E731
            for m in RCP:
                if setting == "self-selected" and m not in S1:
                    continue
                row = {"checkpoint": label, "s1_rate": setting, "model": m,
                       "clean_auroc": float(np.mean([v[("geo", m, r, k)]["clean"] for r, k in P.CELLS]))}
                row.update({f"{fam}_deg": float(deg(m, fam).mean()) for fam in FAMS})
                desc.append(row)
            for a, b in PAIRS:
                for fam in FAMS:
                    r2r.append({"checkpoint": label, "s1_rate": setting, "pair": f"{a} - {b}", "family": fam,
                                "mean_delta": float((deg(a, fam) - deg(b, fam)).mean())})
            if kind == "phase3":
                analyses = (("H3-B1 [C]", ["occlusion", "blur"]), ("[S] Phase 3 families", P.NEW + ["occ_mean", "occ_mucosa"]))
            else:
                analyses = (("[S] valauroc checkpoints", ["occlusion", "blur"]),)
            rows = []
            for an, fams in analyses:
                for s, t in product(RCP[:2], RCP[2:]):
                    for fam in fams:
                        rows.append(P.test_row(deg(s, fam) - deg(t, fam), analysis=an, pairing=f"{s} vs {t}", family=fam))
            t = P.adjust(rows, ["analysis", "pairing"])
            t.insert(0, "s1_rate", setting)
            tests.append(t)
    pd.DataFrame(desc).to_csv(args.out / "descriptive.csv", index=False)
    r2r = pd.DataFrame(r2r)
    r2r.to_csv(args.out / "run_to_run.csv", index=False)
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(args.out / "h3b1_domain.csv", index=False)
    claimed = P.agreement(tests, ["s1_rate", "analysis", "family"])
    claimed.to_csv(args.out / "h3b1_claimed.csv", index=False)

    print(summ.to_string(index=False))
    print(r2r.pivot_table(index=["checkpoint", "pair", "family"], columns="s1_rate", values="mean_delta", aggfunc="first").round(4).to_string())
    print(claimed.pivot_table(index=["analysis", "family"], columns="s1_rate", values="claimed", aggfunc="first").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
