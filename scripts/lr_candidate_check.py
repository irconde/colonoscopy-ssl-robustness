#!/usr/bin/env python3
"""Learning-rate candidate check: how much the degradation of one pretraining run moves with the rate.

Reads the tree written by run_lr_candidate_check.sh (--check) and the run-to-run differences are
compared with these within-run differences. Writes to --out:
  cell_degradation.csv  degradation per model, rate, cell and family
  rate_effect.csv       per model, family and pair of rates: mean over the 15 cells of the difference
                        in degradation (rate a minus rate b), its SD, and the mean absolute difference;
                        and per model and family the difference between each fixed rate and the
                        selected-rate run
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_analysis as p3  # noqa: E402

MODELS = ["ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_s0", "ssl_colon_s0", "ssl_colon_rcp_s0"]
LRS = ["0.00025", "0.0005", "0.001"]
FAMS = ["occlusion", "blur"] + p3.NEW


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", type=Path, default=ROOT / "checkpoints" / "classification" / "cv_lrcheck")
    ap.add_argument("--primary", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in MODELS:
        for r, k in p3.CELLS:
            sel = float((a.primary / "geo" / f"r{r}" / f"f{k}" / model / "selected_lr").read_text())
            for lr in LRS:
                f = p3.load_frames(a.check / f"lr{lr}", "geo", model, r, k, "phase3")
                if f is None:
                    raise SystemExit(f"missing {model} lr{lr} r{r} f{k}")
                v = {("geo", model, r, k): p3.cell_auroc(f)}
                row = {"model": model, "lr": lr, "rep": r, "fold": k, "selected": float(lr) == sel,
                       "clean_auroc": v[("geo", model, r, k)]["clean"]}
                for fam in FAMS:
                    tags = p3.FAMILIES[fam]
                    row[fam] = float(v[("geo", model, r, k)]["clean"] - np.mean([v[("geo", model, r, k)][t] for t in tags]))
                rows.append(row)
    cells = pd.DataFrame(rows)
    cells.to_csv(a.out / "cell_degradation.csv", index=False)
    eff = []
    for model, g in cells.groupby("model", sort=False):
        piv = {lr: g[g.lr == lr].sort_values(["rep", "fold"]) for lr in LRS}
        selected = g[g.selected].sort_values(["rep", "fold"])
        for fam in FAMS + ["clean_auroc"]:
            for x, y in combinations(LRS, 2):
                d = piv[x][fam].values - piv[y][fam].values
                eff.append({"model": model, "family": fam, "comparison": f"lr {x} - lr {y}", "mean": d.mean(), "sd": d.std(ddof=1), "mean_abs": np.abs(d).mean()})
            for x in LRS:
                d = piv[x][fam].values - selected[fam].values
                eff.append({"model": model, "family": fam, "comparison": f"lr {x} - selected", "mean": d.mean(), "sd": d.std(ddof=1), "mean_abs": np.abs(d).mean()})
    eff = pd.DataFrame(eff)
    eff.to_csv(a.out / "rate_effect.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(eff[eff.family.isin(["bc_ext", "blur_ext", "occlusion", "blur"])].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
