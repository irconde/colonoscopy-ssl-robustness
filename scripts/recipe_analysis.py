#!/usr/bin/env python3
"""Controlled recipe experiment of Phase 3 (docs/revision/phase3_plan.md, section 7).

H3-B1 [C] domain under the SSL4GIE recipe: ssl_colon_rcp_s{0,1} vs ssl_imnet_99k_rcp_s{0,1}, families
      occlusion and blur (Holm within each pairing over the two families; all four pairings must agree),
      and [S] the Phase 3 families with the same rule (Holm within each pairing over those families).
H3-B2 [C] ssl_colon_rcp_s{0,1} vs ssl_colon_ssl4gie, occlusion: TOST at +/- 0.02, both runs (Holm over
      the two runs).
H3-B3 [S] ssl_colon_rcp_s0 - ssl_colon_np and ssl_imnet_99k_rcp_s0 - ssl_imnet_99k_np, occlusion and blur.
--runs (default s0,s1) sets the pretraining runs of every SSL arm (e.g. s0,s1,s2, deviation 20); with s0,s1
the outputs are the registered ones. recipe_between_run_sd.csv: spread of the runs of each rcp arm.
Writes recipe_*.csv to --out (default docs/revision/phase3/).
"""
from __future__ import annotations

import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_analysis as P  # noqa: E402



def rcp_runs():
    """SSL-Colon-S4G runs, then SSL-ImNet-99k-S4G runs (s0, s1 by default)."""
    return P.runs_of("ssl_colon_rcp") + P.runs_of("ssl_imnet_99k_rcp")


def others():
    return (["ssl_colon_ssl4gie", "ssl_colon_np", "ssl_imnet_99k_np"] + P.runs_of("ssl_colon") + P.runs_of("ssl_imnet_99k")
            + ["ssl_imnet", "sup_in1k"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "revision" / "phase3")
    parser.add_argument("--runs", default="s0,s1", help="pretraining runs of the SSL arms (default s0,s1)")
    args = parser.parse_args()
    P.set_runs(P.parse_runs(args.runs))
    RCP, OTHERS = rcp_runs(), others()
    colon_rcp, imnet_rcp = P.runs_of("ssl_colon_rcp"), P.runs_of("ssl_imnet_99k_rcp")
    out = {}
    for kind in ("phase3", "phase3_valauroc"):
        v = {}
        for m in RCP + OTHERS:
            for r, k in P.CELLS:
                f = P.load_frames(args.cv, "geo", m, r, k, kind)
                if f is None:
                    raise SystemExit(f"missing {kind} for {m} r{r} f{k}")
                v[("geo", m, r, k)] = P.cell_auroc(f)
        out[kind] = v
    v = out["phase3"]
    deg = lambda m, fam, vals=v: P.deg(vals, "geo", m, P.FAMILIES[fam])  # noqa: E731

    rows = []
    for label, vals, fams in (("H3-B1 [C]", v, ["occlusion", "blur"]),
                              ("[S] Phase 3 families", v, P.NEW + ["occ_mean", "occ_mucosa"]),
                              ("[S] valauroc checkpoints", out["phase3_valauroc"], ["occlusion", "blur"])):
        for s, t in product(colon_rcp, imnet_rcp):
            for fam in fams:
                rows.append(P.test_row(deg(s, fam, vals) - deg(t, fam, vals), analysis=label, pairing=f"{s} vs {t}", family=fam))
    b1 = P.adjust(rows, ["analysis", "pairing"])
    b1.to_csv(args.out / "recipe_b1_domain.csv", index=False)
    P.agreement(b1, ["analysis", "family"]).to_csv(args.out / "recipe_b1_claimed.csv", index=False)

    rows = [P.test_row(deg(s, "occlusion") - deg("ssl_colon_ssl4gie", "occlusion"), analysis="H3-B2 [C]",
                       comparison=f"{s} - ssl_colon_ssl4gie", family="occlusion") for s in colon_rcp]
    P.adjust(rows, ["analysis"]).to_csv(args.out / "recipe_b2_gap.csv", index=False)

    rows = []
    for a, b in (("ssl_colon_rcp_s0", "ssl_colon_np"), ("ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_np")):
        for fam in ("occlusion", "blur"):
            rows.append(P.test_row(deg(a, fam) - deg(b, fam), analysis="H3-B3 [S]", comparison=f"{a} - {b}", family=fam))
    P.adjust(rows, ["analysis"]).to_csv(args.out / "recipe_b3_optimisation.csv", index=False)

    rows = []
    for a, b in P.run_pairs(["ssl_colon_rcp", "ssl_imnet_99k_rcp"]):
        for fam in ["occlusion", "blur"] + P.NEW:
            d = deg(a, fam) - deg(b, fam)
            rows.append({"pair": f"{a} - {b}", "family": fam, "mean_delta": float(d.mean()), "abs_mean_over_margin": abs(float(d.mean())) / P.MARGIN})
    pd.DataFrame(rows).to_csv(args.out / "recipe_run_to_run.csv", index=False)
    sd = [P.between_run_sd(vals, "geo", ["ssl_colon_rcp", "ssl_imnet_99k_rcp", "ssl_colon", "ssl_imnet_99k"],
                           ["occlusion", "blur"] + P.NEW + ["occ_mean", "occ_mucosa"], kind_label=label)
          for label, vals in (("best validation loss", v), ("best validation AUROC", out["phase3_valauroc"]))]
    pd.concat(sd, ignore_index=True).to_csv(args.out / "recipe_between_run_sd.csv", index=False)

    rows = []
    for m in RCP + OTHERS:
        row = {"model": m, "clean_auroc": float(np.mean([v[("geo", m, r, k)]["clean"] for r, k in P.CELLS]))}
        for fam in ["occlusion", "blur", "occlusion_avoid"] + P.NEW + ["occ_mean", "occ_mucosa"]:
            row[f"{fam}_deg"] = float(deg(m, fam).mean())
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / "recipe_descriptive.csv", index=False)

    P.MODELS = RCP  # PolypGen table of the new encoders, same method as phase3_analysis.py
    P.polypgen(args.cv, np.random.default_rng(20261201)).to_csv(args.out / "recipe_polypgen.csv", index=False)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
