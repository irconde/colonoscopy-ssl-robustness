#!/usr/bin/env python3
"""H3-B2 with SSL-Colon-SSL4GIE at the rate of SSL-Colon-rcp s0 (deviation 18, sensitivity analysis).

ssl_colon_rcp_s{0,1} - ssl_colon_ssl4gie, black occlusion, geo, TOST at +/- 0.02 with Holm over the two
runs, as recipe_analysis.py. SSL-Colon-SSL4GIE takes the refitted cell from --refit where one exists
(scripts/run_ssl4gie_rcp_rate.sh) and the primary cell from --base otherwise. Both checkpoints (best
validation loss, best validation AUROC). The primary H3-B2 is recomputed from --base as a reference.
Also reports blur and the per-cell rates. Writes ssl4gie_rcp_rate_b2.csv and ssl4gie_rcp_rate_cells.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import phase3_analysis as P  # noqa: E402

MODEL, RCP = "ssl_colon_ssl4gie", ["ssl_colon_rcp_s0", "ssl_colon_rcp_s1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    ap.add_argument("--refit", type=Path, default=ROOT / "checkpoints" / "classification" / "cv_ssl4gie_rcp_rate")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "revision" / "phase3")
    args = ap.parse_args()
    rows, cells = [], []
    for kind in ("phase3", "phase3_valauroc"):
        v = {}
        for m in RCP + [MODEL]:
            for r, k in P.CELLS:
                v[("geo", m, r, k)] = P.cell_auroc(P.load_frames(args.base, "geo", m, r, k, kind))
        refit, refitted = {}, {}
        for r, k in P.CELLS:
            f = P.load_frames(args.refit, "geo", MODEL, r, k, kind)
            refitted[(r, k)] = f is not None
            refit[("geo", "refit", r, k)] = P.cell_auroc(f) if f is not None else v[("geo", MODEL, r, k)]
        if kind == "phase3":
            occ = P.FAMILIES["occlusion"]
            deg_primary, deg_refit = P.deg(v, "geo", MODEL, occ), P.deg(refit, "geo", "refit", occ)
            for i, (r, k) in enumerate(P.CELLS):
                cell = args.base / "geo" / f"r{r}" / f"f{k}"
                cells.append({"rep": r, "fold": k, "refitted": refitted[(r, k)],
                              "rate_primary": (cell / MODEL / "selected_lr").read_text().strip(),
                              "rate_rcp_s0": (cell / RCP[0] / "selected_lr").read_text().strip(),
                              "occ_deg_primary": float(deg_primary[i]), "occ_deg_refit": float(deg_refit[i]),
                              "clean_primary": v[("geo", MODEL, r, k)]["clean"],
                              "clean_refit": refit[("geo", "refit", r, k)]["clean"]})
        v.update(refit)
        for variant, ref in (("primary rate (SSL-Colon s0)", MODEL), ("rate of SSL-Colon-rcp s0", "refit")):
            for fam in ("occlusion", "blur"):
                rr = [P.test_row(P.deg(v, "geo", s, P.FAMILIES[fam]) - P.deg(v, "geo", ref, P.FAMILIES[fam]),
                                 checkpoint=kind, ssl4gie=variant, family=fam, comparison=f"{s} - {MODEL}") for s in RCP]
                rows.append(P.adjust(rr, ["checkpoint"]))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(args.out / "ssl4gie_rcp_rate_b2.csv", index=False)
    pd.DataFrame(cells).to_csv(args.out / "ssl4gie_rcp_rate_cells.csv", index=False)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
