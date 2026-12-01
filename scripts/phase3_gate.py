#!/usr/bin/env python3
"""Determinism gate of Phase 3 (docs/revision/phase3_plan.md, section 2).

For every evaluated cell, the per-frame probabilities of the anchor conditions (clean, blur_sigma_1p0,
jpeg_q_50, occ_a0p10) in the Phase 3 output must equal the Phase 2 output of the same checkpoint:
max |difference| <= 1e-5 and AUROC equal to 1e-6. Outputs are joined to their packs row by row
(the evaluation writes one output row per pack row, in pack order).

Usage: phase3_gate.py [--cv checkpoints/classification/cv] [--pairs P2_OUT_CSV P3_OUT_CSV R K ...]
Without --pairs every finished phase3 and phase3_valauroc directory under --cv is checked.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ANCHORS = ["clean", "blur_sigma_1p0", "jpeg_q_50", "occ_a0p10"]


def joined(out_csv: Path, pack_csv: Path) -> pd.DataFrame:
    out = pd.read_csv(out_csv)
    pack = pd.read_csv(pack_csv, usecols=["frame_id", "perturbation_id", "label"])
    if len(out) != len(pack) or not (out["frame_id"].values == pack["frame_id"].values).all():
        raise ValueError(f"{out_csv}: rows do not match {pack_csv}")
    return out.assign(perturbation_id=pack["perturbation_id"].values)


def compare(p2_csv: Path, p3_csv: Path, r: int, k: int) -> tuple[float, float]:
    packs = ROOT / "data_packs"
    a = joined(p2_csv, packs / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv")
    b = joined(p3_csv, packs / f"sun_cv5_r{r}_f{k}_perturb3" / "test.csv")
    worst_p, worst_auc = 0.0, 0.0
    for cond in ANCHORS:
        x = a[a.perturbation_id == cond].set_index("frame_id").sort_index()
        y = b[b.perturbation_id == cond].set_index("frame_id").sort_index()
        if not x.index.equals(y.index):
            raise ValueError(f"{p3_csv}: frames of {cond} differ")
        worst_p = max(worst_p, float(np.abs(x["prob"].values - y["prob"].values).max()))
        worst_auc = max(worst_auc, abs(roc_auc_score(x["label"], x["prob"]) - roc_auc_score(y["label"], y["prob"])))
    return worst_p, worst_auc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    parser.add_argument("--pairs", nargs="+")
    args = parser.parse_args()
    jobs = []
    if args.pairs:
        p = args.pairs
        jobs = [(Path(p[i]), Path(p[i + 1]), int(p[i + 2]), int(p[i + 3])) for i in range(0, len(p), 4)]
    else:
        for kind, ref in (("phase3", "robustness"), ("phase3_valauroc", "robustness_valauroc")):
            for done in sorted(args.cv.glob(f"*/r*/f*/*/{kind}/DONE")):
                cell = done.parent.parent
                r, k = int(cell.parent.parent.name[1:]), int(cell.parent.name[1:])
                p3 = next(done.parent.rglob("*_test_outputs.csv"))
                p2 = next((cell / ref).rglob("*_test_outputs.csv"))
                jobs.append((p2, p3, r, k))
    failures = 0
    for p2, p3, r, k in jobs:
        dp, da = compare(p2, p3, r, k)
        ok = dp <= 1e-5 and da <= 1e-6
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} max|dp|={dp:.2e} max|dAUROC|={da:.2e} {p3}")
    print(f"{len(jobs)} checked, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
