#!/usr/bin/env python3
"""Exploratory norm-pix tests (docs/revision/exploratory_normpix.md); not part of the registered plan.

Geo regime, 15 cells, severity-averaged AUROC degradation for occlusion and blur:
  1. ssl_colon_np - ssl_colon_s0 and ssl_imnet_99k_np - ssl_imnet_99k_s0 (effect of the normalised
     pixel target): corrected repeated k-fold t-test, two-sided, unadjusted, and Bayesian posteriors with
     a +/- 0.02 region of practical equivalence;
  2. ssl_colon_np - ssl_imnet_99k_np (domain contrast within norm-pix): the same test with TOST at
     +/- 0.02 and the posteriors.
Also clean AUROC and the false-positive rate of negative frames at the frozen validation threshold
under clean, occ_a0p20 and occ_avoid_a0p20, pooled per repetition and averaged over repetitions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from colonoscopy_ssl_robustness.classification.analysis.cv_stats import paired_test  # noqa: E402
from primary_analysis import CELLS, FAMILIES, MARGIN, RATIO, degradation, load  # noqa: E402
from pool_cv_outputs import pooled  # noqa: E402

PAIRS = [
    ("ssl_colon_np", "ssl_colon_s0", "norm-pix effect, HyperKvasir"),
    ("ssl_imnet_99k_np", "ssl_imnet_99k_s0", "norm-pix effect, ImageNet-99k"),
    ("ssl_colon_np", "ssl_imnet_99k_np", "domain contrast within norm-pix"),
]
MODELS = ["ssl_colon_s0", "ssl_colon_np", "ssl_imnet_99k_s0", "ssl_imnet_99k_np", "ssl_colon_ssl4gie", "ssl_imnet", "sup_in1k"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=ROOT / "results" / "reporting_inputs" / "cv")
    parser.add_argument("--packs", type=Path, default=ROOT / "data_packs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cv_analysis")
    args = parser.parse_args()
    rows, desc, fpr_rows = [], [], []
    for kind in ("robustness", "robustness_valauroc"):
        values = load(args.inputs, "geo", kind)
        for a, b, label in PAIRS:
            for fam, tags in FAMILIES.items():
                res = paired_test(degradation(values, a, tags) - degradation(values, b, tags), test_train_ratio=RATIO, margin=MARGIN)
                rows.append({"checkpoint": kind, "comparison": label, "pair": f"{a} - {b}", "family": fam,
                             "mean_delta": res.mean, "se_corrected": res.se, "t": res.t, "p_two": res.p_two,
                             "p_tost": res.p_tost, "P_first_better": res.p_better, "P_rope": res.p_rope, "P_second_better": res.p_worse})
        for m in MODELS:
            row = {"checkpoint": kind, "model": m, "clean_auroc": float(np.mean([values[(m, r, k)]["clean"] for r, k in CELLS]))}
            for fam, tags in {**FAMILIES, "occlusion_avoid": ["occ_avoid_a0p05", "occ_avoid_a0p10", "occ_avoid_a0p20"]}.items():
                row[f"{fam}_degradation"] = float(degradation(values, m, tags).mean())
            desc.append(row)
    for m in MODELS:
        for r in range(3):
            df = pooled(args.inputs, args.packs, "geo", m, r)
            for cond in ("clean", "occ_a0p20", "occ_avoid_a0p20"):
                sub = df[(df["perturbation_id"] == cond) & (df["label"] == 0)]
                fpr_rows.append({"model": m, "rep": r, "condition": cond, "fpr": float((sub["pred"] == 1).mean())})
    tests = pd.DataFrame(rows)
    tests.to_csv(args.out / "exploratory_normpix_tests.csv", index=False)
    pd.DataFrame(desc).to_csv(args.out / "exploratory_normpix_descriptive.csv", index=False)
    fpr = pd.DataFrame(fpr_rows).groupby(["model", "condition"], as_index=False)["fpr"].mean()
    fpr.to_csv(args.out / "exploratory_normpix_fpr.csv", index=False)
    pd.set_option("display.width", 220)
    print(tests.round(4).to_string(index=False))
    print(pd.DataFrame(desc).round(4).to_string(index=False))
    print(fpr.pivot(index="model", columns="condition", values="fpr").round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
