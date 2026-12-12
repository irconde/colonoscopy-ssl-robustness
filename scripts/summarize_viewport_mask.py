#!/usr/bin/env python3
"""Viewport-mask analysis, step 5 (deviation 19, post hoc): summary of the test-time mask evaluation.

Reads <dir>/cells/metrics_r*f*.csv of scripts/eval_viewport_mask.py and writes metrics_all_cells.csv,
summary_by_encoder.csv (clean AUROC, false-positive rate and recall without and with M, black-occlusion
degradation, differences with corrected repeated k-fold t intervals) and condition_means_by_encoder.csv.

  python scripts/summarize_viewport_mask.py --dir <dir>
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from colonoscopy_ssl_robustness.classification.analysis.cv_stats import corrected_se  # noqa: E402

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--dir", required=True, help="--out folder of scripts/eval_viewport_mask.py")
OUT = _ap.parse_args().dir
RATIO = 40.0 / 120.0  # scripts/primary_analysis.py:32
OCC = ["occ_a0p05", "occ_a0p10", "occ_a0p20"]

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/cells/metrics_r*f*.csv"))], ignore_index=True)
d.to_csv(f"{OUT}/metrics_all_cells.csv", index=False)

GROUPS = {  # display unit -> member runs (two-run encoders are averaged per cell)
    "sup_in1k": ["sup_in1k"], "sup_imnet": ["sup_imnet"], "ssl_imnet": ["ssl_imnet"],
    "ssl_imnet_99k (s0,s1)": ["ssl_imnet_99k_s0", "ssl_imnet_99k_s1"], "ssl_colon (s0,s1)": ["ssl_colon_s0", "ssl_colon_s1"],
    "ssl_colon_ssl4gie": ["ssl_colon_ssl4gie"], "ssl_colon_np": ["ssl_colon_np"], "ssl_imnet_99k_np": ["ssl_imnet_99k_np"],
    "ssl_colon_rcp (s0,s1)": ["ssl_colon_rcp_s0", "ssl_colon_rcp_s1"], "ssl_imnet_99k_rcp (s0,s1)": ["ssl_imnet_99k_rcp_s0", "ssl_imnet_99k_rcp_s1"],
}
for m in sorted(d.model.unique()):
    GROUPS.setdefault(m, [m])
FAMILY = {"sup_in1k": "supervised", "sup_imnet": "supervised", "ssl_imnet": "MAE public ImageNet",
          "ssl_imnet_99k (s0,s1)": "baseline-recipe MAE", "ssl_colon (s0,s1)": "baseline-recipe MAE",
          "ssl_imnet_99k_s0": "baseline-recipe MAE", "ssl_imnet_99k_s1": "baseline-recipe MAE",
          "ssl_colon_s0": "baseline-recipe MAE", "ssl_colon_s1": "baseline-recipe MAE",
          "ssl_colon_ssl4gie": "SSL4GIE weights", "ssl_colon_np": "baseline recipe + norm-pix", "ssl_imnet_99k_np": "baseline recipe + norm-pix",
          "ssl_colon_rcp (s0,s1)": "SSL4GIE-recipe MAE", "ssl_imnet_99k_rcp (s0,s1)": "SSL4GIE-recipe MAE",
          "ssl_colon_rcp_s0": "SSL4GIE-recipe MAE", "ssl_colon_rcp_s1": "SSL4GIE-recipe MAE",
          "ssl_imnet_99k_rcp_s0": "SSL4GIE-recipe MAE", "ssl_imnet_99k_rcp_s1": "SSL4GIE-recipe MAE"}


def cellvals(members, cond, metric):
    x = d[d.model.isin(members) & (d.condition == cond)].groupby(["rep", "fold"])[metric].mean()
    return x.sort_index()


def ci(diff):
    diff = np.asarray(diff, float)
    se = corrected_se(diff, RATIO)
    t = stats.t.ppf(0.975, len(diff) - 1)
    p = 2 * stats.t.sf(abs(diff.mean() / se), len(diff) - 1) if se > 0 else np.nan
    return diff.mean(), diff.mean() - t * se, diff.mean() + t * se, p, diff.min(), diff.max()


rows = []
for unit, members in GROUPS.items():
    if not d.model.isin(members).any():
        continue
    v = {c: {m: cellvals(members, c, m) for m in ("auroc", "auprc", "fpr_neg", "recall_pos")}
         for c in ["clean", "clean+M"] + OCC + [o + "+M" for o in OCC] + ["occfill_mean_a0p20+M"]}
    deg = v["clean"]["auroc"] - sum(v[o]["auroc"] for o in OCC) / 3
    degM = v["clean+M"]["auroc"] - sum(v[o + "+M"]["auroc"] for o in OCC) / 3
    dfpr = sum(v[o]["fpr_neg"] for o in OCC) / 3 - v["clean"]["fpr_neg"]
    dfprM = sum(v[o + "+M"]["fpr_neg"] for o in OCC) / 3 - v["clean+M"]["fpr_neg"]
    r = dict(unit=unit, family=FAMILY.get(unit, ""), n_runs=len(members), n_cells=len(v["clean"]["auroc"]))
    for c in v:
        for m in ("auroc", "auprc", "fpr_neg", "recall_pos"):
            r[f"{c}|{m}"] = v[c][m].mean()
    for name, diff in [("dAUROC_clean+M_minus_clean", v["clean+M"]["auroc"] - v["clean"]["auroc"]),
                       ("dFPR_clean+M_minus_clean", v["clean+M"]["fpr_neg"] - v["clean"]["fpr_neg"]),
                       ("dRecall_clean+M_minus_clean", v["clean+M"]["recall_pos"] - v["clean"]["recall_pos"]),
                       ("deg_AUROC_black_occ_noM", deg), ("deg_AUROC_black_occ_M", degM),
                       ("deg_M_minus_noM", degM - deg),
                       ("dFPR_occ_avg_vs_clean_noM", dfpr), ("dFPR_occ_avg_vs_clean_M", dfprM),
                       ("dFPR_occ20_minus_clean_noM", v["occ_a0p20"]["fpr_neg"] - v["clean"]["fpr_neg"]),
                       ("dFPR_occ20M_minus_cleanM", v["occ_a0p20+M"]["fpr_neg"] - v["clean+M"]["fpr_neg"]),
                       ("dFPR_meanfill20M_minus_cleanM", v["occfill_mean_a0p20+M"]["fpr_neg"] - v["clean+M"]["fpr_neg"]),
                       ("dFPR_occ20M_minus_meanfill20M", v["occ_a0p20+M"]["fpr_neg"] - v["occfill_mean_a0p20+M"]["fpr_neg"])]:
        m_, lo, hi, p, mn, mx = ci(diff)
        r[f"{name}|mean"] = m_; r[f"{name}|ci_lo"] = lo; r[f"{name}|ci_hi"] = hi; r[f"{name}|p"] = p
        r[f"{name}|min"] = mn; r[f"{name}|max"] = mx
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/summary_by_encoder.csv", index=False)

# per-condition table (mean over cells) per unit
long = []
for unit, members in GROUPS.items():
    for c in d.condition.unique():
        for m in ("auroc", "auprc", "fpr_neg", "recall_pos"):
            x = cellvals(members, c, m)
            if len(x):
                long.append(dict(unit=unit, condition=c, metric=m, mean=x.mean(), sd=x.std(ddof=1), min=x.min(), max=x.max(), n_cells=len(x)))
pd.DataFrame(long).to_csv(f"{OUT}/condition_means_by_encoder.csv", index=False)

# sanity
s = d[d.condition.isin(["clean"] + OCC)]
print("max |AUROC - stored|", (s.auroc - s.stored_auroc).abs().max(), "max |FPR - stored|", (s.fpr_neg - s.stored_fpr_neg).abs().max(),
      "max prob diff", d.max_abs_prob_diff_vs_stored.max(), "cells", d.groupby(["rep", "fold"]).ngroups, "runs", d.groupby(["rep", "fold", "model"]).ngroups)
print("runtime per cell (s):", d.groupby(["rep", "fold"]).cell_runtime_s.first().describe().round(1).to_dict())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
main = S[["unit", "family", "clean|auroc", "clean+M|auroc", "dAUROC_clean+M_minus_clean|ci_lo", "dAUROC_clean+M_minus_clean|ci_hi",
          "clean|fpr_neg", "clean+M|fpr_neg", "dFPR_clean+M_minus_clean|ci_lo", "dFPR_clean+M_minus_clean|ci_hi",
          "clean|recall_pos", "clean+M|recall_pos"]]
print(main.round(4).to_string())
occ = S[["unit", "deg_AUROC_black_occ_noM|mean", "deg_AUROC_black_occ_M|mean", "deg_M_minus_noM|ci_lo", "deg_M_minus_noM|ci_hi",
         "occ_a0p20|fpr_neg", "occ_a0p20+M|fpr_neg", "dFPR_occ20_minus_clean_noM|mean", "dFPR_occ20M_minus_cleanM|mean",
         "dFPR_occ_avg_vs_clean_noM|mean", "dFPR_occ_avg_vs_clean_M|mean", "occfill_mean_a0p20+M|fpr_neg", "occfill_mean_a0p20+M|auroc"]]
print(occ.round(4).to_string())
