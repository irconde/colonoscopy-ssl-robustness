#!/usr/bin/env python3
"""Viewport-mask analysis, step 6 (deviations 19 and 20, post hoc): original vs common-mask geo grid.

Domain contrasts of the primary and Phase 3 analyses for every pairing of pretraining runs (corrected
repeated k-fold t-test, TOST at 0.02, Holm, every-pairing rule), clean AUROC, false-positive rate, recall and
degradation per encoder side by side, masked minus original per encoder, and the between-run spread. Reuses
scripts/phase3_analysis.py (load_frames, cell_auroc, deg, h3d, adjust, between_run_sd).

  python scripts/mask_grid_analysis.py --orig <cv root> --mask <cv_mask root> --out <dir>
  python scripts/mask_grid_analysis.py --mask <cv_mask root> --out <dir> --runs s0,s1,s2 --grids masked

--runs (default s0,s1) sets the pretraining runs of the SSL arms. The s2 runs (deviation 20) exist on the
masked grid only, so use --grids masked with --runs s0,s1,s2. --mask is the output tree of
scripts/run_cv_mask.sh (and of run_cv_mask_s2.sh with LINK_INTO).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import phase3_analysis as P  # noqa: E402

P.FAMILIES.setdefault("jpeg", ["jpeg_q_95", "jpeg_q_75", "jpeg_q_50", "jpeg_q_30"])
P.FAMILIES.setdefault("brightness_contrast", ["bc_b0p8_c0p8", "bc_b0p8_c0p6", "bc_b0p6_c0p8", "bc_b0p6_c0p6"])
ARMS = ["ssl_colon", "ssl_imnet_99k", "ssl_colon_rcp", "ssl_imnet_99k_rcp"]
MODELS: list = []


def configure(runs):
    global MODELS
    P.set_runs(runs)
    MODELS = (["sup_in1k", "sup_imnet", "ssl_imnet"] + P.runs_of("ssl_imnet_99k") + P.runs_of("ssl_colon")
              + ["ssl_colon_ssl4gie", "ssl_colon_np", "ssl_imnet_99k_np"] + P.runs_of("ssl_colon_rcp") + P.runs_of("ssl_imnet_99k_rcp"))


configure(("s0", "s1"))
SIDE_FAMS = ["occlusion", "occlusion_avoid", "occ_mean", "occ_mucosa", "blur", "blur_ext", "bc_ext", "motion", "compound",
             "jpeg", "brightness_contrast"]
GROUPS = [("primary [C]", ["occlusion", "blur"]),
          ("Phase 2 secondary [S]", ["occlusion_avoid", "jpeg", "brightness_contrast"]),
          ("Phase 3 H3-D [C]", P.NEW),
          ("[S] mean fill", ["occ_mean"]), ("[S] mucosa fill", ["occ_mucosa"])]


def load_grid(cv, kind="phase3"):
    vals, clean_rows = {}, []
    for m in MODELS:
        for r, k in P.CELLS:
            f = P.load_frames(cv, "geo", m, r, k, kind)
            if f is None:
                raise SystemExit(f"missing {kind} {m} r{r} f{k} in {cv}")
            vals[("geo", m, r, k)] = P.cell_auroc(f)
            for cond in ("clean", "occ_a0p20", "occfill_mean_a0p20", "occfill_mucosa_a0p20"):
                s = f[f.perturbation_id == cond]
                y, p = s.label.to_numpy(), s.pred.to_numpy()
                clean_rows.append(dict(model=m, rep=r, fold=k, condition=cond, fpr=((p == 1) & (y == 0)).sum() / (y == 0).sum(),
                                       recall=((p == 1) & (y == 1)).sum() / (y == 1).sum()))
    return vals, pd.DataFrame(clean_rows)


def table5(vals, grid):
    out = []
    for label, fams in GROUPS:
        t = P.h3d(vals, "geo", label, fams)
        t["grid"] = grid
        out.append(t)
    t = pd.concat(out, ignore_index=True)
    s4 = []
    for label, fams in GROUPS:  # SSL4GIE in place of the two SSL-Colon runs (descriptive, as in the paper)
        rows = []
        for tt in P.runs_of("ssl_imnet_99k"):
            for fam in fams:
                dc = P.deg(vals, "geo", "ssl_colon_ssl4gie", P.FAMILIES[fam])
                rows.append(P.test_row(dc - P.deg(vals, "geo", tt, P.FAMILIES[fam]), analysis=label, combination=f"ssl4gie+{tt}",
                                       contrast="SSL-Colon-SSL4GIE vs SSL-ImNet-99k", pairing=f"ssl_colon_ssl4gie vs {tt}", family=fam))
                rows.append(P.test_row(dc - P.deg(vals, "geo", "sup_in1k", P.FAMILIES[fam]), analysis=label, combination=f"ssl4gie+{tt}",
                                       contrast="SSL-Colon-SSL4GIE vs SUP-IN1k", pairing="ssl_colon_ssl4gie vs sup_in1k", family=fam))
        x = P.adjust(rows, ["analysis", "combination"])
        x["grid"] = grid
        s4.append(x)
    t = pd.concat([t] + s4, ignore_index=True)
    summ = t.groupby(["grid", "analysis", "contrast", "family"]).agg(
        d_min=("mean_delta", "min"), d_max=("mean_delta", "max"), holm_p_two_max=("p_two_holm", "max"),
        holm_p_tost_max=("p_tost_holm", "max"),
        outcome=("outcome", lambda o: o.iloc[0] if o.nunique() == 1 else "not claimed (" + ", ".join(sorted(set(o))) + ")")).reset_index()
    return t, summ


def side(vals, clean, grid):
    rows = []
    for m in MODELS:
        row = dict(grid=grid, model=m, clean_auroc=np.mean([vals[("geo", m, r, k)]["clean"] for r, k in P.CELLS]))
        c = clean[clean.model == m].groupby("condition")[["fpr", "recall"]].mean()
        for cond in c.index:
            row[f"fpr_{cond}"], row[f"recall_{cond}"] = c.at[cond, "fpr"], c.at[cond, "recall"]
        for fam in SIDE_FAMS:
            row[f"deg_{fam}"] = P.deg(vals, "geo", m, P.FAMILIES[fam]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def paired_changes(vo, vm, co, cm):
    """masked - original per encoder (cells matched), corrected t-test CI."""
    from scipy import stats
    from colonoscopy_ssl_robustness.classification.analysis.cv_stats import corrected_se
    rows = []
    for m in MODELS:
        series = {"clean_auroc": (np.array([vm[("geo", m, r, k)]["clean"] for r, k in P.CELLS]),
                                  np.array([vo[("geo", m, r, k)]["clean"] for r, k in P.CELLS]))}
        for fam in SIDE_FAMS:
            series[f"deg_{fam}"] = (P.deg(vm, "geo", m, P.FAMILIES[fam]), P.deg(vo, "geo", m, P.FAMILIES[fam]))
        for cond in ("clean", "occ_a0p20"):
            a = cm[(cm.model == m) & (cm.condition == cond)].sort_values(["rep", "fold"]).fpr.to_numpy()
            b = co[(co.model == m) & (co.condition == cond)].sort_values(["rep", "fold"]).fpr.to_numpy()
            series[f"fpr_{cond}"] = (a, b)
        for name, (a, b) in series.items():
            d = a - b
            se = corrected_se(d, P.RATIO)
            t = stats.t.ppf(0.975, len(d) - 1)
            p = 2 * stats.t.sf(abs(d.mean() / se), len(d) - 1) if se > 0 else np.nan
            rows.append(dict(model=m, quantity=name, original=b.mean(), masked=a.mean(), diff=d.mean(),
                             ci_lo=d.mean() - t * se, ci_hi=d.mean() + t * se, p=p))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", type=Path, default=REPO / "checkpoints/classification/cv")
    ap.add_argument("--mask", type=Path, default=REPO / "checkpoints/classification/cv_mask")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", default="s0,s1", help="pretraining runs of the SSL arms (default s0,s1)")
    ap.add_argument("--grids", default="original,masked", help="grids to analyse (default original,masked)")
    a = ap.parse_args()
    configure(P.parse_runs(a.runs))
    grids = [g.strip() for g in a.grids.split(",") if g.strip()]
    a.out.mkdir(parents=True, exist_ok=True)
    res = {}
    for grid, cv in (("original", a.orig), ("masked", a.mask)):
        if grid not in grids:
            continue
        vals, clean = load_grid(cv)
        res[grid] = (vals, clean)
        pd.DataFrame([{"model": m, "rep": r, "fold": k, **v} for (_, m, r, k), v in vals.items()]).to_csv(a.out / f"cell_auroc_{grid}.csv", index=False)
        clean.to_csv(a.out / f"cell_fpr_recall_{grid}.csv", index=False)
    t5, s5, sides = [], [], []
    for grid, (vals, clean) in res.items():
        t, s = table5(vals, grid)
        t5.append(t); s5.append(s); sides.append(side(vals, clean, grid))
    pd.concat(t5).to_csv(a.out / "domain_contrasts_all_pairings.csv", index=False)
    s5 = pd.concat(s5)
    s5.to_csv(a.out / "table5_style_original_vs_masked.csv", index=False)
    sd = pd.concat(sides)
    sd.to_csv(a.out / "side_by_side_per_encoder.csv", index=False)
    if "original" in res and "masked" in res:
        pc = paired_changes(res["original"][0], res["masked"][0], res["original"][1], res["masked"][1])
        pc.to_csv(a.out / "masked_minus_original_per_encoder.csv", index=False)
    brs = []
    for grid, (vals, _) in res.items():
        x = P.between_run_sd(vals, "geo", ARMS, SIDE_FAMS)
        x.insert(0, "grid", grid)
        brs.append(x)
    pd.concat(brs, ignore_index=True).to_csv(a.out / "between_run_sd.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(s5[s5.contrast.str.startswith("SSL-Colon vs")].round(4).to_string())


if __name__ == "__main__":
    main()
