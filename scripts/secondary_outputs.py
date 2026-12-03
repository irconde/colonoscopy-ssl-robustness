#!/usr/bin/env python3
"""Secondary outputs of the cross-validation analysis (analysis_plan.md, section 6).

Inputs: the pooled per-frame tables written by pool_cv_outputs.py and the per-cell AUROC tables of
primary_analysis.py. Outputs (CSV under --out, figures under --figures):
  absolute_metrics.csv        positive-class recall, F1 (frozen validation threshold) and AUROC per
                              condition, encoder and regime, pooled per repetition, mean over repetitions;
                              auroc_retention computed per cell (see retention_above_one.csv)
  clean_ranking.csv           clean AUROC per encoder and repetition (pooled) with ranks
  coverage_recall.csv         occlusion recall of positive frames by polyp-coverage stratum, and
                              occlusion_avoid vs occlusion recall
  retention_above_one.csv     conditions with AUROC retention above 1.0, per regime; retention is
                              perturbed / clean AUROC of the same cell, averaged over the 15 cells
  effective_robustness.csv    per-encoder offset from a common linear fit of perturbed vs clean AUROC
  figures/effective_robustness_<regime>.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["sup_in1k", "sup_imnet", "ssl_imnet", "ssl_imnet_99k_s0", "ssl_imnet_99k_s1", "ssl_colon_s0", "ssl_colon_s1", "ssl_colon_ssl4gie"]
FAMILY_TAGS = {
    "occlusion": ["occ_a0p05", "occ_a0p10", "occ_a0p20"],
    "blur": ["blur_sigma_0p5", "blur_sigma_1p0", "blur_sigma_1p5", "blur_sigma_2p0"],
}


def metrics(df: pd.DataFrame) -> dict:
    y, p, s = df["label"].values, df["pred"].values, df["prob"].values
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    auroc = float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
    return {"recall": recall, "f1": f1, "auroc": auroc}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--analysis", type=Path, default=ROOT / "results" / "cv_analysis")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs" / "revision" / "figures")
    args = parser.parse_args()
    pooled = args.analysis / "pooled"
    abs_rows, cov_rows = [], []
    for regime in ("geo", "full"):
        for m in MODELS:
            for r in range(3):
                df = pd.read_csv(pooled / regime / f"{m}_r{r}.csv.gz")
                for cond, sub in df.groupby("perturbation_id"):
                    abs_rows.append({"regime": regime, "model": m, "rep": r, "condition": cond, **metrics(sub)})
                pos = df[(df["label"] == 1) & df["perturbation_id"].str.startswith("occ_")]
                pos = pos.assign(kind=np.where(pos["perturbation_id"].str.startswith("occ_avoid"), "occlusion_avoid", "occlusion"))
                bins = pd.cut(pos["polyp_coverage"], [-1e-9, 0.0, 0.1, 0.5, 1.0], labels=["0", "(0,0.1]", "(0.1,0.5]", "(0.5,1]"])
                for (kind, stratum), sub in pos.groupby([pos["kind"], bins], observed=True):
                    cov_rows.append({"regime": regime, "model": m, "rep": r, "kind": kind, "coverage": str(stratum), "n": len(sub), "recall": float((sub["pred"] == 1).mean())})
    absolute = pd.DataFrame(abs_rows)
    mean_abs = absolute.groupby(["regime", "model", "condition"], as_index=False)[["recall", "f1", "auroc"]].mean()
    # AUROC retention per cell (perturbed / clean AUROC of the same cell), then mean over the 15 cells
    ret_rows = []
    for regime in ("geo", "full"):
        label = "primary" if regime == "geo" else "secondary_full"
        cells = pd.read_csv(args.analysis / f"{label}_cell_auroc.csv")
        conds = [c for c in cells.columns if c not in ("model", "rep", "fold", "ALL-perturbed")]
        for c in conds:
            per_cell = cells.assign(ret=cells[c] / cells["clean"]).groupby("model")["ret"].mean()
            ret_rows += [{"regime": regime, "model": m, "condition": c, "auroc_retention": v} for m, v in per_cell.items()]
    mean_abs = mean_abs.merge(pd.DataFrame(ret_rows), on=["regime", "model", "condition"], how="left")
    mean_abs.to_csv(args.analysis / "absolute_metrics.csv", index=False)

    ranking = absolute[absolute["condition"] == "clean"][["regime", "model", "rep", "auroc"]].copy()
    ranking["rank"] = ranking.groupby(["regime", "rep"])["auroc"].rank(ascending=False)
    ranking.to_csv(args.analysis / "clean_ranking.csv", index=False)

    coverage = pd.DataFrame(cov_rows)
    coverage.groupby(["regime", "model", "kind", "coverage"], as_index=False)[["n", "recall"]].mean().to_csv(args.analysis / "coverage_recall.csv", index=False)

    above = mean_abs[(mean_abs["condition"] != "clean") & (mean_abs["auroc_retention"] > 1.0)]
    above.to_csv(args.analysis / "retention_above_one.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.figures.mkdir(parents=True, exist_ok=True)
    eff_rows = []
    for regime in ("geo", "full"):
        label = "primary" if regime == "geo" else "secondary_full"
        cells = pd.read_csv(args.analysis / f"{label}_cell_auroc.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, (fam, tags) in zip(axes, FAMILY_TAGS.items()):
            x = cells["clean"].values
            y = cells[tags].mean(axis=1).values
            slope, intercept = np.polyfit(x, y, 1)
            cells_fam = cells.assign(resid=y - (slope * x + intercept))
            for m in MODELS:
                sel = cells_fam["model"] == m
                ax.scatter(x[sel], y[sel], s=12, label=m)
                eff_rows.append({"regime": regime, "family": fam, "model": m, "offset_mean": float(cells_fam.loc[sel, "resid"].mean()), "slope": slope, "intercept": intercept})
            lo, hi = x.min(), x.max()
            ax.plot([lo, hi], [slope * lo + intercept, slope * hi + intercept], color="black", lw=1)
            ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, ls="--")
            ax.set_xlabel("clean AUROC (per cell)")
            ax.set_ylabel(f"{fam} AUROC, mean over severities")
            ax.set_title(f"{regime}: {fam}")
        axes[1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(args.figures / f"effective_robustness_{regime}.png", dpi=150)
        plt.close(fig)
    pd.DataFrame(eff_rows).to_csv(args.analysis / "effective_robustness.csv", index=False)
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
