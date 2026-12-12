#!/usr/bin/env python3
"""Post hoc contrasts between pretraining recipes at a fixed corpus (SSL4GIE recipe `rcp` vs baseline recipe).

Not in either analysis plan. On the per-cell degradations of the geo grid: recipe within corpus for every
pairing of runs (Holm within family), recipe and corpus main effects and their interaction on the per-cell
means over runs (Holm over the effects of each family), the interaction per run pairing, and the between-run
spread. Reuses scripts/phase3_analysis.py (load_frames, cell_auroc, deg, test_row with the corrected repeated
k-fold t-test and TOST at 0.02, Holm via adjust).

  python scripts/recipe_corpus_test.py --cv <grid root containing geo/r*/f*/<model>/> --out <dir> [--runs s0,s1,s2]

--cv is the primary grid (checkpoints/classification/cv) or the common-mask grid (cv_mask, deviation 19);
--runs (default s0,s1) sets the pretraining runs of every arm (s2 exists on the masked grid only).
"""
import argparse
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))
import phase3_analysis as P  # noqa: E402
from colonoscopy_ssl_robustness.classification.analysis.cv_stats import corrected_se  # noqa: E402

FAMS = {"occlusion": P.FAMILIES["occlusion"], "blur": P.FAMILIES["blur"],
        "fill_mean_mucosa": P.FAMILIES["occ_mean"] + P.FAMILIES["occ_mucosa"],
        "occ_mean": P.FAMILIES["occ_mean"], "occ_mucosa": P.FAMILIES["occ_mucosa"]}
CORPORA = {"HyperKvasir": ("ssl_colon_rcp", "ssl_colon"), "ImageNet-99k": ("ssl_imnet_99k_rcp", "ssl_imnet_99k")}
RUNS = ("s0", "s1")


def ci_row(d, **labels):
    row = P.test_row(np.asarray(d, float), **labels)
    se = corrected_se(d, P.RATIO)
    t = stats.t.ppf(0.975, len(d) - 1)
    row["ci_lo"], row["ci_hi"] = row["mean_delta"] - t * se, row["mean_delta"] + t * se
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=Path, default=REPO / "checkpoints/classification/cv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kind", default="phase3")
    ap.add_argument("--runs", default="s0,s1", help="pretraining runs of every arm (default s0,s1)")
    a = ap.parse_args()
    global RUNS
    RUNS = tuple(x.strip() for x in a.runs.split(",") if x.strip())
    a.out.mkdir(parents=True, exist_ok=True)
    models = [f"{m}_{s}" for pair in CORPORA.values() for m in pair for s in RUNS]
    vals = {}
    for m in models:
        for r, k in P.CELLS:
            f = P.load_frames(a.cv, "geo", m, r, k, a.kind)
            if f is None:
                raise SystemExit(f"missing {a.kind} {m} r{r} f{k} under {a.cv}")
            vals[("geo", m, r, k)] = P.cell_auroc(f)
    deg = {(m, fam): P.deg(vals, "geo", m, conds) for m in models for fam, conds in FAMS.items()}
    pd.DataFrame([{"model": m, "family": fam, "rep": r, "fold": k, "degradation": deg[(m, fam)][i]}
                  for (m, fam) in deg for i, (r, k) in enumerate(P.CELLS)]).to_csv(a.out / "cell_degradation.csv", index=False)

    # 1. recipe within corpus, every pairing (rcp si x base sj): 8 tests per family, Holm within family
    rows = []
    for fam in FAMS:
        for corpus, (rcp, base) in CORPORA.items():
            for si, sj in product(RUNS, RUNS):
                rows.append(ci_row(deg[(f"{rcp}_{si}", fam)] - deg[(f"{base}_{sj}", fam)], family=fam, corpus=corpus,
                                   pairing=f"{rcp}_{si} - {base}_{sj}"))
    rec = P.adjust(rows, ["family"])
    rec.to_csv(a.out / "recipe_within_corpus_pairings.csv", index=False)

    # 2. per-cell means over runs: recipe and corpus main effects, interaction; Holm over the 3 per family
    rows = []
    for fam in FAMS:
        mean = lambda m: sum(deg[(f"{m}_{s}", fam)] for s in RUNS) / len(RUNS)  # noqa: E731
        rec_h = mean("ssl_colon_rcp") - mean("ssl_colon")
        rec_i = mean("ssl_imnet_99k_rcp") - mean("ssl_imnet_99k")
        cor_b = mean("ssl_colon") - mean("ssl_imnet_99k")
        cor_r = mean("ssl_colon_rcp") - mean("ssl_imnet_99k_rcp")
        for name, d in (("recipe effect, HyperKvasir (rcp - baseline)", rec_h),
                        ("recipe effect, ImageNet-99k (rcp - baseline)", rec_i),
                        ("corpus effect, baseline recipe (HyperKvasir - ImageNet-99k)", cor_b),
                        ("corpus effect, rcp recipe (HyperKvasir - ImageNet-99k)", cor_r),
                        ("recipe main effect (mean over corpora)", (rec_h + rec_i) / 2),
                        ("corpus main effect (mean over recipes)", (cor_b + cor_r) / 2),
                        ("interaction (recipe effect HyperKvasir - recipe effect ImageNet-99k)", rec_h - rec_i),
                        ("|recipe main| - |corpus main| (per cell, descriptive)", np.abs((rec_h + rec_i) / 2) - np.abs((cor_b + cor_r) / 2))):
            rows.append(ci_row(d, family=fam, contrast=name))
    eff = P.adjust(rows, ["family"])
    eff.to_csv(a.out / "main_effects_interaction.csv", index=False)

    # 3. interaction per matched run pairing
    rows = []
    for fam in FAMS:
        for si, sj in product(RUNS, RUNS):
            d = (deg[(f"ssl_colon_rcp_{si}", fam)] - deg[(f"ssl_colon_{sj}", fam)]) - \
                (deg[(f"ssl_imnet_99k_rcp_{si}", fam)] - deg[(f"ssl_imnet_99k_{sj}", fam)])
            rows.append(ci_row(d, family=fam, pairing=f"rcp_{si} - base_{sj}"))
    P.adjust(rows, ["family"]).to_csv(a.out / "interaction_pairings.csv", index=False)
    P.set_runs(RUNS)
    P.between_run_sd(vals, "geo", [m for pair in CORPORA.values() for m in pair],
                     ["occlusion", "blur", "occ_mean", "occ_mucosa"]).to_csv(a.out / "between_run_sd.csv", index=False)

    means = pd.DataFrame([{"model": m, "family": fam, "mean_degradation": deg[(m, fam)].mean()} for (m, fam) in deg])
    means.pivot(index="model", columns="family", values="mean_degradation").to_csv(a.out / "mean_degradation.csv")
    cols = ["family", "corpus", "pairing", "mean_delta", "ci_lo", "ci_hi", "p_two", "p_two_holm", "p_tost", "p_tost_holm", "outcome"]
    pd.set_option("display.width", 250)
    print(rec[cols].round(4).to_string())
    print(eff[["family", "contrast", "mean_delta", "ci_lo", "ci_hi", "p_two", "p_two_holm", "p_tost", "p_tost_holm", "outcome"]].round(4).to_string())


if __name__ == "__main__":
    main()
