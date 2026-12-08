#!/usr/bin/env python3
"""Phase 3 analysis (docs/revision/phase3_plan.md, tag phase3-plan-v1).

--runs (default s0,s1) sets the pretraining runs of the SSL arms; with s0,s1 the outputs are the registered ones.

Reads the per-frame outputs of the Phase 2 robustness evaluations (robustness, robustness_valauroc)
and of the Phase 3 evaluations (phase3, phase3_valauroc, polypgen) under --cv, joins them row by row
with their packs, and writes CSV tables to --out:

  cell_auroc_<kind>.csv        AUROC per regime, model, cell and condition
  h3d_domain.csv               H3-D (+ full regime and valauroc sensitivity, labelled)
  h3r_recipe.csv               H3-R (+ the s1 check and valauroc sensitivity)
  h3e_domain_normpix.csv       H3-E
  h3o_occluder.csv             H3-O and the domain contrasts with the alternative occluders
  run_to_run.csv               differences between the runs of the same corpus per family (s0 - s1, ...)
  between_run_sd.csv           spread of the runs of each arm (SD of run means; mean per-cell SD)
  decomposition.csv            section 5: N_eff, C_eff, T_eff per encoder (+ decision)
  coverage_strata.csv          section 5: recall retention per stratum and severity, F1 retention
  fpr_fills.csv                false-positive rate of negatives per occluder and severity
  additivity.csv               section 8: compound interaction terms
  range_inside_outside.csv     section 8: degradation by augmentation range
  absolute_metrics.csv         section 8: AUROC, positive-class recall and F1 per condition
  effective_robustness.csv     section 8: offsets per family
  polypgen.csv                 section 6
  descriptive.csv              mean degradation per family, model and regime
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from colonoscopy_ssl_robustness.classification.analysis.cv_stats import holm, outcome, paired_test  # noqa: E402

PACKS = ROOT / "data_packs"
import os  # noqa: E402

# PHASE3_TEST_CELLS="0:0,0:1,..." restricts the cells, only to test the script on a partial grid.
CELLS = ([tuple(int(x) for x in c.split(":")) for c in os.environ["PHASE3_TEST_CELLS"].split(",")]
         if os.environ.get("PHASE3_TEST_CELLS") else [(r, k) for r in range(3) for k in range(5)])
SEEDS = {0: 47, 1: 29, 2: 13}
MARGIN, RATIO, N_BOOT = 0.02, 40.0 / 120.0, 2000
# Pretraining runs of each SSL arm entering the contrasts ("every pairing" rule, deviation 3). The
# registered analyses use ("s0", "s1"); set_runs() (or --runs in the scripts) adds e.g. "s2" (deviation 20).
RUNS = ("s0", "s1")


def runs_of(arm: str) -> list:
    """Model keys of the pretraining runs of an SSL arm, e.g. runs_of("ssl_colon") -> ["ssl_colon_s0", ...]."""
    return [f"{arm}_{run}" for run in RUNS]


def build_models() -> list:
    return (["sup_in1k", "sup_imnet", "ssl_imnet"] + runs_of("ssl_imnet_99k") + runs_of("ssl_colon")
            + ["ssl_colon_ssl4gie", "ssl_colon_np", "ssl_imnet_99k_np"])


def set_runs(runs) -> None:
    global RUNS, MODELS
    RUNS = tuple(runs)
    MODELS = build_models()


def parse_runs(text: str) -> tuple:
    runs = tuple(x.strip() for x in text.split(",") if x.strip())
    if len(runs) < 2 or len(set(runs)) != len(runs):
        raise SystemExit(f"--runs {text!r}: give at least two distinct runs, e.g. s0,s1,s2")
    return runs


MODELS = build_models()
SEV = ["0p05", "0p10", "0p20"]
FAMILIES = {
    # Phase 2
    "occlusion": [f"occ_a{t}" for t in SEV],
    "blur": ["blur_sigma_0p5", "blur_sigma_1p0", "blur_sigma_1p5", "blur_sigma_2p0"],
    "occlusion_avoid": [f"occ_avoid_a{t}" for t in SEV],
    # Phase 3
    "blur_ext": ["blur_sigma_3p0", "blur_sigma_4p0"],
    "bc_ext": ["bc_b0p4_c0p4", "bc_b0p4_c0p6", "bc_b0p6_c0p4"],
    "motion": ["motion_l09", "motion_l15", "motion_l25"],
    "compound": ["cmp_blur1p0_jpeg50", "cmp_b0p6_jpeg50", "cmp_blur1p0_occ0p10"],
    "occ_mean": [f"occfill_mean_a{t}" for t in SEV],
    "occ_mucosa": [f"occfill_mucosa_a{t}" for t in SEV],
}
NEW = ["blur_ext", "bc_ext", "motion", "compound"]
PHASE2_KIND = {"phase3": "robustness", "phase3_valauroc": "robustness_valauroc"}


# ----------------------------------------------------------------------------------------------- io
def outputs(directory: Path, pack_csv: Path) -> pd.DataFrame:
    out = pd.read_csv(next(directory.rglob("*_test_outputs.csv")), usecols=["frame_id", "prob", "label", "pred"])
    cols = ["frame_id", "perturbation_id", "recording_id", "polyp_coverage", "polyp_bboxes", "width", "height", "case_id"]
    pack = pd.read_csv(pack_csv, usecols=lambda c: c in cols, dtype={"recording_id": str, "case_id": str}, low_memory=False)
    if len(out) != len(pack) or not (out.frame_id.values == pack.frame_id.values).all():
        raise ValueError(f"{directory}: outputs do not match {pack_csv}")
    return pd.concat([out, pack.drop(columns="frame_id")], axis=1)


def load_frames(cv: Path, regime: str, model: str, r: int, k: int, kind: str) -> pd.DataFrame | None:
    base = cv / regime / f"r{r}" / f"f{k}" / model
    p3 = base / kind
    if not (p3 / "DONE").exists():
        return None
    a = outputs(base / PHASE2_KIND[kind], PACKS / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv")
    b = outputs(p3, PACKS / f"sun_cv5_r{r}_f{k}_perturb3" / "test.csv")
    b = b[~b.perturbation_id.isin(["clean", "blur_sigma_1p0", "jpeg_q_50", "occ_a0p10"])]  # anchors: identical (gate)
    return pd.concat([a, b], ignore_index=True)


def cell_auroc(frames: pd.DataFrame) -> dict:
    return {c: float(roc_auc_score(s.label, s.prob)) for c, s in frames.groupby("perturbation_id")}


# ---------------------------------------------------------------------------------------- endpoint
def deg(values, regime, model, conds):
    return np.array([values[(regime, model, r, k)]["clean"] - np.mean([values[(regime, model, r, k)][c] for c in conds]) for r, k in CELLS])


def test_row(d, **labels):
    res = paired_test(d, test_train_ratio=RATIO, margin=MARGIN)
    return {**labels, "n": res.n, "mean_delta": res.mean, "sd": res.sd, "se_corrected": res.se, "t": res.t,
            "p_two": res.p_two, "p_tost": res.p_tost, "P_first_better": res.p_better, "P_rope": res.p_rope,
            "P_second_better": res.p_worse}


def adjust(rows, group_keys):
    df = pd.DataFrame(rows)
    df["p_two_holm"], df["p_tost_holm"] = np.nan, np.nan
    for _, idx in df.groupby(group_keys).groups.items():
        p2 = holm({i: df.at[i, "p_two"] for i in idx})
        pt = holm({i: df.at[i, "p_tost"] for i in idx})
        for i in idx:
            df.at[i, "p_two_holm"], df.at[i, "p_tost_holm"] = p2[i], pt[i]
    df["outcome"] = [outcome(m, a, b) for m, a, b in zip(df.mean_delta, df.p_two_holm, df.p_tost_holm)]
    return df


def agreement(df, keys):
    g = df.groupby(keys)["outcome"].agg(lambda o: o.iloc[0] if o.nunique() == 1 else "not claimed (" + ", ".join(sorted(set(o))) + ")")
    return g.rename("claimed").reset_index()


def run_pairs(arms):
    """(a, b) model pairs of the same arm for every pair of runs, arm by arm (s0-s1, s0-s2, s1-s2, ...)."""
    return [(f"{arm}_{a}", f"{arm}_{b}") for arm in arms for a, b in combinations(RUNS, 2)]


def between_run_sd(values, regime, arms, families, kind_label=""):
    """Spread of the pretraining runs of each arm: per family, the mean degradation of every run (over the
    cells), the SD of those run means (ddof 1) and the mean over cells of the per-cell SD across runs."""
    rows = []
    for arm in arms:
        models = [m for m in runs_of(arm) if all((regime, m, r, k) in values for r, k in CELLS)]
        if len(models) < 2:
            continue
        for fam in families:
            d = np.vstack([deg(values, regime, m, FAMILIES[fam]) for m in models])  # runs x cells
            run_means = d.mean(axis=1)
            row = {"regime": regime, "arm": arm, "family": fam, "runs": " ".join(m[len(arm) + 1:] for m in models),
                   "n_runs": len(models), "mean_over_runs": float(run_means.mean()),
                   "sd_between_run_means": float(run_means.std(ddof=1)),
                   "range_run_means": float(run_means.max() - run_means.min()),
                   "mean_cellwise_sd": float(d.std(axis=0, ddof=1).mean())}
            for m, x in zip(models, run_means):
                row[f"mean_{m[len(arm) + 1:]}"] = float(x)
            if kind_label:
                row = {"checkpoint": kind_label, **row}
            rows.append(row)
    return pd.DataFrame(rows)


def h3d(values, regime, label, families):
    rows = []
    for s, t in product(runs_of("ssl_colon"), runs_of("ssl_imnet_99k")):
        for fam in families:
            tags = FAMILIES[fam]
            dc = deg(values, regime, s, tags)
            rows.append(test_row(dc - deg(values, regime, t, tags), analysis=label, combination=f"{s}+{t}",
                                 contrast="SSL-Colon vs SSL-ImNet-99k", pairing=f"{s} vs {t}", family=fam))
            rows.append(test_row(dc - deg(values, regime, "sup_in1k", tags), analysis=label, combination=f"{s}+{t}",
                                 contrast="SSL-Colon vs SUP-IN1k", pairing=f"{s} vs sup_in1k", family=fam))
    return adjust(rows, ["analysis", "combination"])


# ------------------------------------------------------------------------------- decomposition (5)
def auc_w(pos, neg):
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def decomposition(cv, regime, model):
    rows = []
    for r, k in CELLS:
        base = cv / regime / f"r{r}" / f"f{k}" / model
        f = outputs(base / "robustness", PACKS / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv")
        clean = f[f.perturbation_id == "clean"].set_index("frame_id")
        comp = {"N_eff": [], "C_eff": [], "T_eff": [], "total_retained": [], "total_all": []}
        skipped = 0
        for t in SEV:
            o = f[f.perturbation_id == f"occ_a{t}"].set_index("frame_id")
            a = f[(f.perturbation_id == f"occ_avoid_a{t}") & (f.label == 1)].set_index("frame_id")
            pos_ids = a.index
            skipped += int((clean.label == 1).sum() - len(pos_ids))
            pc, nc = clean.loc[pos_ids, "prob"].values, clean.loc[clean.label == 0, "prob"].values
            po, no, pa = o.loc[pos_ids, "prob"].values, o.loc[o.label == 0, "prob"].values, a["prob"].values
            A_cc, A_co, A_ao, A_oo = auc_w(pc, nc), auc_w(pc, no), auc_w(pa, no), auc_w(po, no)
            comp["N_eff"].append(A_cc - A_co)
            comp["C_eff"].append(A_co - A_ao)
            comp["T_eff"].append(A_ao - A_oo)
            comp["total_retained"].append(A_cc - A_oo)
            comp["total_all"].append(auc_w(clean.loc[clean.label == 1, "prob"].values, nc) - auc_w(o.loc[o.label == 1, "prob"].values, no))
        rows.append({"regime": regime, "model": model, "rep": r, "fold": k, "skipped_positive_rows": skipped,
                     **{key: float(np.mean(v)) for key, v in comp.items()}})
    return rows


def decomposition_tests(cells: pd.DataFrame):
    out = []
    for regime, sub in cells.groupby("regime"):
        rows = []
        for model, m in sub.groupby("model"):
            m = m.sort_values(["rep", "fold"])
            for comp, values in (("N_eff", m.N_eff), ("C_eff", m.C_eff), ("T_eff", m.T_eff), ("context", m.N_eff + m.C_eff)):
                rows.append(test_row(values.values, regime=regime, model=model, component=comp,
                                     total_retained=float(m.total_retained.mean()), total_all=float(m.total_all.mean()),
                                     skipped_positive_rows_mean=float(m.skipped_positive_rows.mean())))
        df = adjust(rows, ["regime", "component"])
        dec = {}
        for model, g in df.groupby("model"):
            ctx, tgt = g.set_index("component").loc["context"], g.set_index("component").loc["T_eff"]
            ctx_pos = ctx.p_two_holm < 0.05 and ctx.mean_delta > 0
            tgt_pos = tgt.p_two_holm < 0.05 and tgt.mean_delta > 0
            if ctx_pos and tgt.p_tost_holm < 0.05:
                dec[model] = "context-driven"
            elif tgt_pos and ctx.p_tost_holm < 0.05:
                dec[model] = "target-driven"
            else:
                dec[model] = "mixed or inconclusive"
        df["decision"] = df.model.map(dec)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------- coverage strata (5)
def box_area_frac(row):
    if not isinstance(row.polyp_bboxes, str) or not row.polyp_bboxes:
        return np.nan
    total = sum(float(p.split(",")[2]) * float(p.split(",")[3]) for p in row.polyp_bboxes.split(";"))
    return total / (float(row.width) * float(row.height))


def strata(cov):
    return pd.cut(cov, [-1e-9, 0.0, 0.5, 1.0], labels=["0", "(0,0.5]", "(0.5,1]"])


def coverage_tables(pooled: dict, rng):
    """Recall retention per stratum and severity; F1 retention without positives of coverage > 0.5."""
    rows = []
    for (regime, model, r), df in pooled.items():
        clean = df[df.perturbation_id == "clean"].set_index(["fold", "frame_id"])
        for fam, prefix in (("occlusion", "occ_a"), ("occ_mean", "occfill_mean_a"), ("occ_mucosa", "occfill_mucosa_a")):
            for t in SEV:
                cond = df[df.perturbation_id == f"{prefix}{t}"]
                if cond.empty:
                    continue
                pos = cond[cond.label == 1].copy()
                pos["stratum"] = strata(pos.polyp_coverage.astype(float))
                pos["clean_pred"] = clean.loc[list(zip(pos.fold, pos.frame_id)), "pred"].values
                pos["area"] = clean.loc[list(zip(pos.fold, pos.frame_id)), "area"].values
                for st, s in pos.groupby("stratum", observed=True):
                    hits = s.groupby("recording_id").agg(tp=("pred", "sum"), tp0=("clean_pred", "sum"))
                    ret = hits.tp.sum() / hits.tp0.sum() if hits.tp0.sum() else np.nan
                    idx = rng.integers(0, len(hits), size=(N_BOOT, len(hits)))
                    boot = hits.tp.values[idx].sum(1) / np.maximum(hits.tp0.values[idx].sum(1), 1)
                    rows.append({"regime": regime, "model": model, "rep": r, "family": fam, "severity": t, "stratum": str(st),
                                 "n": len(s), "polyp_area_median": float(s.area.median()), "recall": float(s.pred.mean()),
                                 "recall_clean_same_frames": float(s.clean_pred.mean()), "recall_retention": ret,
                                 "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5))})
                # F1 retention with positives of coverage > 0.5 excluded (perturbed and clean sets alike)
                keep = cond[(cond.label == 0) | (cond.polyp_coverage.astype(float) <= 0.5)]
                cl = clean.loc[list(zip(keep.fold, keep.frame_id))]

                def f1(y, p):
                    tp, fp, fn = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum()
                    return 2 * tp / (2 * tp + fp + fn)
                rows.append({"regime": regime, "model": model, "rep": r, "family": fam, "severity": t, "stratum": "F1 (coverage <= 0.5)",
                             "n": len(keep), "recall": np.nan, "recall_clean_same_frames": np.nan,
                             "recall_retention": f1(keep.label.values, keep.pred.values) / f1(cl.label.values, cl.pred.values)})
    df = pd.DataFrame(rows)
    return df.groupby(["regime", "model", "family", "severity", "stratum"], as_index=False).mean(numeric_only=True).drop(columns="rep")


# ------------------------------------------------------------------------------------ PolypGen (6)
def weighted_auroc(scores, labels, weights):
    """AUROC for B weight vectors at once (rows of ``weights``), ties counted as one half."""
    order = np.argsort(scores, kind="mergesort")
    s, y, w = scores[order], labels[order], weights[:, order]
    _, group = np.unique(s, return_inverse=True)
    wn = np.where(y == 0, w, 0.0)
    wp = np.where(y == 1, w, 0.0)
    ng = np.zeros((w.shape[0], group.max() + 1))
    np.add.at(ng.T, group, wn.T)
    below = np.cumsum(ng, axis=1) - ng  # negatives with strictly lower score, per group
    credit = below[:, group] + 0.5 * ng[:, group]
    num = (wp * credit).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (wp.sum(1) * wn.sum(1))


def polypgen(cv, rng):
    pack = pd.read_csv(PACKS / "polypgen_ext_perturb3" / "test.csv", usecols=["frame_id", "perturbation_id", "case_id"], dtype=str)
    cluster = np.where(pack.frame_id.str.startswith("NEGSEQ."), pack.frame_id.str.extract(r"NEGSEQ\.([^.]+)\.")[0], pack.case_id)
    pack = pack.assign(cluster=cluster)
    clusters = sorted(set(cluster))
    cid = {c: i for i, c in enumerate(clusters)}
    mult = rng.multinomial(len(clusters), [1 / len(clusters)] * len(clusters), size=N_BOOT).astype(float)
    rows = []
    for model in MODELS:
        per_cell = []
        for r, k in CELLS:
            d = cv / "geo" / f"r{r}" / f"f{k}" / model / "polypgen"
            if not (d / "DONE").exists():
                break
            out = pd.read_csv(next(d.rglob("*_test_outputs.csv")), usecols=["frame_id", "prob", "label", "pred"])
            if not (out.frame_id.values == pack.frame_id.values).all():
                raise ValueError(f"{d}: rows do not match the PolypGen pack")
            out = out.assign(perturbation_id=pack.perturbation_id.values, cluster=pack.cluster.values)
            res = {}
            for cond, s in out.groupby("perturbation_id"):
                w = mult[:, [cid[c] for c in s.cluster]]
                y = s.label.values
                tp, fp, fn = ((s.pred == 1) & (y == 1)).sum(), ((s.pred == 1) & (y == 0)).sum(), ((s.pred == 0) & (y == 1)).sum()
                res[cond] = {"auroc": roc_auc_score(y, s.prob), "boot": weighted_auroc(s.prob.values, y, w),
                             "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (y == 0).sum(), "recall": tp / (y == 1).sum()}
            per_cell.append(res)
        if len(per_cell) < len(CELLS):
            continue
        for fam, conds in [("clean", ["clean"]), ("blur", FAMILIES["blur"]), ("occlusion", FAMILIES["occlusion"]), ("occ_mean", FAMILIES["occ_mean"])]:
            if fam == "clean":
                cell_v = np.array([c["clean"]["auroc"] for c in per_cell])
                boot = np.mean([c["clean"]["boot"] for c in per_cell], axis=0)
            else:
                cell_v = np.array([c["clean"]["auroc"] - np.mean([c[x]["auroc"] for x in conds]) for c in per_cell])
                boot = np.mean([c["clean"]["boot"] - np.mean([c[x]["boot"] for x in conds], axis=0) for c in per_cell], axis=0)
            rows.append({"model": model, "quantity": "clean AUROC" if fam == "clean" else f"{fam} AUROC degradation",
                         "mean_over_cells": float(cell_v.mean()), "cell_min": float(cell_v.min()), "cell_max": float(cell_v.max()),
                         # replicates that draw no positive (or no negative) cluster have no AUROC and are dropped
                         "cluster_boot_lo": float(np.nanpercentile(boot, 2.5)), "cluster_boot_hi": float(np.nanpercentile(boot, 97.5)),
                         "boot_valid": int(np.isfinite(boot).sum())})
        for cond in ["clean"] + FAMILIES["occlusion"] + FAMILIES["occ_mean"]:
            rows.append({"model": model, "quantity": f"{cond} F1 / recall / FPR at SUN threshold",
                         "f1": float(np.mean([c[cond]["f1"] for c in per_cell])),
                         "recall": float(np.mean([c[cond]["recall"] for c in per_cell])),
                         "fpr": float(np.mean([c[cond]["fpr"] for c in per_cell]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", type=Path, default=ROOT / "checkpoints" / "classification" / "cv")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "revision" / "phase3")
    parser.add_argument("--runs", default="s0,s1", help="pretraining runs of the SSL arms (default s0,s1)")
    args = parser.parse_args()
    set_runs(parse_runs(args.runs))
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261201)

    values = {"phase3": {}, "phase3_valauroc": {}}
    pooled, absolute = {}, []
    for kind in values:
        for regime in ("geo", "full"):
            for model in MODELS:
                parts = []
                for r, k in CELLS:
                    f = load_frames(args.cv, regime, model, r, k, kind)
                    if f is None:
                        break
                    values[kind][(regime, model, r, k)] = cell_auroc(f)
                    if kind == "phase3":
                        parts.append(f.assign(rep=r, fold=k))
                if kind == "phase3" and len(parts) == len(CELLS):
                    allf = pd.concat(parts, ignore_index=True)
                    allf["area"] = [box_area_frac(x) for x in allf.itertuples()]
                    for r in range(3):
                        df = allf[allf.rep == r]
                        pooled[(regime, model, r)] = df
                        for cond, s in df.groupby("perturbation_id"):
                            y, p = s.label.values, s.pred.values
                            tp, fp, fn = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum()
                            absolute.append({"regime": regime, "model": model, "rep": r, "condition": cond,
                                             "auroc": roc_auc_score(y, s.prob), "recall": tp / (tp + fn),
                                             "f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (y == 0).sum()})
        rows = [{"regime": g, "model": m, "rep": r, "fold": k, **v} for (g, m, r, k), v in values[kind].items()]
        pd.DataFrame(rows).to_csv(args.out / f"cell_auroc_{kind}.csv", index=False)

    v, vs = values["phase3"], values["phase3_valauroc"]
    have = lambda vals, regime, models: all((regime, m, r, k) in vals for m in models for r, k in CELLS)  # noqa: E731

    # H3-D (+ full, + valauroc)
    d = [h3d(v, "geo", "H3-D [C] geo", NEW)]
    if have(v, "full", runs_of("ssl_colon") + runs_of("ssl_imnet_99k") + ["sup_in1k"]):
        d.append(h3d(v, "full", "[S] full regime", NEW))
    if have(vs, "geo", runs_of("ssl_colon") + runs_of("ssl_imnet_99k") + ["sup_in1k"]):
        d.append(h3d(vs, "geo", "[S] valauroc checkpoints", NEW))
    d = pd.concat(d, ignore_index=True)
    d.to_csv(args.out / "h3d_domain.csv", index=False)
    agreement(d, ["analysis", "contrast", "family"]).to_csv(args.out / "h3d_domain_claimed.csv", index=False)

    # H3-R (+ s1 check, + valauroc)
    rr = []
    checks = [("H3-R [C]", v, RUNS[0])] + [(f"[S] vs {run}", v, run) for run in RUNS[1:]] + [("[S] valauroc checkpoints", vs, RUNS[0])]
    for label, vals, ref in checks:
        rows = []
        for corpus, np_m, base in (("HyperKvasir", "ssl_colon_np", "ssl_colon"), ("ImageNet-99k", "ssl_imnet_99k_np", "ssl_imnet_99k")):
            if not have(vals, "geo", [np_m, f"{base}_{ref}"]):
                continue
            for fam in NEW:
                rows.append(test_row(deg(vals, "geo", np_m, FAMILIES[fam]) - deg(vals, "geo", f"{base}_{ref}", FAMILIES[fam]),
                                     analysis=label, corpus=corpus, comparison=f"{np_m} - {base}_{ref}", family=fam))
        if rows:
            rr.append(adjust(rows, ["analysis"]))
    rr = pd.concat(rr, ignore_index=True)
    rr.to_csv(args.out / "h3r_recipe.csv", index=False)
    agreement(rr, ["analysis", "family"]).to_csv(args.out / "h3r_recipe_claimed.csv", index=False)

    # H3-E
    rows = [test_row(deg(v, "geo", "ssl_colon_np", FAMILIES[f]) - deg(v, "geo", "ssl_imnet_99k_np", FAMILIES[f]),
                     analysis="H3-E [C]", comparison="ssl_colon_np - ssl_imnet_99k_np", family=f) for f in NEW]
    adjust(rows, ["analysis"]).to_csv(args.out / "h3e_domain_normpix.csv", index=False)

    # H3-O and the domain contrasts with alternative occluders
    rows = []
    for m in MODELS:
        for fill in ("occ_mean", "occ_mucosa"):
            rows.append(test_row(deg(v, "geo", m, FAMILIES[fill]) - deg(v, "geo", m, FAMILIES["occlusion"]),
                                 analysis="H3-O [C]", model=m, comparison=f"{fill} - occlusion (black)", family=fill))
    o = [adjust(rows, ["analysis"])]
    for fill in ("occ_mean", "occ_mucosa"):
        x = h3d(v, "geo", f"[S] domain contrasts, {fill}", [fill])
        o.append(x)
    pd.concat(o, ignore_index=True).to_csv(args.out / "h3o_occluder.csv", index=False)

    # run-to-run
    rows = []
    for a, b in run_pairs(["ssl_colon", "ssl_imnet_99k"]):
        for fam in NEW + ["occ_mean", "occ_mucosa"]:
            res = paired_test(deg(v, "geo", a, FAMILIES[fam]) - deg(v, "geo", b, FAMILIES[fam]), test_train_ratio=RATIO, margin=MARGIN)
            rows.append({"pair": f"{a} - {b}", "family": fam, "mean_delta": res.mean, "se_corrected": res.se,
                         "abs_mean_over_margin": abs(res.mean) / MARGIN})
    pd.DataFrame(rows).to_csv(args.out / "run_to_run.csv", index=False)
    between_run_sd(v, "geo", ["ssl_colon", "ssl_imnet_99k"], NEW + ["occlusion", "blur", "occ_mean", "occ_mucosa"]
                   ).to_csv(args.out / "between_run_sd.csv", index=False)

    # descriptive
    rows = []
    for (regime, m) in sorted({(g, m) for g, m, _, _ in v}):
        if not have(v, regime, [m]):
            continue
        row = {"regime": regime, "model": m, "clean_auroc": float(np.mean([v[(regime, m, r, k)]["clean"] for r, k in CELLS]))}
        for fam, tags in FAMILIES.items():
            x = deg(v, regime, m, tags)
            row[f"{fam}_deg"], row[f"{fam}_sd"] = float(x.mean()), float(x.std(ddof=1))
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / "descriptive.csv", index=False)

    # decomposition
    cells = pd.DataFrame([row for regime in ("geo", "full") for m in MODELS
                          if all((args.cv / regime / f"r{r}" / f"f{k}" / m / "DONE").exists() for r, k in CELLS)
                          for row in decomposition(args.cv, regime, m)])
    cells.to_csv(args.out / "decomposition_cells.csv", index=False)
    decomposition_tests(cells).to_csv(args.out / "decomposition.csv", index=False)

    # coverage strata, FPR, absolute metrics
    coverage_tables(pooled, rng).to_csv(args.out / "coverage_strata.csv", index=False)
    absm = pd.DataFrame(absolute).groupby(["regime", "model", "condition"], as_index=False).mean(numeric_only=True).drop(columns="rep")
    absm.to_csv(args.out / "absolute_metrics.csv", index=False)
    fills = ["clean"] + [f"{p}{t}" for p in ("occ_a", "occ_avoid_a", "occfill_mean_a", "occfill_mucosa_a") for t in SEV]
    absm[absm.condition.isin(fills)][["regime", "model", "condition", "fpr", "recall"]].to_csv(args.out / "fpr_fills.csv", index=False)

    # additivity
    rows = []
    for regime in ("geo", "full"):
        for m in MODELS:
            if not have(v, regime, [m]):
                continue
            for cmp_, a, b in (("cmp_blur1p0_jpeg50", "blur_sigma_1p0", "jpeg_q_50"), ("cmp_b0p6_jpeg50", "bc_b0p6_c1p0", "jpeg_q_50"),
                               ("cmp_blur1p0_occ0p10", "blur_sigma_1p0", "occ_a0p10")):
                inter = deg(v, regime, m, [cmp_]) - deg(v, regime, m, [a]) - deg(v, regime, m, [b])
                res = paired_test(inter, test_train_ratio=RATIO, margin=MARGIN)
                rows.append({"regime": regime, "model": m, "compound": cmp_, "deg_compound": deg(v, regime, m, [cmp_]).mean(),
                             "deg_a": deg(v, regime, m, [a]).mean(), "deg_b": deg(v, regime, m, [b]).mean(),
                             "interaction": res.mean, "ci_lo": res.mean - 2.145 * res.se, "ci_hi": res.mean + 2.145 * res.se})
    pd.DataFrame(rows).to_csv(args.out / "additivity.csv", index=False)

    # inside / outside the augmentation range
    rows = []
    for regime in ("geo", "full"):
        for m in MODELS:
            if not have(v, regime, [m]):
                continue
            for label, conds in (("blur 2.0 (inside full)", ["blur_sigma_2p0"]), ("blur 3.0-4.0 (outside)", FAMILIES["blur_ext"]),
                                 ("bc 0.6/0.6 (inside full)", ["bc_b0p6_c0p6"]), ("bc with 0.4 (outside)", FAMILIES["bc_ext"]),
                                 ("motion (outside)", FAMILIES["motion"])):
                rows.append({"regime": regime, "model": m, "conditions": label, "degradation": float(deg(v, regime, m, conds).mean())})
    pd.DataFrame(rows).to_csv(args.out / "range_inside_outside.csv", index=False)

    # effective robustness per family (geo; common fit over the encoders of the primary analysis)
    rows = []
    for regime in ("geo", "full"):
        ms = [m for m in MODELS if have(v, regime, [m])]
        if not ms:
            continue
        for fam in NEW + ["occ_mean", "occ_mucosa"]:
            x = np.array([v[(regime, m, r, k)]["clean"] for m in ms for r, k in CELLS])
            y = np.array([np.mean([v[(regime, m, r, k)][c] for c in FAMILIES[fam]]) for m in ms for r, k in CELLS])
            slope, icpt = np.polyfit(x, y, 1)
            resid = (y - (slope * x + icpt)).reshape(len(ms), len(CELLS))
            rows += [{"regime": regime, "family": fam, "model": m, "offset_mean": float(resid[i].mean()), "slope": slope} for i, m in enumerate(ms)]
    pd.DataFrame(rows).to_csv(args.out / "effective_robustness.csv", index=False)

    polypgen(args.cv, rng).to_csv(args.out / "polypgen.csv", index=False)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
