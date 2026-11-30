#!/usr/bin/env python3
"""Pool the per-frame robustness outputs per encoder, regime and repetition, with bootstrap intervals.

For every encoder, regime and repetition the five test folds (each scored with its own frozen
validation threshold) are concatenated into one 200-case set and joined, row by row, with the
perturbation packs (perturbation_id, recording_id, polyp_coverage). Writes the pooled tables to
--out/pooled/<regime>/<model>_r<r>.csv.gz and the descriptive intervals (analysis_plan.md, section 5):
recording-clustered bootstrap within each repetition, 2,000 replicates, percentile, averaged over
repetitions, for clean AUROC, the severity-averaged AUROC degradation per family and the primary
contrasts. The intervals cover test-sampling variance only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    "occlusion": ["occ_a0p05", "occ_a0p10", "occ_a0p20"],
    "blur": ["blur_sigma_0p5", "blur_sigma_1p0", "blur_sigma_1p5", "blur_sigma_2p0"],
    "occlusion_avoid": ["occ_avoid_a0p05", "occ_avoid_a0p10", "occ_avoid_a0p20"],
}
MODELS = ["sup_in1k", "sup_imnet", "ssl_imnet", "ssl_imnet_99k_s0", "ssl_imnet_99k_s1", "ssl_colon_s0", "ssl_colon_s1", "ssl_colon_ssl4gie"]
CONTRASTS = [
    ("ssl_colon_s0", "ssl_imnet_99k_s0"), ("ssl_colon_s0", "ssl_imnet_99k_s1"),
    ("ssl_colon_s1", "ssl_imnet_99k_s0"), ("ssl_colon_s1", "ssl_imnet_99k_s1"),
    ("ssl_colon_s0", "sup_in1k"), ("ssl_colon_s1", "sup_in1k"),
]


def pooled(inputs: Path, packs: Path, regime: str, model: str, r: int) -> pd.DataFrame:
    parts = []
    for k in range(5):
        fold_dir = inputs / regime / "robustness" / "cv_robustness" / f"r{r}" / f"f{k}"
        matches = []
        for metrics in fold_dir.glob("*.metrics.json"):
            if metrics.name.endswith("_last.metrics.json"):
                continue
            if json.loads(metrics.read_text())["provenance"]["model"] == model:
                matches.append(metrics)
        if len(matches) != 1:
            raise SystemExit(f"{fold_dir}: {len(matches)} metrics files for {model}")
        out = pd.read_csv(str(matches[0]).replace(".metrics.json", "_test_outputs.csv"))
        pack = pd.read_csv(packs / f"sun_cv5_r{r}_f{k}_perturb" / "test.csv", low_memory=False)
        if len(out) != len(pack) or not (out["frame_id"].values == pack["frame_id"].values).all():
            raise SystemExit(f"{matches[0]}: rows do not match the perturbation pack")
        out["perturbation_id"] = pack["perturbation_id"].values
        out["recording_id"] = pack["recording_id"].values
        out["polyp_coverage"] = pd.to_numeric(pack["polyp_coverage"], errors="coerce").values
        out["fold"] = k
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def auroc_by_condition(df: pd.DataFrame, weights: np.ndarray | None = None) -> dict:
    res = {}
    for cond, idx in df.groupby("perturbation_id").indices.items():
        w = None if weights is None else weights[idx]
        if w is not None and w.sum() == 0:
            res[cond] = float("nan")
            continue
        res[cond] = float(roc_auc_score(df["label"].values[idx], df["prob"].values[idx], sample_weight=w))
    return res


def summaries(aurocs: dict) -> dict:
    out = {"clean": aurocs["clean"]}
    for fam, tags in FAMILIES.items():
        out[f"deg_{fam}"] = aurocs["clean"] - float(np.mean([aurocs[t] for t in tags]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=ROOT / "results" / "reporting_inputs" / "cv")
    parser.add_argument("--packs", type=Path, default=ROOT / "data_packs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cv_analysis")
    parser.add_argument("--regimes", nargs="+", default=["geo", "full"])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--reps", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--tag", default="", help="Suffix of the per-repetition table (for parallel runs)")
    parser.add_argument("--merge", action="store_true", help="Only average existing per-repetition tables")
    args = parser.parse_args()
    rows = []
    if args.merge:
        table = pd.concat([pd.read_csv(p) for p in sorted(args.out.glob("pooled_bootstrap_per_rep*.csv"))], ignore_index=True)
        avg = table.groupby(["regime", "quantity", "model"], as_index=False)[["estimate", "ci_low", "ci_high"]].mean()
        avg.to_csv(args.out / "pooled_bootstrap_averaged.csv", index=False)
        return 0
    for regime in args.regimes:
        (args.out / "pooled" / regime).mkdir(parents=True, exist_ok=True)
        for r in args.reps:
            data = {m: pooled(args.inputs, args.packs, regime, m, r) for m in MODELS}
            for m, df in data.items():
                df.to_csv(args.out / "pooled" / regime / f"{m}_r{r}.csv.gz", index=False)
            recordings = np.array(sorted(set(data[MODELS[0]]["recording_id"])))
            codes = {m: pd.Categorical(df["recording_id"], categories=recordings).codes for m, df in data.items()}
            point = {m: summaries(auroc_by_condition(df)) for m, df in data.items()}
            rng = np.random.default_rng(args.seed + r)
            boots = {m: [] for m in MODELS}
            for _ in range(args.bootstrap):
                counts = np.bincount(rng.integers(0, len(recordings), len(recordings)), minlength=len(recordings))
                for m, df in data.items():
                    boots[m].append(summaries(auroc_by_condition(df, counts[codes[m]].astype(float))))
            for m in MODELS:
                for key, value in point[m].items():
                    reps = np.array([b[key] for b in boots[m]])
                    rows.append({"regime": regime, "rep": r, "quantity": key, "model": m, "estimate": value,
                                 "ci_low": float(np.nanpercentile(reps, 2.5)), "ci_high": float(np.nanpercentile(reps, 97.5))})
            for a, b in CONTRASTS:
                for fam in FAMILIES:
                    key = f"deg_{fam}"
                    reps = np.array([x[key] - y[key] for x, y in zip(boots[a], boots[b])])
                    rows.append({"regime": regime, "rep": r, "quantity": f"delta_{key}", "model": f"{a} - {b}",
                                 "estimate": point[a][key] - point[b][key],
                                 "ci_low": float(np.nanpercentile(reps, 2.5)), "ci_high": float(np.nanpercentile(reps, 97.5))})
            print(f"{regime} r{r} done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / f"pooled_bootstrap_per_rep{args.tag}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
