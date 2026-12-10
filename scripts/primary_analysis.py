#!/usr/bin/env python3
"""Primary and sensitivity analyses of the cross-validation grid (docs/revision/analysis_plan.md).

Reads the robustness metrics of every cell from results/reporting_inputs/cv/<regime>/<kind>/
and writes per-cell values and the test tables as JSON and CSV to --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from colonoscopy_ssl_robustness.classification.analysis.cv_stats import holm, outcome, paired_test  # noqa: E402

FAMILIES = {
    "occlusion": ["occ_a0p05", "occ_a0p10", "occ_a0p20"],
    "blur": ["blur_sigma_0p5", "blur_sigma_1p0", "blur_sigma_1p5", "blur_sigma_2p0"],
}
SECONDARY_FAMILIES = {
    "occlusion_avoid": ["occ_avoid_a0p05", "occ_avoid_a0p10", "occ_avoid_a0p20"],
    "jpeg": ["jpeg_q_95", "jpeg_q_75", "jpeg_q_50", "jpeg_q_30"],
    "brightness_contrast": ["bc_b0p8_c0p8", "bc_b0p8_c0p6", "bc_b0p6_c0p8", "bc_b0p6_c0p6"],
}
MARGIN = 0.02
RATIO = 40.0 / 120.0
CELLS = [(r, k) for r in range(3) for k in range(5)]
# Pretraining runs of the SSL arms (default: the registered s0 and s1; --runs adds e.g. s2, deviation 20).
RUNS = ("s0", "s1")


def runs_of(arm):
    return [f"{arm}_{run}" for run in RUNS]


def load(root: Path, regime: str, kind: str, metric: str = "auroc"):
    values = {}
    base = root / regime / kind
    for path in base.rglob("*.metrics.json"):
        if path.name.endswith("_last.metrics.json"):
            continue
        payload = json.loads(path.read_text())
        model = payload["provenance"]["model"]
        r, k = int(path.parent.parent.name[1:]), int(path.parent.name[1:])
        per_tag = payload["test_perturbations"]["per_tag"]
        values[(model, r, k)] = {tag: float(stats[metric]) for tag, stats in per_tag.items() if metric in stats}
    return values


def degradation(values, model, family_tags):
    out = []
    for r, k in CELLS:
        v = values[(model, r, k)]
        out.append(v["clean"] - float(np.mean([v[t] for t in family_tags])))
    return np.asarray(out)


def contrast_table(values, colon_runs, imnet_runs, families):
    """Tests for every pairing; Holm over the 4 tests of each (colon run, ImageNet-99k run) combination."""

    rows = []
    for s, t in product(colon_runs, imnet_runs):
        tests = {}
        for fam, tags in families.items():
            dc = degradation(values, s, tags)
            tests[(f"{s} vs {t}", fam)] = paired_test(dc - degradation(values, t, tags), test_train_ratio=RATIO, margin=MARGIN)
            tests[(f"{s} vs sup_in1k", fam)] = paired_test(dc - degradation(values, "sup_in1k", tags), test_train_ratio=RATIO, margin=MARGIN)
        p2 = holm({key: res.p_two for key, res in tests.items()})
        pt = holm({key: res.p_tost for key, res in tests.items()})
        for key, res in tests.items():
            rows.append(
                {
                    "combination": f"{s}+{t}",
                    "contrast": "SSL-Colon vs SSL-ImNet-99k" if "99k" in key[0] else "SSL-Colon vs SUP-IN1k",
                    "pairing": key[0],
                    "family": key[1],
                    "n": res.n,
                    "mean_delta": res.mean,
                    "sd": res.sd,
                    "se_corrected": res.se,
                    "t": res.t,
                    "p_two": res.p_two,
                    "p_tost": res.p_tost,
                    "p_two_holm": p2[key],
                    "p_tost_holm": pt[key],
                    "P_colon_better": res.p_better,
                    "P_rope": res.p_rope,
                    "P_control_better": res.p_worse,
                    "outcome": outcome(res.mean, p2[key], pt[key]),
                }
            )
    return rows


def overall(rows):
    summary = {}
    for row in rows:
        summary.setdefault((row["contrast"], row["family"]), set()).add(row["outcome"])
    return {f"{c} | {f}": (next(iter(o)) if len(o) == 1 else "not claimed (pairings disagree: " + ", ".join(sorted(o)) + ")") for (c, f), o in summary.items()}


def run_to_run(values, families):
    out = []
    pairs = [(f"{arm}_{a}", f"{arm}_{b}") for arm in ("ssl_colon", "ssl_imnet_99k") for a, b in combinations(RUNS, 2)]
    for a, b in pairs:
        for fam, tags in families.items():
            res = paired_test(degradation(values, a, tags) - degradation(values, b, tags), test_train_ratio=RATIO, margin=MARGIN)
            out.append({"pair": f"{a} - {b}", "family": fam, "mean_delta": res.mean, "se_corrected": res.se, "p_two": res.p_two, "p_tost": res.p_tost, "abs_mean_over_margin": abs(res.mean) / MARGIN})
    return out


def descriptive(values, models, families):
    out = []
    for model in models:
        row = {"model": model, "clean_auroc_mean": float(np.mean([values[(model, r, k)]["clean"] for r, k in CELLS]))}
        for fam, tags in families.items():
            d = degradation(values, model, tags)
            row[f"{fam}_degradation_mean"] = float(d.mean())
            row[f"{fam}_degradation_sd"] = float(d.std(ddof=1))
        out.append(row)
    return out


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=ROOT / "results" / "reporting_inputs" / "cv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "cv_analysis")
    parser.add_argument("--runs", default="s0,s1", help="pretraining runs of the SSL arms (default s0,s1)")
    args = parser.parse_args()
    global RUNS
    RUNS = tuple(x.strip() for x in args.runs.split(",") if x.strip())
    if len(RUNS) < 2 or len(set(RUNS)) != len(RUNS):
        raise SystemExit(f"--runs {args.runs!r}: give at least two distinct runs")
    args.out.mkdir(parents=True, exist_ok=True)
    models = ["sup_in1k", "sup_imnet", "ssl_imnet"] + runs_of("ssl_imnet_99k") + runs_of("ssl_colon") + ["ssl_colon_ssl4gie"]
    result = {}
    for regime, kind, label in (
        ("geo", "robustness", "primary"),
        ("geo", "robustness_valauroc", "sensitivity_valauroc"),
        ("full", "robustness", "secondary_full"),
    ):
        values = load(args.inputs, regime, kind)
        missing = [(m, r, k) for m in models for r, k in CELLS if (m, r, k) not in values]
        if missing:
            raise SystemExit(f"{regime}/{kind}: missing cells {missing[:5]}")
        rows = contrast_table(values, runs_of("ssl_colon"), runs_of("ssl_imnet_99k"), FAMILIES)
        ssl4gie = contrast_table(values, ["ssl_colon_ssl4gie"], runs_of("ssl_imnet_99k"), FAMILIES)
        result[label] = {
            "tests": rows,
            "overall": overall(rows),
            "run_to_run": run_to_run(values, FAMILIES),
            "ssl4gie_tests": ssl4gie,
            "ssl4gie_overall": overall(ssl4gie),
            "descriptive": descriptive(values, models, {**FAMILIES, **SECONDARY_FAMILIES}),
        }
        write_csv(args.out / f"{label}_tests.csv", rows)
        write_csv(args.out / f"{label}_ssl4gie_tests.csv", ssl4gie)
        write_csv(args.out / f"{label}_run_to_run.csv", result[label]["run_to_run"])
        write_csv(args.out / f"{label}_descriptive.csv", result[label]["descriptive"])
        cells = [{"model": m, "rep": r, "fold": k, **{t: values[(m, r, k)][t] for t in sorted(values[(m, r, k)])}} for m in models for r, k in CELLS]
        write_csv(args.out / f"{label}_cell_auroc.csv", cells)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2))
    for label, block in result.items():
        print(label)
        for key, value in block["overall"].items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
