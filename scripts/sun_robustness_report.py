#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from colonoscopy_ssl_robustness.classification.analysis.sun_robustness_report import (
    discover_runs,
    PRIMARY_RETENTION_METRICS,
    summarize_runs,
    DEFAULT_PAIRS,
    REQUIRED_SEEDS,
    write_severity_csv,
    write_tables,
)
from colonoscopy_ssl_robustness.classification.analysis.display import format_mean_std  # type: ignore[import]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate SUN robustness robustness metrics across runs.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("results"),
        help="Root directory containing *_metrics.json files (default: results)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the full summary JSON. If omitted, a compact summary is printed.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to write the per-severity table as CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to materialize standard SUN robustness tables (T1–T5).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional list of model identifiers to include. Defaults to all discovered models.",
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Comparisons as target:baseline (default: the four revision comparisons).",
    )
    parser.add_argument(
        "--cluster-key",
        default="case_id",
        help="Per-case field used as bootstrap cluster (e.g. case_id, source_case_id, recording_id).",
    )
    parser.add_argument(
        "--required-seeds",
        nargs="*",
        type=int,
        default=None,
        help="Seeds every model must have (default: 13 29 47; pass none to disable).",
    )
    return parser.parse_args()


def _stringify_path(path: Path) -> str:
    return str(path.expanduser().resolve())


def _emit_summary(summary: dict[str, object], models: Sequence[str]) -> None:
    model_block = summary.get("models")
    if not isinstance(model_block, dict):
        print("No models found in summary payload.")
        return
    print("SUN robustness robustness summary for models: " + ", ".join(models))
    for model in models:
        entry = model_block.get(model)
        if not isinstance(entry, dict):
            continue
        ausc_block = entry.get("ausc")
        if not isinstance(ausc_block, dict):
            continue
        print(f"\nModel: {model}")
        for family, payload in sorted(ausc_block.items()):
            if not isinstance(payload, dict):
                continue
            retention_display = []
            retention_block = payload.get("retention") if isinstance(payload.get("retention"), dict) else {}
            for metric in PRIMARY_RETENTION_METRICS:
                stats = retention_block.get(metric)
                if not isinstance(stats, dict):
                    continue
                mean = stats.get("mean")
                std = stats.get("std")
                if not isinstance(mean, (int, float)):
                    continue
                retention_display.append(f"ret_{metric}={format_mean_std(mean, std)}")
            if retention_display:
                print(f"  {family}: " + "; ".join(retention_display))
        macro_block = entry.get("ausc_macro_retention")
        if isinstance(macro_block, dict) and macro_block:
            macro_display = []
            for metric in PRIMARY_RETENTION_METRICS:
                stats = macro_block.get(metric)
                if not isinstance(stats, dict):
                    continue
                mean = stats.get("mean")
                std = stats.get("std")
                if not isinstance(mean, (int, float)):
                    continue
                macro_display.append(f"macro_ret_{metric}={format_mean_std(mean, std)}")
            if macro_display:
                print("  macro: " + "; ".join(macro_display))


def main() -> None:
    args = parse_args()
    runs_root = args.runs_root.expanduser()
    if not runs_root.exists():
        raise FileNotFoundError(f"Runs root '{runs_root}' does not exist")
    runs = discover_runs(runs_root, models=args.models)
    if not runs:
        print("No matching runs with perturbation summaries were found.")
        return
    if args.pairs is None:
        pairs = DEFAULT_PAIRS
    else:
        pairs = tuple(tuple(item.split(":", 1)) for item in args.pairs)
    required = REQUIRED_SEEDS if args.required_seeds is None else tuple(args.required_seeds)
    summary = summarize_runs(runs, pairs=pairs, cluster_key=args.cluster_key, required_seeds=required)
    if args.output_json is not None:
        output_json = args.output_json.expanduser()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Wrote summary JSON to {_stringify_path(output_json)}")
    if args.output_csv is not None:
        output_csv = args.output_csv.expanduser()
        write_severity_csv(summary, output_csv)
        print(f"Wrote severity table CSV to {_stringify_path(output_csv)}")
    if args.output_dir is not None:
        created = write_tables(summary, args.output_dir)
        for label, path in sorted(created.items()):
            print(f"Wrote {label} table to {_stringify_path(path)}")
    if args.output_json is None:
        _emit_summary(summary, sorted(runs.keys()))


if __name__ == "__main__":
    main()
