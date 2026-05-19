#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd

from experiment_utils import (
    EXPERIMENTS_DIR,
    REPO_ROOT,
    resolve_artifact_path,
    resolve_experiment_dir,
)


MANIFEST_CSV = (
    EXPERIMENTS_DIR / "bench_manifest.csv"
    if (EXPERIMENTS_DIR / "bench_manifest.csv").exists()
    else EXPERIMENTS_DIR / "benchmark_manifest.csv"
)

STATUS_RE = re.compile(r"Model status\s*:\s*(.+)")
ITER_RE = re.compile(r"Simplex\s+iterations:\s*([0-9]+)")
OBJECTIVE_RE = re.compile(r"Objective value\s*:\s*([^\s]+)")
RUNTIME_RE = re.compile(r"HiGHS run time\s*:\s*([0-9eE+.\-]+)")
LP_DIM_RE = re.compile(r"LP\s+.+?\s+has\s+([0-9]+)\s+rows;\s+([0-9]+)\s+cols;\s+([0-9]+)\s+nonzeros")
OPTION_THREADS_RE = re.compile(r"Set option threads to ([0-9]+)")
OPTION_STRATEGY_RE = re.compile(r"Set option simplex_strategy to ([0-9]+)")
SOLVER_RE = re.compile(r"Using\s+(.+?)\s+solver")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse one experiment run into CSV summaries")
    parser.add_argument("--run-id", type=str, default="", help="Experiment run id under experiments/results/runs")
    parser.add_argument("--experiment-dir", type=Path, default=None, help="Explicit experiment directory")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest override; defaults to the manifest recorded in the experiment run config",
    )
    return parser.parse_args()


def resolve_manifest_path(experiment_dir: Path, manifest_override: Path | None) -> Path:
    if manifest_override is not None:
        return manifest_override.resolve()
    config_path = experiment_dir / "run_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        manifest_value = config.get("manifest")
        if manifest_value:
            return (REPO_ROOT / manifest_value).resolve()
    return MANIFEST_CSV.resolve()


def parse_log(log_path: Path) -> dict[str, object]:
    text = log_path.read_text(errors="replace")

    def first_match(regex: re.Pattern[str]) -> str:
        match = regex.search(text)
        return match.group(1).strip() if match else ""

    dims = LP_DIM_RE.search(text)
    rows = int(dims.group(1)) if dims else None
    cols = int(dims.group(2)) if dims else None
    nonzeros = int(dims.group(3)) if dims else None

    iterations = first_match(ITER_RE)
    objective = first_match(OBJECTIVE_RE)
    runtime = first_match(RUNTIME_RE)
    requested_threads_in_log = first_match(OPTION_THREADS_RE)
    strategy_in_log = first_match(OPTION_STRATEGY_RE)
    solver_name = first_match(SOLVER_RE)
    model_status = first_match(STATUS_RE)

    return {
        "parsed_model_status": model_status,
        "parsed_simplex_iterations": int(iterations) if iterations else None,
        "parsed_objective_value": float(objective) if objective else None,
        "parsed_highs_runtime_seconds": float(runtime) if runtime else None,
        "parsed_log_rows": rows,
        "parsed_log_cols": cols,
        "parsed_log_nonzeros": nonzeros,
        "parsed_log_threads": int(requested_threads_in_log) if requested_threads_in_log else None,
        "parsed_log_simplex_strategy": int(strategy_in_log) if strategy_in_log else None,
        "parsed_solver_name": solver_name,
    }


def _density_bucket(value: float | None) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    if value < 0.001:
        return "very_low"
    if value < 0.01:
        return "low"
    if value < 0.05:
        return "medium"
    return "high"


def _size_bucket(dim: float | None) -> str | pd.NA:
    if pd.isna(dim):
        return pd.NA
    if dim < 1000:
        return "small"
    if dim < 10000:
        return "medium"
    return "large"


def parse_experiment(experiment_dir: Path, manifest_override: Path | None = None) -> tuple[Path, Path]:
    experiment_dir = experiment_dir.resolve()
    run_records_csv = experiment_dir / "run_records.csv"
    raw_results_csv = experiment_dir / "raw_results.csv"
    summary_results_csv = experiment_dir / "summary_results.csv"
    if not run_records_csv.exists():
        raise FileNotFoundError(f"Missing run records: {run_records_csv}")

    manifest_path = resolve_manifest_path(experiment_dir, manifest_override)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    runs = pd.read_csv(run_records_csv)
    manifest = pd.read_csv(manifest_path)

    parsed_rows = []
    for row in runs.to_dict(orient="records"):
        log_path = resolve_artifact_path(experiment_dir, row["log_path"])
        parsed = parse_log(log_path)
        parsed_rows.append({**row, **parsed})

    raw = pd.DataFrame(parsed_rows)
    raw["wall_seconds"] = raw["wall_seconds"].astype(float)
    raw = raw.merge(manifest, how="left", on="benchmark_id", suffixes=("", "_manifest"))
    if "replacement_for_manifest" in raw.columns:
        raw["replacement_for"] = raw["replacement_for"].fillna(raw["replacement_for_manifest"])
        raw = raw.drop(columns=["replacement_for_manifest"])
    for col in ["rows", "cols", "nonzeros"]:
        parsed_col = f"parsed_log_{col}"
        if col in raw.columns and parsed_col in raw.columns:
            raw[col] = raw[col].fillna(raw[parsed_col])
        elif parsed_col in raw.columns:
            raw[col] = raw[parsed_col]
    if {"rows", "cols", "nonzeros"}.issubset(raw.columns):
        denom = raw["rows"] * raw["cols"]
        computed_density = raw["nonzeros"] / denom.where(denom != 0)
        if "density" in raw.columns:
            raw["density"] = raw["density"].fillna(computed_density)
        else:
            raw["density"] = computed_density
    if "density_bucket" in raw.columns:
        raw["density_bucket"] = raw["density_bucket"].fillna(raw["density"].map(_density_bucket))
    if "size_bucket" in raw.columns:
        raw["size_bucket"] = raw["size_bucket"].fillna((raw["rows"] + raw["cols"]).map(_size_bucket))

    raw_temp = raw_results_csv.with_name(f".{raw_results_csv.name}.tmp")
    raw.to_csv(raw_temp, index=False, quoting=csv.QUOTE_MINIMAL)
    raw_temp.replace(raw_results_csv)

    timed = raw[raw["phase"] == "timed"].copy()
    summary = (
        timed.groupby(
            [
                "benchmark_id",
                "strategy",
                "simplex_strategy",
                "requested_threads",
                "rows",
                "cols",
                "nonzeros",
                "density",
                "density_bucket",
                "size_bucket",
                "replacement_for",
            ],
            dropna=False,
        )
        .agg(
            timed_runs=("run_id", "count"),
            mean_wall_seconds=("wall_seconds", "mean"),
            std_wall_seconds=("wall_seconds", "std"),
            min_wall_seconds=("wall_seconds", "min"),
            max_wall_seconds=("wall_seconds", "max"),
            mean_simplex_iterations=("parsed_simplex_iterations", "mean"),
            model_status=("parsed_model_status", lambda s: s.dropna().iloc[-1] if len(s.dropna()) else ""),
            solver_name=("parsed_solver_name", lambda s: s.dropna().iloc[-1] if len(s.dropna()) else ""),
        )
        .reset_index()
    )

    serial_mean = (
        summary[summary["strategy"] == "serial"][["benchmark_id", "mean_wall_seconds"]]
        .rename(columns={"mean_wall_seconds": "serial_mean_wall_seconds"})
    )
    summary = summary.merge(serial_mean, how="left", on="benchmark_id")
    summary["speedup_vs_serial"] = summary["serial_mean_wall_seconds"] / summary["mean_wall_seconds"]

    best_per_instance = summary.groupby("benchmark_id")["mean_wall_seconds"].transform("min")
    summary["performance_ratio"] = summary["mean_wall_seconds"] / best_per_instance

    summary = summary.sort_values(["benchmark_id", "strategy"]).reset_index(drop=True)
    summary_temp = summary_results_csv.with_name(f".{summary_results_csv.name}.tmp")
    summary.to_csv(summary_temp, index=False, quoting=csv.QUOTE_MINIMAL)
    summary_temp.replace(summary_results_csv)
    return raw_results_csv, summary_results_csv


def main() -> int:
    args = parse_args()
    experiment_dir = resolve_experiment_dir(run_id=args.run_id or None, experiment_dir=args.experiment_dir)
    raw_results_csv, summary_results_csv = parse_experiment(experiment_dir, args.manifest)
    print(f"Wrote {raw_results_csv.relative_to(REPO_ROOT)}")
    print(f"Wrote {summary_results_csv.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
