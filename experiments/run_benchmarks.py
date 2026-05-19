#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from experiment_utils import (
    EXPERIMENTS_DIR,
    REPO_ROOT,
    append_csv_row,
    append_merge_history_row,
    atomic_write_json,
    ensure_results_layout,
    experiment_paths,
    load_run_config,
    next_sequence_id,
    relative_to_repo,
    resolve_experiment_dir,
    split_csv_values,
    staging_paths,
    unique_csv_values,
    update_experiment_index,
)
from parse_results import parse_experiment
from plot_results import plot_experiment


MANIFEST_CSV = (
    EXPERIMENTS_DIR / "bench_manifest.csv"
    if (EXPERIMENTS_DIR / "bench_manifest.csv").exists()
    else EXPERIMENTS_DIR / "benchmark_manifest.csv"
)
HIGHS_BIN = REPO_ROOT / "build" / "bin" / "highs"

STRATEGY_CONFIG = {
    "serial": {"template": "serial.options.template", "simplex_strategy": 1},
    "sip": {"template": "sip.options.template", "simplex_strategy": 2},
    "pami": {"template": "pami.options.template", "simplex_strategy": 3},
}

RUN_RECORD_FIELDS = [
    "run_id",
    "timestamp_utc",
    "benchmark_id",
    "replacement_for",
    "strategy",
    "simplex_strategy",
    "phase",
    "repetition",
    "requested_threads",
    "model_path",
    "options_file",
    "log_path",
    "command",
    "exit_code",
    "wall_seconds",
]


@dataclass
class Benchmark:
    benchmark_id: str
    relative_path: str
    replacement_for: str

    @property
    def model_path(self) -> Path:
        return REPO_ROOT / self.relative_path


def load_manifest(path: Path) -> list[Benchmark]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        return [
            Benchmark(
                benchmark_id=row["benchmark_id"],
                relative_path=row["relative_path"],
                replacement_for=row.get("replacement_for", ""),
            )
            for row in reader
        ]


def default_parallel_threads() -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count))


def render_options(strategy: str, threads: int, simplex_crash_strategy: int) -> str:
    template_path = EXPERIMENTS_DIR / "templates" / STRATEGY_CONFIG[strategy]["template"]
    text = template_path.read_text()
    text = text.replace("__THREADS__", str(threads))
    return text.replace("simplex_crash_strategy = 0", f"simplex_crash_strategy = {simplex_crash_strategy}")


def ensure_experiment_dirs(experiment_dir: Path) -> None:
    (experiment_dir / "logs").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "generated_options").mkdir(parents=True, exist_ok=True)
    (experiment_dir / "plots").mkdir(parents=True, exist_ok=True)


def write_generated_options(
    experiment_dir: Path, strategy: str, threads: int, simplex_crash_strategy: int
) -> Path:
    text = render_options(strategy, threads, simplex_crash_strategy)
    path = (
        experiment_dir
        / "generated_options"
        / f"{strategy}_threads{threads}_crash{simplex_crash_strategy}.options"
    )
    path.write_text(text)
    return path


def write_run_config(
    experiment_dir: Path,
    args: argparse.Namespace,
    parallel_threads: int,
    run_id: str,
    mode: str,
    source_run_id: str = "",
) -> None:
    manifest_value = (
        relative_to_repo(args.manifest.resolve())
        if args.manifest.resolve().is_relative_to(REPO_ROOT)
        else str(args.manifest.resolve())
    )
    config = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "last_updated_at": datetime.now(timezone.utc).isoformat(),
        "results_format": "per_run_v1",
        "mode": mode,
        "source_run_id": source_run_id,
        "highs_binary": str(args.highs_bin),
        "manifest": manifest_value,
        "warmup_runs": args.warmup,
        "timed_runs": args.repeats,
        "parallel_threads": parallel_threads,
        "simplex_crash_strategy": args.simplex_crash_strategy,
        "strategies": args.strategies,
        "instances": args.instances,
    }
    atomic_write_json(experiment_dir / "run_config.json", config)


def run_one(
    highs_bin: Path,
    options_file: Path,
    experiment_dir: Path,
    benchmark: Benchmark,
    strategy: str,
    threads: int,
    phase: str,
    repetition: int,
) -> dict[str, object]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    row_run_id = f"{benchmark.benchmark_id}__{strategy}__{phase}{repetition:02d}"
    log_name = f"{timestamp}__{row_run_id}.log"
    log_path = experiment_dir / "logs" / log_name
    command = [
        str(highs_bin),
        f"--options_file={options_file}",
        str(benchmark.model_path),
    ]
    started = time.perf_counter()
    with log_path.open("w", buffering=1) as log_fh:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log_fh.write(line)
        process.stdout.close()
        exit_code = process.wait()
    elapsed = time.perf_counter() - started
    return {
        "run_id": row_run_id,
        "timestamp_utc": timestamp,
        "benchmark_id": benchmark.benchmark_id,
        "replacement_for": benchmark.replacement_for,
        "strategy": strategy,
        "simplex_strategy": STRATEGY_CONFIG[strategy]["simplex_strategy"],
        "phase": phase,
        "repetition": repetition,
        "requested_threads": threads,
        "model_path": str(benchmark.model_path.relative_to(REPO_ROOT)),
        "options_file": str(Path("generated_options") / options_file.name),
        "log_path": str(Path("logs") / log_name),
        "command": " ".join(command),
        "exit_code": exit_code,
        "wall_seconds": f"{elapsed:.6f}",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HiGHS simplex strategy benchmarks")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_CSV)
    parser.add_argument("--highs-bin", type=Path, default=HIGHS_BIN)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--instances",
        type=str,
        default="",
        help="Comma-separated benchmark ids; defaults to all in the manifest",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="serial,sip,pami",
        help="Comma-separated strategies from: serial,sip,pami",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit after filtering instances",
    )
    parser.add_argument(
        "--parallel-threads",
        type=int,
        default=0,
        help="Thread count for SIP/PAMI; default 0 uses min(8, os.cpu_count())",
    )
    parser.add_argument(
        "--simplex-crash-strategy",
        type=int,
        default=0,
        help="Value for simplex_crash_strategy in generated HiGHS options files",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Compatibility flag for starting a fresh experiment run",
    )
    parser.add_argument(
        "--append-to",
        type=str,
        default="",
        help="Existing experiment run id to update with additional or replacement benchmarks",
    )
    parser.add_argument(
        "--keep-staging",
        action="store_true",
        help="Preserve successful append staging folders instead of deleting them after merge",
    )
    return parser.parse_args()


def select_benchmarks(all_benchmarks: list[Benchmark], instances_csv: str, limit: int) -> list[Benchmark]:
    benchmarks = list(all_benchmarks)
    if instances_csv:
        wanted = [item.strip() for item in instances_csv.split(",") if item.strip()]
        wanted_set = set(wanted)
        missing = [item for item in wanted if item not in {bench.benchmark_id for bench in all_benchmarks}]
        if missing:
            raise ValueError(f"Unknown benchmark ids: {', '.join(missing)}")
        benchmarks = [bench for bench in benchmarks if bench.benchmark_id in wanted_set]
        benchmarks.sort(key=lambda bench: wanted.index(bench.benchmark_id))
    if limit:
        benchmarks = benchmarks[:limit]
    return benchmarks


def execute_batch(
    experiment_dir: Path,
    args: argparse.Namespace,
    requested_strategies: list[str],
    benchmarks: list[Benchmark],
    parallel_threads: int,
) -> list[dict[str, object]]:
    ensure_experiment_dirs(experiment_dir)
    generated_options: dict[tuple[str, int], Path] = {}
    for strategy in requested_strategies:
        threads = 1 if strategy == "serial" else parallel_threads
        generated_options[(strategy, threads)] = write_generated_options(
            experiment_dir, strategy, threads, args.simplex_crash_strategy
        )

    rows: list[dict[str, object]] = []
    run_records_csv = experiment_dir / "run_records.csv"
    for benchmark in benchmarks:
        for strategy in requested_strategies:
            threads = 1 if strategy == "serial" else parallel_threads
            options_file = generated_options[(strategy, threads)]
            for repetition in range(1, args.warmup + 1):
                row = run_one(
                    args.highs_bin,
                    options_file,
                    experiment_dir,
                    benchmark,
                    strategy,
                    threads,
                    phase="warmup",
                    repetition=repetition,
                )
                append_csv_row(run_records_csv, RUN_RECORD_FIELDS, row)
                rows.append(row)
            for repetition in range(1, args.repeats + 1):
                row = run_one(
                    args.highs_bin,
                    options_file,
                    experiment_dir,
                    benchmark,
                    strategy,
                    threads,
                    phase="timed",
                    repetition=repetition,
                )
                append_csv_row(run_records_csv, RUN_RECORD_FIELDS, row)
                rows.append(row)
    return rows


def any_failed(rows: list[dict[str, object]]) -> bool:
    return any(int(row["exit_code"]) != 0 for row in rows)


def rebuild_outputs(experiment_dir: Path, manifest_override: Path | None = None) -> None:
    parse_experiment(experiment_dir, manifest_override)
    plot_experiment(experiment_dir)


def validate_manifest_for_append(target_dir: Path, manifest_path: Path) -> None:
    target_config = load_run_config(target_dir)
    target_manifest = target_config.get("manifest", "")
    if not target_manifest:
        return
    expected = (REPO_ROOT / target_manifest).resolve()
    if manifest_path.resolve() != expected:
        raise ValueError(
            "Append runs currently require the same manifest as the target experiment. "
            f"Expected {expected.relative_to(REPO_ROOT)}, got {manifest_path.relative_to(REPO_ROOT)}"
        )


def merge_stage_into_target(
    target_dir: Path,
    stage_dir: Path,
    args: argparse.Namespace,
) -> None:
    target_run_records = list(csv.DictReader((target_dir / "run_records.csv").open(newline="")))
    stage_run_records = list(csv.DictReader((stage_dir / "run_records.csv").open(newline="")))
    if not stage_run_records:
        raise ValueError("No staged run records found to merge")

    staged_benchmarks = sorted({row["benchmark_id"] for row in stage_run_records})
    replaced_benchmarks = sorted({row["benchmark_id"] for row in target_run_records if row["benchmark_id"] in staged_benchmarks})
    candidate_dir = stage_dir.parent / f"{target_dir.name}__merge_candidate"
    backup_dir = target_dir.parent / f"{target_dir.name}__backup"
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    shutil.copytree(target_dir, candidate_dir)

    retained_rows = [row for row in target_run_records if row["benchmark_id"] not in staged_benchmarks]
    merged_rows = retained_rows + stage_run_records
    with (candidate_dir / "run_records.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(merged_rows)

    existing_log_names = {
        Path(row["log_path"]).name
        for row in target_run_records
        if row["benchmark_id"] in staged_benchmarks and row.get("log_path")
    }
    for log_name in existing_log_names:
        log_path = candidate_dir / "logs" / log_name
        if log_path.exists():
            log_path.unlink()

    for staged_log in (stage_dir / "logs").glob("*.log"):
        shutil.copy2(staged_log, candidate_dir / "logs" / staged_log.name)
    for staged_option in (stage_dir / "generated_options").glob("*.options"):
        shutil.copy2(staged_option, candidate_dir / "generated_options" / staged_option.name)

    candidate_config = load_run_config(candidate_dir)
    stage_config = load_run_config(stage_dir)
    candidate_config["last_updated_at"] = datetime.now(timezone.utc).isoformat()
    candidate_config["instances"] = unique_csv_values(
        split_csv_values(candidate_config.get("instances", "")) + split_csv_values(stage_config.get("instances", ""))
    )
    candidate_config["last_append_run_id"] = stage_config.get("run_id", "")
    atomic_write_json(candidate_dir / "run_config.json", candidate_config)
    append_merge_history_row(
        candidate_dir,
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "append_replace",
            "source_run_id": stage_config.get("run_id", ""),
            "appended_instances": stage_config.get("instances", ""),
            "replaced_instances": ",".join(replaced_benchmarks),
            "manifest": stage_config.get("manifest", ""),
            "strategies": stage_config.get("strategies", ""),
            "warmup_runs": stage_config.get("warmup_runs", ""),
            "timed_runs": stage_config.get("timed_runs", ""),
            "parallel_threads": stage_config.get("parallel_threads", ""),
            "notes": "Rebuilt experiment outputs after staged append/replace",
        },
    )

    rebuild_outputs(candidate_dir)

    try:
        target_dir.rename(backup_dir)
        candidate_dir.rename(target_dir)
    except Exception:
        if backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    else:
        shutil.rmtree(backup_dir)


def run_new_experiment(args: argparse.Namespace, benchmarks: list[Benchmark], requested_strategies: list[str], parallel_threads: int) -> Path:
    run_id = next_sequence_id("run")
    run_dir = experiment_paths(run_id)
    suffix = 1
    while run_dir.exists():
        run_dir = experiment_paths(f"{run_id}_{suffix:02d}")
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(run_dir, args, parallel_threads, run_dir.name, mode="base")
    rows = execute_batch(run_dir, args, requested_strategies, benchmarks, parallel_threads)
    rebuild_outputs(run_dir)
    update_experiment_index(run_dir, status="failed" if any_failed(rows) else "complete")
    print(f"Created experiment {run_dir.name} at {relative_to_repo(run_dir)}")
    return run_dir


def run_append_experiment(args: argparse.Namespace, benchmarks: list[Benchmark], requested_strategies: list[str], parallel_threads: int) -> Path:
    target_dir = resolve_experiment_dir(run_id=args.append_to)
    validate_manifest_for_append(target_dir, args.manifest)

    stage_run_id = next_sequence_id("append")
    stage_dir = staging_paths(stage_run_id)
    stage_dir.mkdir(parents=True, exist_ok=True)
    write_run_config(stage_dir, args, parallel_threads, stage_dir.name, mode="append_stage", source_run_id=target_dir.name)
    rows = execute_batch(stage_dir, args, requested_strategies, benchmarks, parallel_threads)
    if any_failed(rows):
        update_experiment_index(target_dir, status="complete")
        raise RuntimeError(
            f"Append run failed; preserved target experiment at {relative_to_repo(target_dir)} "
            f"and staged artifacts at {relative_to_repo(stage_dir)}"
        )
    rebuild_outputs(stage_dir)
    merge_stage_into_target(target_dir, stage_dir, args)
    if not args.keep_staging and stage_dir.exists():
        shutil.rmtree(stage_dir)
    update_experiment_index(target_dir, status="complete")
    if args.keep_staging:
        print(
            f"Updated experiment {target_dir.name} with staged run {stage_dir.name}; "
            f"staged artifacts kept at {relative_to_repo(stage_dir)}"
        )
    else:
        print(
            f"Updated experiment {target_dir.name} with staged run {stage_dir.name}; "
            "successful staging artifacts cleaned up automatically"
        )
    return target_dir


def main() -> int:
    args = parse_args()
    ensure_results_layout()

    if args.append_to and args.reset:
        print("--reset cannot be used together with --append-to", file=sys.stderr)
        return 1
    if args.append_to and not args.instances:
        print("--append-to requires explicit --instances", file=sys.stderr)
        return 1
    if not args.highs_bin.exists():
        print(f"Missing HiGHS binary: {args.highs_bin}", file=sys.stderr)
        return 1
    if not args.manifest.exists():
        print(f"Missing manifest: {args.manifest}", file=sys.stderr)
        return 1

    requested_strategies = [item.strip() for item in args.strategies.split(",") if item.strip()]
    invalid = [item for item in requested_strategies if item not in STRATEGY_CONFIG]
    if invalid:
        print(f"Unknown strategies: {', '.join(invalid)}", file=sys.stderr)
        return 1

    try:
        benchmarks = select_benchmarks(load_manifest(args.manifest), args.instances, args.limit)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not benchmarks:
        print("No benchmarks selected", file=sys.stderr)
        return 1

    parallel_threads = (
        args.parallel_threads if args.parallel_threads > 0 else default_parallel_threads()
    )

    try:
        if args.append_to:
            run_append_experiment(args, benchmarks, requested_strategies, parallel_threads)
        else:
            run_new_experiment(args, benchmarks, requested_strategies, parallel_threads)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
