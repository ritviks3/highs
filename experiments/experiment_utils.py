#!/usr/bin/env python3

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
STAGING_DIR = RESULTS_DIR / "staging"
INDEX_JSON = RESULTS_DIR / "experiment_index.json"
RUN_ID_RE = re.compile(r"^run_(\d+)$")
APPEND_ID_RE = re.compile(r"^append_(\d+)$")


def ensure_results_layout() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)


def relative_to_repo(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_text(text)
    temp_path.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def append_csv_row(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def experiment_paths(run_id: str) -> Path:
    return RUNS_DIR / run_id


def staging_paths(run_id: str) -> Path:
    return STAGING_DIR / run_id


def resolve_experiment_dir(run_id: str | None = None, experiment_dir: Path | None = None) -> Path:
    if experiment_dir is not None:
        return experiment_dir.resolve()
    if run_id:
        return experiment_paths(run_id)
    latest = latest_experiment_dir()
    if latest is None:
        raise FileNotFoundError("No experiment runs found under experiments/results/runs")
    return latest


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def load_run_config(experiment_dir: Path) -> dict[str, Any]:
    return load_json(experiment_dir / "run_config.json", {})


def load_experiment_index() -> dict[str, Any]:
    ensure_results_layout()
    payload = load_json(INDEX_JSON, {"version": 1, "experiments": [], "counters": {}})
    payload.setdefault("version", 1)
    payload.setdefault("experiments", [])
    counters = payload.setdefault("counters", {})
    counters.setdefault("run", _next_counter_value(payload["experiments"], RUN_ID_RE))
    counters.setdefault("append", 1)
    return payload


def write_experiment_index(payload: dict[str, Any]) -> None:
    atomic_write_json(INDEX_JSON, payload)


def _next_counter_value(experiments: list[dict[str, Any]], pattern: re.Pattern[str]) -> int:
    highest = 0
    for item in experiments:
        match = pattern.match(item.get("run_id", ""))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def next_sequence_id(kind: str) -> str:
    if kind not in {"run", "append"}:
        raise ValueError(f"Unknown sequence kind: {kind}")
    payload = load_experiment_index()
    counters = payload.setdefault("counters", {})
    pattern = RUN_ID_RE if kind == "run" else APPEND_ID_RE
    next_value = counters.get(kind)
    if not isinstance(next_value, int) or next_value < 1:
        next_value = _next_counter_value(payload.get("experiments", []), pattern)
    counters[kind] = next_value + 1
    write_experiment_index(payload)
    return f"{kind}_{next_value:04d}"


def update_experiment_index(experiment_dir: Path, status: str) -> None:
    payload = load_experiment_index()
    config = load_run_config(experiment_dir)
    run_id = experiment_dir.name
    entry = {
        "run_id": run_id,
        "path": relative_to_repo(experiment_dir),
        "status": status,
        "created_at": config.get("generated_at", ""),
        "last_updated_at": config.get("last_updated_at", config.get("generated_at", "")),
        "manifest": config.get("manifest", ""),
        "instances": config.get("instances", ""),
        "strategies": config.get("strategies", ""),
        "warmup_runs": config.get("warmup_runs", ""),
        "timed_runs": config.get("timed_runs", ""),
        "parallel_threads": config.get("parallel_threads", ""),
    }
    experiments = [item for item in payload.get("experiments", []) if item.get("run_id") != run_id]
    experiments.append(entry)
    experiments.sort(key=lambda item: item.get("created_at", ""))
    payload["experiments"] = experiments
    counters = payload.setdefault("counters", {})
    counters.setdefault("run", _next_counter_value(experiments, RUN_ID_RE))
    counters.setdefault("append", 1)
    write_experiment_index(payload)


def latest_experiment_dir() -> Path | None:
    payload = load_experiment_index()
    experiments = payload.get("experiments", [])
    if experiments:
        latest = max(experiments, key=lambda item: item.get("last_updated_at") or item.get("created_at", ""))
        return REPO_ROOT / latest["path"]
    candidates = sorted((path for path in RUNS_DIR.iterdir() if path.is_dir()), key=lambda path: path.name)
    return candidates[-1] if candidates else None


def split_csv_values(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def unique_csv_values(values: list[str]) -> str:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return ",".join(seen)


def append_merge_history_row(experiment_dir: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "timestamp_utc",
        "action",
        "source_run_id",
        "appended_instances",
        "replaced_instances",
        "manifest",
        "strategies",
        "warmup_runs",
        "timed_runs",
        "parallel_threads",
        "notes",
    ]
    append_csv_row(experiment_dir / "merge_history.csv", fieldnames, row)


def resolve_artifact_path(experiment_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    local_candidate = experiment_dir / candidate
    if local_candidate.exists():
        return local_candidate
    repo_candidate = REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate
    return local_candidate
