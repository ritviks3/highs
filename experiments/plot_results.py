#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiment_utils import REPO_ROOT, RESULTS_DIR, resolve_experiment_dir

os.environ.setdefault("MPLCONFIGDIR", str(RESULTS_DIR / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(RESULTS_DIR / ".cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate plots for one experiment run")
    parser.add_argument("--run-id", type=str, default="", help="Experiment run id under experiments/results/runs")
    parser.add_argument("--experiment-dir", type=Path, default=None, help="Explicit experiment directory")
    return parser.parse_args()


def ensure_plot_dir(experiment_dir: Path) -> Path:
    plots_dir = experiment_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return plots_dir


def _atomic_save(fig: plt.Figure, target: Path, dpi: int = 160) -> None:
    temp_path = target.with_name(f"{target.stem}.tmp{target.suffix}")
    fig.savefig(temp_path, dpi=dpi)
    temp_path.replace(target)
    plt.close(fig)


def per_instance_speedup(summary: pd.DataFrame, plots_dir: Path) -> None:
    pivot = summary.pivot(index="benchmark_id", columns="strategy", values="speedup_vs_serial")
    order = list(pivot.index)
    x = np.arange(len(order))
    width = 0.35
    has_parallel = any(strategy in pivot.columns for strategy in ("sip", "pami"))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(
        x - width / 2,
        pivot.get("sip", pd.Series(index=order, dtype=float)).reindex(order),
        width,
        label="SIP",
    )
    ax.bar(
        x + width / 2,
        pivot.get("pami", pd.Series(index=order, dtype=float)).reindex(order),
        width,
        label="PAMI",
    )
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax.set_ylabel("Speedup vs serial")
    ax.set_title("Per-instance speedup relative to serial dual simplex")
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right")
    if has_parallel:
        ax.legend()
    fig.tight_layout()
    _atomic_save(fig, plots_dir / "per_instance_speedup.png")


def speedup_vs_density(summary: pd.DataFrame, plots_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_df = summary[summary["strategy"].isin(["sip", "pami"])].copy()
    colors = {"sip": "#1f77b4", "pami": "#ff7f0e"}
    for strategy, group in plot_df.groupby("strategy"):
        ax.scatter(
            group["density"],
            group["speedup_vs_serial"],
            s=np.clip(group["rows"] + group["cols"], 40, 400) / 4,
            alpha=0.8,
            label=strategy.upper(),
            color=colors[strategy],
        )
        for _, row in group.iterrows():
            ax.annotate(row["benchmark_id"], (row["density"], row["speedup_vs_serial"]), fontsize=8, alpha=0.8)
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Matrix density")
    ax.set_ylabel("Speedup vs serial")
    ax.set_title("Speedup vs density (marker size scales with rows + cols)")
    if not plot_df.empty:
        ax.legend()
    fig.tight_layout()
    _atomic_save(fig, plots_dir / "speedup_vs_density.png")


def performance_profile(summary: pd.DataFrame, plots_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    taus = np.linspace(1.0, max(2.5, summary["performance_ratio"].max() + 0.1), 300)
    for strategy in ["serial", "sip", "pami"]:
        ratios = summary.loc[summary["strategy"] == strategy, "performance_ratio"].dropna().to_numpy()
        if ratios.size == 0:
            continue
        profile = [(ratios <= tau).mean() for tau in taus]
        ax.plot(taus, profile, label=strategy.upper())
    ax.set_xlabel("Performance ratio")
    ax.set_ylabel("Fraction of instances")
    ax.set_title("Performance profile over benchmark subset")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    _atomic_save(fig, plots_dir / "performance_profile.png")


def plot_experiment(experiment_dir: Path) -> Path:
    experiment_dir = experiment_dir.resolve()
    summary_results_csv = experiment_dir / "summary_results.csv"
    plots_dir = ensure_plot_dir(experiment_dir)
    summary = pd.read_csv(summary_results_csv)
    if summary.empty:
        raise SystemExit("Summary CSV is empty")
    per_instance_speedup(summary, plots_dir)
    speedup_vs_density(summary, plots_dir)
    performance_profile(summary, plots_dir)
    return plots_dir


def main() -> int:
    args = parse_args()
    experiment_dir = resolve_experiment_dir(run_id=args.run_id or None, experiment_dir=args.experiment_dir)
    plots_dir = plot_experiment(experiment_dir)
    print(f"Wrote plots to {plots_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
