# HiGHS Parallel Dual Simplex Experiments

This directory contains a CLI-based experiment harness for reproducing and comparing the three dual simplex variants available in HiGHS:

- `serial` (`simplex_strategy = 1`)
- `sip` (`simplex_strategy = 2`)
- `pami` (`simplex_strategy = 3`)

The harness is designed to keep experiments reproducible and easy to analyze. It:

- uses the existing `bin/highs` executable
- applies the same fairness policy across all strategies
- stores raw solver logs for every run
- parses logs into CSV summaries and report-ready plots
- keeps each experiment in its own self-contained run directory

---

## Repository Layout

- `bench_manifest.csv` - benchmark list and metadata
- `templates/` — option templates for serial, SIP, and PAMI
- `run_benchmarks.py` — generates option files and runs HiGHS
- `parse_results.py` — parses logs into CSV outputs
- `plot_results.py` — generates summary plots
- `results/runs/<run_id>/` — experiment directories
- `results/experiment_index.json` — index of known experiments

---

## Fairness Policy

All strategies are run with the same core solver settings:

```text
solver = simplex
presolve = choose
simplex_crash_strategy = 0
highs_analysis_level = 14
```

The crash strategy can optionally be overridden with:

```bash
--simplex-crash-strategy N
```

Thread configuration:

- `serial`: `threads = 1`
- `sip` / `pami`: `threads = min(8, os.cpu_count())`

The generated option files also set:

- `parallel = off` for `serial`
- `parallel = on` for `sip` and `pami`

---

## Running a New Experiment

```bash
python3 experiments/run_benchmarks.py \
  --instances pilot87,stormG2_1000 \
  --warmup 1 \
  --repeats 3
```

This creates a new directory under:

```text
experiments/results/runs/<run_id>/
```

Each experiment directory contains:

- `run_config.json`
- `run_records.csv`
- `raw_results.csv`
- `summary_results.csv`
- `plots/*.png`
- `logs/*.log`
- `generated_options/*.options`

---

## Useful Runner Options

### Run a Selected Subset of Benchmarks

```bash
--instances a,b,c
```

### Choose Which Strategies to Run

```bash
--strategies serial,sip,pami
```

### Override the SIP/PAMI Thread Count

```bash
--parallel-threads N
```

### Override the Crash Strategy

```bash
--simplex-crash-strategy N
```

### Use a Different Benchmark Set

```bash
--manifest path/to/bench_manifest.csv
```

### Limit the Number of Benchmarks

```bash
--limit N
```

### Notes

- `--repeats` defaults to `5`
- `--warmup` defaults to `1`
- `--reset` to perform a fresh run

---

## Rebuilding CSVs or Plots

To regenerate parsed outputs or plots for an existing experiment:

```bash
python3 experiments/parse_results.py --run-id <run_id>
python3 experiments/plot_results.py --run-id <run_id>
```

You can also point directly to an experiment directory:

```bash
python3 experiments/parse_results.py \
  --experiment-dir experiments/results/runs/<run_id>

python3 experiments/plot_results.py \
  --experiment-dir experiments/results/runs/<run_id>
```

---

## Appending Benchmarks to an Existing Experiment

```bash
python3 experiments/run_benchmarks.py \
  --append-to <run_id> \
  --instances ns1688926 \
  --warmup 1 \
  --repeats 3
```

Append runs are first staged separately. If the staged run fails, the original experiment remains unchanged. Successful staging directories are deleted automatically unless:

```bash
--keep-staging
```

### Append Rules

- `--append-to` requires explicit `--instances`
- the append run must use the same benchmark set as the target experiment
- if a benchmark already exists in the target experiment, its previous rows are replaced
- after merging, all CSV summaries and plots are rebuilt automatically