[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/DVNh9-5L)
# Final Project

[Project Rubric PDF](/docs/GPU_Project.pdf)

[Milestone 1: Project Proposal](/docs/PROPOSAL.md)

[Milestone 2: Design and Progress Report](/docs/PROGRESS.md) 

[Milestone 3: Preliminary Benchmark](/docs/BENCHMARK.md)

[Project Report](/docs/gpu_final_report.pdf)

## One-Sweep Experiment Pipeline

The project now supports running a full CPU/GPU Monte Carlo sweep locally in one command, including:

1. Build CPU and GPU binaries.
2. Sweep path counts and trial repeats.
3. Export run-level statistics and per-run distributions.
4. Generate visualization figures from the aggregated outputs.

### Run locally (recommended)

```bash
scripts/run_sweep_local.sh --mode full
```

Quick smoke run:

```bash
scripts/run_sweep_local.sh --mode quick
```

CPU-only run:

```bash
scripts/run_sweep_local.sh --mode quick --skip-gpu
```

### Optional: Run on cluster (if SLURM is available)

```bash
sbatch monte_carlo.slurm
```

### Python plotting dependencies

```bash
pip install -r requirements.txt
```

If Python dependencies are installed, the local runner and SLURM job automatically run:

```bash
python3 scripts/make_figures.py
```

### Generated outputs

After the sweep job finishes:

1. `results/runs_summary.csv`
2. `results/distributions/*.csv`
3. `results/paths/*.csv` (sample path trajectories)
4. `figures/01_sample_paths_fanchart.png`
5. `figures/02_terminal_distribution_var.png`
6. `figures/03_runtime_scaling.png`
7. `figures/04_speedup_scaling.png`
8. `figures/05_var_stability_errorbars.png`

### CLI examples (manual single run)

```bash
./bin/mc_cpu data/SP500.csv --paths 1000000 --days 252 --trial 1 --seed 1234 --summary-csv results/runs_summary.csv
./bin/mc_gpu data/SP500.csv --paths 1000000 --days 252 --trial 1 --seed 1234 --summary-csv results/runs_summary.csv
```
