#!/bin/bash
#SBATCH --job-name=gpu_mc_sim
#SBATCH --mem=4g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpuA100x4
#SBATCH --time=00:15:00
#SBATCH --account=bfzu-delta-gpu
### GPU options ###
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
### Log options ###
#SBATCH --output=logs/mc_sim_%j.out  # Standard output goes here

set -euo pipefail

echo "Job starting on `hostname` at `date`"

# 1. Compile both implementations
mkdir -p bin results/distributions results/paths logs figures

g++ -O3 -std=c++17 src/MonteCarlo_CPU.cpp -o bin/mc_cpu
nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets src/MonteCarlo_GPU.cu -o bin/mc_gpu

SUMMARY_CSV="results/runs_summary.csv"
if [[ ! -f "$SUMMARY_CSV" ]]; then
	: > "$SUMMARY_CSV"
fi

PATH_COUNTS=(10000 100000 1000000 5000000 10000000)
TRIALS=3
SAMPLE_PATHS=120
DAYS=252

echo -e "\n--- Step 2: Sweep CPU/GPU over paths and trials ---"
for N in "${PATH_COUNTS[@]}"; do
	for TRIAL in $(seq 1 "$TRIALS"); do
		SEED=$((1000 + N + TRIAL))

		CPU_DIST="results/distributions/cpu_N${N}_trial${TRIAL}.csv"
		GPU_DIST="results/distributions/gpu_N${N}_trial${TRIAL}.csv"
		CPU_PATHS=""
		GPU_PATHS=""

		# Export sample trajectories only once per backend at N=100000.
		if [[ "$N" -eq 100000 && "$TRIAL" -eq 1 ]]; then
			CPU_PATHS="results/paths/cpu_paths_sample_N${N}_trial${TRIAL}.csv"
			GPU_PATHS="results/paths/gpu_paths_sample_N${N}_trial${TRIAL}.csv"
		fi

		echo "[CPU] N=${N} Trial=${TRIAL} Seed=${SEED}"
		./bin/mc_cpu data/SP500.csv \
			--paths "$N" \
			--days "$DAYS" \
			--trial "$TRIAL" \
			--seed "$SEED" \
			--summary-csv "$SUMMARY_CSV" \
			--distribution-csv "$CPU_DIST" \
			--sample-paths "$SAMPLE_PATHS" \
			${CPU_PATHS:+--paths-csv "$CPU_PATHS"}

		echo "[GPU] N=${N} Trial=${TRIAL} Seed=${SEED}"
		./bin/mc_gpu data/SP500.csv \
			--paths "$N" \
			--days "$DAYS" \
			--trial "$TRIAL" \
			--seed "$SEED" \
			--summary-csv "$SUMMARY_CSV" \
			--distribution-csv "$GPU_DIST" \
			--sample-paths "$SAMPLE_PATHS" \
			${GPU_PATHS:+--paths-csv "$GPU_PATHS"}
	done
done

echo -e "\n--- Step 3: Generate figures from sweep outputs ---"
if command -v python3 >/dev/null 2>&1; then
	python3 scripts/make_figures.py || echo "Figure generation skipped: missing Python packages (see requirements.txt)."
else
	echo "Figure generation skipped: python3 not found."
fi

echo -e "\n--- Job Complete ---" && exit