#!/usr/bin/env bash
set -euo pipefail

CSV_PATH="data/SP500.csv"
PATH_COUNTS=(10000 100000 1000000 5000000 10000000)
TRIALS=3
DAYS=252
SAMPLE_PATHS=120
SUMMARY_CSV="results/runs_summary.csv"
SKIP_GPU=0
SKIP_FIGURES=0
MODE="full"

usage() {
  cat <<'EOF'
Usage: scripts/run_sweep_local.sh [options]

Options:
  --mode <quick|full>         Preset run profile. quick uses smaller defaults.
  --csv <path>                Input CSV path (default: data/SP500.csv)
  --paths "N1 N2 ..."          Space-separated path counts
  --trials <int>              Number of trials per path count (default: 3)
  --days <int>                Number of simulated days (default: 252)
  --sample-paths <int>        Number of sampled trajectories to export (default: 120)
  --summary-csv <path>        Run summary CSV output path (default: results/runs_summary.csv)
  --skip-gpu                  Run CPU only
  --skip-figures              Skip figure generation step
  -h, --help                  Show this help

Examples:
  scripts/run_sweep_local.sh --mode quick
  scripts/run_sweep_local.sh --paths "50000 100000 500000" --trials 2
  scripts/run_sweep_local.sh --skip-gpu --mode quick
EOF
}

apply_mode() {
  case "$MODE" in
    quick)
      PATH_COUNTS=(10000 50000 100000)
      TRIALS=2
      SAMPLE_PATHS=80
      ;;
    full)
      ;;
    *)
      echo "Unknown mode: $MODE"
      usage
      exit 1
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --csv)
      CSV_PATH="$2"
      shift 2
      ;;
    --paths)
      IFS=' ' read -r -a PATH_COUNTS <<< "$2"
      shift 2
      ;;
    --trials)
      TRIALS="$2"
      shift 2
      ;;
    --days)
      DAYS="$2"
      shift 2
      ;;
    --sample-paths)
      SAMPLE_PATHS="$2"
      shift 2
      ;;
    --summary-csv)
      SUMMARY_CSV="$2"
      shift 2
      ;;
    --skip-gpu)
      SKIP_GPU=1
      shift
      ;;
    --skip-figures)
      SKIP_FIGURES=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

apply_mode

if [[ ! -f "$CSV_PATH" ]]; then
  echo "Input CSV not found: $CSV_PATH"
  exit 1
fi

mkdir -p bin results/distributions results/paths logs

if [[ ! -f "$SUMMARY_CSV" ]]; then
  mkdir -p "$(dirname "$SUMMARY_CSV")"
  : > "$SUMMARY_CSV"
fi

echo "== Building binaries =="
g++ -O3 -std=c++17 src/MonteCarlo_CPU.cpp -o bin/mc_cpu

GPU_AVAILABLE=0
if [[ "$SKIP_GPU" -eq 0 ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    nvcc -O3 -std=c++17 -Wno-deprecated-gpu-targets src/MonteCarlo_GPU.cu -o bin/mc_gpu
    GPU_AVAILABLE=1
  else
    echo "nvcc not found; proceeding CPU-only."
  fi
fi

echo "== Running sweep =="
echo "CSV: $CSV_PATH"
echo "Paths: ${PATH_COUNTS[*]}"
echo "Trials: $TRIALS"
echo "Days: $DAYS"
echo "GPU enabled: $GPU_AVAILABLE"

for N in "${PATH_COUNTS[@]}"; do
  for TRIAL in $(seq 1 "$TRIALS"); do
    SEED=$((1000 + N + TRIAL))

    CPU_DIST="results/distributions/cpu_N${N}_trial${TRIAL}.csv"
    GPU_DIST="results/distributions/gpu_N${N}_trial${TRIAL}.csv"
    CPU_PATHS=""
    GPU_PATHS=""

    if [[ "$N" -eq 100000 && "$TRIAL" -eq 1 ]]; then
      CPU_PATHS="results/paths/cpu_paths_sample_N${N}_trial${TRIAL}.csv"
      GPU_PATHS="results/paths/gpu_paths_sample_N${N}_trial${TRIAL}.csv"
    fi

    echo "[CPU] N=${N} Trial=${TRIAL} Seed=${SEED}"
    ./bin/mc_cpu "$CSV_PATH" \
      --paths "$N" \
      --days "$DAYS" \
      --trial "$TRIAL" \
      --seed "$SEED" \
      --summary-csv "$SUMMARY_CSV" \
      --distribution-csv "$CPU_DIST" \
      --sample-paths "$SAMPLE_PATHS" \
      ${CPU_PATHS:+--paths-csv "$CPU_PATHS"}

    if [[ "$GPU_AVAILABLE" -eq 1 ]]; then
      echo "[GPU] N=${N} Trial=${TRIAL} Seed=${SEED}"
      ./bin/mc_gpu "$CSV_PATH" \
        --paths "$N" \
        --days "$DAYS" \
        --trial "$TRIAL" \
        --seed "$SEED" \
        --summary-csv "$SUMMARY_CSV" \
        --distribution-csv "$GPU_DIST" \
        --sample-paths "$SAMPLE_PATHS" \
        ${GPU_PATHS:+--paths-csv "$GPU_PATHS"}
    fi
  done
done

if [[ "$SKIP_FIGURES" -eq 0 ]]; then
  echo "== Generating figures =="
  if command -v python3 >/dev/null 2>&1; then
    if python3 -c "import matplotlib,pandas,numpy,seaborn" >/dev/null 2>&1; then
      python3 scripts/make_figures.py --summary-csv "$SUMMARY_CSV" --dist-dir results/distributions --paths-dir results/paths --figures-dir figures
    else
      echo "Figure generation skipped: missing Python packages. Run: pip install -r requirements.txt"
    fi
  else
    echo "Figure generation skipped: python3 not found."
  fi
fi

echo "== Sweep complete =="
echo "Summary CSV: $SUMMARY_CSV"
