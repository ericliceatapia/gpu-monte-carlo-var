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

echo "Job starting on `hostname` at `date`"

# 1. Compile both implementations

g++ -O3 src/MonteCarlo_CPU.cpp -o bin/mc_cpu
nvcc -O3 -Wno-deprecated-gpu-targets src/MonteCarlo_GPU.cu -o bin/mc_gpu

echo -e "\n--- Step 1: Calibration & CPU Baseline ---"
./bin/mc_cpu data/SP500.csv

echo -e "\n--- Step 2: GPU Implementation (Correctness Validation) ---"
./bin/mc_gpu data/SP500.csv

echo -e "\n--- Job Complete ---" && exit