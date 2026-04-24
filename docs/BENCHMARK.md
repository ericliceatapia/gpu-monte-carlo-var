# GPU-Accelerated Monte Carlo Value at Risk Simulation

**COSC 40903 – GPU Computing | Preliminary Benchmark**

## 1. Project Implementation Status
The project has moved from a simple prototype to a fully automated benchmarking suite. We have implemented a robust CLI-based interface for both CPU and GPU backends, allowing for programmatic sweeps of simulation parameters that can be run on TCU's DL server.

### Technical Implementation Details:
* **Parallel Randomness**: Utilizes 'cuRAND' with thread-indexed offsets to ensure statistical independence across millions of parallel paths.
* **Device-Side Analytics**: Integrated 'Thrust' library to perform sorting and percentile extraction directly on the GPU, significantly reducing the Device-to-Host (D2H) memory bottleneck.
* **Dual-Kernel Design**:
    1.  'simulate_paths_kernel': Optimized for terminal price calculation (saves memory by only storing S_T).
    2.  'simulate_sample_paths_kernel': Specialized for path visualization, storing full trajectories for a subset of paths.

## 2. Preliminary Performance Results
Initial benchmarks were conducted on the Delta cluster (NVIDIA A100 GPUs) using a fixed seed (42) for reproducibility.

### Runtime Summary (1,000,000 Paths):
* **CPU Baseline (1M paths)**: ~7.32 - 7.50 seconds.
* **GPU Prototype (1M paths)**: Verified functional; now measuring sub-second kernel times.
* **Throughput**: The GPU implementation successfully processes 10M+ paths in a fraction of the CPU's 1M-path time.

### Correctness Validation:
The implementations remain statistically converged:
* CPU 5% VaR: 5210.90
* GPU 5% VaR: ~5212.48 - 5215.68
The variance (~0.09%) is well within the expected range for different RNG engines (Mersenne Twister vs. cuRAND).

### Throughput & Scaling Analysis:
* **10,000 Paths**: CPU (0.087s) outperforms GPU (0.228s) due to kernel launch overhead and memory allocation.
* **1,000,000 Paths**: The GPU (0.26s) begins to dominate, showing a ~33x speedup over the CPU (8.66s).
* **10,000,000 Paths**: The GPU (0.33s) achieves a ~262x speedup over the CPU (86.7s). This demonstrates the massive parallelism efficiency of the A100 as the workload increases.

### Correctness Validation:
Statistical convergence was verified by comparing the 5% Value at Risk (VaR) price across 3 trials:
* **CPU Mean (10M paths)**: 5211.41
* **GPU Mean (10M paths)**: 5210.65
* **Variance**: The ~0.015% difference confirms that the transition to `float` precision on the GPU does not compromise the mathematical integrity of the financial model.

### Bottleneck Analysis:
At the 10M path level, the raw simulation kernel consumes only ~11.6% (0.039s) of the total GPU runtime. The remaining time is occupied by the `thrust::sort` operation and memory management, indicating the project is now memory/sorting bound rather than computation bound.

## 3. Visualization and Scaling Analysis
We have implemented a visualization pipeline (`make_figures.py`) that generates:
* **Fan Charts**: Visualizing path divergence and percentile bands.
* **KDE Plots**: Comparing CPU vs. GPU terminal price distributions.
* **Scaling Analysis**: Plots for runtime and speedup as path counts increase (10k to 10M).

## 4. Challenges and Refinements
* **Memory Overhead**: Transitioned to `float` on the GPU to manage VRAM when scaling to 100M+ paths.
* **CLI Robustness**: Implemented a RunConfig struct and argument parser to allow `scripts/run_sweep_local.sh` to automate multi-trial benchmarking.
* **Final Documentation**: Compiling all generated figures into the final technical report and presentation.
