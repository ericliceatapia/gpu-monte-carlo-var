# GPU-Accelerated Monte Carlo Value at Risk Simulation

**COSC 40903 – GPU Computing | Design and Progress Report**

## 1. Refined Project Design
The project design has been refined to focus on high-precision financial modeling using Geometric Brownian Motion (GBM). To ensure a fair performance comparison, the CPU baseline utilizes double-precision (64-bit) floating-point math with the Mersenne Twister (std::mt19937) engine, while the GPU implementation utilizes single-precision (32-bit) math to maximize throughput on the NVIDIA architecture. We have implemented a modular design where calibration and simulation are decoupled to allow for flexible testing of different market assets.

## 2. Dataset Acquisition
We have successfully acquired 5 years of historical S&P 500 price data (1,256 observations).
* Source: FRED (SPY/SP500).
* Pre-processing: We implemented a C++ parser to extract the 'Adj Close' column.
* Data Cleaning: The parser was refined to identify and skip empty rows corresponding to market holidays to prevent mathematical errors in log-return calculations.

## 3. CPU Baseline Status
The CPU baseline is operational and serves as our "Golden Model" for correctness validation.
* Implementation: Sequential C++ using the <random> library.
* Calibration Results: 
    - Annualized Drift (Mu): 0.0947
    - Annualized Volatility (Sigma): 0.1685
* Performance: Running 1,000,000 paths (252 time-steps each) completes in approximately 7.32 - 7.50 seconds on the cluster nodes.

## 4. Preliminary GPU Design and Prototype
We have developed a functional CUDA prototype that successfully replicates the GBM simulation logic in parallel.
* Approach: One CUDA thread per simulation path using cuRAND for independent random streams and Thrust::sort for device-side distribution analysis.
* Kernel Implementation: Custom kernel simulates the full 252-day trajectory but only stores the final price S(T) to minimize device memory usage.

## 5. Early Results and Correctness Validation
Early testing confirms that the GPU implementation is mathematically sound.
* CPU 5% VaR: 5210.9
* GPU 5% VaR: 5212.48 (Trial 1), 5215.68 (Trial 2)
* Statistical Variance: < 0.1%
The results demonstrate convergence between the CPU and GPU implementations, fulfilling the core correctness requirement.

## 6. Next Steps
* Scaling experiments: Benchmarking the GPU speedup from 1 million to 10 million paths.
* Profiling: Analyzing the performance trade-off between kernel computation and memory transfer overhead.
* Command-Line Interface (CLI) Development: Customizing the program to receive runtime options (e.g., number of paths) as arguments.