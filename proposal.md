
# GPU-Accelerated Monte Carlo Value at Risk Simulation

**COSC 40903 – GPU Computing | Project Proposal**

## Problem Description

Financial institutions must continuously estimate how much money they stand to lose on a given portfolio under adverse market conditions. The standard industry metric for this is **Value at Risk (VaR)** — a probabilistic bound on potential losses over a defined time horizon at a given confidence level (e.g., "there is a 95% chance we will not lose more than $X in the next 252 trading days").

Monte Carlo simulation is one of the most widely used approaches to computing VaR. The method works by simulating a large number of possible future price paths for an asset using **Geometric Brownian Motion (GBM)**, then computing the distribution of final prices to extract risk metrics. Each simulated path follows the recurrence:

```
S(t+1) = S(t) * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)

```

where `Z` is a standard normal random variable, `mu` is the annualized drift, and `sigma` is the annualized volatility.

The computational challenge is scale: accurate VaR estimates require millions of independent simulation trials. On a CPU, these must be run sequentially, which becomes prohibitively slow as the number of paths grows. Because each path is **fully independent of every other**, this problem is embarrassingly parallel — a natural fit for GPU acceleration via CUDA.

----------

## Proposed Dataset / Workload

We will use **real historical stock price data** downloaded as a CSV from Yahoo Finance (finance.yahoo.com) or FRED (https://fred.stlouisfed.org/series/SP500). We plan to use the S&P 500 ETF (`SPY`) as our primary asset, using 5 years of daily adjusted closing prices to calibrate our model parameters.

The CSV will be parsed in C++ to extract the `Adj Close` column. From the price series we compute log returns and derive the annualized drift and volatility to use as simulation inputs:

```cpp
// Compute daily log returns from price array
std::vector<double> log_returns(n_prices - 1);
for (int i = 0; i < n_prices - 1; i++)
    log_returns[i] = std::log(prices[i + 1] / prices[i]);

double mean   = /* sum / n */;
double stddev = /* sqrt(variance) */;

double mu    = mean * 252;                // annualized drift
double sigma = stddev * std::sqrt(252.0); // annualized volatility
double S0    = prices[n_prices - 1];      // most recent price

```

The primary workload will consist of simulating **1 million to 100 million price paths**, each with **252 time steps** (one trading year). We will vary the number of paths as our primary scaling dimension for performance evaluation.

----------

## Planned GPU Approach

We will implement the GPU solution using **CUDA C++** with custom kernels and the **cuRAND** library for parallel random number generation.

The GPU implementation will:

1.  **Initialize cuRAND states** — one RNG state per thread, seeded with a unique thread ID to ensure independent random streams across all paths.
2.  **Launch one CUDA thread per simulation path** — each thread independently simulates all 252 time steps of its assigned price path.
3.  **Store only the final price** `S(T)` per path rather than the full trajectory to minimize device memory usage.
4.  **Sort the output distribution** on the device using Thrust's `thrust::sort`.
5.  **Extract VaR and risk metrics** by reading the appropriate percentile indices from the sorted array.

```cpp
__global__ void simulate_paths(
    float* d_finals, float S0, float mu, float sigma,
    float dt, int T, int N, curandState* states)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    curandState local_state = states[idx];
    float S = S0;
    for (int t = 0; t < T; t++) {
        float Z = curand_normal(&local_state);
        S *= expf((mu - 0.5f * sigma * sigma) * dt
                  + sigma * sqrtf(dt) * Z);
    }
    d_finals[idx] = S;
    states[idx] = local_state;
}

```

No communication is needed between threads — each path is fully independent — making this problem ideal for the SIMT execution model of modern GPUs.

----------

## CPU Baseline Plan

We will implement the CPU baseline in **C++** using the standard library, running the same GBM formula sequentially with `std::mt19937` and `std::normal_distribution` for random number generation. The math is identical to the GPU version, ensuring a fair comparison.

```cpp
void simulate_cpu(float* finals, float S0, float mu, float sigma,
                  float dt, int T, int N)
{
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int i = 0; i < N; i++) {
        float S = S0;
        for (int t = 0; t < T; t++) {
            float Z = dist(rng);
            S *= std::exp((mu - 0.5f * sigma * sigma) * dt
                          + sigma * std::sqrtf(dt) * Z);
        }
        finals[i] = S;
    }
}

```

We will use `std::chrono` to measure wall-clock runtime for both implementations across varying values of N (10K, 100K, 1M, 10M paths) and report speedup as `t_CPU / t_GPU`.

----------

## Expected Challenges

1.  **Parallel random number generation:** Each CUDA thread needs its own independent RNG state. We will use `curand_init()` to initialize one `curandState` per thread and validate that generated samples pass basic normality checks.
    
2.  **Memory constraints:** Storing N final prices as 32-bit floats requires 400 MB at 100M paths. We will benchmark at sizes that fit within device VRAM and process larger workloads in batches if needed.
    
3.  **Correctness validation:** Both implementations must converge to the same VaR estimate as N grows. We will compare the 5th percentile of the sorted final price distribution between CPU and GPU runs and verify agreement within a small tolerance (< 0.1%).
    
4.  **Fair timing:** We will include GPU memory transfer time (host → device for cuRAND states, device → host for results) in our end-to-end timing, and separately report kernel-only execution time, to give a complete picture of GPU overhead.

