#include <iostream>
#include <vector>
#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include "CSVParser.hpp"

__global__ void simulate_paths_kernel(
    float *d_finals,
    float s0,
    float mu,
    float sigma,
    float dt,
    int T,
    int N,
    unsigned long seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    curandState state;
    curand_init(seed, idx, 0, &state);

    float S = s0;
    for (int t = 0; t < T; t++) {
        float Z = curand_normal(&state); // Standard Normal Z ~ N(0,1)

        // GBM formula implementation
        S *= expf((mu - 0.5f * sigma * sigma) * dt + sigma * sqrtf(dt) * Z);
    }

    d_finals[idx] = S;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_csv>" << std::endl;
        return 1;
    }

    // 1. Calibration
    CalibratedParams params = CSVParser::calibrateFromCSV(argv[1]);
    
    // Simulation Parameters
    int N = 1000000;  // 1 Million paths
    int T = 252;      // 1 Trading year
    float dt = 1.0f / 252.0f;

    // 2. Allocate GPU Memory
    float *d_finals;
    cudaMalloc(&d_finals, N * sizeof(float));

    // 3. Launch Kernel
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    simulate_paths_kernel<<<gridSize, blockSize>>>(
        d_finals, params.s0, params.mu, params.sigma, dt, T, N, time(NULL));
    
    cudaDeviceSynchronize();

    // 4. Sort on Device using Thrust
    thrust::device_ptr<float> dev_ptr(d_finals);
    thrust::sort(dev_ptr, dev_ptr + N);

    // 5. Extract Results
    float var_5_price;
    cudaMemcpy(&var_5_price, d_finals + (int)(N * 0.05), sizeof(float), cudaMemcpyDeviceToHost);

    // 6. Output Results for Evaluation
    std::cout << "--- GPU Simulation Results ---" << std::endl;
    std::cout << "Paths: " << N << std::endl;
    std::cout << "5% VaR Price: " << var_5_price << std::endl;

    cudaFree(d_finals);
    return 0;
}
