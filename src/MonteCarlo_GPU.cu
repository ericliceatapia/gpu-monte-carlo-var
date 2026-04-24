#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <stdexcept>
#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include "CSVParser.hpp"

struct RunConfig {
    std::string csv_path;
    int num_paths = 1000000;
    int num_days = 252;
    int trial = 1;
    unsigned int seed = 42;
    std::string summary_csv;
    std::string distribution_csv;
    std::string paths_csv;
    int sample_paths = 0;
};

struct SimulationResult {
    double runtime_total_s = 0.0;
    double runtime_kernel_s = 0.0;
    double host_to_device_s = 0.0;
    double device_to_host_s = 0.0;
    double var_5 = 0.0;
    double var_1 = 0.0;
    double mean_terminal = 0.0;
    double median_terminal = 0.0;
    double std_terminal = 0.0;
    std::vector<float> final_prices_sorted;
    std::vector<float> sampled_paths;
};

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

__global__ void simulate_sample_paths_kernel(
    float* d_paths,
    float s0,
    float mu,
    float sigma,
    float dt,
    int T,
    int K,
    unsigned long seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K) return;

    curandState state;
    curand_init(seed, idx, 0, &state);

    float S = s0;
    for (int t = 0; t < T; ++t) {
        float Z = curand_normal(&state);
        S *= expf((mu - 0.5f * sigma * sigma) * dt + sigma * sqrtf(dt) * Z);
        d_paths[idx * T + t] = S;
    }
}

static bool file_has_content(const std::string& path) {
    std::ifstream f(path);
    return f.good() && f.peek() != std::ifstream::traits_type::eof();
}

static void ensure_parent_dir(const std::string& file_path) {
    std::filesystem::path p(file_path);
    if (!p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path());
    }
}

static void append_summary_row(
    const std::string& out_path,
    const RunConfig& cfg,
    const CalibratedParams& params,
    const SimulationResult& result)
{
    if (out_path.empty()) return;
    ensure_parent_dir(out_path);
    const bool has_content = file_has_content(out_path);

    std::ofstream out(out_path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open summary CSV: " + out_path);
    }

    if (!has_content) {
        out << "backend,paths,days,trial,seed,mu,sigma,s0,var_5_price,var_1_price,mean_terminal,median_terminal,std_terminal,runtime_total_s,runtime_kernel_s,host_to_device_s,device_to_host_s,node_name,timestamp\n";
    }

    const char* node = std::getenv("HOSTNAME");
    if (node == nullptr) node = "unknown";

    auto now = std::chrono::system_clock::now();
    std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now = *std::localtime(&now_time);

    out << std::fixed << std::setprecision(8)
        << "gpu," << cfg.num_paths << "," << cfg.num_days << "," << cfg.trial << "," << cfg.seed << ","
        << params.mu << "," << params.sigma << "," << params.s0 << ","
        << result.var_5 << "," << result.var_1 << "," << result.mean_terminal << ","
        << result.median_terminal << "," << result.std_terminal << ","
        << result.runtime_total_s << "," << result.runtime_kernel_s << ","
        << result.host_to_device_s << "," << result.device_to_host_s << ","
        << node << "," << std::put_time(&tm_now, "%Y-%m-%dT%H:%M:%S") << "\n";
}

static void write_distribution_csv(const std::string& out_path, const std::vector<float>& final_prices) {
    if (out_path.empty()) return;
    ensure_parent_dir(out_path);

    std::ofstream out(out_path);
    if (!out) {
        throw std::runtime_error("Failed to open distribution CSV: " + out_path);
    }

    out << "terminal_price\n";
    out << std::fixed << std::setprecision(8);
    for (float v : final_prices) {
        out << v << "\n";
    }
}

static void write_paths_csv(const std::string& out_path, const std::vector<float>& sampled_paths, int K, int T) {
    if (out_path.empty() || sampled_paths.empty() || K <= 0 || T <= 0) return;
    ensure_parent_dir(out_path);

    std::ofstream out(out_path);
    if (!out) {
        throw std::runtime_error("Failed to open sampled paths CSV: " + out_path);
    }

    out << "day,path_id,price\n";
    out << std::fixed << std::setprecision(8);
    for (int k = 0; k < K; ++k) {
        for (int t = 0; t < T; ++t) {
            out << (t + 1) << "," << k << "," << sampled_paths[k * T + t] << "\n";
        }
    }
}

static void check_cuda(cudaError_t status, const std::string& context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(context + ": " + cudaGetErrorString(status));
    }
}

static RunConfig parse_args(int argc, char* argv[]) {
    if (argc < 2) {
        throw std::runtime_error(
            "Usage: " + std::string(argv[0]) + " <path_to_csv> [--paths N] [--days D] [--seed S] "
            "[--trial I] [--summary-csv PATH] [--distribution-csv PATH] [--paths-csv PATH] [--sample-paths K]");
    }

    RunConfig cfg;
    cfg.csv_path = argv[1];

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + flag);
            }
            return argv[++i];
        };

        if (arg == "--paths") cfg.num_paths = std::stoi(require_value(arg));
        else if (arg == "--days") cfg.num_days = std::stoi(require_value(arg));
        else if (arg == "--trial") cfg.trial = std::stoi(require_value(arg));
        else if (arg == "--seed") cfg.seed = static_cast<unsigned int>(std::stoul(require_value(arg)));
        else if (arg == "--summary-csv") cfg.summary_csv = require_value(arg);
        else if (arg == "--distribution-csv") cfg.distribution_csv = require_value(arg);
        else if (arg == "--paths-csv") cfg.paths_csv = require_value(arg);
        else if (arg == "--sample-paths") cfg.sample_paths = std::stoi(require_value(arg));
        else throw std::runtime_error("Unknown argument: " + arg);
    }

    if (cfg.num_paths <= 0 || cfg.num_days <= 0 || cfg.trial <= 0 || cfg.sample_paths < 0) {
        throw std::runtime_error("paths, days, and trial must be positive, sample-paths must be non-negative");
    }
    cfg.sample_paths = std::min(cfg.sample_paths, cfg.num_paths);
    return cfg;
}

static SimulationResult run_gpu_simulation(const CalibratedParams& params, const RunConfig& cfg) {
    SimulationResult result;
    const float dt = 1.0f / 252.0f;
    const int N = cfg.num_paths;
    const int T = cfg.num_days;

    auto total_start = std::chrono::high_resolution_clock::now();

    float* d_finals = nullptr;
    check_cuda(cudaMalloc(&d_finals, static_cast<size_t>(N) * sizeof(float)), "cudaMalloc d_finals");

    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    cudaEvent_t kernel_start, kernel_stop;
    check_cuda(cudaEventCreate(&kernel_start), "cudaEventCreate kernel_start");
    check_cuda(cudaEventCreate(&kernel_stop), "cudaEventCreate kernel_stop");

    check_cuda(cudaEventRecord(kernel_start), "cudaEventRecord kernel_start");
    simulate_paths_kernel<<<grid_size, block_size>>>(
        d_finals,
        static_cast<float>(params.s0),
        static_cast<float>(params.mu),
        static_cast<float>(params.sigma),
        dt,
        T,
        N,
        cfg.seed);
    check_cuda(cudaGetLastError(), "simulate_paths_kernel launch");
    check_cuda(cudaEventRecord(kernel_stop), "cudaEventRecord kernel_stop");
    check_cuda(cudaEventSynchronize(kernel_stop), "cudaEventSynchronize kernel_stop");

    float kernel_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop), "cudaEventElapsedTime kernel");
    result.runtime_kernel_s = static_cast<double>(kernel_ms) / 1000.0;

    thrust::device_ptr<float> dev_ptr(d_finals);
    thrust::sort(dev_ptr, dev_ptr + N);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after sort");

    result.final_prices_sorted.resize(N);
    auto d2h_start = std::chrono::high_resolution_clock::now();
    check_cuda(
        cudaMemcpy(result.final_prices_sorted.data(), d_finals, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy finals D2H");
    auto d2h_end = std::chrono::high_resolution_clock::now();
    result.device_to_host_s = std::chrono::duration<double>(d2h_end - d2h_start).count();

    if (cfg.sample_paths > 0) {
        const int K = cfg.sample_paths;
        const size_t sample_count = static_cast<size_t>(K) * static_cast<size_t>(T);
        float* d_paths = nullptr;
        check_cuda(cudaMalloc(&d_paths, sample_count * sizeof(float)), "cudaMalloc d_paths");

        const int sample_grid = (K + block_size - 1) / block_size;
        simulate_sample_paths_kernel<<<sample_grid, block_size>>>(
            d_paths,
            static_cast<float>(params.s0),
            static_cast<float>(params.mu),
            static_cast<float>(params.sigma),
            dt,
            T,
            K,
            cfg.seed + 777u);
        check_cuda(cudaGetLastError(), "simulate_sample_paths_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize sample paths");

        result.sampled_paths.resize(sample_count);
        check_cuda(
            cudaMemcpy(result.sampled_paths.data(), d_paths, sample_count * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy sampled paths D2H");
        check_cuda(cudaFree(d_paths), "cudaFree d_paths");
    }

    const int idx_5 = std::min(N - 1, std::max(0, static_cast<int>(N * 0.05)));
    const int idx_1 = std::min(N - 1, std::max(0, static_cast<int>(N * 0.01)));
    result.var_5 = static_cast<double>(result.final_prices_sorted[idx_5]);
    result.var_1 = static_cast<double>(result.final_prices_sorted[idx_1]);

    double sum = 0.0;
    for (float v : result.final_prices_sorted) sum += static_cast<double>(v);
    result.mean_terminal = sum / static_cast<double>(N);

    if (N % 2 == 0) {
        result.median_terminal = 0.5 * (
            static_cast<double>(result.final_prices_sorted[N / 2 - 1]) +
            static_cast<double>(result.final_prices_sorted[N / 2]));
    } else {
        result.median_terminal = static_cast<double>(result.final_prices_sorted[N / 2]);
    }

    double sq = 0.0;
    for (float v : result.final_prices_sorted) {
        const double d = static_cast<double>(v) - result.mean_terminal;
        sq += d * d;
    }
    result.std_terminal = std::sqrt(sq / static_cast<double>(N - 1));

    check_cuda(cudaEventDestroy(kernel_start), "cudaEventDestroy kernel_start");
    check_cuda(cudaEventDestroy(kernel_stop), "cudaEventDestroy kernel_stop");
    check_cuda(cudaFree(d_finals), "cudaFree d_finals");

    auto total_end = std::chrono::high_resolution_clock::now();
    result.runtime_total_s = std::chrono::duration<double>(total_end - total_start).count();
    return result;
}

int main(int argc, char* argv[]) {
    try {
        RunConfig cfg = parse_args(argc, argv);
        CalibratedParams params = CSVParser::calibrateFromCSV(cfg.csv_path);
        SimulationResult result = run_gpu_simulation(params, cfg);

        append_summary_row(cfg.summary_csv, cfg, params, result);
        write_distribution_csv(cfg.distribution_csv, result.final_prices_sorted);
        write_paths_csv(cfg.paths_csv, result.sampled_paths, cfg.sample_paths, cfg.num_days);

        std::cout << "--- GPU Simulation Results ---" << std::endl;
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Paths: " << cfg.num_paths << " | Total Time: " << result.runtime_total_s << "s" << std::endl;
        std::cout << "Kernel Time: " << result.runtime_kernel_s << "s | D2H Time: " << result.device_to_host_s << "s" << std::endl;
        std::cout << "5% VaR Price: " << result.var_5 << std::endl;
        std::cout << "1% VaR Price: " << result.var_1 << std::endl;
        std::cout << "Mean Terminal: " << result.mean_terminal << " | Median Terminal: " << result.median_terminal << std::endl;
        std::cout << "Std Terminal: " << result.std_terminal << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
