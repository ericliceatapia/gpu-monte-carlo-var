#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <stdexcept>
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

struct SamplePoint {
    int day;
    int path_id;
    double price;
};

struct SimulationResult {
    double runtime_total_s = 0.0;
    double var_5 = 0.0;
    double var_1 = 0.0;
    double mean_terminal = 0.0;
    double median_terminal = 0.0;
    double std_terminal = 0.0;
    std::vector<double> final_prices;
    std::vector<SamplePoint> sampled_points;
};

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
    << "cpu," << cfg.num_paths << "," << cfg.num_days << "," << cfg.trial << "," << cfg.seed << ","
        << params.mu << "," << params.sigma << "," << params.s0 << ","
        << result.var_5 << "," << result.var_1 << "," << result.mean_terminal << ","
        << result.median_terminal << "," << result.std_terminal << ","
        << result.runtime_total_s << ",,,," << node << ","
        << std::put_time(&tm_now, "%Y-%m-%dT%H:%M:%S")
        << "\n";
}

static void write_distribution_csv(const std::string& out_path, const std::vector<double>& final_prices) {
    if (out_path.empty()) return;
    ensure_parent_dir(out_path);

    std::ofstream out(out_path);
    if (!out) {
        throw std::runtime_error("Failed to open distribution CSV: " + out_path);
    }

    out << "terminal_price\n";
    out << std::fixed << std::setprecision(8);
    for (double v : final_prices) {
        out << v << "\n";
    }
}

static void write_paths_csv(const std::string& out_path, const std::vector<SamplePoint>& points) {
    if (out_path.empty() || points.empty()) return;
    ensure_parent_dir(out_path);

    std::ofstream out(out_path);
    if (!out) {
        throw std::runtime_error("Failed to open sampled paths CSV: " + out_path);
    }

    out << "day,path_id,price\n";
    out << std::fixed << std::setprecision(8);
    for (const SamplePoint& p : points) {
        out << p.day << "," << p.path_id << "," << p.price << "\n";
    }
}

static SimulationResult run_simulation(const CalibratedParams& params, const RunConfig& cfg) {
    SimulationResult result;

    auto start = std::chrono::high_resolution_clock::now();
    const double dt = 1.0 / 252.0;
    const double drift = (params.mu - 0.5 * params.sigma * params.sigma) * dt;
    const double diffusion = params.sigma * std::sqrt(dt);

    result.final_prices.resize(cfg.num_paths);

    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < cfg.num_paths; ++i) {
        double s = params.s0;
        for (int t = 0; t < cfg.num_days; ++t) {
            const double z = dist(rng);
            s *= std::exp(drift + diffusion * z);

            if (i < cfg.sample_paths) {
                result.sampled_points.push_back({t + 1, i, s});
            }
        }
        result.final_prices[i] = s;
    }

    auto end = std::chrono::high_resolution_clock::now();
    result.runtime_total_s = std::chrono::duration<double>(end - start).count();

    std::vector<double> sorted = result.final_prices;
    std::sort(sorted.begin(), sorted.end());

    const int idx_5 = std::min(cfg.num_paths - 1, std::max(0, static_cast<int>(cfg.num_paths * 0.05)));
    const int idx_1 = std::min(cfg.num_paths - 1, std::max(0, static_cast<int>(cfg.num_paths * 0.01)));
    result.var_5 = sorted[idx_5];
    result.var_1 = sorted[idx_1];

    double sum = 0.0;
    for (double v : result.final_prices) sum += v;
    result.mean_terminal = sum / static_cast<double>(cfg.num_paths);

    if (cfg.num_paths % 2 == 0) {
        result.median_terminal = 0.5 * (sorted[cfg.num_paths / 2 - 1] + sorted[cfg.num_paths / 2]);
    } else {
        result.median_terminal = sorted[cfg.num_paths / 2];
    }

    double sq = 0.0;
    for (double v : result.final_prices) {
        const double d = v - result.mean_terminal;
        sq += d * d;
    }
    result.std_terminal = std::sqrt(sq / static_cast<double>(cfg.num_paths - 1));

    return result;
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

int main(int argc, char* argv[]) {
    try {
        RunConfig cfg = parse_args(argc, argv);
        CalibratedParams params = CSVParser::calibrateFromCSV(cfg.csv_path);
        SimulationResult result = run_simulation(params, cfg);

        append_summary_row(cfg.summary_csv, cfg, params, result);
        write_distribution_csv(cfg.distribution_csv, result.final_prices);
        write_paths_csv(cfg.paths_csv, result.sampled_points);

        std::cout << "--- CPU Simulation Results ---" << std::endl;
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Paths: " << cfg.num_paths << " | Time: " << result.runtime_total_s << "s" << std::endl;
        std::cout << "5% VaR Price: " << result.var_5 << std::endl;
        std::cout << "1% VaR Price: " << result.var_1 << std::endl;
        std::cout << "Mean Terminal: " << result.mean_terminal << " | Median Terminal: " << result.median_terminal << std::endl;
        std::cout << "Std Terminal: " << result.std_terminal << std::endl;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
