#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <chrono>
#include "CSVParser.hpp"

void run_simulation(CalibratedParams params, int num_paths, int num_days) {
    auto start = std::chrono::high_resolution_clock::now();

    double dt = 1.0 / 252.0;
    std::vector<double> final_prices(num_paths);
    std::mt19937 rng(42); // Fixed seed for reproducibility
    std::normal_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < num_paths; ++i) {
        double s = params.s0;
        for (int t = 0; t < num_days; ++t) {
            double z = dist(rng);

            // GBM Formula from proposal
            s *= std::exp((params.mu - 0.5 * params.sigma * params.sigma) * dt + 
                          params.sigma * std::sqrt(dt) * z);
        }
        final_prices[i] = s;
    }

    std::sort(final_prices.begin(), final_prices.end());
    double var_5 = final_prices[num_paths * 0.05];

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "--- CPU Simulation Results ---" << std::endl;
    std::cout << "Paths: " << num_paths << " | Time: " << elapsed.count() << "s" << std::endl;
    std::cout << "5% VaR Price: " << var_5 << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_csv>" << std::endl;
        return 1;
    }

    try {
        CalibratedParams params = CSVParser::calibrateFromCSV(argv[1]);
        run_simulation(params, 1000000, 252); // Example: 1M paths
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
    }
    return 0;
}
