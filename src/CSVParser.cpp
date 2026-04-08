#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <numeric>
#include <iomanip>

struct CalibratedParams {
    double s0;
    double mu;
    double sigma;
};

class CSVParser {
public:
    static std::vector<double> parseSP500(const std::string& path) {
        std::vector<double> prices;
        std::ifstream file(path);
        std::string line;

        if (!file.is_open()) {
            throw std::runtime_error("Could not open file: " + path);
        }

        std::getline(file, line);

        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string date, price_str;

            if (std::getline(ss, date, ',') && std::getline(ss, price_str, ',')) {
                try {
                    if (!price_str.empty() && price_str != "\r" && price_str != "\n") {
                        prices.push_back(std::stod(price_str));
                    }
                } catch (...) {}
            }
        }
        return prices;
    }

    static CalibratedParams calibrate(const std::vector<double>& prices) {
        if (prices.size() < 2) throw std::runtime_error("Insufficient data for calibration.");

        size_t n = prices.size();
        std::vector<double> log_returns(n - 1);

        for (size_t i = 0; i < n - 1; i++) {
            log_returns[i] = std::log(prices[i + 1] / prices[i]);
        }

        double sum = std::accumulate(log_returns.begin(), log_returns.end(), 0.0);
        double mean = sum / log_returns.size();

        double sq_sum = 0.0;
        for (double r : log_returns) {
            sq_sum += (r - mean) * (r - mean);
        }
        double variance = sq_sum / (log_returns.size() - 1);
        double stddev = std::sqrt(variance);

        CalibratedParams params;
        params.mu = mean * 252.0;
        params.sigma = stddev * std::sqrt(252.0);
        params.s0 = prices[n - 1];

        return params;
    }
};

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_SP500.csv>" << std::endl;
        return 1;
    }

    try {
        std::vector<double> prices = CSVParser::parseSP500(argv[1]);
        CalibratedParams params = CSVParser::calibrate(prices);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "--- Calibration Results ---" << std::endl;
        std::cout << "Observations: " << prices.size() << std::endl;
        std::cout << "S0 (Latest):  " << params.s0 << std::endl;
        std::cout << "Annual Mu:    " << params.mu << std::endl;
        std::cout << "Annual Sigma: " << params.sigma << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
