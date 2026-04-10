#ifndef CSVPARSER_HPP
#define CSVPARSER_HPP

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
#include <numeric>

struct CalibratedParams {
    double s0;
    double mu;
    double sigma;
};

class CSVParser {
public:
    static CalibratedParams calibrateFromCSV(const std::string &path) {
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
                if (!price_str.empty() && price_str != "\r" && price_str != "\n") {
                    prices.push_back(std::stod(price_str));
                }
            }
        }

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

        double stddev = std::sqrt(sq_sum / (log_returns.size() - 1));

        return { prices.back(), mean * 252.0, stddev * std::sqrt(252.0) };
    }
};

#endif
