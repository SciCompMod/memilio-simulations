#ifndef GERMANY_STUDY_INPUTS_H
#define GERMANY_STUDY_INPUTS_H

// Common integer inputs for the deterministic/stochastic Germany comparison.
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace germany_study {
using Count = std::int64_t;
using Counts = Eigen::Matrix<Count, Eigen::Dynamic, 1>;
using CountMatrix = Eigen::Matrix<Count, Eigen::Dynamic, Eigen::Dynamic>;

inline Counts largest_remainder(const Eigen::VectorXd& expected, Count total)
{
    if (!expected.allFinite() || (expected.array() < 0).any())
        throw std::runtime_error("Invalid integer allocation weights.");
    Counts result(expected.size());
    std::vector<Eigen::Index> order(expected.size());
    Count allocated = 0;
    for (Eigen::Index i = 0; i < expected.size(); ++i) {
        result[i] = static_cast<Count>(std::floor(expected[i]));
        allocated += result[i];
        order[i] = i;
    }
    if (total < allocated || total - allocated > expected.size())
        throw std::runtime_error("Invalid integer rounding total.");
    std::stable_sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) {
        return expected[a] - result[a] > expected[b] - result[b];
    });
    for (Count i = 0; i < total - allocated; ++i) ++result[order[size_t(i)]];
    return result;
}

inline Counts integer_age_population(const Eigen::VectorXd& population)
{
    const double total = population.sum();
    if (total <= 0 || std::abs(total - std::round(total)) >= 1e-6)
        throw std::runtime_error("County population must sum to a positive integer.");
    return largest_remainder(population, std::llround(total));
}

inline Counts initial_seir(const Counts& population, Count exposed, Count infected)
{
    if (exposed < 0 || infected < 0 || exposed + infected > population.sum() || population.sum() <= 0)
        throw std::runtime_error("Invalid initial SEIR counts.");
    const auto e = largest_remainder(population.cast<double>() * (double(exposed) / population.sum()), exposed);
    const auto i = largest_remainder(population.cast<double>() * (double(infected) / population.sum()), infected);
    Counts result = Counts::Zero(4 * population.size());
    for (Eigen::Index b = 0; b < population.size(); ++b) {
        result[4 * b] = population[b] - e[b] - i[b];
        result[4 * b + 1] = e[b];
        result[4 * b + 2] = i[b];
    }
    if (result.minCoeff() < 0) throw std::runtime_error("Seed rounding exceeds an age population.");
    return result;
}

// Apply after filtering the absolute commuter matrix. Removed edges stay at home.
// Every age total is preserved exactly; ties in quotas use ascending destination index.
inline CountMatrix commuter_quotas(const Counts& population, const Eigen::VectorXd& commuters, int home)
{
    const std::array<double, 6> weights{0., 0., 1., 1., .33, 0.};
    if (population.size() != 6 || home < 0 || home >= commuters.size() ||
        !commuters.allFinite() || (commuters.array() < 0).any())
        throw std::runtime_error("Invalid integer commuting inputs.");
    double eligible = 0;
    for (int b = 0; b < 6; ++b) eligible += weights[b] * population[b];
    if (eligible <= 0 && commuters.sum() - commuters[home] > 0)
        throw std::runtime_error("Commuters without eligible population.");
    CountMatrix result(6, commuters.size());
    for (int b = 0; b < 6; ++b) {
        Eigen::VectorXd expected = Eigen::VectorXd::Zero(commuters.size());
        if (eligible > 0) expected = population[b] * weights[b] * commuters / eligible;
        expected[home] = 0.;
        const double outbound = expected.sum();
        if (outbound > double(population[b]) + 1e-7)
            throw std::runtime_error("Outbound commuters exceed age population.");
        expected[home] = std::max(0., population[b] - outbound);
        result.row(b) = largest_remainder(expected, population[b]).transpose();
    }
    return result;
}
} // namespace germany_study
#endif
