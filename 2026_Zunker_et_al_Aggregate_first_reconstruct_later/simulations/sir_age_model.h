// Age-resolved SIR input for the paper benchmarks. Group columns retain origin;
// rows are (S_a, I_a, R_a). Age is immutable, including during reconstruction.
#pragma once
#include "lsmm/model.h"

namespace paper_sir
{
constexpr mio::lsmm::Count population = 104500;
constexpr double beta = .3, gamma = .1;

inline mio::lsmm::Matrix initial_state(int groups, int ages)
{
    if (groups < 1 || groups > 10450 || ages < 1 || ages > 16) {
        throw std::invalid_argument("Expected 1..10450 groups and 1..16 ages.");
    }
    auto x = mio::lsmm::Matrix::Zero(3 * ages, groups).eval();
    mio::lsmm::Count offset = 0;
    for (int g = 0; g < groups; ++g) {
        const auto n = population / groups + (g < population % groups);
        for (int a = 0; a < ages; ++a) x(3 * a, g) = n / ages;
        for (int k = 0; k < n % ages; ++k) ++x(3 * ((offset + k) % ages), g);
        offset += n;
    }
    // Ten infectious in the last origin group, spread over occupied ages.
    for (int infected = 0, a = 0; infected < 10; a = (a + 1) % ages) {
        if (x(3 * a, groups - 1) > 0) {
            --x(3 * a, groups - 1);
            ++x(3 * a + 1, groups - 1);
            ++infected;
        }
    }
    return x;
}

inline mio::lsmm::Model model(const mio::lsmm::Matrix& initial)
{
    const int ages = static_cast<int>(initial.rows() / 3);
    std::vector<mio::lsmm::Count> totals(ages);
    std::vector<Eigen::Index> infected;
    for (int a = 0; a < ages; ++a) {
        totals[a] = initial.middleRows(3 * a, 3).sum();
        infected.push_back(3 * a + 1);
    }
    std::vector<mio::lsmm::Transition> transitions;
    for (int a = 0; a < ages; ++a) {
        // C_ab = 0.5 delta_ab + 0.5 N_b/N; row sums are one.
        // lambda_a = beta * sum_b C_ab I_b/N_b. No aging or demographic events.
        transitions.push_back({3 * a, 3 * a + 1, [a, ages, totals](const mio::lsmm::State& z) {
            double force = 0.;
            for (int b = 0; b < ages; ++b) {
                const double contact = .5 * (a == b) + .5 * double(totals[b]) / population;
                if (totals[b]) force += contact * double(z[3 * b + 1]) / totals[b];
            }
            return beta * force;
        }, infected});
        transitions.push_back({3 * a + 1, 3 * a + 2,
                               [](const mio::lsmm::State&) { return gamma; }, std::vector<Eigen::Index>{}});
    }
    return mio::lsmm::Model(3 * ages, std::move(transitions));
}

inline void check_age_margins(const mio::lsmm::Matrix& initial, const mio::lsmm::Matrix& result)
{
    if (result.rows() != initial.rows() || result.cols() != initial.cols() || result.minCoeff() < 0) {
        throw std::runtime_error("Invalid age-resolved endpoint dimensions/counts.");
    }
    for (Eigen::Index a = 0; a < initial.rows() / 3; ++a) {
        if (result.middleRows(3 * a, 3).colwise().sum() != initial.middleRows(3 * a, 3).colwise().sum()) {
            throw std::runtime_error("Age-by-origin population conservation failed.");
        }
    }
}
} // namespace paper_sir
