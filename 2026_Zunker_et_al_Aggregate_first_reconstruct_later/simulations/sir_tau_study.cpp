// SIR tau-leaping accuracy and serial endpoint benchmarks using MEmilio LSMM.
// Run via cluster/run_sir_accuracy.sbatch and scripts/run_benchmarks.py sir. Output/checks are outside timed regions.
#include "lsmm/simulation.h"
#include "lsmm/tau_leaping.h"
#include "sir_age_model.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

using namespace mio::lsmm;
constexpr unsigned seed = 20260917;
constexpr Count population = 104500;
constexpr double beta = .3, gamma_rate = .1;
constexpr std::array<double, 6> steps{1., .5, .25, .125, .03125, .0078125};
constexpr std::array<double, 4> times{10., 30., 60., 120.};

Matrix initial_state(int groups, bool asymmetric)
{
    Matrix x = Matrix::Zero(3, groups);
    for (int g = 0; g < groups; ++g)
        x(0, g) = population / groups + (g < population % groups);
    if (asymmetric) {
        if (groups != 10) throw std::invalid_argument("Asymmetric study requires ten groups.");
        x.row(0).setConstant(500);
        x(0, 0) = 100000;
    }
    x(0, groups - 1) -= 10;
    x(1, groups - 1) = 10;
    return x;
}

Model sir_model()
{
    return Model(3, {{0, 1, [](const State& z) { return beta * z[1] / population; },
                     std::vector<Eigen::Index>{1}},
                    {1, 2, [](const State&) { return gamma_rate; }, std::vector<Eigen::Index>{}}});
}

// Generalization of the original study's independent Gillespie reference to 2G channels.
// Both rate recomputation and channel selection use a linear scan.
Matrix direct_sir(const Matrix& initial, std::mt19937_64& rng, size_t& events)
{
    Matrix x = initial;
    std::vector<double> rates(2 * x.cols());
    double t = 0.;
    while (t < 120.) {
        const double infection = beta * x.row(1).sum() / population;
        double total = 0.;
        for (Eigen::Index g = 0; g < x.cols(); ++g) {
            rates[2 * g] = infection * x(0, g);
            rates[2 * g + 1] = gamma_rate * x(1, g);
            total += rates[2 * g] + rates[2 * g + 1];
        }
        if (total == 0.) break;
        t += std::exponential_distribution<double>(total)(rng);
        if (t > 120.) break;
        double draw = std::uniform_real_distribution<double>(0., total)(rng);
        size_t channel = 0;
        while (channel + 1 < rates.size() && draw >= rates[channel]) draw -= rates[channel++];
        --x(channel % 2, channel / 2);
        ++x(channel % 2 + 1, channel / 2);
        ++events;
    }
    return x;
}

// Group-resolved Gillespie reference with 2*A*G channels and shared age forces.
Matrix direct_age_sir(const Model& model, const Matrix& initial, std::mt19937_64& rng,
                      size_t& events, double tmax = 120.)
{
    Matrix x = initial;
    State totals = x.rowwise().sum();
    const size_t channels = model.transitions().size();
    std::vector<double> common(channels), rates(channels * x.cols());
    double t = 0.;
    while (t < tmax) {
        for (size_t r = 0; r < channels; ++r) common[r] = model.per_capita_rate(r, totals);
        double total = 0.;
        for (Eigen::Index g = 0; g < x.cols(); ++g) {
            for (size_t r = 0; r < channels; ++r) {
                rates[g * channels + r] = common[r] * x(model.transitions()[r].source, g);
                total += rates[g * channels + r];
            }
        }
        if (total == 0.) break;
        t += std::exponential_distribution<double>(total)(rng);
        if (t > tmax) break;
        double draw = std::uniform_real_distribution<double>(0., total)(rng);
        size_t channel = 0;
        while (channel + 1 < rates.size() && draw >= rates[channel]) draw -= rates[channel++];
        const auto& transition = model.transitions()[channel % channels];
        const auto group = channel / channels;
        --x(transition.source, group);
        ++x(transition.target, group);
        --totals[transition.source];
        ++totals[transition.target];
        ++events;
    }
    return x;
}

void check(const Matrix& initial, const Matrix& x, const State& z, const Matrix* history = nullptr)
{
    if (x.minCoeff() < 0 || x.rowwise().sum() != z || x.colwise().sum() != initial.colwise().sum())
        throw std::runtime_error("Group conservation failed.");
    if (history && (history->minCoeff() < 0 || history->rowwise().sum() != z ||
                    history->colwise().sum().transpose() != initial.rowwise().sum()))
        throw std::runtime_error("History conservation failed.");
}

// The same bounded SIR step can retain initial compartments (history columns)
// or origin groups (direct columns). Rates use the old aggregate state, and
// newly infected people cannot recover until the next step.
class BoundedSIR
{
public:
    BoundedSIR(Matrix initial, mio::RandomNumberGenerator& generator, double step)
        : counts(std::move(initial)), rng(generator), tau(step)
    {
        if (counts.rows() != 3 || counts.cols() == 0 || !std::isfinite(tau) || tau <= 0.)
            throw std::invalid_argument("Invalid bounded SIR initial counts or step.");
        details::validate_counts(counts);
    }

    void advance(double endpoint)
    {
        if (!std::isfinite(endpoint) || endpoint < time)
            throw std::invalid_argument("Invalid bounded SIR endpoint.");
        using Binomial = mio::DistributionAdapter<std::binomial_distribution<Count>>;
        while (time < endpoint) {
            const double dt = std::min(tau, endpoint - time);
            if (time + dt == time) throw std::invalid_argument("SIR step cannot advance time.");
            const std::array<double, 2> probability{
                -std::expm1(-beta * counts.row(1).sum() / population * dt),
                -std::expm1(-gamma_rate * dt)};
            Matrix updated = counts;
            for (int source = 0; source < 2; ++source)
                for (Eigen::Index column = 0; column < counts.cols(); ++column) {
                    const Count moved = Binomial::get_instance()(rng, counts(source, column), probability[source]);
                    updated(source, column) -= moved;
                    updated(source + 1, column) += moved;
                }
            counts = std::move(updated);
            time += dt;
        }
    }
    Matrix counts;
private:
    mio::RandomNumberGenerator& rng;
    double tau, time = 0.;
};

// Group-resolved counterpart of production simulate_tau_leaping for an arbitrary Model:
// the same bounded binomial kernel and frozen aggregate rates, applied to the
// C x G origin-group table instead of the C x C history table. Every step draws
// for all G groups; no endpoint reconstruction is needed.
Matrix group_tau_leaping(const Model& model, const Matrix& initial, mio::RandomNumberGenerator& rng,
                         double t0, double tmax, double dt)
{
    if (initial.rows() != model.num_states() || initial.cols() == 0 || !std::isfinite(t0) || !std::isfinite(tmax) ||
        tmax < t0 || !std::isfinite(dt) || dt <= 0.)
        throw std::invalid_argument("Invalid group tau-leaping input.");
    details::validate_counts(initial);
    Matrix counts = initial;
    State z = counts.rowwise().sum();
    const auto& transitions = model.transitions();
    std::vector<std::vector<size_t>> outgoing(static_cast<size_t>(model.num_states()));
    for (size_t r = 0; r < transitions.size(); ++r) outgoing[transitions[r].source].push_back(r);
    std::vector<double> rates(transitions.size());
    using Binomial = mio::DistributionAdapter<std::binomial_distribution<Count>>;
    for (double t = t0; t < tmax;) {
        const double step = std::min(dt, tmax - t);
        if (t + step == t) throw std::invalid_argument("Group tau step cannot advance time.");
        for (size_t r = 0; r < transitions.size(); ++r) rates[r] = model.per_capita_rate(r, z);
        Matrix updated = counts;
        for (Eigen::Index source = 0; source < model.num_states(); ++source) {
            double total_rate = 0.;
            size_t last = 0;
            for (auto r : outgoing[source]) {
                total_rate += rates[r];
                if (rates[r] > 0.) last = r;
            }
            if (!std::isfinite(total_rate)) throw std::domain_error("Total exit rate must be finite.");
            if (total_rate == 0.) continue;
            const double departure_probability = -std::expm1(-total_rate * step);
            for (Eigen::Index group = 0; group < counts.cols(); ++group) {
                Count remaining = Binomial::get_instance()(rng, counts(source, group), departure_probability);
                updated(source, group) -= remaining;
                double remaining_rate = total_rate;
                for (auto r : outgoing[source]) {
                    if (remaining == 0) break;
                    if (rates[r] == 0.) continue;
                    const Count count = r == last ? remaining : Binomial::get_instance()(
                                            rng, remaining, std::clamp(rates[r] / remaining_rate, 0., 1.));
                    updated(transitions[r].target, group) += count;
                    remaining -= count;
                    remaining_rate -= rates[r];
                }
            }
        }
        counts = std::move(updated);
        z = counts.rowwise().sum();
        t += step;
    }
    return counts;
}

void check_group_tau()
{
    // With the initial-state classes as columns, the group kernel must reproduce
    // the production history table draw for draw, with and without age groups.
    // With origin groups as columns it must reproduce the SIR stepper that
    // generated the direct group tau accuracy samples.
    const auto sir = initial_state(10, true);
    const auto aged = paper_sir::initial_state(8, 3);
    const auto aged_model = paper_sir::model(aged);
    for (const auto tau : steps) {
        for (int variant = 0; variant < 2; ++variant) {
            const auto& initial = variant ? aged : sir;
            const auto model = variant ? aged_model : sir_model();
            mio::RandomNumberGenerator first, second;
            first.seed({seed, 710, unsigned(variant)});
            second.seed({seed, 710, unsigned(variant)});
            const auto production = simulate_tau_leaping(model, initial, first, 0., 4., tau);
            const Matrix classes = initial.rowwise().sum().asDiagonal();
            if (production.history != group_tau_leaping(model, classes, second, 0., 4., tau))
                throw std::runtime_error("Group tau kernel differs from production tau leaping.");
            mio::RandomNumberGenerator third;
            third.seed({seed, 711, unsigned(variant)});
            const auto x = group_tau_leaping(model, initial, third, 0., 4., tau);
            check(initial, x, x.rowwise().sum());
            paper_sir::check_age_margins(initial, x);
        }
        mio::RandomNumberGenerator first, second;
        first.seed({seed, 712});
        second.seed({seed, 712});
        BoundedSIR study(sir, first, tau);
        study.advance(4.);
        if (study.counts != group_tau_leaping(sir_model(), sir, second, 0., 4., tau))
            throw std::runtime_error("Group tau kernel differs from the accuracy study stepper.");
    }
}

void check_bounded_sir()
{
    // This study stepper must reproduce the production history implementation
    // with the same draws, including when observations interrupt advancement.
    const auto initial = initial_state(10, true);
    const auto model = sir_model();
    for (const auto tau : steps) {
        mio::RandomNumberGenerator first, second;
        first.seed({seed, 700});
        second.seed({seed, 700});
        const auto production = simulate_tau_leaping(model, initial, first, 0., 4., tau);
        BoundedSIR study(initial.rowwise().sum().asDiagonal(), second, tau);
        for (int day = 1; day <= 4; ++day) study.advance(day);
        if (production.history != study.counts)
            throw std::runtime_error("Study history stepper differs from production tau leaping.");
    }
    // One-step group draws must have the binomial means dictated by the same
    // frozen infection and recovery rates, while preserving each group total.
    mio::RandomNumberGenerator rng;
    rng.seed({seed, 701});
    Matrix small = Matrix::Zero(3, 2);
    small << 30, 20, 5, 5, 0, 0;
    const double dt = 1.;
    const double infection_p = -std::expm1(-beta * 10. / population * dt);
    const double recovery_p = -std::expm1(-gamma_rate * dt);
    constexpr int repetitions = 10000;
    double infected = 0., recovered = 0.;
    for (int rep = 0; rep < repetitions; ++rep) {
        BoundedSIR direct(small, rng, dt);
        direct.advance(dt);
        check(small, direct.counts, direct.counts.rowwise().sum());
        infected += 50 - direct.counts.row(0).sum();
        recovered += direct.counts.row(2).sum();
    }
    if (std::abs(infected / repetitions - 50 * infection_p) >
            6 * std::sqrt(50 * infection_p * (1 - infection_p) / repetitions) ||
        std::abs(recovered / repetitions - 10 * recovery_p) >
            6 * std::sqrt(10 * recovery_p * (1 - recovery_p) / repetitions))
        throw std::runtime_error("Direct group tau one-step moment check failed.");
}

void accuracy(unsigned samples, const std::filesystem::path& output, unsigned first_step = 0)
{
    const auto initial = initial_state(10, true);
    check_bounded_sir();
    std::ofstream out(output / "sir_tau_endpoints.csv", first_step ? std::ios::app : std::ios::out);
    std::ofstream direct_out(output / "sir_tau_direct_endpoints.csv", first_step ? std::ios::app : std::ios::out);
    std::ofstream daily(output / "sir_tau_aggregate.csv", first_step ? std::ios::app : std::ios::out);
    if (!first_step) {
        out << "tau,rep,time,Z_S,Z_I,Z_R";
        direct_out << "tau,rep,time,Z_S,Z_I,Z_R";
        for (int g = 1; g <= 10; ++g)
            for (const auto state : {"S", "I", "R"}) {
                out << ",g" << g << '_' << state;
                direct_out << ",g" << g << '_' << state;
            }
        for (const auto i : {"S", "I", "R"})
            for (const auto j : {"S", "I", "R"}) out << ",H_" << i << j;
        out << '\n';
        direct_out << '\n';
        daily << "method,tau,rep,time,Z_S,Z_I,Z_R\n";
    }
    out << std::setprecision(17);
    direct_out << std::setprecision(17);
    daily << std::setprecision(17);
    // Aggregate and directly simulated group paths persist across observations.
    // History endpoints at different days are independent conditional draws,
    // not a joint sample of a group path. Reconstruction uses its own RNG stream.
    for (unsigned k = first_step; k < steps.size(); ++k) {
        for (unsigned rep = 0; rep < samples; ++rep) {
            mio::RandomNumberGenerator history_rng, direct_rng, reconstruction_rng;
            history_rng.seed({seed, 500, k, rep});
            direct_rng.seed({seed, 510, k, rep});
            reconstruction_rng.seed({seed, 520, k, rep});
            BoundedSIR history(initial.rowwise().sum().asDiagonal(), history_rng, steps[k]);
            BoundedSIR direct(initial, direct_rng, steps[k]);
            for (int day = 0; day <= 120; ++day) {
                history.advance(day);
                direct.advance(day);
                const State z = history.counts.rowwise().sum();
                const State direct_z = direct.counts.rowwise().sum();
                for (const auto& entry : {std::make_pair("tau_history", z), std::make_pair("tau_direct", direct_z)}) {
                    daily << entry.first << ',' << steps[k] << ',' << rep << ',' << day;
                    for (const auto value : entry.second) daily << ',' << value;
                    daily << '\n';
                }
                check(initial, direct.counts, direct_z);
                if (std::find(times.begin(), times.end(), day) == times.end()) continue;
                const auto x = reconstruct(initial, history.counts, reconstruction_rng);
                check(initial, x, z, &history.counts);
                out << steps[k] << ',' << rep << ',' << day;
                direct_out << steps[k] << ',' << rep << ',' << day;
                for (int i = 0; i < 3; ++i) {
                    out << ',' << z[i];
                    direct_out << ',' << direct_z[i];
                }
                for (int g = 0; g < 10; ++g)
                    for (int i = 0; i < 3; ++i) {
                        out << ',' << x(i, g);
                        direct_out << ',' << direct.counts(i, g);
                    }
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) out << ',' << history.counts(i, j);
                out << '\n';
                direct_out << '\n';
            }
        }
        std::cerr << "tau=" << steps[k] << " days=0..120 n=" << samples << " per method\n";
    }
}

void benchmark(const std::string& method, int groups, double tau, unsigned repeats,
               bool asymmetric, const std::filesystem::path& output, int ages = 1, bool age_columns = false)
{
    if (asymmetric && ages != 1) throw std::invalid_argument("Asymmetric accuracy scenario has one age group.");
    const auto initial = ages == 1 ? initial_state(groups, asymmetric) : paper_sir::initial_state(groups, ages);
    const auto model = age_columns ? paper_sir::model(initial) : sir_model();
    struct Record { double seconds; size_t events; };
    std::vector<Record> records;
    for (unsigned rep = 0; rep <= repeats; ++rep) {
        mio::RandomNumberGenerator rng;
        rng.seed({seed, 600, unsigned(groups), rep});
        std::mt19937_64 direct_rng((uint64_t(seed) << 32) | (unsigned(groups) * 10000 + rep));
        if (ages != 1) {
            rng.seed({seed, 610, unsigned(ages), unsigned(groups), rep});
            std::seed_seq stream{seed, 610u, unsigned(ages), unsigned(groups), rep};
            direct_rng.seed(stream);
        }
        size_t events = 0;
        Matrix x;
        const auto start = std::chrono::steady_clock::now();
        if (method == "direct") {
            x = age_columns ? direct_age_sir(model, initial, direct_rng, events) : direct_sir(initial, direct_rng, events);
        }
        else if (method == "history") {
            Simulation simulation(model, initial, rng);
            simulation.advance(120.);
            x = simulation.sample_endpoints();
            events = simulation.get_num_events();
        }
        else if (method == "tau") {
            auto result = simulate_tau_leaping(model, initial, rng, 0., 120., tau);
            x = std::move(result.endpoints);
        }
        else if (method == "tau_direct") {
            // Same generic Model and kernel as the production history variant, with G columns.
            x = group_tau_leaping(model, initial, rng, 0., 120., tau);
        }
        else if (method == "tau_direct_sir" && ages == 1 && !age_columns) {
            // Hand-specialized SIR stepper of the accuracy study: a lower bound on the direct cost.
            BoundedSIR simulation(initial, rng, tau);
            simulation.advance(120.);
            x = std::move(simulation.counts);
        }
        else throw std::invalid_argument("Unknown benchmark method.");
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (method.rfind("tau", 0) == 0) {
            for (int a = 0; a < ages; ++a) {
                events += (initial.row(3 * a).sum() - x.row(3 * a).sum()) +
                          (x.row(3 * a + 2).sum() - initial.row(3 * a + 2).sum());
            }
        }
        paper_sir::check_age_margins(initial, x);
        check(initial, x, x.rowwise().sum());
        if (rep) records.push_back({seconds, events}); // One complete warmup, never timed in the results.
    }
    std::ifstream status("/proc/self/status");
    std::string line;
    long peak_rss = 0;
    while (std::getline(status, line))
        if (line.rfind("VmHWM:", 0) == 0) peak_rss = std::stol(line.substr(6));
    if (!peak_rss) throw std::runtime_error("Could not read process peak RSS.");
    // Every case runs in a fresh process, making the RSS peak specific to this case.
    std::ofstream out(output, std::ios::app);
    out << std::setprecision(17);
    for (unsigned rep = 0; rep < records.size(); ++rep) {
        out << (asymmetric ? "accuracy" : "scaling") << ',' << method << ',' << groups << ',' << tau << ','
            << rep << ',' << records[rep].seconds << ',' << records[rep].events << ',' << peak_rss << ',' << seed << ',' << rep + 1;
        if (age_columns) out << ',' << ages;
        out << '\n';
    }
}

int main(int argc, char** argv)
{
    if (argc == 4 && (std::string(argv[1]) == "accuracy" || std::string(argv[1]) == "accuracy-fine")) {
        std::filesystem::create_directories(argv[3]);
        accuracy(std::stoul(argv[2]), argv[3], std::string(argv[1]) == "accuracy-fine" ? 4 : 0);
    }
    else if ((argc == 8 || argc == 9) && std::string(argv[1]) == "benchmark") {
        benchmark(argv[2], std::stoi(argv[3]), std::stod(argv[4]), std::stoul(argv[5]),
                  std::string(argv[6]) == "accuracy", argv[7], argc == 9 ? std::stoi(argv[8]) : 1, argc == 9);
    }
    else if (argc == 2 && std::string(argv[1]) == "check") {
        check_bounded_sir();
        check_group_tau();
        std::cout << "Tau-leaping kernel checks passed.\n";
    }
    else {
        std::cerr << "Usage: accuracy N OUTDIR, check, or benchmark METHOD G TAU REPEATS SCENARIO OUTFILE [AGES]\n";
        return 1;
    }
    return 0;
}
