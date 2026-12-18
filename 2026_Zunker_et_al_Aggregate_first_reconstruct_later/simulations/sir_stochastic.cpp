// Reproducible SIR distribution study using the production LSMM implementation.
// See README.md for build and run instructions.
#include "lsmm/simulation.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>

using namespace mio::lsmm;
constexpr double beta = .3, recovery_rate = .1;
constexpr unsigned seed = 20260910;
constexpr std::array<double, 5> observations{0., 10., 30., 60., 120.};

Matrix initial_state()
{
    Matrix x = Matrix::Zero(3, 10);
    x.row(0).setConstant(500);
    x(0, 0) = 100000;
    x(0, 9) = 490;
    x(1, 9) = 10;
    return x;
}

// Independent reference: Gillespie direct method for all 2G group channels.
// Retain the proposed event across observation times; output does not affect the path.
class DirectSIR
{
public:
    DirectSIR(const Matrix& initial, unsigned repetition)
        : x(initial), rng((uint64_t(seed) << 32) | repetition), population(initial.sum())
    {
        schedule();
    }

    const Matrix& advance(double endpoint)
    {
        while (event_time <= endpoint) {
            --x(channel % 2, channel / 2);
            ++x(channel % 2 + 1, channel / 2);
            time = event_time;
            ++events;
            schedule();
        }
        return x;
    }
    size_t events = 0;

private:
    void schedule()
    {
        const double infection = beta * x.row(1).sum() / population;
        std::array<double, 20> rates;
        double total = 0.;
        for (int g = 0; g < 10; ++g) {
            rates[2 * g]     = infection * x(0, g);
            rates[2 * g + 1] = recovery_rate * x(1, g);
            total += rates[2 * g] + rates[2 * g + 1];
        }
        if (total == 0.) {
            event_time = std::numeric_limits<double>::infinity();
            return;
        }
        event_time = time + std::exponential_distribution<double>(total)(rng);
        double draw = std::uniform_real_distribution<double>(0., total)(rng);
        channel = 0;
        while (channel + 1 < rates.size() && draw >= rates[channel]) {
            draw -= rates[channel++];
        }
    }
    Matrix x;
    std::mt19937_64 rng;
    double population, time = 0., event_time;
    size_t channel;
};

void write_row(std::ofstream& out, const char* method, unsigned repetition, double time,
               const Matrix& x, const State& z, const Matrix* history)
{
    const Matrix initial = initial_state();
    if (x.minCoeff() < 0 || x.rowwise().sum() != z || x.colwise().sum() != initial.colwise().sum()) {
        throw std::runtime_error("Endpoint conservation failed.");
    }
    if (history && (history->minCoeff() < 0 || history->rowwise().sum() != z ||
                   history->colwise().sum().transpose() != initial.rowwise().sum())) {
        throw std::runtime_error("History conservation failed.");
    }
    out << method << ',' << repetition << ',' << time;
    for (int i = 0; i < 3; ++i) out << ',' << z[i];
    for (int g = 0; g < 10; ++g)
        for (int i = 0; i < 3; ++i) out << ',' << x(i, g);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            out << ',';
            if (history) out << (*history)(i, j);
        }
    out << '\n';
}

// Enumerate all nine equally likely identity choices for Q=(infection,recovery).
// The identities have groups (1,1,2,1,2), and initial states (S,S,S,I,I).
using Endpoint = std::array<int, 6>;
using Frequencies = std::map<Endpoint, unsigned>;
std::pair<int, Endpoint> small_outcome(int infected, int recovered)
{
    const std::array<int, 5> groups{0, 0, 1, 0, 1};
    std::array<int, 5> states{0, 0, 0, 1, 1};
    states[infected] = 1;
    const int recovered_identity = recovered == 2 ? infected : recovered + 3;
    states[recovered_identity] = 2;
    Endpoint result{};
    for (int id = 0; id < 5; ++id) ++result[3 * groups[id] + states[id]];
    return {recovered == 2 ? 1 : 0, result}; // 0 = H_I, 1 = H_S.
}

void conditional_study(const std::filesystem::path& output, unsigned n)
{
    Matrix initial(3, 2), h_i(3, 3), h_s(3, 3);
    initial << 2, 1, 1, 1, 0, 0;
    h_i << 2, 0, 0, 1, 1, 0, 0, 1, 0;
    h_s << 2, 0, 0, 0, 2, 0, 1, 0, 0;
    std::array<Frequencies, 2> exact, direct, eventwise;
    std::array<unsigned, 2> exact_total{}, accepted{};
    for (int infected = 0; infected < 3; ++infected)
        for (int recovered = 0; recovered < 3; ++recovered) {
            const auto [h, endpoint] = small_outcome(infected, recovered);
            ++exact[h][endpoint];
            ++exact_total[h];
        }
    std::ofstream raw(output / "sir_stochastic_conditional_samples.csv");
    raw << "method,history,rep,g1_S,g1_I,g1_R,g2_S,g2_I,g2_R\n";
    const auto write = [&](const char* method, int h, unsigned rep, const Endpoint& endpoint) {
        raw << method << ',' << (h == 0 ? "H_I" : "H_S") << ',' << rep;
        for (auto count : endpoint) raw << ',' << count;
        raw << '\n';
    };
    for (int h = 0; h < 2; ++h) {
        mio::RandomNumberGenerator rng;
        rng.seed({seed, 300, unsigned(h)});
        for (unsigned rep = 0; rep < n; ++rep) {
            const auto x = reconstruct(initial, h == 0 ? h_i : h_s, rng);
            Endpoint endpoint{};
            for (int g = 0; g < 2; ++g)
                for (int i = 0; i < 3; ++i) endpoint[3 * g + i] = int(x(i, g));
            if (!exact[h].count(endpoint)) throw std::runtime_error("Infeasible conditional endpoint.");
            ++direct[h][endpoint];
            write("history", h, rep, endpoint);
        }
    }
    std::mt19937_64 rng((uint64_t(seed) << 32) | 400);
    std::uniform_int_distribution<int> draw(0, 2);
    while (accepted[0] < n || accepted[1] < n) {
        const int infected = draw(rng), recovered = draw(rng);
        const auto [h, endpoint] = small_outcome(infected, recovered);
        if (accepted[h] == n) continue;
        ++eventwise[h][endpoint];
        write("eventwise", h, accepted[h]++, endpoint);
    }
    std::ofstream summary(output / "sir_stochastic_conditional.csv");
    summary << "history,g1_S,g1_I,g1_R,g2_S,g2_I,g2_R,exact_probability,history_count,eventwise_count,samples\n";
    summary << std::setprecision(17);
    for (int h = 0; h < 2; ++h)
        for (const auto& [endpoint, count] : exact[h]) {
            summary << (h == 0 ? "H_I" : "H_S");
            for (auto value : endpoint) summary << ',' << value;
            summary << ',' << double(count) / exact_total[h] << ',' << direct[h][endpoint] << ','
                    << eventwise[h][endpoint] << ',' << n << '\n';
        }
}

int main(int argc, char** argv)
{
    const unsigned repetitions = argc > 1 ? std::stoul(argv[1]) : 1000;
    const std::filesystem::path output = argc > 2 ? argv[2] : "results";
    const unsigned conditional_samples = argc > 3 ? std::stoul(argv[3]) : 20000;
    std::filesystem::create_directories(output);
    std::ofstream aggregate(output / "sir_stochastic_aggregate.csv");
    aggregate << "method,rep,time,Z_S,Z_I,Z_R\n";
    const auto write_aggregate = [&](const char* method, unsigned rep, int day, const State& z) {
        aggregate << method << ',' << rep << ',' << day;
        for (const auto count : z) aggregate << ',' << count;
        aggregate << '\n';
    };
    std::ofstream out(output / "sir_stochastic_endpoints.csv");
    out << "method,rep,time,Z_S,Z_I,Z_R";
    for (int g = 1; g <= 10; ++g)
        for (const auto state : {"S", "I", "R"}) out << ",g" << g << '_' << state;
    for (const auto i : {"S", "I", "R"})
        for (const auto j : {"S", "I", "R"}) out << ",H_" << i << j;
    out << '\n';
    const double population = initial_state().sum();
    const Model model(3, {{0, 1, [population](const State& z) { return beta * z[1] / population; },
                          std::vector<Eigen::Index>{1}},
                         {1, 2, [](const State&) { return recovery_rate; }, std::vector<Eigen::Index>{}}});
    std::array<double, 2> elapsed{};
    std::array<size_t, 2> events{};
    for (unsigned method = 0; method < 2; ++method) {
        const auto start = std::chrono::steady_clock::now();
        for (unsigned rep = 0; rep < repetitions; ++rep) {
            const auto initial = initial_state();
            if (method == 0) {
                DirectSIR direct(initial, rep);
                for (int day = 0; day <= 120; ++day) {
                    const auto& x = direct.advance(day);
                    write_aggregate("direct", rep, day, x.rowwise().sum());
                    if (std::find(observations.begin(), observations.end(), day) != observations.end())
                        write_row(out, "direct", rep, day, x, x.rowwise().sum(), nullptr);
                }
                events[method] += direct.events;
            }
            else {
                mio::RandomNumberGenerator rng, reconstruction_rng;
                rng.seed({seed, 100, rep});
                reconstruction_rng.seed({seed, 200, rep});
                Simulation history(model, initial, rng);
                for (int day = 0; day <= 120; ++day) {
                    history.advance(day);
                    write_aggregate("history", rep, day, history.get_state());
                    if (std::find(observations.begin(), observations.end(), day) == observations.end()) continue;
                    // Observation draws use an independent stream: advancing Z and H is unaffected.
                    const auto x = reconstruct(initial, history.get_history(), reconstruction_rng);
                    write_row(out, "history", rep, day, x, history.get_state(), &history.get_history());
                }
                events[method] += history.get_num_events();
            }
            if ((rep + 1) % 100 == 0)
                std::cerr << (method == 0 ? "direct" : "history") << ' ' << rep + 1 << '/' << repetitions << '\n';
        }
        elapsed[method] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << (method == 0 ? "direct" : "history") << " seconds: " << elapsed[method] << '\n';
    }
    conditional_study(output, conditional_samples);
    std::ofstream metadata(output / "sir_stochastic_metadata.json");
    metadata << std::setprecision(17)
             << "{\n  \"seed\": " << seed << ",\n  \"beta\": 0.3, \"gamma\": 0.1,\n"
             << "  \"population\": 104500, \"groups\": 10,\n  \"replicates_per_method\": " << repetitions
             << ",\n  \"observation_days\": [0, 10, 30, 60, 120],\n  \"conditional_samples_per_history_method\": "
             << conditional_samples << ",\n  \"direct_seconds\": " << elapsed[0]
             << ",\n  \"history_seconds\": " << elapsed[1] << ",\n  \"direct_events\": " << events[0]
             << ",\n  \"history_events\": " << events[1] << ",\n"
             << "  \"aggregate_output\": \"sir_stochastic_aggregate.csv: connected aggregate paths at every integer day from 0 to 120.\",\n"
             << "  \"conservation_checks\": \"All emitted endpoints and histories passed exact integer checks.\",\n"
             << "  \"observation_interpretation\": \"History-reconstructed endpoints are time marginals, not connected group paths. Aggregate paths and residual clocks persist across observations.\",\n"
             << "  \"rng\": \"Direct: std::mt19937_64 with (seed<<32)|rep. History: MEmilio RNG seeded {seed,100,rep}. Independent reconstruction RNG: {seed,200,rep}. Conditional: tags300 and400.\",\n"
             << "  \"timing_scope\": \"Wall times include output and checks, use an existing MEmilio library, and are not performance benchmarks.\"\n}\n";
}
