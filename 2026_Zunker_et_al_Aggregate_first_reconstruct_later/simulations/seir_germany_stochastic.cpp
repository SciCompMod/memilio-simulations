// Exact stochastic SEIR with scheduled commuting and permanent home/age labels.
// The aggregate/history solver is the production MEmilio LSMM implementation.
#include "lsmm/simulation.h"
#include "germany_study_inputs.h"
#include <Eigen/Eigenvalues>
#include "memilio/io/epi_data.h"
#include "memilio/io/directories.h"
#include <json/json.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>

using mio::lsmm::Count;
using mio::lsmm::State;
using mio::lsmm::Matrix;
using RealMatrix = Eigen::MatrixXd;
using RNG = mio::RandomNumberGenerator;
namespace study_fs = std::filesystem;
constexpr int ages = 6, states = 24;

void require(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}

struct Options {
    std::string population = "data/Germany/pydata/county_current_population.json";
    std::string mobility = "data/Germany/mobility/commuter_mobility_2022.txt";
    std::string contacts = (mio::data_dir() / "Germany" / "contacts").string(), mobility_ids;
    std::string output = "results/seir_germany_stochastic", method = "both";
    int days = 120, seed_county = 9162, repeats = 21, warmup = 1;
    unsigned seed = 20260925, repeat_offset = 0;
    Count exposed = 100, infected = 20;
    double transmission = -1., reference_r0 = 1.4, latent_days = 1.6, infectious_days = 1., away_duration = .5;
    std::vector<double> edge_fractions{.25, .5, .75, 1.};
    std::vector<int> cities{9162, 6412, 3241, 2000};
    // Days on which all districts are written, in addition to the final day.
    std::vector<int> snapshot_days{30, 60};
    bool self_test = false, validate_only = false;
};

std::vector<std::string> split(const std::string& value)
{
    std::vector<std::string> result;
    std::istringstream stream(value);
    for (std::string item; std::getline(stream, item, ',');) result.push_back(item);
    return result;
}

Options parse_options(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "Exact stochastic SEIR Germany baseline (no interventions).\n"
              "--population FILE --mobility FILE --mobility-ids FILE --contacts DIRECTORY\n"
              "--output DIRECTORY --method both|direct|history --repeats 21 --warmup 1\n"
              "--edge-fractions 0.25,0.5,0.75,1 --cities 9162,6412,3241,2000 --snapshot-days 30,60\n"
              "--seed 20260925 --repeat-offset 0 --seed-county 9162 --days 120\n"
              "--exposed 100 --infected 20 --r0 1.4 (or explicit --transmission VALUE)\n"
              "--latent-days 1.6 --infectious-days 1 --away-duration 0.5\n"
              "--validate-only (read/round/check all inputs, no simulations) --self-test\n"
              "Fractions retain the strongest directed positive off-diagonal edges globally.\n"
              "The output directory must not already contain study output.\n";
            std::exit(0);
        }
        if (key == "--self-test") { o.self_test = true; continue; }
        if (key == "--validate-only") { o.validate_only = true; continue; }
        require(i + 1 < argc, "Missing value for " + key);
        const std::string v = argv[++i];
        if (key == "--population") o.population = v;
        else if (key == "--mobility") o.mobility = v;
        else if (key == "--mobility-ids") o.mobility_ids = v;
        else if (key == "--contacts") o.contacts = v;
        else if (key == "--output") o.output = v;
        else if (key == "--method") o.method = v;
        else if (key == "--days") o.days = std::stoi(v);
        else if (key == "--repeats") o.repeats = std::stoi(v);
        else if (key == "--warmup") o.warmup = std::stoi(v);
        else if (key == "--seed") o.seed = std::stoul(v);
        else if (key == "--repeat-offset") o.repeat_offset = std::stoul(v);
        else if (key == "--seed-county") o.seed_county = std::stoi(v);
        else if (key == "--exposed") o.exposed = std::stoll(v);
        else if (key == "--infected") o.infected = std::stoll(v);
        else if (key == "--transmission") o.transmission = std::stod(v);
        else if (key == "--r0") o.reference_r0 = std::stod(v);
        else if (key == "--latent-days") o.latent_days = std::stod(v);
        else if (key == "--infectious-days") o.infectious_days = std::stod(v);
        else if (key == "--away-duration") o.away_duration = std::stod(v);
        else if (key == "--edge-fractions") {
            o.edge_fractions.clear();
            for (const auto& s : split(v)) o.edge_fractions.push_back(std::stod(s));
        }
        else if (key == "--cities") {
            o.cities.clear();
            for (const auto& s : split(v)) o.cities.push_back(std::stoi(s));
        }
        else if (key == "--snapshot-days") {
            o.snapshot_days.clear();
            for (const auto& s : split(v)) o.snapshot_days.push_back(std::stoi(s));
        }
        else throw std::runtime_error("Unknown option: " + key);
    }
    require(o.days > 0 && o.repeats > 0 && o.warmup >= 0, "Invalid days/repetitions/warmup.");
    require(o.method == "both" || o.method == "direct" || o.method == "history", "Invalid method.");
    require(o.exposed >= 0 && o.infected >= 0 && (o.transmission == -1. || (o.transmission >= 0 && o.transmission <= 1)) && o.reference_r0 > 0 &&
        o.latent_days > 0 && o.infectious_days > 0 && o.away_duration > 0 && o.away_duration < 1,
        "Invalid SEIR parameters.");
    for (double v : {o.transmission, o.reference_r0, o.latent_days, o.infectious_days, o.away_duration})
        require(std::isfinite(v), "Nonfinite model parameter.");
    require(!o.edge_fractions.empty(), "No edge fractions supplied.");
    std::sort(o.edge_fractions.begin(), o.edge_fractions.end());
    require(std::adjacent_find(o.edge_fractions.begin(), o.edge_fractions.end()) == o.edge_fractions.end(),
            "Duplicate edge fractions.");
    for (double f : o.edge_fractions) require(std::isfinite(f) && f >= 0 && f <= 1, "Invalid edge fraction.");
    return o;
}

RealMatrix read_matrix(const std::string& path, int n)
{
    std::ifstream input(path);
    require(bool(input), "Cannot open " + path);
    RealMatrix m(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            require(bool(input >> m(i, j)), "Wrong matrix dimensions: " + path);
    std::string extra;
    require(!(input >> extra) && m.allFinite() && m.minCoeff() >= 0, "Invalid matrix: " + path);
    return m;
}

struct Network {
    std::vector<int> ids;
    Matrix population; // age x home, integer and preserving each county total
    RealMatrix contacts, commuters;
};

Network read_network(const Options& o)
{
    auto data = mio::read_population_data(o.population, true);
    require(bool(data), data ? "" : data.error().formatted_message());
    auto records = std::move(data.value());
    require(!records.empty(), "Empty population data.");
    for (const auto& r : records) require(bool(r.county_id), "Missing county ID.");
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        return int(*a.county_id) < int(*b.county_id);
    });
    Network net;
    const int n = int(records.size());
    net.population.resize(ages, n);
    for (int h = 0; h < n; ++h) {
        const int id = int(*records[h].county_id);
        require(h == 0 || id != net.ids.back(), "Duplicate county ID.");
        net.ids.push_back(id);
        Eigen::VectorXd age_counts(ages);
        for (int b = 0; b < ages; ++b) age_counts[b] = records[h].population[mio::AgeGroup(b)];
        net.population.col(h) = germany_study::integer_age_population(age_counts);
    }
    net.commuters = read_matrix(o.mobility, n);
    if (!o.mobility_ids.empty()) {
        std::ifstream input(o.mobility_ids);
        std::vector<int> ids(n), perm(n);
        for (auto& id : ids) require(bool(input >> id), "Wrong mobility IDs length.");
        std::string extra;
        require(!(input >> extra), "Extra mobility IDs.");
        auto sorted = ids;
        std::sort(sorted.begin(), sorted.end());
        require(sorted == net.ids, "Mobility IDs differ from population IDs.");
        for (int h = 0; h < n; ++h) perm[h] = int(std::find(ids.begin(), ids.end(), net.ids[h]) - ids.begin());
        const auto original = net.commuters.eval();
        for (int h = 0; h < n; ++h)
            for (int l = 0; l < n; ++l) net.commuters(h, l) = original(perm[h], perm[l]);
    }
    net.commuters.diagonal().setZero();
    net.contacts = RealMatrix::Zero(ages, ages);
    for (const std::string name : {"home", "school_pf_eig", "work", "other"})
        net.contacts += read_matrix((study_fs::path(o.contacts) / ("baseline_" + name + ".txt")).string(), ages);
    return net;
}

struct Edge { int home, destination; double count; };
std::vector<Edge> ranked_edges(const Network& net)
{
    std::vector<Edge> edges;
    for (int h = 0; h < int(net.ids.size()); ++h)
        for (int l = 0; l < int(net.ids.size()); ++l)
            if (h != l && net.commuters(h, l) > 0) edges.push_back({h, l, net.commuters(h, l)});
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.count > b.count; });
    return edges;
}

struct Location {
    std::vector<int> homes;
    Matrix quotas; // age x home group at this location
};
struct Schedule {
    std::vector<Location> locations;
    size_t original_edges = 0, retained_edges = 0, integer_edges = 0, positive_age_routes = 0;
    double retained_commuters = 0;
    Count actual_commuters = 0;
};

Schedule make_schedule(const Network& net, double fraction)
{
    const int n = int(net.ids.size());
    const auto edges = ranked_edges(net);
    Schedule result;
    result.original_edges = edges.size();
    result.retained_edges = size_t(std::ceil(fraction * edges.size()));
    RealMatrix retained = RealMatrix::Zero(n, n);
    for (size_t i = 0; i < result.retained_edges; ++i) {
        const auto& e = edges[i];
        retained(e.home, e.destination) = e.count;
        result.retained_commuters += e.count;
    }
    std::vector<Matrix> home_quotas;
    for (int h = 0; h < n; ++h)
        home_quotas.push_back(germany_study::commuter_quotas(net.population.col(h), retained.row(h).transpose(), h));
    result.locations.resize(n);
    for (int l = 0; l < n; ++l) {
        auto& loc = result.locations[l];
        for (int h = 0; h < n; ++h)
            if (home_quotas[h].col(l).sum() > 0) loc.homes.push_back(h);
        loc.quotas.resize(ages, loc.homes.size());
        for (size_t g = 0; g < loc.homes.size(); ++g) {
            const int h = loc.homes[g];
            loc.quotas.col(g) = home_quotas[h].col(l);
            if (h != l) {
                ++result.integer_edges; result.actual_commuters += loc.quotas.col(g).sum();
                for (int b = 0; b < ages; ++b) if (loc.quotas(b, g) > 0) ++result.positive_age_routes;
            }
        }
    }
    return result;
}

Matrix initial_state(const Network& net, const Options& o)
{
    Matrix x = Matrix::Zero(states, net.ids.size());
    for (int h = 0; h < x.cols(); ++h)
        for (int b = 0; b < ages; ++b) x(4 * b, h) = net.population(b, h);
    const auto it = std::find(net.ids.begin(), net.ids.end(), o.seed_county);
    require(it != net.ids.end(), "Seed county not in population input.");
    const int h = int(it - net.ids.begin());
    x.col(h) = germany_study::initial_seir(net.population.col(h), o.exposed, o.infected);
    return x;
}

void check_home(const Matrix& x, const Network& net)
{
    require(x.minCoeff() >= 0, "Negative population.");
    for (int b = 0; b < ages; ++b)
        require(x.middleRows(4 * b, 4).colwise().sum() == net.population.row(b), "Home/age conservation failed.");
}

// Fixed age/destination quotas; each destination receives a sample without replacement
// from the remaining home/age compartment counts. No person is allocated twice.
std::vector<Matrix> depart(const Matrix& home, const Schedule& schedule, RNG& rng)
{
    Matrix remaining = home;
    std::vector<Matrix> away;
    away.reserve(schedule.locations.size());
    for (const auto& loc : schedule.locations) {
        away.push_back(Matrix::Zero(states, loc.homes.size()));
        auto& x = away.back();
        for (size_t g = 0; g < loc.homes.size(); ++g) {
            const int h = loc.homes[g];
            for (int b = 0; b < ages; ++b) {
                Count total = remaining.col(h).segment(4 * b, 4).sum(), draws = loc.quotas(b, g);
                for (int i = 0; i < 4; ++i) {
                    const Count successes = remaining(4 * b + i, h);
                    const Count count = mio::lsmm::details::hypergeometric(total, successes, draws, rng);
                    total -= successes;
                    draws -= count;
                    remaining(4 * b + i, h) -= count;
                    x(4 * b + i, g) = count;
                }
                require(draws == 0, "Incomplete transport allocation.");
            }
        }
    }
    require(remaining.sum() == 0, "Transport did not allocate every person.");
    return away;
}

std::array<double, ages> infection_rates(const State& z, const std::array<Count, ages>& population,
                                         const RealMatrix& contacts, double transmission)
{
    std::array<double, ages> force{};
    for (int b = 0; b < ages; ++b)
        for (int a = 0; a < ages; ++a)
            if (population[a]) force[b] += transmission * contacts(b, a) * z[4 * a + 2] / population[a];
    return force;
}

mio::lsmm::Model make_model(const std::array<Count, ages>& population, const Network& net, const Options& o)
{
    std::vector<mio::lsmm::Transition> transitions;
    for (int b = 0; b < ages; ++b) {
        std::vector<Eigen::Index> dependencies;
        for (int a = 0; a < ages; ++a) if (net.contacts(b, a) > 0 && population[a] > 0) dependencies.push_back(4 * a + 2);
        transitions.push_back({4 * b, 4 * b + 1, [population, b, &net, &o](const State& z) {
            double rate = 0;
            for (int a = 0; a < ages; ++a)
                if (population[a]) rate += o.transmission * net.contacts(b, a) * z[4 * a + 2] / population[a];
            return rate;
        }, dependencies});
        transitions.push_back({4 * b + 1, 4 * b + 2, [&o](const State&) { return 1. / o.latent_days; },
                               std::vector<Eigen::Index>{}});
        transitions.push_back({4 * b + 2, 4 * b + 3, [&o](const State&) { return 1. / o.infectious_days; },
                               std::vector<Eigen::Index>{}});
    }
    return mio::lsmm::Model(states, std::move(transitions));
}

// Independent Gillespie direct reference with one channel per (home, age, transition).
// This deliberately retains the direct group-resolved state, not eventwise conditional allocation.
size_t direct_advance(Matrix& x, double duration, const Network& net, const Options& o, RNG& rng)
{
    State z = x.rowwise().sum();
    std::array<Count, ages> population{};
    for (int b = 0; b < ages; ++b) population[b] = z.segment(4 * b, 4).sum();
    std::vector<double> rates(size_t(x.cols()) * ages * 3);
    size_t events = 0;
    double time = 0;
    while (true) {
        const auto infection = infection_rates(z, population, net.contacts, o.transmission);
        double total = 0;
        size_t r = 0;
        for (int g = 0; g < x.cols(); ++g)
            for (int b = 0; b < ages; ++b) {
                rates[r++] = infection[b] * x(4 * b, g);
                rates[r++] = x(4 * b + 1, g) / o.latent_days;
                rates[r++] = x(4 * b + 2, g) / o.infectious_days;
            }
        for (auto rate : rates) total += rate;
        if (total == 0) break;
        require(std::isfinite(total) && total > 0, "Invalid direct event rate.");
        time += mio::ExponentialDistribution<double>::get_instance()(rng, total);
        if (time > duration) break;
        double draw = mio::UniformDistribution<double>::get_instance()(rng, 0., total);
        size_t selected = 0;
        while (selected + 1 < rates.size() && draw >= rates[selected]) draw -= rates[selected++];
        const int g = int(selected / (ages * 3)), source = 4 * int((selected / 3) % ages) + int(selected % 3);
        require(x(source, g) > 0, "Selected empty direct source.");
        --x(source, g); ++x(source + 1, g); --z[source]; ++z[source + 1]; ++events;
    }
    return events;
}

size_t local_advance(Matrix& x, const mio::lsmm::Model& model, double duration, bool history,
                     const Network& net, const Options& o, RNG& event_rng, RNG& reconstruction_rng)
{
    if (x.cols() == 0 || x.sum() == 0) return 0;
    Count active = 0;
    for (int b = 0; b < ages; ++b) active += x.row(4 * b + 1).sum() + x.row(4 * b + 2).sum();
    if (!active) return 0;
    const Matrix initial = x;
    size_t events;
    if (history) {
        mio::lsmm::Simulation simulation(model, initial, event_rng);
        simulation.advance(duration);
        const auto& h = simulation.get_history();
        require(h.minCoeff() >= 0 && h.colwise().sum().transpose() == initial.rowwise().sum() &&
                h.rowwise().sum() == simulation.get_state(), "Invalid history margins.");
        x = mio::lsmm::reconstruct(initial, h, reconstruction_rng);
        require(x.rowwise().sum() == simulation.get_state(), "Reconstruction aggregate mismatch.");
        events = simulation.get_num_events();
    }
    else events = direct_advance(x, duration, net, o, event_rng);
    require(x.minCoeff() >= 0, "Negative local endpoint.");
    for (int b = 0; b < ages; ++b)
        require(x.middleRows(4 * b, 4).colwise().sum() == initial.middleRows(4 * b, 4).colwise().sum(),
                "Local home/age totals changed.");
    return events;
}

struct Row { int day, county; std::array<Count, 4> counts{}; };
void save_day(std::vector<Row>& rows, int day, const Matrix& home, const Network& net, const Options& o)
{
    Row national{day, 0};
    for (int h = 0; h < home.cols(); ++h) {
        Row row{day, net.ids[h]};
        for (int b = 0; b < ages; ++b)
            for (int i = 0; i < 4; ++i) row.counts[i] += home(4 * b + i, h);
        for (int i = 0; i < 4; ++i) national.counts[i] += row.counts[i];
        const bool snapshot = day == o.days || std::find(o.snapshot_days.begin(), o.snapshot_days.end(), day) != o.snapshot_days.end();
        if (snapshot || std::find(o.cities.begin(), o.cities.end(), row.county) != o.cities.end()) rows.push_back(row);
    }
    rows.push_back(national);
}

struct Run {
    double seconds; size_t events; std::vector<Row> rows; Matrix endpoint;
    std::vector<int> peak_day; std::vector<Count> peak_infectious; // per home district, daily resolution
};

void track_peaks(Run& run, int day, const Matrix& home)
{
    for (int h = 0; h < home.cols(); ++h) {
        Count infectious = 0;
        for (int b = 0; b < ages; ++b) infectious += home(4 * b + 2, h);
        if (infectious > run.peak_infectious[h]) {
            run.peak_infectious[h] = infectious;
            run.peak_day[h] = day;
        }
    }
}
Run simulate(const Network& net, const Options& o, const Schedule& schedule, double fraction, bool history, unsigned repeat)
{
    Matrix home = initial_state(net, o);
    RNG event_rng, transport_rng, reconstruction_rng;
    const unsigned method = history ? 2 : 1, fraction_key = std::lround(fraction * 1000000.);
    event_rng.seed({o.seed, method, fraction_key, repeat, 1});
    transport_rng.seed({o.seed, method, fraction_key, repeat, 2});
    reconstruction_rng.seed({o.seed, method, fraction_key, repeat, 3});
    std::vector<mio::lsmm::Model> day_models, night_models;
    for (int l = 0; l < int(net.ids.size()); ++l) {
        std::array<Count, ages> daytime{}, nighttime{};
        for (int b = 0; b < ages; ++b) {
            daytime[b] = schedule.locations[l].quotas.row(b).sum();
            nighttime[b] = net.population(b, l);
        }
        day_models.push_back(make_model(daytime, net, o));
        night_models.push_back(make_model(nighttime, net, o));
    }
    Run result{0., 0, {}, {}, std::vector<int>(net.ids.size(), 0), std::vector<Count>(net.ids.size(), -1)};
    result.rows.reserve((o.days + 1) * (o.cities.size() + 1) + net.ids.size());
    // Setup, input/output, model construction, initial state and RNG seeding are excluded.
    const auto start = std::chrono::steady_clock::now();
    save_day(result.rows, 0, home, net, o);
    track_peaks(result, 0, home);
    for (int day = 0; day < o.days; ++day) {
        auto away = depart(home, schedule, transport_rng);
        home.setZero();
        for (size_t l = 0; l < away.size(); ++l) {
            result.events += local_advance(away[l], day_models[l], o.away_duration, history, net, o, event_rng, reconstruction_rng);
            for (size_t g = 0; g < schedule.locations[l].homes.size(); ++g)
                home.col(schedule.locations[l].homes[g]) += away[l].col(g);
        }
        check_home(home, net);
        for (int h = 0; h < home.cols(); ++h) {
            Matrix x = home.col(h);
            result.events += local_advance(x, night_models[h], 1. - o.away_duration, history, net, o, event_rng, reconstruction_rng);
            home.col(h) = x;
        }
        check_home(home, net);
        save_day(result.rows, day + 1, home, net, o);
        track_peaks(result, day + 1, home);
    }
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Count final_weight = 0;
    for (int b = 0; b < ages; ++b)
        for (int i = 1; i < 4; ++i) final_weight += i * home.row(4 * b + i).sum();
    require(final_weight - o.exposed - 2 * o.infected == Count(result.events), "SEIR event counter mismatch.");
    result.endpoint = std::move(home);
    return result;
}

void self_test()
{
    Network net;
    net.ids = {1, 2};
    net.population = Matrix::Constant(ages, 2, 40);
    net.contacts = RealMatrix::Constant(ages, ages, .3);
    net.contacts.diagonal().array() += 2.;
    net.commuters = RealMatrix::Zero(2, 2);
    net.commuters(0, 1) = 18; net.commuters(1, 0) = 12;
    Options o;
    o.seed_county = 1; o.exposed = 4; o.infected = 2; o.days = 4; o.cities = {1, 2};
    o.transmission = .1; o.latent_days = 1.4; o.infectious_days = 2.6;
    for (double f : {0., .5, 1.}) {
        const auto schedule = make_schedule(net, f);
        require(schedule.retained_edges == size_t(std::ceil(2 * f)), "Wrong edge retention.");
        for (bool history : {false, true}) {
            const auto first = simulate(net, o, schedule, f, history, 0);
            const auto second = simulate(net, o, schedule, f, history, 0);
            require(first.endpoint == second.endpoint && first.events == second.events, "Seed reproducibility failed.");
            require(first.endpoint.sum() == net.population.sum(), "Network conservation failed.");
        }
    }
    // Independent distribution check of full local endpoints for a small two-group system.
    Matrix initial = Matrix::Zero(states, 2);
    initial(0, 0) = 20; initial(1, 0) = 2; initial(2, 0) = 1;
    initial(0, 1) = 15; initial(2, 1) = 2;
    std::array<Count, ages> population{}; population[0] = initial.sum();
    const auto model = make_model(population, net, o);
    std::array<Eigen::VectorXd, 2> sums{Eigen::VectorXd::Zero(8), Eigen::VectorXd::Zero(8)};
    auto squares = sums;
    constexpr int repetitions = 800;
    for (int method = 0; method < 2; ++method)
        for (int rep = 0; rep < repetitions; ++rep) {
            RNG event_rng, reconstruction_rng;
            event_rng.seed({987U, unsigned(method), unsigned(rep)});
            reconstruction_rng.seed({988U, unsigned(method), unsigned(rep)});
            Matrix x = initial;
            local_advance(x, model, 5., method == 1, net, o, event_rng, reconstruction_rng);
            for (int g = 0; g < 2; ++g)
                for (int i = 0; i < 4; ++i) {
                    const int k = 4 * g + i;
                    sums[method][k] += x(i, g);
                    squares[method][k] += double(x(i, g)) * x(i, g);
                }
        }
    double maximum = 0;
    for (int k = 0; k < 8; ++k) {
        double variance = 0;
        for (int m = 0; m < 2; ++m)
            variance += (squares[m][k] - sums[m][k] * sums[m][k] / repetitions) / (repetitions - 1);
        const double difference = std::abs(sums[0][k] - sums[1][k]) / repetitions;
        const double error = std::sqrt(variance / repetitions);
        require(error > 0 ? difference <= 6. * error : difference == 0., "Direct/history mean check failed.");
        if (error > 0) maximum = std::max(maximum, difference / error);
    }
    std::cout << "Self-test passed: transport/reconstruction home-age conservation, reproducibility, edge retention; "
              << "800 independent local runs per method, maximum mean gap " << maximum << " standard errors.\n";
}

int main(int argc, char** argv)
{
    try {
        auto o = parse_options(argc, argv);
        if (o.self_test) { self_test(); return 0; }
        const auto net = read_network(o);
        const Eigen::EigenSolver<RealMatrix> spectrum(net.contacts, false);
        require(spectrum.info() == Eigen::Success, "Contact eigensolver failed.");
        const double spectral_radius = spectrum.eigenvalues().cwiseAbs().maxCoeff();
        if (o.transmission < 0) {
            require(spectral_radius > 0, "Cannot calibrate transmission from zero contacts.");
            o.transmission = o.reference_r0 / (o.infectious_days * spectral_radius);
        }
        require(o.transmission <= 1, "Calibrated transmission exceeds one.");
        initial_state(net, o);
        for (int city : o.cities) require(std::find(net.ids.begin(), net.ids.end(), city) != net.ids.end(), "Unknown requested city.");
        std::cout << "Counties: " << net.ids.size() << ", integer population: " << net.population.sum() << '\n';
        if (o.validate_only) {
            for (double f : o.edge_fractions) {
                const auto s = make_schedule(net, f);
                std::cout << "Fraction " << f << ": " << s.retained_edges << '/' << s.original_edges
                          << " input edges, " << s.integer_edges << " nonzero integer edges, "
                          << s.actual_commuters << " commuters\n";
            }
            return 0;
        }
        const study_fs::path output(o.output);
        require(!study_fs::exists(output / "timings.csv") && !study_fs::exists(output / "summary.json"), "Study output already exists.");
        study_fs::create_directories(output);
        std::ofstream times(output / "timings.csv"), paths(output / "trajectories.csv"), populations(output / "integer_population.csv"),
            peaks(output / "peak_days.csv");
        require(bool(times) && bool(paths) && bool(populations) && bool(peaks), "Cannot write output.");
        peaks << "method,edge_fraction,repeat,county_id,peak_day,peak_infectious\n";
        times << "method,edge_fraction,repeat,seconds,event_count,population,home_age_conserved,nonnegative\n" << std::setprecision(17);
        paths << "method,edge_fraction,repeat,day,county_id,S,E,I,R\n" << std::setprecision(17);
        populations << "county_id,age,population,initial_S,initial_E,initial_I,initial_R\n";
        const auto initial = initial_state(net, o);
        for (int h = 0; h < int(net.ids.size()); ++h)
            for (int b = 0; b < ages; ++b) {
                populations << net.ids[h] << ',' << b << ',' << net.population(b, h);
                for (int i = 0; i < 4; ++i) populations << ',' << initial(4 * b + i, h);
                populations << '\n';
            }
        Json::Value summary;
        summary["population_file"] = study_fs::absolute(o.population).string();
        summary["mobility_file"] = study_fs::absolute(o.mobility).string();
        summary["mobility_ids_file"] = o.mobility_ids.empty() ? "" : study_fs::absolute(o.mobility_ids).string();
        summary["contact_directory"] = study_fs::absolute(o.contacts).string();
        summary["population"] = Json::Int64(net.population.sum());
        summary["counties"] = int(net.ids.size()); summary["ages"] = ages;
        summary["trajectory_county_zero"] = "county_id=0 is the nationwide total; daily output is home-resolved, not current-location counts.";
        summary["trajectory_scope"] = "Daily national and selected counties; all counties at the snapshot days and the final day. Initial age/compartment counts are in integer_population.csv.";
        summary["days"] = o.days; summary["repeats"] = o.repeats; summary["warmup"] = o.warmup;
        summary["seed"] = o.seed; summary["repeat_offset"] = o.repeat_offset; summary["seed_county"] = o.seed_county;
        summary["transmission"] = o.transmission;
        summary["well_mixed_reference_r0"] = o.transmission * o.infectious_days * spectral_radius;
        summary["contact_spectral_radius"] = spectral_radius; summary["latent_days"] = o.latent_days;
        summary["infectious_days"] = o.infectious_days; summary["away_duration"] = o.away_duration;
        summary["exposed"] = Json::Int64(o.exposed); summary["infected"] = Json::Int64(o.infected);
        summary["timing_scope"] = "Whole network, daily departure and return, local CTMC, history reconstruction, conservation checks and in-memory output; excludes setup and file IO.";
        summary["transport"] = "Fixed integer age/destination quotas rounded by largest remainder. Compartments drawn jointly without replacement each morning; all commuters return home after away_duration.";
        summary["edge_rule"] = "Global strongest positive directed off-diagonal counts, ceil(fraction*edges), ties by ascending home and destination IDs. Removed commuters remain home. Integer-zero quotas are not stored.";
        summary["direct_algorithm"] = "Gillespie direct method, explicit home-age-transition channels, full propensity recomputation and linear categorical scan.";
        summary["history_algorithm"] = "MEmilio LSMM internal-time next-reaction algorithm with rate dependencies, online history, joint endpoint reconstruction at every transport event.";
        summary["random_streams"] = "Independent event/transport/reconstruction streams and independent methods/repetitions, keyed by seed, method, fraction*1e6, repeat and stream.";
        for (int city : o.cities) summary["cities"].append(city);
        for (int day : o.snapshot_days) summary["snapshot_days"].append(day);
        summary["peak_days"] = "peak_days.csv: day of the largest infectious count per home district and run (daily resolution, first maximum).";
        for (double f : o.edge_fractions) {
            const auto schedule = make_schedule(net, f);
            Json::Value config;
            config["edge_fraction"] = f; config["original_edges"] = Json::UInt64(schedule.original_edges);
            config["retained_edges"] = Json::UInt64(schedule.retained_edges); config["integer_edges"] = Json::UInt64(schedule.integer_edges);
            config["positive_realized_age_routes"] = Json::UInt64(schedule.positive_age_routes);
            config["input_commuter_weight_retained"] = schedule.retained_commuters;
            config["integer_commuters"] = Json::Int64(schedule.actual_commuters);
            summary["configurations"].append(config);
            for (int rep = -o.warmup; rep < o.repeats; ++rep) {
                // Alternate method order to limit systematic drift; all RNG keys remain fixed.
                for (int position = 0; position < 2; ++position) {
                    const bool history = ((position + rep + o.warmup) % 2 == 1);
                    const std::string method = history ? "history" : "direct";
                    if (o.method != "both" && o.method != method) continue;
                    const unsigned key = rep < 0 ? unsigned(0x80000000U + rep + o.warmup) : o.repeat_offset + unsigned(rep);
                    const auto result = simulate(net, o, schedule, f, history, key);
                    std::cout << method << " fraction=" << f << " repeat=" << rep << " seconds=" << result.seconds
                              << " events=" << result.events << (rep < 0 ? " warmup" : "") << std::endl;
                    if (rep < 0) continue;
                    times << method << ',' << f << ',' << key << ',' << result.seconds << ',' << result.events << ','
                          << result.endpoint.sum() << ",1,1\n";
                    for (const auto& row : result.rows) {
                        paths << method << ',' << f << ',' << key << ',' << row.day << ',' << row.county;
                        for (Count value : row.counts) paths << ',' << value;
                        paths << '\n';
                    }
                    for (size_t h = 0; h < net.ids.size(); ++h)
                        peaks << method << ',' << f << ',' << key << ',' << net.ids[h] << ','
                              << result.peak_day[h] << ',' << result.peak_infectious[h] << '\n';
                    times.flush(); paths.flush(); peaks.flush();
                    require(bool(times) && bool(paths), "Output write failed.");
                }
            }
        }
        Json::StreamWriterBuilder builder;
        builder["indentation"] = "  ";
        std::ofstream metadata(output / "summary.json"); metadata << Json::writeString(builder, summary) << '\n';
        require(bool(metadata), "Metadata write failed.");
        std::ofstream(output / "SIMULATION_COMPLETE") << "All configured simulations and invariant checks complete.\n";
        return 0;
    }
    catch (const std::exception& error) { std::cerr << "Error: " << error.what() << '\n'; return 1; }
}
