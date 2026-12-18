// Germany-wide SEIR scenario. All integration and transport take place in C++.
// See README.md for build and run instructions.
#include "ode_seir/model.h"
#include "germany_study_inputs.h"
#include <Eigen/Eigenvalues>
#include "memilio/io/epi_data.h"
#include "memilio/io/directories.h"
#include <boost/numeric/odeint/stepper/runge_kutta4.hpp>
#include <boost/numeric/odeint/external/eigen/eigen.hpp>
#include <json/json.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace study_fs = std::filesystem;
using State = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using Model = mio::oseir::Model<double>;
constexpr int ages = 6, compartments = 4 * ages;

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Options {
    std::string population = "data/Germany/pydata/county_current_population.json";
    std::string mobility = "data/Germany/mobility/commuter_mobility_2022.txt";
    std::string contacts = (mio::data_dir() / "Germany" / "contacts").string(), mobility_ids;
    std::string output = "results/seir_germany", method = "phi", scenario = "baseline";
    int days = 60, seed_county = 9162;
    double dt = .1, away_duration = .5, exposed = 100., infected = 20.;
    double transmission = .04, latent_days = 3., infectious_days = 5.;
    double intervention_start = 10., intervention_end = 24., reduction = .4;
    double edge_fraction = 1., reference_r0 = 0.;
    bool integer_inputs = false;
    bool no_mobility = false, self_test = false, validate_only = false, summary_only = false, batch = false, detailed_output = false;
};

Options parse_options(int argc, char** argv)
{
    Options o;
    bool selection_given = false, transmission_given = false;
    for (int k = 1; k < argc; ++k) {
        const std::string key = argv[k];
        if (key == "--help") {
            std::cout << "SEIR Germany: --population FILE --mobility FILE [--mobility-ids FILE]\n"
                         "  --contacts DIRECTORY --output DIRECTORY --method phi|direct|both\n"
                         "  --scenario baseline|contacts|commuting --reduction 0.4\n"
                         "  --batch (two baselines + 100 Phi interventions) --detailed-output\n"
                         "  --summary-only --validate-only\n"
                         "  --edge-fraction 1 --integer-inputs --r0 1.4\n"
                         "  --days 60 --dt 0.1 --away-duration 0.5 --seed-county ID\n"
                         "  --exposed 100 --infected 20 --transmission 0.04\n"
                         "  --latent-days 3 --infectious-days 5\n"
                         "  --intervention-start 10 --intervention-end 24 --reduction 0.4\n"
                         "  --no-mobility (explicit control experiment) or --self-test\n"
                         "Matrix rows: home county, columns: destination. Default order: sorted\n"
                         "population county IDs, as in EpiData. Edge fractions retain the strongest\n"
                         "positive directed connections; ties use county ID order.\n";
            std::exit(0);
        }
        if (key == "--integer-inputs") { o.integer_inputs = true; continue; }
        if (key == "--batch") { o.batch = true; continue; }
        if (key == "--detailed-output") { o.detailed_output = true; continue; }
        if (key == "--validate-only") { o.validate_only = true; continue; }
        if (key == "--summary-only") { o.summary_only = true; continue; }
        if (key == "--self-test") { o.self_test = true; continue; }
        if (key == "--no-mobility") { o.no_mobility = true; continue; }
        require(k + 1 < argc, "Missing value for " + key);
        const std::string value = argv[++k];
        if (key == "--scenario" || key == "--method" || key == "--reduction") selection_given = true;
        if (key == "--population") o.population = value;
        else if (key == "--mobility") o.mobility = value;
        else if (key == "--mobility-ids") o.mobility_ids = value;
        else if (key == "--contacts") o.contacts = value;
        else if (key == "--output") o.output = value;
        else if (key == "--scenario") o.scenario = value;
        else if (key == "--method") o.method = value;
        else if (key == "--days") o.days = std::stoi(value);
        else if (key == "--seed-county") o.seed_county = std::stoi(value);
        else if (key == "--dt") o.dt = std::stod(value);
        else if (key == "--away-duration") o.away_duration = std::stod(value);
        else if (key == "--exposed") o.exposed = std::stod(value);
        else if (key == "--infected") o.infected = std::stod(value);
        else if (key == "--transmission") { o.transmission = std::stod(value); transmission_given = true; }
        else if (key == "--edge-fraction") o.edge_fraction = std::stod(value);
        else if (key == "--r0") o.reference_r0 = std::stod(value);
        else if (key == "--latent-days") o.latent_days = std::stod(value);
        else if (key == "--infectious-days") o.infectious_days = std::stod(value);
        else if (key == "--intervention-start") o.intervention_start = std::stod(value);
        else if (key == "--intervention-end") o.intervention_end = std::stod(value);
        else if (key == "--reduction") o.reduction = std::stod(value);
        else throw std::runtime_error("Unknown option: " + key);
    }
    for (double v : {o.dt, o.away_duration, o.exposed, o.infected, o.transmission, o.latent_days,
                     o.infectious_days, o.intervention_start, o.intervention_end, o.reduction, o.edge_fraction, o.reference_r0})
        require(std::isfinite(v), "Options must be finite.");
    require(o.edge_fraction >= 0. && o.edge_fraction <= 1. && o.reference_r0 >= 0., "Invalid edge fraction/reference R0.");
    require(!(transmission_given && o.reference_r0 > 0.), "Choose --r0 or --transmission, not both.");
    require(!o.integer_inputs || (o.exposed == std::floor(o.exposed) && o.infected == std::floor(o.infected)),
            "Integer initialization requires integer E and I totals.");
    require(o.days > 0 && o.dt > 0. && o.away_duration > 0. && o.away_duration < 1.,
            "Positive duration/step and 0 < away-duration < 1 are required.");
    require(o.exposed >= 0. && o.infected >= 0. && o.transmission >= 0. && o.transmission <= 1. &&
                o.latent_days > 0. && o.infectious_days > 0., "Invalid SEIR parameters.");
    require(o.reduction >= 0. && o.reduction <= 1. && o.intervention_start >= 0. &&
                o.intervention_end > o.intervention_start, "Invalid intervention.");
    require(o.method == "phi" || o.method == "direct" || o.method == "both", "Invalid method.");
    require(o.scenario == "baseline" || o.scenario == "contacts" || o.scenario == "commuting", "Invalid scenario.");
    require(!o.batch || !selection_given, "--batch fixes methods, scenarios and strengths; omit --method/--scenario/--reduction.");
    require(!o.batch || !o.summary_only, "--batch requires trajectories and county endpoints; omit --summary-only.");
    return o;
}

Matrix read_matrix(const std::string& path, int n)
{
    std::ifstream file(path);
    require(bool(file), "Cannot open " + path);
    Matrix result(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            require(bool(file >> result(i, j)), "Expected " + std::to_string(n) + "x" +
                        std::to_string(n) + " numerical matrix in " + path);
    std::string extra;
    require(!(file >> extra), "Too many entries in " + path);
    require(result.allFinite() && result.minCoeff() >= 0., "Negative/nonfinite matrix entry in " + path);
    return result;
}

// A column represents residents of one origin, even while they are elsewhere.
struct Network {
    std::vector<int> ids;
    Matrix population; // age x home
    Matrix commuters;  // home x destination, absolute counts per departure
    Matrix contacts;
    bool integer_inputs = false;
    int input_positive_edges = 0;
    double input_commuters = 0.;
};

Network read_network(const Options& o)
{
    auto data = mio::read_population_data(o.population, true);
    require(bool(data), data ? "" : data.error().formatted_message());
    auto records = std::move(data.value());
    for (const auto& record : records) require(bool(record.county_id), "Population entry lacks ID_County.");
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        return int(*a.county_id) < int(*b.county_id);
    });
    const int n = static_cast<int>(records.size());
    require(n > 0, "Empty population file.");
    Network net;
    net.population.resize(ages, n);
    net.integer_inputs = o.integer_inputs;
    for (int h = 0; h < n; ++h) {
        net.ids.push_back(int(*records[h].county_id));
        require(h == 0 || net.ids[h] != net.ids[h - 1], "Duplicate county ID.");
        for (int a = 0; a < ages; ++a) net.population(a, h) = records[h].population[mio::AgeGroup(a)];
    }
    if (o.integer_inputs)
        for (int h = 0; h < n; ++h)
            net.population.col(h) = germany_study::integer_age_population(net.population.col(h)).cast<double>();
    require(net.population.allFinite() && net.population.minCoeff() >= 0. &&
                net.population.colwise().sum().minCoeff() > 0., "Invalid county populations.");
    net.commuters = o.no_mobility ? Matrix::Zero(n, n).eval() : read_matrix(o.mobility, n);
    if (!o.mobility_ids.empty() && !o.no_mobility) {
        std::ifstream file(o.mobility_ids);
        require(bool(file), "Cannot open mobility ID file.");
        std::vector<int> order(n), permutation(n);
        for (int& id : order) require(bool(file >> id), "Mobility ID file has too few IDs.");
        std::string extra;
        require(!(file >> extra), "Mobility ID file has too many IDs.");
        auto sorted = order;
        std::sort(sorted.begin(), sorted.end());
        require(sorted == net.ids, "Mobility IDs must match population IDs exactly.");
        for (int h = 0; h < n; ++h)
            permutation[h] = int(std::find(order.begin(), order.end(), net.ids[h]) - order.begin());
        const Matrix original = net.commuters;
        for (int h = 0; h < n; ++h)
            for (int l = 0; l < n; ++l) net.commuters(h, l) = original(permutation[h], permutation[l]);
    }
    // Within-county commuters remain in the same location.
    net.commuters.diagonal().setZero();
    struct Edge { int home, destination; double count; };
    std::vector<Edge> edges;
    for (int h = 0; h < n; ++h)
        for (int l = 0; l < n; ++l)
            if (net.commuters(h,l) > 0.) edges.push_back({h,l,net.commuters(h,l)});
    net.input_positive_edges = int(edges.size());
    net.input_commuters = net.commuters.sum();
    std::stable_sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.count > b.count; });
    const size_t kept = size_t(std::ceil(o.edge_fraction * edges.size()));
    for (size_t k = kept; k < edges.size(); ++k) net.commuters(edges[k].home, edges[k].destination) = 0.;
    net.contacts = Matrix::Zero(ages, ages);
    for (const std::string name : {"home", "school_pf_eig", "work", "other"})
        net.contacts += read_matrix((study_fs::path(o.contacts) / ("baseline_" + name + ".txt")).string(), ages);
    return net;
}

Model make_model(const Options& o, const Matrix& contacts, double factor = 1.)
{
    Model model(ages);
    model.parameters.set<mio::oseir::TimeExposed<double>>(o.latent_days);
    model.parameters.set<mio::oseir::TimeInfected<double>>(o.infectious_days);
    model.parameters.set<mio::oseir::TransmissionProbabilityOnContact<double>>(o.transmission);
    model.parameters.get<mio::oseir::ContactPatterns<double>>().get_cont_freq_mat()[0].get_baseline() = factor * contacts;
    return model;
}

struct Group {
    int home;
    State fraction; // fraction of each home age group present at this location
};
using Schedule = std::vector<std::vector<Group>>;

Schedule daytime_schedule(const Network& net, int hotspot = -1, double reduction = 0.)
{
    const int n = int(net.ids.size());
    Schedule schedule(n);
    if (net.integer_inputs) {
        for (int h = 0; h < n; ++h) {
            State row = net.commuters.row(h).transpose();
            for (int l = 0; l < n; ++l)
                if (h == hotspot || l == hotspot) row[l] *= 1. - reduction;
            const auto counts = germany_study::commuter_quotas(net.population.col(h).cast<germany_study::Count>(), row, h);
            for (int l = 0; l < n; ++l) {
                if (l != h && counts.col(l).sum() == 0) continue;
                State fraction(ages);
                for (int a = 0; a < ages; ++a)
                    fraction[a] = net.population(a,h) > 0. ? double(counts(a,l)) / net.population(a,h) : double(l == h);
                schedule[l].push_back({h,fraction});
            }
        }
        return schedule;
    }
    // Working-age allocation, explicitly prescribed; the mobility file is not age resolved.
    State weights(ages);
    weights << 0., 0., 1., 1., .33, 0.;
    for (int h = 0; h < n; ++h) {
        const double eligible = net.population.col(h).dot(weights);
        const double outbound = net.commuters.row(h).sum();
        require(outbound == 0. || eligible > 0., "Commuters without eligible population.");
        State remaining = State::Ones(ages);
        for (int l = 0; l < n; ++l) {
            if (h == l || net.commuters(h, l) == 0.) continue;
            const double factor = (h == hotspot || l == hotspot) ? 1. - reduction : 1.;
            const State fraction = weights * (factor * net.commuters(h, l) / eligible);
            remaining -= fraction;
            schedule[l].push_back({h, fraction});
        }
        require(remaining.minCoeff() >= 0., "Outbound commuting exceeds an age group's population in county " +
                    std::to_string(net.ids[h]) + ". Check units, matrix orientation and age allocation.");
        schedule[h].push_back({h, remaining});
    }
    return schedule;
}

// A departure uses the policy at its departure time; return trips never change.
bool intervention_active(const Options& o, double time)
{
    return time >= o.intervention_start && time < o.intervention_end;
}

const Schedule& departure_schedule(const Options& o, int day, const Schedule& normal, const Schedule& reduced)
{
    return o.scenario == "commuting" && o.reduction > 0. && intervention_active(o, day) ? reduced : normal;
}

// Direct reference: all origin states are advanced together. Every RK stage uses
// their current sum as the shared population argument of MEmilio's SEIR model.
struct DirectSystem {
    const Model& model;
    int groups;
    void operator()(const State& y, State& dy, double t) const
    {
        const Eigen::Map<const Matrix> x(y.data(), compartments, groups);
        const State z = x.rowwise().sum();
        dy.resize(y.size());
        for (int g = 0; g < groups; ++g)
            model.get_derivatives(z, x.col(g), t, dy.segment(g * compartments, compartments));
    }
};

// Packed lower-triangular 4x4 age blocks: 00,10,11,20,21,22,30,31,32,33.
struct PhiSystem {
    const Model& model;
    void operator()(const State& y, State& dy, double t) const
    {
        const State z = y.head(compartments);
        State rates = State::Zero(3 * ages);
        // Setting every source count to one extracts per-capita rates directly
        // from MEmilio, including the full dependence on the present population.
        model.get_flows(z, State::Ones(compartments), t, rates);
        dy.setZero(y.size());
        for (int a = 0; a < ages; ++a) {
            const int s = 4 * a, p = compartments + 10 * a;
            const double lambda = rates[3 * a], sigma = rates[3 * a + 1], gamma = rates[3 * a + 2];
            dy[s]     = -lambda * z[s];
            dy[s + 1] = lambda * z[s] - sigma * z[s + 1];
            dy[s + 2] = sigma * z[s + 1] - gamma * z[s + 2];
            dy[s + 3] = gamma * z[s + 2];
            dy[p]     = -lambda * y[p];
            dy[p + 1] = lambda * y[p] - sigma * y[p + 1];
            dy[p + 2] = -sigma * y[p + 2];
            dy[p + 3] = sigma * y[p + 1] - gamma * y[p + 3];
            dy[p + 4] = sigma * y[p + 2] - gamma * y[p + 4];
            dy[p + 5] = -gamma * y[p + 5];
            dy[p + 6] = gamma * y[p + 3];
            dy[p + 7] = gamma * y[p + 4];
            dy[p + 8] = gamma * y[p + 5];
        }
    }
};

template <class System>
void integrate(const System& rhs, State& y, double start, double end, double dt)
{
    boost::numeric::odeint::runge_kutta4<State> rk4;
    for (double t = start; t < end;) {
        const double next = std::min(end, t + dt);
        require(next > t, "Step size is too small to advance time.");
        rk4.do_step(rhs, y, t, next - t);
        t = next;
    }
}

struct Diagnostics {
    double phi_column_error = 0., aggregate_error = 0., conservation_error = 0., minimum = 0.;
};

Matrix advance_local(const Matrix& x, const Model& model, const std::string& method,
                     double start, double end, double dt, Diagnostics& diagnostics)
{
    if (x.sum() == 0.) return x;
    if (method == "direct") {
        State y = Eigen::Map<const State>(x.data(), x.size());
        integrate(DirectSystem{model, int(x.cols())}, y, start, end, dt);
        return Eigen::Map<const Matrix>(y.data(), compartments, x.cols());
    }
    State y = State::Zero(compartments + 10 * ages);
    y.head(compartments) = x.rowwise().sum();
    for (int a = 0; a < ages; ++a)
        for (int j : {0, 2, 5, 9}) y[compartments + 10 * a + j] = 1.;
    integrate(PhiSystem{model}, y, start, end, dt);
    Matrix result(compartments, x.cols());
    for (int a = 0; a < ages; ++a) {
        Eigen::Matrix4d phi = Eigen::Matrix4d::Zero();
        int k = compartments + 10 * a;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j <= i; ++j) phi(i, j) = y[k++];
        diagnostics.phi_column_error = std::max(diagnostics.phi_column_error,
                                               (phi.colwise().sum().array() - 1.).abs().maxCoeff());
        require(phi.allFinite() && phi.minCoeff() >= -1e-12, "Invalid Phi; reduce --dt.");
        result.middleRows(4 * a, 4).noalias() = phi * x.middleRows(4 * a, 4);
    }
    diagnostics.aggregate_error = std::max(diagnostics.aggregate_error,
                                           (result.rowwise().sum() - y.head(compartments)).cwiseAbs().maxCoeff());
    return result;
}

struct Run {
    std::string scenario, method;
    std::vector<Matrix> home; // daily states immediately before departure
    Matrix infections;      // cumulative new S->E transitions, home x infection location
    Diagnostics diagnostics;
    double seconds = 0., reduction = 0.;
    std::vector<int> reduced_departure_days;
};

Matrix initial_state(const Network& net, const Options& o, int seed)
{
    Matrix x = Matrix::Zero(compartments, net.ids.size());
    const double n_seed = net.population.col(seed).sum();
    require(o.exposed + o.infected <= n_seed, "Seed exceeds county population.");
    for (int a = 0; a < ages; ++a) {
        x.row(4 * a) = net.population.row(a);
        x(4 * a + 1, seed) = o.exposed * net.population(a, seed) / n_seed;
        x(4 * a + 2, seed) = o.infected * net.population(a, seed) / n_seed;
        x(4 * a, seed) -= x(4 * a + 1, seed) + x(4 * a + 2, seed);
    }
    if (o.integer_inputs)
        x.col(seed) = germany_study::initial_seir(net.population.col(seed).cast<germany_study::Count>(),
                                                germany_study::Count(o.exposed), germany_study::Count(o.infected)).cast<double>();
    return x;
}

void check_counts(const Matrix& home, const Network& net, Diagnostics& d)
{
    require(home.allFinite(), "Nonfinite group counts; reduce --dt.");
    d.minimum = std::min(d.minimum, home.minCoeff());
    require(home.minCoeff() >= -1e-8, "Negative group counts; reduce --dt.");
    for (int a = 0; a < ages; ++a) {
        const auto totals = home.middleRows(4 * a, 4).colwise().sum();
        const double error = (totals - net.population.row(a)).cwiseAbs().maxCoeff();
        d.conservation_error = std::max(d.conservation_error, error);
        require(error < 1e-7 + 1e-10 * net.population.row(a).maxCoeff(), "Home/age population is not conserved.");
    }
}

Run simulate(const Network& net, const Options& o, int seed, const std::string& method)
{
    const int n = int(net.ids.size());
    const Schedule day = daytime_schedule(net);
    const Schedule reduced_day = o.scenario == "commuting" ? daytime_schedule(net, seed, o.reduction) : Schedule{};
    const bool contact_intervention = o.scenario == "contacts" && o.reduction > 0.;
    Schedule night(n);
    for (int h = 0; h < n; ++h) night[h].push_back({h, State::Ones(ages)});
    Model baseline = make_model(o, net.contacts);
    Model reduced = make_model(o, net.contacts, 1. - o.reduction);
    Run run;
    run.scenario = o.scenario;
    run.reduction = o.scenario == "baseline" ? 0. : o.reduction;
    run.method = method;
    run.infections = Matrix::Zero(n, n);
    run.home.push_back(initial_state(net, o, seed));
    Matrix home = run.home.front();
    const auto clock_start = std::chrono::steady_clock::now();
    for (int day_index = 0; day_index < o.days; ++day_index) {
        const auto& departures = departure_schedule(o, day_index, day, reduced_day);
        if (&departures == &reduced_day) run.reduced_departure_days.push_back(day_index);
        for (int phase = 0; phase < 2; ++phase) {
            const double start = day_index + (phase ? o.away_duration : 0.);
            const double end = day_index + (phase ? 1. : o.away_duration);
            const auto& schedule = phase ? night : departures;
            Matrix returned = Matrix::Zero(compartments, n);
            for (int l = 0; l < n; ++l) {
                const auto& groups = schedule[l];
                Matrix x(compartments, groups.size());
                for (int g = 0; g < int(groups.size()); ++g)
                    for (int a = 0; a < ages; ++a)
                        x.block(4 * a, g, 4, 1) = groups[g].fraction[a] * home.block(4 * a, groups[g].home, 4, 1);
                const Matrix initial = x;
                // Split at prescribed rate changes, holding each side's contact matrix fixed.
                // In particular the last RK stage before a jump uses the pre-jump rates.
                std::vector<double> stops{start, end};
                if (contact_intervention && l == seed)
                    for (double t : {o.intervention_start, o.intervention_end})
                        if (t > start && t < end) stops.push_back(t);
                std::sort(stops.begin(), stops.end());
                for (size_t k = 1; k < stops.size(); ++k) {
                    const bool active = contact_intervention && l == seed && intervention_active(o, stops[k - 1]);
                    x = advance_local(x, active ? reduced : baseline, method, stops[k - 1], stops[k], o.dt,
                                      run.diagnostics);
                }
                require(x.allFinite() && x.minCoeff() >= -1e-8, "Invalid local states; reduce --dt.");
                for (int g = 0; g < int(groups.size()); ++g) {
                    const int h = groups[g].home;
                    returned.col(h) += x.col(g);
                    for (int a = 0; a < ages; ++a)
                        run.infections(h, l) += initial(4 * a, g) - x(4 * a, g);
                }
            }
            // All locations used the same departure snapshot; returns are simultaneous.
            home = std::move(returned);
            check_counts(home, net, run.diagnostics);
        }
        run.home.push_back(home);
    }
    run.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - clock_start).count();
    // With no reinfection, loss of S is an independent check of the flow counters.
    for (int h = 0; h < n; ++h) {
        double susceptible_loss = 0.;
        for (int a = 0; a < ages; ++a) susceptible_loss += run.home[0](4 * a, h) - home(4 * a, h);
        require(std::abs(susceptible_loss - run.infections.row(h).sum()) <
                    1e-6 + 1e-10 * net.population.col(h).sum(), "Infection counters do not match loss of S.");
    }
    return run;
}

double difference(const Run& a, const Run& b)
{
    double error = 0.;
    for (size_t k = 0; k < a.home.size(); ++k)
        error = std::max(error, (a.home[k] - b.home[k]).cwiseAbs().maxCoeff());
    return error;
}

std::ofstream output_file(const study_fs::path& path)
{
    std::ofstream file(path);
    require(bool(file), "Cannot create " + path.string());
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << std::setprecision(17);
    return file;
}

Json::Value write_results(const Network& net, const Options& o, int seed, const std::vector<Run>& runs)
{
    const study_fs::path dir(o.output);
    study_fs::create_directories(dir);
    auto counties = output_file(dir / "counties.csv");
    counties << "matrix_index,county,population,inbound_commuters,outbound_commuters\n";
    for (int h = 0; h < int(net.ids.size()); ++h)
        counties << h << ',' << net.ids[h] << ',' << net.population.col(h).sum() << ','
                 << net.commuters.col(h).sum() << ',' << net.commuters.row(h).sum() << '\n';
    std::ofstream counts, endpoints, age_counts, routes;
    if (!o.summary_only) {
        counts = output_file(dir / "county_trajectories.csv");
        counts << "scenario,reduction,method,day,county,S,E,I,R,cumulative_infections\n";
        endpoints = output_file(dir / "county_endpoints.csv");
        endpoints << "scenario,reduction,method,day,county,population,cumulative_infections\n";
        if (o.detailed_output) {
            age_counts = output_file(dir / "home_trajectories.csv");
            age_counts << "scenario,reduction,method,day,county,age,S,E,I,R,cumulative_infections\n";
            routes = output_file(dir / "infection_locations.csv");
            routes << "scenario,reduction,method,home,location,cumulative_infections\n";
        }
    }
    Json::Value summary;
    summary["model"] = "MEmilio ode_seir, six age groups, deterministic synthetic outbreak on a data-based network";
    summary["population_file"] = study_fs::absolute(o.population).string();
    summary["mobility_file"] = o.no_mobility ? "" : study_fs::absolute(o.mobility).string();
    summary["mobility_ids_file"] = o.mobility_ids.empty() ? "" : study_fs::absolute(o.mobility_ids).string();
    summary["contact_directory"] = study_fs::absolute(o.contacts).string();
    summary["matrix_order"] = "rows home, columns destination; input order explicitly supplied or sorted population IDs (EpiData convention)";
    summary["county_count"] = int(net.ids.size());
    summary["age_groups"] = "0-4,5-14,15-34,35-59,60-79,80+; MEmilio interpolation from population file bins";
    summary["population"] = net.population.sum();
    summary["positive_mobility_edges"] = int((net.commuters.array() > 0.).count());
    summary["commuters_per_departure"] = net.commuters.sum();
    summary["input_positive_edges"] = net.input_positive_edges;
    summary["input_commuters_per_departure"] = net.input_commuters;
    summary["edge_fraction"] = o.edge_fraction;
    summary["edge_selection"] = "ceil(fraction * positive directed edges), strongest counts first; ties ascending home/destination IDs; removed commuters stay home";
    summary["integer_inputs"] = o.integer_inputs;
    summary["reference_r0"] = o.reference_r0;
    summary["reference_r0_definition"] = "transmission * infectious_days * spectral_radius(contact_matrix), fully susceptible well-mixed age-structured reference";
    int group_routes = 0;
    double actual_commuters = 0.;
    const auto schedule = daytime_schedule(net);
    for (int l = 0; l < int(schedule.size()); ++l)
        for (const auto& group : schedule[l])
            if (group.home != l) { ++group_routes; actual_commuters += group.fraction.dot(net.population.col(group.home)); }
    summary["actual_intercounty_group_routes"] = group_routes;
    summary["actual_commuters_per_departure"] = actual_commuters;
    summary["seed_and_intervention_county"] = net.ids[seed];
    summary["seed_selection"] = o.seed_county ? "explicit county ID" : "largest inbound commuter count; largest population if no mobility";
    summary["initial_exposed"] = o.exposed;
    summary["initial_infectious"] = o.infected;
    summary["seed_age_distribution"] = o.integer_inputs ? "largest-remainder integer allocation proportional to seed county ages" : "proportional to seed county age population";
    summary["days"] = o.days;
    summary["rk4_max_step_days"] = o.dt;
    summary["away_duration_days"] = o.away_duration;
    summary["transmission_probability_per_contact"] = o.transmission;
    summary["latent_days"] = o.latent_days;
    summary["infectious_days"] = o.infectious_days;
    summary["intervention_start_day"] = o.intervention_start;
    summary["intervention_end_day"] = o.intervention_end;
    summary["scenario"] = o.scenario;
    summary["reduction"] = o.scenario == "baseline" ? 0. : o.reduction;
    summary["contacts"] = "sum of home, school_pf_eig, work, other baseline matrices; same throughout day and night";
    summary["transport"] = "daily departure at integer days, simultaneous return after away_duration; all SEIR states eligible with age weights 0,0,1,1,0.33,0; home labels retained; daily allocation uses current home composition";
    summary["intervention"] = "contacts: scale hotspot contacts; commuting: scale edges to/from hotspot at departures in [start,end), retained people stay home, returns unchanged; baseline: neither";
    summary["phi"] = "one augmented solve per location/transport-free interval, ten entries per age block, shared RK4 stages, reconstruction of all origin groups";
    summary["direct"] = "group-resolved RK4; aggregate recomputed each stage; MEmilio derivatives evaluated for every origin group";
    summary["timing_scope"] = "per-simulation serial wall time: transport, integration, reconstruction, counters, in-memory daily output and phase invariant checks; excludes network/model setup, final validation and file I/O";
    summary["infection_counts"] = "new S->E transitions after t=0, excluding initial E/I; infection_locations includes later transmission generations";
    for (const auto& run : runs) {
        if (!o.summary_only) {
            for (int d = 0; d <= o.days; ++d) {
                for (int h = 0; h < int(net.ids.size()); ++h) {
                    Eigen::Vector4d total = Eigen::Vector4d::Zero();
                    double infections = 0.;
                    for (int a = 0; a < ages; ++a) {
                        total += run.home[d].block(4 * a, h, 4, 1);
                        infections += run.home[0](4 * a, h) - run.home[d](4 * a, h);
                        if (o.detailed_output) {
                            age_counts << run.scenario << ',' << run.reduction << ',' << run.method << ',' << d
                                       << ',' << net.ids[h] << ',' << a;
                            for (int i = 0; i < 4; ++i) age_counts << ',' << run.home[d](4 * a + i, h);
                            age_counts << ',' << run.home[0](4 * a, h) - run.home[d](4 * a, h) << '\n';
                        }
                    }
                    counts << run.scenario << ',' << run.reduction << ',' << run.method << ',' << d << ',' << net.ids[h];
                    for (int i = 0; i < 4; ++i) counts << ',' << total[i];
                    counts << ',' << infections << '\n';
                    if (d == o.days)
                        endpoints << run.scenario << ',' << run.reduction << ',' << run.method << ',' << d << ','
                                  << net.ids[h] << ',' << net.population.col(h).sum() << ',' << infections << '\n';
                }
            }
            if (o.detailed_output)
                for (int h = 0; h < int(net.ids.size()); ++h)
                    for (int l = 0; l < int(net.ids.size()); ++l)
                        if (run.infections(h, l) != 0.)
                            routes << run.scenario << ',' << run.reduction << ',' << run.method << ',' << net.ids[h]
                                   << ',' << net.ids[l] << ',' << run.infections(h, l) << '\n';
        }
        Json::Value result;
        result["scenario"] = run.scenario;
        result["reduction"] = run.reduction;
        result["method"] = run.method;
        result["wall_seconds"] = run.seconds;
        result["new_infections"] = run.infections.sum();
        result["max_home_age_conservation_error"] = run.diagnostics.conservation_error;
        result["minimum_count"] = run.diagnostics.minimum;
        result["reduced_departure_days"] = Json::Value(Json::arrayValue);
        for (int day : run.reduced_departure_days) result["reduced_departure_days"].append(day);
        if (run.method == "phi") {
            result["max_phi_column_sum_error"] = run.diagnostics.phi_column_error;
            result["max_aggregate_reconstruction_error"] = run.diagnostics.aggregate_error;
        }
        summary["runs"].append(result);
    }
    if (o.method == "both") {
        const auto find = [&](const std::string& method) -> const Run& {
            const auto it = std::find_if(runs.begin(), runs.end(), [&](const Run& r) { return r.method == method; });
            require(it != runs.end(), "Missing comparison method.");
            return *it;
        };
        const double error = difference(find("direct"), find("phi"));
        const double flow_error = (find("direct").infections - find("phi").infections).cwiseAbs().maxCoeff();
        summary["comparison"][o.scenario]["max_absolute_daily_group_difference"] = error;
        summary["comparison"][o.scenario]["max_absolute_infection_location_difference"] = flow_error;
        summary["comparison"][o.scenario]["direct_over_phi_wall_time"] = find("direct").seconds / find("phi").seconds;
        require(std::max(error, flow_error) < 1e-6 + 1e-9 * net.population.maxCoeff(), "Direct/phi comparison failed.");
    }
    auto metadata = output_file(dir / "summary.json");
    metadata << summary << '\n';
    return summary;
}

// Input is shared, but each simulate call constructs exactly the same initial state.
// Results are written immediately; only two baseline trajectories coexist in memory.
void run_batch(const Network& net, const Options& o, int seed)
{
    Options selected = o;
    selected.scenario = "baseline"; selected.reduction = 0.; selected.method = "both";
    selected.output = (study_fs::path(o.output) / "baseline").string();
    Json::Value summary;
    {
        std::vector<Run> baselines;
        for (const std::string method : {"phi", "direct"}) {
            std::cout << "Baseline " << method << "..." << std::flush;
            baselines.push_back(simulate(net, selected, seed, method));
            std::cout << ' ' << baselines.back().seconds << " s\n" << std::flush;
        }
        summary = write_results(net, selected, seed, baselines);
    }
    summary.removeMember("scenario"); summary.removeMember("reduction");
    summary["mode"] = "parameter_study";
    summary["strengths"] = Json::Value(Json::arrayValue);
    for (int k = 1; k <= 50; ++k) summary["strengths"].append(.016 * k);
    for (auto& result : summary["runs"]) result["output_directory"] = "baseline";
    selected.method = "phi";
    int completed = 0;
    double operator_seconds = 0.;
    auto timings = output_file(study_fs::path(o.output) / "timings_raw.csv");
    timings << "scenario,reduction,method,wall_seconds\n";
    for (const auto& result : summary["runs"])
        timings << "baseline,0," << result["method"].asString() << ',' << result["wall_seconds"].asDouble() << '\n';
    for (const std::string scenario : {"contacts", "commuting"}) {
        selected.scenario = scenario;
        for (int k = 1; k <= 50; ++k) {
            selected.reduction = .016 * k;
            const std::string name = scenario + "_" + (k < 10 ? "0" : "") + std::to_string(k);
            selected.output = (study_fs::path(o.output) / name).string();
            std::cout << "[" << completed + 1 << "/100] " << name << " reduction=" << selected.reduction << "..." << std::flush;
            auto result = write_results(net, selected, seed, {simulate(net, selected, seed, "phi")})["runs"][0];
            result["output_directory"] = name;
            summary["runs"].append(result);
            const double seconds = result["wall_seconds"].asDouble();
            operator_seconds += seconds;
            ++completed;
            timings << scenario << ',' << selected.reduction << ",phi," << seconds << '\n';
            timings.flush();
            std::cout << ' ' << seconds << " s; remaining simulation estimate "
                      << operator_seconds / completed * (100 - completed) / 3600. << " h\n" << std::flush;
            auto checkpoint = output_file(study_fs::path(o.output) / "summary.json");
            checkpoint << summary << '\n';
        }
    }
}

void self_test()
{
    Network net;
    net.ids = {1001, 1002, 1003};
    net.population.resize(ages, 3);
    for (int a = 0; a < ages; ++a) net.population.row(a) << 200. + 30. * a, 90. + 10. * a, 300. - 20. * a;
    net.commuters = Matrix::Zero(3, 3);
    net.commuters(0, 1) = 140.; net.commuters(1, 2) = 45.; net.commuters(2, 0) = 210.;
    net.contacts = Matrix::Constant(ages, ages, 1.);
    net.contacts.diagonal().array() += 3.;
    Options o;
    o.days = 8; o.dt = .1; o.exposed = 12.; o.infected = 7.;
    o.scenario = "contacts";
    o.intervention_start = 1.23; o.intervention_end = 5.67; // deliberately inside transport/RK intervals
    auto direct = simulate(net, o, 0, "direct");
    auto phi = simulate(net, o, 0, "phi");
    const double matched_error = difference(direct, phi);
    require(matched_error < 1e-9, "Self-test: direct/phi mismatch.");
    require((direct.infections - phi.infections).cwiseAbs().maxCoeff() < 1e-9, "Self-test: flow mismatch.");
    require(phi.diagnostics.phi_column_error < 1e-12, "Self-test: Phi column sums.");
    Options half = o; half.dt /= 2.;
    Options fine = o; fine.dt /= 16.;
    const Run refined = simulate(net, fine, 0, "direct");
    const double coarse_error = difference(direct, refined);
    const double half_error = difference(simulate(net, half, 0, "phi"), refined);
    require(coarse_error > 5. * half_error, "Self-test: RK4 refinement did not reduce the error.");

    // Policy boundaries and bidirectional edge reduction on an asymmetric network.
    Options policy = o;
    policy.days = 26; policy.intervention_start = 10.; policy.intervention_end = 24.;
    policy.scenario = "baseline";
    const auto base_phi = simulate(net, policy, 0, "phi");
    const auto base_direct = simulate(net, policy, 0, "direct");
    require(difference(base_phi, base_direct) < 1e-9, "Self-test: baseline methods disagree.");
    for (const std::string scenario : {"contacts", "commuting"}) {
        policy.scenario = scenario; policy.reduction = 0.;
        require(difference(base_phi, simulate(net, policy, 0, "phi")) < 1e-12,
                "Self-test: zero reduction differs from baseline.");
    }
    policy.scenario = "commuting"; policy.reduction = .8;
    const auto normal = daytime_schedule(net);
    const auto reduced = daytime_schedule(net, 0, policy.reduction);
    require(&departure_schedule(policy, 9, normal, reduced) == &normal &&
                &departure_schedule(policy, 10, normal, reduced) == &reduced &&
                &departure_schedule(policy, 23, normal, reduced) == &reduced &&
                &departure_schedule(policy, 24, normal, reduced) == &normal,
            "Self-test: departure boundary selection.");
    require(!intervention_active(policy, 10. - 1e-9) && intervention_active(policy, 10.) &&
                intervention_active(policy, 24. - 1e-9) && !intervention_active(policy, 24.),
            "Self-test: contact boundary selection.");
    auto fractions = [&](const Schedule& schedule, int home, int location) -> State {
        for (const auto& group : schedule[location]) if (group.home == home) return group.fraction;
        return State::Zero(ages);
    };
    for (double reduction : {0., .8, 1.}) {
        const auto changed = daytime_schedule(net, 0, reduction);
        for (int h = 0; h < 3; ++h) {
            State expected_residents = fractions(normal, h, h);
            State total = State::Zero(ages);
            for (int l = 0; l < 3; ++l) {
                total += fractions(changed, h, l);
                if (h == l) continue;
                const double factor = (h == 0 || l == 0) ? 1. - reduction : 1.;
                const State old = fractions(normal, h, l);
                require((fractions(changed, h, l) - factor * old).norm() < 1e-14,
                        "Self-test: unrelated edge changed or hotspot edge not scaled.");
                expected_residents += (1. - factor) * old;
            }
            require((total - State::Ones(ages)).norm() < 1e-14 &&
                        (fractions(changed, h, h) - expected_residents).norm() < 1e-14,
                    "Self-test: cancelled commuters not retained at home.");
        }
    }
    const auto commuting = simulate(net, policy, 0, "phi");
    require(commuting.reduced_departure_days.size() == 14 && commuting.reduced_departure_days.front() == 10 &&
                commuting.reduced_departure_days.back() == 23, "Self-test: reduced departures outside [10,24).");
    for (int d = 0; d <= 10; ++d)
        require((commuting.home[d] - base_phi.home[d]).norm() < 1e-12, "Self-test: commuting changed before day 10.");
    require((commuting.home[11] - base_phi.home[11]).norm() > 1e-8, "Self-test: commuting policy had no effect.");
    require(difference(commuting, simulate(net, policy, 0, "direct")) < 1e-9,
            "Self-test: commuting methods disagree.");
    policy.scenario = "contacts";
    const auto contacts = simulate(net, policy, 0, "phi");
    require(contacts.reduced_departure_days.empty(), "Self-test: contacts policy changes commuting.");
    for (int d = 0; d <= 10; ++d)
        require((contacts.home[d] - base_phi.home[d]).norm() < 1e-12, "Self-test: contacts changed before day 10.");
    require((contacts.home[11] - base_phi.home[11]).norm() > 1e-8, "Self-test: contacts policy had no effect.");

    // Integer study inputs must preserve exact quota totals and initial SEIR counts.
    Network integer_net = net;
    integer_net.integer_inputs = true;
    Options integer_options;
    integer_options.integer_inputs = true;
    integer_options.days = 3;
    integer_options.exposed = 12.; integer_options.infected = 7.;
    integer_options.latent_days = 1.6; integer_options.infectious_days = 1.;
    const auto integer_schedule = daytime_schedule(integer_net);
    const Matrix integer_initial = initial_state(integer_net, integer_options, 0);
    require((integer_initial.array() == integer_initial.array().round()).all(), "Self-test: initial counts not integers.");
    for (int h = 0; h < 3; ++h) {
        const auto expected = germany_study::commuter_quotas(integer_net.population.col(h).cast<germany_study::Count>(),
                                                            integer_net.commuters.row(h).transpose(), h);
        State total = State::Zero(ages);
        for (int l = 0; l < 3; ++l) {
            const State actual = fractions(integer_schedule, h, l).cwiseProduct(integer_net.population.col(h));
            require((actual - expected.col(l).cast<double>()).cwiseAbs().maxCoeff() < 1e-12,
                    "Self-test: integer ODE transport differs from shared quotas.");
            total += actual;
        }
        require((total - integer_net.population.col(h)).norm() < 1e-12, "Self-test: integer quota totals.");
    }
    const auto integer_direct = simulate(integer_net, integer_options, 0, "direct");
    const auto integer_phi = simulate(integer_net, integer_options, 0, "phi");
    require(difference(integer_direct, integer_phi) < 1e-9, "Self-test: integer direct/Phi mismatch.");

    // Independent target: E -> I -> R with no new infections, despite repeated commuting.
    o.scenario = "baseline";
    o.transmission = 0.; o.dt = .05;
    auto analytic = simulate(net, o, 0, "phi");
    for (int d = 0; d <= o.days; ++d) {
        const double sigma = 1. / o.latent_days, gamma = 1. / o.infectious_days;
        const double e = o.exposed * std::exp(-sigma * d);
        const double i = o.infected * std::exp(-gamma * d) + o.exposed * sigma / (sigma - gamma) *
                         (std::exp(-gamma * d) - std::exp(-sigma * d));
        double actual_e = 0., actual_i = 0.;
        for (int a = 0; a < ages; ++a) {
            actual_e += analytic.home[d](4 * a + 1, 0);
            actual_i += analytic.home[d](4 * a + 2, 0);
            require(analytic.home[d].row(4 * a + 2).tail(2).norm() < 1e-12, "Self-test: home labels changed.");
        }
        require(std::abs(e - actual_e) < 1e-8 && std::abs(i - actual_i) < 1e-8, "Self-test: analytic E/I solution.");
    }
    require(analytic.infections.cwiseAbs().maxCoeff() < 1e-9, "Self-test: infections with zero transmission.");
    Diagnostics diag;
    require(advance_local(Matrix::Zero(compartments, 2), make_model(o, net.contacts), "phi", 0., .5, .1, diag).norm() == 0.,
            "Self-test: empty location.");
    std::cout << "Self-tests passed: transport, home/age conservation, direct/Phi, RK4 refinement, rate jumps,"
                 " analytic E->I->R, infection counters, empty locations, zero reductions, hotspot edges, policy boundaries, integer inputs.\n"
              << "Maximum direct/Phi difference: " << matched_error << "; refinement error: " << coarse_error
              << " -> " << half_error << '\n';
}

int main(int argc, char** argv)
{
    try {
        mio::set_log_level(mio::LogLevel::warn);
        Options o = parse_options(argc, argv);
        if (o.self_test) { self_test(); return 0; }
        const Network net = read_network(o);
        if (o.reference_r0 > 0.) {
            const Eigen::EigenSolver<Matrix> eig(net.contacts, false);
            require(eig.info() == Eigen::Success, "Contact eigenvalue calculation failed.");
            const double radius = eig.eigenvalues().cwiseAbs().maxCoeff();
            require(radius > 0., "Reference R0 requires nonzero contacts.");
            o.transmission = o.reference_r0 / (o.infectious_days * radius);
            require(o.transmission <= 1., "Reference R0 gives transmission probability above one.");
        }
        int seed = 0;
        if (o.seed_county) {
            const auto it = std::find(net.ids.begin(), net.ids.end(), o.seed_county);
            require(it != net.ids.end(), "Seed county is absent from population data.");
            seed = int(it - net.ids.begin());
        }
        else {
            Eigen::Index index;
            if (net.commuters.sum() > 0.) net.commuters.colwise().sum().maxCoeff(&index);
            else net.population.colwise().sum().maxCoeff(&index);
            seed = int(index);
        }
        daytime_schedule(net); // validate all departures before starting simulations
        if (o.validate_only) {
            std::cout << "Validated input: " << net.ids.size() << " counties, population "
                      << std::setprecision(17) << net.population.sum() << ", seed " << net.ids[seed]
                      << ", positive mobility edges " << (net.commuters.array() > 0.).count() << '\n';
            return 0;
        }
        require(!study_fs::exists(o.output) || study_fs::is_empty(o.output), "Output directory must be empty: " + o.output);
        study_fs::create_directories(o.output);
        std::cout << "Counties: " << net.ids.size() << ", population: " << std::setprecision(17)
                  << net.population.sum() << ", seed/hotspot county: " << net.ids[seed] << '\n';
        if (o.batch) {
            run_batch(net, o, seed);
        }
        else {
            const std::vector<std::string> methods = o.method == "both" ? std::vector<std::string>{"phi", "direct"} :
                                                                         std::vector<std::string>{o.method};
            std::vector<Run> runs;
            for (const auto& method : methods) {
                std::cout << "Running " << method << ' ' << o.scenario << "..." << std::flush;
                runs.push_back(simulate(net, o, seed, method));
                std::cout << ' ' << runs.back().seconds << " s\n" << std::flush;
            }
            write_results(net, o, seed, runs);
        }
        auto complete = output_file(study_fs::path(o.output) / "COMPLETE");
        complete << "All simulations, invariants and requested comparisons passed.\n";
        std::cout << "Results: " << study_fs::absolute(o.output) << '\n';
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "seir_germany: " << error.what() << '\n';
        return 1;
    }
}
