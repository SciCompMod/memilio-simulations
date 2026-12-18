// Deterministic single-location study using the existing MEmilio SIR model.
// See README.md for build and run instructions.
#include "ode_sir/model.h"
#include <boost/numeric/odeint/stepper/runge_kutta4.hpp>
#include <boost/numeric/odeint/external/eigen/eigen.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using State = Eigen::VectorXd;
using Groups = Eigen::Matrix<double, 3, Eigen::Dynamic>;
constexpr int group_count = 10;
constexpr double beta = 0.3, recovery_rate = 0.1, end_time = 120., output_dt = 0.25;

Groups initial_groups()
{
    Groups x = Groups::Zero(3, group_count);
    x.row(0).setConstant(500.);
    x(0, 0) = 100000.;
    x(0, 9) = 490.;
    x(1, 9) = 10.;
    return x;
}

// Home groups are separate columns, not age groups. All use the same one-age
// SIR model, with the aggregate recomputed from all 30 states at every RK stage.
struct DirectLagrangian {
    const mio::osir::Model<double>& model;
    void operator()(const State& y, State& dy, double t) const
    {
        const Eigen::Map<const Groups> x(y.data(), 3, group_count);
        const State z = x.rowwise().sum();
        dy.setZero(y.size()); // SIR derivatives accumulate using +=.
        for (int g = 0; g < group_count; ++g) {
            model.get_derivatives(z, x.col(g), t, dy.segment<3>(3 * g));
        }
    }
};

// Z and Phi are integrated together. The model's response to each basis vector
// gives a column of A(Z,t), ensuring identical epidemiological rates.
struct AggregateOperator {
    const mio::osir::Model<double>& model;
    void operator()(const State& y, State& dy, double t) const
    {
        const State z = y.head<3>();
        dy.setZero(y.size());
        model.get_derivatives(z, z, t, dy.head<3>());
        Eigen::Matrix3d a = Eigen::Matrix3d::Zero();
        for (int j = 0; j < 3; ++j) {
            const State basis = State::Unit(3, j);
            model.get_derivatives(z, basis, t, a.col(j));
        }
        Eigen::Map<Eigen::Matrix3d>(dy.data() + 3) =
            a * Eigen::Map<const Eigen::Matrix3d>(y.data() + 3);
    }
};

struct Trajectory {
    std::vector<State> samples;
    double peak_time = 0., peak_infected = 0.;
};

template <class System>
Trajectory integrate(const System& rhs, State state, double dt, bool direct = true)
{
    boost::numeric::odeint::runge_kutta4<State> stepper;
    Trajectory result;
    const auto steps = static_cast<int>(std::lround(end_time / dt));
    const auto stride = std::max(1, static_cast<int>(std::lround(output_dt / dt)));
    for (int step = 0; step <= steps; ++step) {
        if (step % stride == 0) result.samples.push_back(state);
        if (direct) {
            const double infected = Eigen::Map<const Groups>(state.data(), 3, group_count).row(1).sum();
            if (infected > result.peak_infected) {
                result.peak_infected = infected;
                result.peak_time = step * dt;
            }
        }
        if (step < steps) stepper.do_step(rhs, state, step * dt, dt);
    }
    return result;
}

// CSV uses compartment-major order to match X[time, compartment, group] in NPZ.
void write_groups(std::ofstream& out, const Groups& x)
{
    for (int i = 0; i < 3; ++i)
        for (int g = 0; g < group_count; ++g) out << ',' << x(i, g);
}

int main(int argc, char** argv)
{
    try {
        if (argc != 2) throw std::runtime_error("Usage: sir_deterministic OUTPUT_DIRECTORY");
        const std::filesystem::path output(argv[1]);
        std::filesystem::create_directories(output);
        mio::osir::Model<double> model(1);
        model.parameters.set<mio::osir::TimeInfected<double>>(1. / recovery_rate);
        model.parameters.set<mio::osir::TransmissionProbabilityOnContact<double>>(beta);
        model.parameters.get<mio::osir::ContactPatterns<double>>()
            .get_cont_freq_mat()[0].get_baseline().setConstant(1.);
        if (model.check_constraints()) throw std::runtime_error("Invalid SIR parameters.");

        const Groups x0 = initial_groups();
        const State direct0 = Eigen::Map<const State>(x0.data(), x0.size());
        State augmented0 = State::Zero(12);
        augmented0.head<3>() = x0.rowwise().sum();
        Eigen::Map<Eigen::Matrix3d>(augmented0.data() + 3).setIdentity();
        const DirectLagrangian direct_rhs{model};
        const AggregateOperator augmented_rhs{model};
        const auto direct = integrate(direct_rhs, direct0, output_dt);
        const auto augmented = integrate(augmented_rhs, augmented0, output_dt, false);
        const auto reference = integrate(direct_rhs, direct0, 1. / 64.);
        const auto refined = integrate(direct_rhs, direct0, 1. / 128.);

        std::ofstream trajectory(output / "sir_deterministic_trajectories.csv");
        trajectory << std::setprecision(17) << "time";
        for (const auto* method : {"direct", "reconstructed", "reference", "refined"})
            for (const auto* compartment : {"S", "I", "R"})
                for (int g = 1; g <= group_count; ++g)
                    trajectory << ',' << method << '_' << compartment << "_g" << g;
        for (const auto* compartment : {"S", "I", "R"}) trajectory << ",Z_" << compartment;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) trajectory << ",Phi_" << i << j;
        trajectory << '\n';
        for (size_t k = 0; k < direct.samples.size(); ++k) {
            const Eigen::Map<const Eigen::Matrix3d> phi(augmented.samples[k].data() + 3);
            trajectory << k * output_dt;
            write_groups(trajectory, Eigen::Map<const Groups>(direct.samples[k].data(), 3, group_count));
            write_groups(trajectory, phi * x0);
            write_groups(trajectory, Eigen::Map<const Groups>(reference.samples[k].data(), 3, group_count));
            write_groups(trajectory, Eigen::Map<const Groups>(refined.samples[k].data(), 3, group_count));
            for (int i = 0; i < 3; ++i) trajectory << ',' << augmented.samples[k][i];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) trajectory << ',' << phi(i, j);
            trajectory << '\n';
        }

        std::ofstream convergence(output / "sir_deterministic_convergence.csv");
        convergence << std::setprecision(17) << "dt,direct_error,reconstructed_error\n";
        const Eigen::Map<const Groups> reference_end(reference.samples.back().data(), 3, group_count);
        for (double dt : {2., 1., .5, .25, .125}) {
            const State direct_end = integrate(direct_rhs, direct0, dt).samples.back();
            const State augmented_end = integrate(augmented_rhs, augmented0, dt, false).samples.back();
            const Groups reconstructed_end = Eigen::Map<const Eigen::Matrix3d>(augmented_end.data() + 3) * x0;
            convergence << dt << ','
                        << (Eigen::Map<const Groups>(direct_end.data(), 3, group_count) - reference_end).cwiseAbs().maxCoeff()
                        << ',' << (reconstructed_end - reference_end).cwiseAbs().maxCoeff() << '\n';
        }
        std::ofstream metadata(output / "sir_deterministic_metadata.json");
        metadata << std::setprecision(17)
                 << "{\n  \"beta_per_day\": " << beta << ",\n  \"gamma_per_day\": " << recovery_rate
                 << ",\n  \"end_time_days\": " << end_time << ",\n  \"rk4_step_days\": " << output_dt
                 << ",\n  \"reference_step_days\": " << 1. / 64.
                 << ",\n  \"reference_check_step_days\": " << 1. / 128.
                 << ",\n  \"refined_peak_time_days\": " << refined.peak_time
                 << ",\n  \"refined_peak_infected\": " << refined.peak_infected << "\n}\n";
        if (!trajectory || !convergence || !metadata) throw std::runtime_error("Writing study outputs failed.");
        std::cout << "C++ MEmilio SIR study written to " << output << '\n';
    }
    catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
