#define main paper_driver_main
#include "sir_tau_study.cpp"
#undef main
#include <cassert>

void require(bool condition) { if (!condition) throw std::runtime_error("Age SIR check failed"); }
int main()
{
    for (int groups : {1, 2, 1024, 2048, 4096, 8096, 8192}) {
        for (int ages : {1, 2, 3, 4, 5, 6, 16}) {
            auto x = paper_sir::initial_state(groups, ages);
            require(x.sum() == population && x.minCoeff() >= 0);
            Count infected = 0;
            for (int a = 0; a < ages; ++a) infected += x.row(3 * a + 1).sum();
            require(infected == 10);
            const auto group_totals = x.colwise().sum().eval();
            require(group_totals.maxCoeff() - group_totals.minCoeff() <= 1);
            Count amin = population, amax = 0;
            for (int a = 0; a < ages; ++a) {
                auto n = x.middleRows(3 * a, 3).sum();
                amin = std::min(amin, n); amax = std::max(amax, n);
            }
            require(amax - amin <= 1);
            if (ages == 1) require(x == initial_state(groups, false));
            auto model = paper_sir::model(x);
            State z = x.rowwise().sum();
            double mixed = 0.;
            for (int a = 0; a < ages; ++a) mixed += z[3 * a + 1];
            for (int a = 0; a < ages; ++a) {
                const double expected = .3 * (.5 * mixed / population + .5 * z[3 * a + 1] / x.middleRows(3 * a, 3).sum());
                require(std::abs(model.per_capita_rate(2 * a, z) - expected) < 1e-14);
                auto changed = z; ++changed[3 * ((a + 1) % ages) + 1];
                require(model.per_capita_rate(2 * a, changed) > model.per_capita_rate(2 * a, z));
            }
        }
    }
    // Actual solvers at all six ages; verify age-by-origin margins and history blocks.
    for (int ages = 1; ages <= 6; ++ages) {
        const auto initial = paper_sir::initial_state(8, ages);
        const auto model = paper_sir::model(initial);
        mio::RandomNumberGenerator rng; rng.seed({123u, unsigned(ages)});
        Simulation sim(model, initial, rng); sim.advance(1.);
        auto x = sim.sample_endpoints();
        paper_sir::check_age_margins(initial, x);
        check(initial, x, sim.get_state(), &sim.get_history());
        auto tau = simulate_tau_leaping(model, initial, rng, 0., 1., .125);
        paper_sir::check_age_margins(initial, tau.endpoints);
        check(initial, tau.endpoints, tau.state, &tau.history);
        for (int i = 0; i < 3 * ages; ++i)
            for (int j = 0; j < 3 * ages; ++j)
                if (i / 3 != j / 3) require(sim.get_history()(i,j) == 0 && tau.history(i,j) == 0);
        std::mt19937_64 direct_rng(123); size_t events = 0;
        auto direct = direct_age_sir(model, initial, direct_rng, events, 1.);
        paper_sir::check_age_margins(initial, direct);
    }
    // Independent analytic recovery-only expectation for both exact algorithms.
    Matrix initial = Matrix::Zero(6, 2); initial(1,0)=100; initial(4,1)=100;
    Model decay(6, {{1,2,[](const State&){return 1.;},std::vector<Eigen::Index>{}},
                    {4,5,[](const State&){return 1.;},std::vector<Eigen::Index>{}}});
    double direct_sum=0., history_sum=0.;
    for (unsigned rep=0;rep<64;++rep) {
        std::mt19937_64 drng(rep); size_t events=0;
        auto d=direct_age_sir(decay,initial,drng,events,.7);
        direct_sum += d.row(1).sum()+d.row(4).sum();
        mio::RandomNumberGenerator rng; rng.seed({17,rep});
        Simulation sim(decay,initial,rng); sim.advance(.7);
        auto h=sim.sample_endpoints(); history_sum += h.row(1).sum()+h.row(4).sum();
        paper_sir::check_age_margins(initial,h);
    }
    const double expected=200*std::exp(-.7);
    require(std::abs(direct_sum/64-expected)<6 && std::abs(history_sum/64-expected)<6);
    std::cout << "Age SIR initialization, hazards, solver conservation, and analytic recovery checks passed.\n";
}
