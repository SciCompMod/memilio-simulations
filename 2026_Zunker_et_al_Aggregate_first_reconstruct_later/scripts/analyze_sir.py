#!/usr/bin/env python3
"""Statistics of the SIR studies, read by plot_sir.py and plot_benchmarks.py.

deterministic: reconstruction residuals and RK4 errors (output of build/bin/sir_deterministic in --results).
stochastic: direct CTMC vs. history reconstruction (output of build/bin/sir_stochastic in --results).
tau:        tau leaping vs. direct CTMC (output of build/bin/sir_tau_study accuracy in --results).
null-gaps:  sampling noise of two disjoint direct-CTMC samples (--null-gap-runs, 10,000 runs per method).
Without arguments, all four steps run in this order. The energy test compares endpoints at each
observation time separately; it does not treat independent reconstructions as group-resolved paths.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import chisquare


RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 20260911
JOINT_SAMPLES = 1000
PERMUTATIONS = 499
TIMES = (10, 30, 60, 120)
STEPS = (.0078125, .03125, .125, .25, .5, 1.)
FIELDS = [f"g{g}_{state}" for g in range(1, 11) for state in "SIR"]


def analyze_deterministic(results):
    raw = np.loadtxt(results / "sir_deterministic_trajectories.csv", delimiter=",", skiprows=1)
    direct, reconstructed, reference, refined = [raw[:, 1 + 30 * j:1 + 30 * (j + 1)].reshape(-1, 3, 10) for j in range(4)]
    z, phi = raw[:, 121:124], raw[:, 124:133].reshape(-1, 3, 3)
    steps, direct_errors, reconstructed_errors = np.loadtxt(results / "sir_deterministic_convergence.csv", delimiter=",", skiprows=1).T
    residual = np.abs(direct - reconstructed)
    worst = np.unravel_index(residual.argmax(), residual.shape)
    summary = {
        "matched_step_max_abs_group_residual": float(residual.max()),
        "matched_step_relative_residual_at_worst_entry": float(residual[worst] / abs(direct[worst])),
        "group_total_max_abs_residual": float(np.max(np.abs(reconstructed.sum(axis=1) - direct[0].sum(axis=0)))),
        "aggregate_reconstruction_max_abs_residual": float(np.max(np.abs(reconstructed.sum(axis=2) - z))),
        "operator_column_sum_max_abs_residual": float(np.max(np.abs(phi.sum(axis=1) - 1.0))),
        "minimum_operator_entry": float(phi.min()), "minimum_reconstructed_population": float(reconstructed.min()),
        "direct_max_abs_error_vs_reference": float(np.max(np.abs(direct - reference))),
        "reconstructed_max_abs_error_vs_reference": float(np.max(np.abs(reconstructed - reference))),
        "reference_refinement_max_abs": float(np.max(np.abs(reference - refined))),
        "stepsizes_days": steps.tolist(), "direct_endpoint_max_abs": direct_errors.tolist(),
        "reconstructed_endpoint_max_abs": reconstructed_errors.tolist(),
        "reconstructed_observed_orders": np.log2(reconstructed_errors[:-1] / reconstructed_errors[1:]).tolist(),
    }
    (results / "sir_deterministic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def holm(pvalues):
    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        pvalues[order] * np.arange(len(order), 0, -1)))
    return adjusted


def energy_test(first, second, rng):
    """V-statistic energy distance with label-invariant pooled standardization."""
    pooled = np.vstack((first, second)).astype(float)
    scale = pooled.std(axis=0, ddof=1)
    active = scale > 0
    standardized = (pooled[:, active] - pooled[:, active].mean(axis=0)) / scale[active]
    distances = cdist(standardized, standardized, metric="euclidean")
    n = len(first)
    assert n == len(second)
    weights = np.r_[np.ones(n), -np.ones(n)] / n
    observed = float(-weights @ distances @ weights)
    assert observed >= -1e-10
    reference = []
    for start in range(0, PERMUTATIONS, 50):
        permutations = np.column_stack([
            rng.permutation(weights) for _ in range(min(50, PERMUTATIONS - start))])
        reference.extend(-np.sum(permutations * (distances @ permutations), axis=0))
    reference = np.asarray(reference)
    return {
        "samples_per_method": n,
        "active_coordinates": int(active.sum()),
        "observed_energy": observed,
        "permutation_q05": float(np.quantile(reference, 0.05)),
        "permutation_q95": float(np.quantile(reference, 0.95)),
        "p_raw": float((1 + np.count_nonzero(reference >= observed)) / (PERMUTATIONS + 1)),
    }


def analyze_stochastic(results, joint_samples=JOINT_SAMPLES):
    metadata = json.loads((results / "sir_stochastic_metadata.json").read_text())
    rows = np.genfromtxt(results / "sir_stochastic_endpoints.csv", delimiter=",",
                         names=True, dtype=None, encoding="utf-8")
    conditional = np.genfromtxt(results / "sir_stochastic_conditional.csv", delimiter=",",
                                names=True, dtype=None, encoding="utf-8")
    n = metadata["replicates_per_method"]
    joint_samples = min(joint_samples, n)
    assert len(rows) == 2 * n * 5
    rng = np.random.default_rng(SEED)
    # Choose replicate subsets once, before calculating any statistic, and keep
    # the same subsets at all times. All samples are used for marginal summaries.
    subsets = {method: rng.choice(n, joint_samples, replace=False) for method in ("direct", "history")}
    arrays, joint, means = {}, [], []
    fields = [f"g{g}_{state}" for g in range(1, 11) for state in "SIR"]
    for time in TIMES:
        by_method = {}
        for method in ("direct", "history"):
            selected = rows[(rows["method"] == method) & (rows["time"] == time)]
            selected = np.sort(selected, order="rep")
            assert len(selected) == n
            x = np.column_stack([selected[field] for field in fields]).reshape(n, 10, 3)
            z = np.column_stack([selected[f"Z_{state}"] for state in "SIR"])
            assert np.array_equal(x.sum(axis=1), z)
            assert np.array_equal(x.sum(axis=2), np.tile([100000] + [500] * 9, (n, 1)))
            if method == "history":
                history = np.column_stack([selected[f"H_{i}{j}"] for i in "SIR" for j in "SIR"])
                history = history.reshape(n, 3, 3)
                assert np.array_equal(history.sum(axis=2), z)
                assert np.array_equal(history.sum(axis=1), np.tile([104490, 10, 0], (n, 1)))
            arrays[f"{method}_{time}"] = x
            by_method[method] = x
        first, second = by_method["direct"], by_method["history"]
        se = np.sqrt(first[:, :, 1].var(axis=0, ddof=1) / n +
                     second[:, :, 1].var(axis=0, ddof=1) / n)
        difference = second[:, :, 1].mean(axis=0) - first[:, :, 1].mean(axis=0)
        means.append({"time": time, "I_mean_difference": difference.tolist(),
                      "I_difference_standard_error": se.tolist(),
                      "I_standardized_mean_difference": np.divide(difference, se, out=np.zeros_like(difference), where=se>0).tolist()})
        check = energy_test(first[subsets["direct"]].reshape(joint_samples, 30),
                            second[subsets["history"]].reshape(joint_samples, 30), rng)
        check["time"] = time
        joint.append(check)
        print(f"day {time}: energy permutation p={check['p_raw']:.3f}", flush=True)

    condition_checks = []
    for history in ("H_I", "H_S"):
        selected = conditional[conditional["history"] == history]
        assert np.isclose(selected["exact_probability"].sum(), 1)
        for method in ("history", "eventwise"):
            observed = selected[f"{method}_count"]
            sample_count = int(selected["samples"][0])
            assert observed.sum() == sample_count
            expected = sample_count * selected["exact_probability"]
            statistic, pvalue = chisquare(observed, expected)
            condition_checks.append({"history": history, "method": method,
                                     "samples": sample_count, "statistic": float(statistic),
                                     "p_raw": float(pvalue),
                                     "max_absolute_probability_error": float(np.max(np.abs(
                                         observed / sample_count - selected["exact_probability"])))})
    # One family consists of the four joint tests and the four conditional tests.
    checks = joint + condition_checks
    for check, adjusted in zip(checks, holm([check["p_raw"] for check in checks])):
        check["p_holm_eight_tests"] = float(adjusted)
    summary = {
        "samples_per_method": n, "observation_days": list(TIMES),
        "analysis_seed": SEED, "joint_samples_per_method": joint_samples,
        "permutations": PERMUTATIONS,
        "joint_diagnostic": "Euclidean energy V-statistic on all 30 group-state counts, standardized by pooled coordinate SD; constant coordinates omitted.",
        "permutation_interval": "5th and 95th percentiles of the permutation reference distribution, not a confidence interval.",
        "multiplicity": "Holm adjustment jointly across four energy tests and four conditional multinomial goodness-of-fit tests.",
        "joint_tests": joint, "conditional_tests": condition_checks,
        "group_mean_diagnostics": means,
        "minimum_holm_p": min(check["p_holm_eight_tests"] for check in checks),
        "all_integer_conservation_checks_passed": True,
    }
    aggregate_file = results / "sir_stochastic_aggregate.csv"
    if aggregate_file.exists():
        daily = np.genfromtxt(aggregate_file, delimiter=",", names=True, dtype=None, encoding="utf-8")
        days = np.arange(121)
        assert len(daily) == 2 * n * len(days)
        arrays["aggregate_time"] = days
        for method in ("direct", "history"):
            selected = np.sort(daily[daily["method"] == method], order=["rep", "time"])
            assert np.array_equal(selected["rep"], np.repeat(np.arange(n), len(days)))
            assert np.array_equal(selected["time"], np.tile(days, n))
            counts = np.column_stack([selected[f"Z_{s}"] for s in "SIR"]).reshape(n, len(days), 3)
            assert counts.min() >= 0 and np.all(counts.sum(axis=2) == 104500)
            for time in TIMES:
                assert np.array_equal(counts[:, time, :], arrays[f"{method}_{time}"].sum(axis=1))
            arrays[f"{method}_aggregate_I"] = counts[:, :, 1]
            arrays[f"{method}_aggregate_mean"] = counts.mean(axis=0)
            arrays[f"{method}_aggregate_quantiles"] = np.quantile(counts, [.05, .25, .5, .75, .95], axis=0)
        summary["aggregate_trajectory_statistics"] = "Daily connected aggregate paths; mean and pointwise 5th,25th,50th,75th,95th percentiles across independent runs. These are variability intervals, not confidence intervals for the mean."
    np.savez_compressed(results / "sir_stochastic_plot_data.npz", **arrays)
    (results / "sir_stochastic_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved:", results / "sir_stochastic_analysis.json")


def cdf_gap(first, second):
    """Largest vertical gap of two empirical CDFs, including discrete ties."""
    points = np.unique(np.r_[first, second])
    return float(np.max(np.abs(np.searchsorted(np.sort(first), points, side="right") / len(first)
                               - np.searchsorted(np.sort(second), points, side="right") / len(second))))


def all_gaps(first, second):
    return np.array([cdf_gap(first[:, g, state], second[:, g, state])
                     for g in range(10) for state in range(3)])


def analyze_tau(results, joint_samples=JOINT_SAMPLES):
    exact = np.load(results / "sir_stochastic_plot_data.npz")
    raw = np.genfromtxt(results / "sir_tau_endpoints.csv", names=True, delimiter=",")
    n = len(raw) // (len(STEPS) * len(TIMES))
    assert len(raw) == n * len(STEPS) * len(TIMES)
    assert all(len(exact[f"direct_{time}"]) == n for time in TIMES)
    rng = np.random.default_rng(20260918)
    samples = min(joint_samples, n)
    reference_indices = rng.choice(n, samples, replace=False)
    tau_indices = {tau: rng.choice(n, samples, replace=False) for tau in STEPS}
    fields = [f"g{g}_{state}" for g in range(1, 11) for state in "SIR"]
    arrays, checks, summaries = {}, [], []
    baseline_by_time = {time: float(all_gaps(exact[f"direct_{time}"], exact[f"history_{time}"]).max())
                        for time in TIMES}
    for tau in STEPS:
        gaps_for_tau = []
        for time in TIMES:
            selected = np.sort(raw[(raw["tau"] == tau) & (raw["time"] == time)], order="rep")
            assert len(selected) == n
            assert np.array_equal(selected["rep"], np.arange(n))
            x = np.column_stack([selected[field] for field in fields]).astype(np.int64).reshape(n, 10, 3)
            history = np.column_stack([selected[f"H_{i}{j}"] for i in "SIR" for j in "SIR"])
            history = history.astype(np.int64).reshape(n, 3, 3)
            z = np.column_stack([selected[f"Z_{state}"] for state in "SIR"]).astype(np.int64)
            assert x.min() >= 0 and history.min() >= 0
            assert np.array_equal(x.sum(axis=1), z)
            assert np.array_equal(x.sum(axis=2), np.tile([100000] + [500] * 9, (n, 1)))
            assert np.array_equal(history.sum(axis=2), z)
            assert np.array_equal(history.sum(axis=1), np.tile([104490, 10, 0], (n, 1)))
            arrays[f"tau_{tau:g}_{time}"] = x
            reference = exact[f"direct_{time}"]
            gaps = all_gaps(reference, x)
            gaps_for_tau.append(gaps)
            energy = energy_test(reference[reference_indices].reshape(samples, 30),
                                 x[tau_indices[tau]].reshape(samples, 30), rng)
            difference = x[:, :, 1].mean(axis=0) - reference[:, :, 1].mean(axis=0)
            se = np.sqrt(x[:, :, 1].var(axis=0, ddof=1) / n
                         + reference[:, :, 1].var(axis=0, ddof=1) / n)
            checks.append({"tau": tau, "time": time, "cdf_gaps": gaps.tolist(),
                           "max_cdf_gap": float(gaps.max()), "I_mean_difference": difference.tolist(),
                           "I_mean_difference_standard_error": se.tolist(), **energy})
            print(f"tau={tau:g} day={time}: max CDF gap={gaps.max():.4f}, energy p={energy['p_raw']:.3f}",
                  flush=True)
        values = np.array(gaps_for_tau)
        t_index, component = np.unravel_index(values.argmax(), values.shape)
        summaries.append({"tau": tau, "max_cdf_gap": float(values.max()),
                          "worst_time": TIMES[t_index], "worst_group": int(component // 3 + 1),
                          "worst_state": "SIR"[component % 3]})
    for check, adjusted in zip(checks, holm([c["p_raw"] for c in checks])):
        check["p_holm"] = float(adjusted)

    summary = {
        "analysis_seed": 20260918, "joint_samples_per_method": samples, "permutations": PERMUTATIONS,
        "samples_per_tau_and_time": n, "steps_days": list(STEPS), "observation_days": list(TIMES),
        "accuracy": summaries, "checks": checks,
        "exact_vs_exact_max_cdf_gap": max(baseline_by_time.values()),
        "exact_vs_exact_by_time": baseline_by_time,
        "cdf_metric": "Maximum vertical empirical-CDF gap over the 30 separate counts and four observation times; not a joint-distribution metric.",
        "baseline": f"Observed exact history-vs-direct discrepancy with the same {n} samples; not a confidence bound.",
        "joint_test": f"30-dimensional energy permutation test; {samples} samples/method, {PERMUTATIONS} permutations, Holm correction over these24 tau/time comparisons.",
        "all_conservation_checks_passed": True,
    }
    direct_file = results / "sir_tau_direct_endpoints.csv"
    if direct_file.exists():
        direct = np.genfromtxt(direct_file, names=True, delimiter=",")
        assert len(direct) == n * len(STEPS) * len(TIMES)
        direct_accuracy, matched_accuracy = [], []
        for tau in STEPS:
            direct_gaps, matched_gaps = [], []
            for time in TIMES:
                selected = np.sort(direct[(direct["tau"] == tau) & (direct["time"] == time)], order="rep")
                assert np.array_equal(selected["rep"], np.arange(n))
                x = np.column_stack([selected[field] for field in fields]).astype(np.int64).reshape(n, 10, 3)
                z = np.column_stack([selected[f"Z_{s}"] for s in "SIR"]).astype(np.int64)
                assert x.min() >= 0 and np.array_equal(x.sum(axis=1), z)
                assert np.array_equal(x.sum(axis=2), np.tile([100000] + [500] * 9, (n, 1)))
                arrays[f"tau_direct_{tau:g}_{time}"] = x
                direct_gaps.append(all_gaps(exact[f"direct_{time}"], x))
                matched_gaps.append(all_gaps(arrays[f"tau_{tau:g}_{time}"], x))
            direct_accuracy.append({"tau": tau, "max_cdf_gap": float(np.max(direct_gaps))})
            matched_accuracy.append({"tau": tau, "max_cdf_gap": float(np.max(matched_gaps))})
        summary["direct_accuracy"] = direct_accuracy
        summary["direct_vs_history_tau"] = matched_accuracy

    daily_file = results / "sir_tau_aggregate.csv"
    if daily_file.exists():
        # Stream the potentially large file; only retain infected-count paths.
        days = np.arange(121)
        arrays["aggregate_time"] = days
        seen = {}
        for method in ("tau_history", "tau_direct"):
            for tau in STEPS:
                key = f"{method}_{tau:g}_aggregate_I"
                arrays[key] = np.zeros((n, len(days)), dtype=np.int64)
                seen[key] = np.zeros((n, len(days)), dtype=bool)
        with daily_file.open() as file:
            for row in csv.DictReader(file):
                method, tau, rep, day = row["method"], float(row["tau"]), int(row["rep"]), int(row["time"])
                z = [int(row[f"Z_{state}"]) for state in "SIR"]
                assert min(z) >= 0 and sum(z) == 104500
                key = f"{method}_{tau:g}_aggregate_I"
                assert not seen[key][rep, day]
                seen[key][rep, day] = True
                arrays[key][rep, day] = z[1]
        for key, present in seen.items():
            assert present.all(), f"Missing aggregate observations for {key}"
            values = arrays[key]
            arrays[key.replace("_I", "_mean_I")] = values.mean(axis=0)
            arrays[key.replace("_I", "_quantiles_I")] = np.quantile(values, [.05, .25, .5, .75, .95], axis=0)
        for method in ("tau_history", "tau_direct"):
            for tau in STEPS:
                endpoint_prefix = "tau" if method == "tau_history" else method
                for time in TIMES:
                    assert np.array_equal(arrays[f"{method}_{tau:g}_aggregate_I"][:, time],
                                          arrays[f"{endpoint_prefix}_{tau:g}_{time}"][:, :, 1].sum(axis=1))
        summary["aggregate_trajectory_statistics"] = "Mean and pointwise50% and90% central variability intervals of daily connected aggregate paths; not confidence intervals for the mean. Direct group tau has connected group paths; separately reconstructed history endpoints do not."
    np.savez_compressed(results / "sir_tau_plot_data.npz", **arrays)
    (results / "sir_tau_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"accuracy": summaries, "baseline": summary["exact_vs_exact_max_cdf_gap"]}, indent=2))


def analyze_null_gaps(runs, output, sizes=(500, 1000, 2500, 5000), draws=200):
    """Max. CDF gap over 30 group counts and the observation days: two disjoint direct samples
    (sampling noise) and history vs. direct, for several sample sizes."""
    rows = np.genfromtxt(runs / "sir_stochastic_endpoints.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    data = {}
    for method in ("direct", "history"):
        per_day = []
        for day in TIMES:
            selected = np.sort(rows[(rows["method"] == method) & (rows["time"] == day)], order="rep")
            per_day.append(np.column_stack([selected[f] for f in FIELDS]))
        data[method] = np.stack(per_day)  # day, run, count

    def max_gap(first, second):
        return max(cdf_gap(first[d, :, k], second[d, :, k]) for d in range(first.shape[0]) for k in range(first.shape[2]))

    pool = data["direct"].shape[1]
    if any(2 * n > pool for n in sizes):
        raise ValueError("Each sample size needs two disjoint direct samples from the pool.")
    rng = np.random.default_rng(20261016)
    report = dict(metric="Max. empirical-CDF gap over 30 group counts and days 10, 30, 60, 120",
                  pool_runs_per_method=pool, draws=draws, sizes={})
    for n in sizes:
        null, history = [], []
        for _ in range(draws):
            # Direct vs direct: two disjoint random samples of the direct pool.
            order = rng.permutation(pool)
            null.append(max_gap(data["direct"][:, order[:n]], data["direct"][:, order[n:2 * n]]))
            # History vs direct: a direct sample and an independent history sample of the same size.
            history.append(max_gap(data["direct"][:, rng.permutation(pool)[:n]], data["history"][:, rng.permutation(pool)[:n]]))
        null, history = np.array(null), np.array(history)
        report["sizes"][str(n)] = dict(
            direct_vs_direct=null.tolist(), history_vs_direct=history.tolist(),
            null_quantiles={q: float(np.quantile(null, float(q))) for q in ("0.05", "0.5", "0.95")},
            history_quantiles={q: float(np.quantile(history, float(q))) for q in ("0.05", "0.5", "0.95")})
        print(f"n={n}: direct vs direct median {np.median(null):.4f}, history vs direct median {np.median(history):.4f}", flush=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    print("Saved:", output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", help="deterministic, stochastic, tau and/or null-gaps (default: all)")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--null-gap-runs", type=Path, default=RESULTS / "sir_stochastic_10000")
    args = parser.parse_args()
    steps = args.steps or ["deterministic", "stochastic", "tau", "null-gaps"]
    if set(steps) - {"deterministic", "stochastic", "tau", "null-gaps"}:
        parser.error("Steps are deterministic, stochastic, tau and null-gaps.")
    if "deterministic" in steps:
        analyze_deterministic(args.results)
    if "stochastic" in steps:
        analyze_stochastic(args.results)
    if "tau" in steps:
        analyze_tau(args.results)
    if "null-gaps" in steps:
        analyze_null_gaps(args.null_gap_runs, args.results / "sir_null_gaps.json")
