#!/usr/bin/env python3
"""Convert flow-paper Google Benchmark JSON output to plotting CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


TIME_TO_MS = {
    "ns": 1e-6,
    "us": 1e-3,
    "ms": 1.0,
    "s": 1e3,
}
MODEL_ORDER = {"SEIR": 0, "SECIR": 1, "SECIRTS": 2}


def secir_transition_preference(
    age_groups: int, selection_order: str, tracked_transition_pool: int
) -> list[tuple[int, int]]:
    if tracked_transition_pool % age_groups != 0:
        raise ValueError(
            f"SECIR transition pool {tracked_transition_pool} is not divisible by "
            f"{age_groups} age groups"
        )
    transition_kinds = range(tracked_transition_pool // age_groups)
    infections = [(group, 0) for group in range(age_groups)]
    remaining = [
        (group, kind)
        for group in range(age_groups)
        for kind in transition_kinds
        if kind != 0
    ]
    if selection_order == "group_wise":
        return [
            (group, kind)
            for group in range(age_groups)
            for kind in transition_kinds
        ]
    if selection_order == "infection_first":
        return infections + remaining
    if selection_order == "other_first":
        return remaining + infections
    raise ValueError(f"Unknown SECIR transition selection order {selection_order!r}")


def secir_selection_signature(
    age_groups: int,
    selection_order: str,
    tracked_transitions: int,
    tracked_transition_pool: int,
) -> tuple[tuple[int, int], ...]:
    preference = secir_transition_preference(
        age_groups, selection_order, tracked_transition_pool
    )
    if not 0 <= tracked_transitions <= len(preference):
        raise ValueError(
            f"Invalid SECIR transition count {tracked_transitions} for {age_groups} age groups"
        )
    return tuple(sorted(preference[:tracked_transitions]))


def resolve_json(path: Path) -> Path:
    if path.is_dir():
        candidates = [
            path / "runtime_google_all.json",
            path / "runtime_google_publication.json",
            path / "runtime_google_core.json",
            path / "runtime_google_implementation.json",
            path / "runtime_google_naive_auxiliary.json",
            path / "runtime_google_rate_reuse.json",
            path / "runtime_google_direct.json",
        ]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[-1])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def parse_name(run_name: str) -> dict[str, object] | None:
    parts = run_name.split("/")
    if len(parts) < 4 or parts[0] not in {
        "flow_paper",
        "flow_paper_core",
        "flow_paper_implementation",
        "flow_paper_rate_reuse",
    }:
        return None

    model = parts[1]
    age_groups = int(parts[2])
    if parts[0] == "flow_paper_rate_reuse" and len(parts) == 4 and parts[3] in {
        "compartment_cached",
        "compartment_equation_wise",
        "flow",
    }:
        return {
            "category": "rate_reuse",
            "model": model,
            "age_groups": age_groups,
            "method": parts[3],
            "parameterization": "",
            "selection_order": "",
            "tracked_transitions": -1,
        }
    if (
        parts[0] == "flow_paper_implementation"
        and len(parts) == 5
        and parts[3] in {"times", "rates"}
        and parts[4] in {"compartment_cached", "compartment_equation_wise", "flow"}
    ):
        return {
            "category": "implementation",
            "model": model,
            "age_groups": age_groups,
            "method": parts[4],
            "parameterization": parts[3],
            "selection_order": "",
            "tracked_transitions": -1,
        }
    if parts[0] == "flow_paper_core" and len(parts) == 4 and parts[3] in {
        "flow_primary",
        "auxiliary_full",
        "flow_complete",
        "flow_final",
        "auxiliary_final",
    }:
        return {
            "category": "primary_state",
            "model": model,
            "age_groups": age_groups,
            "method": parts[3],
            "parameterization": "",
            "selection_order": "",
            "tracked_transitions": -1,
        }
    if len(parts) == 4 and parts[3] in {"compartment", "flow"}:
        return {
            "category": "direct",
            "model": model,
            "age_groups": age_groups,
            "method": parts[3],
            "parameterization": "",
            "selection_order": "",
            "tracked_transitions": -1,
        }
    if len(parts) == 5 and parts[3] == "auxiliary_reuse":
        return {
            "category": "auxiliary_reuse",
            "model": model,
            "age_groups": age_groups,
            "method": "auxiliary_reuse",
            "parameterization": "",
            "selection_order": "",
            "tracked_transitions": int(parts[4]),
        }
    if len(parts) == 6 and parts[3] == "auxiliary_recomputed":
        return {
            "category": "auxiliary_recomputed",
            "model": model,
            "age_groups": age_groups,
            "method": "auxiliary_recomputed",
            "parameterization": "",
            "selection_order": parts[4],
            "tracked_transitions": int(parts[5]),
        }
    return None


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return (1.0 - weight) * ordered[lower] + weight * ordered[upper]


def read_job(path: Path) -> list[dict[str, object]]:
    with path.open() as handle:
        document = json.load(handle)

    iteration_cpu_times: dict[str, list[float]] = {}
    iteration_counts: dict[str, list[int]] = {}
    for benchmark in document["benchmarks"]:
        if benchmark.get("run_type") != "iteration" or parse_name(benchmark["run_name"]) is None:
            continue
        unit = benchmark["time_unit"]
        if unit not in TIME_TO_MS:
            raise ValueError(f"Unsupported time unit {unit!r} in {path}")
        iteration_cpu_times.setdefault(benchmark["run_name"], []).append(
            float(benchmark["cpu_time"]) * TIME_TO_MS[unit]
        )
        iteration_counts.setdefault(benchmark["run_name"], []).append(int(benchmark["iterations"]))

    rows: list[dict[str, object]] = []
    for benchmark in document["benchmarks"]:
        if benchmark.get("run_type") != "aggregate" or benchmark.get("aggregate_name") != "median":
            continue
        parsed = parse_name(benchmark["run_name"])
        if parsed is None:
            continue
        unit = benchmark["time_unit"]
        if unit not in TIME_TO_MS:
            raise ValueError(f"Unsupported time unit {unit!r} in {path}")
        iteration_times = iteration_cpu_times.get(benchmark["run_name"], [])
        if not iteration_times:
            raise ValueError(f"No iteration times found for {benchmark['run_name']} in {path}")
        rows.append(
            {
                "run_id": path.parent.name,
                **parsed,
                "median_cpu_ms": float(benchmark["cpu_time"]) * TIME_TO_MS[unit],
                "median_real_ms": float(benchmark["real_time"]) * TIME_TO_MS[unit],
                "cpu_q10_ms": quantile(iteration_times, 0.1),
                "cpu_q90_ms": quantile(iteration_times, 0.9),
                "median_iterations_per_repetition": statistics.median(iteration_counts[benchmark["run_name"]]),
                "compartment_dim": int(benchmark["N_C"]),
                "flow_dim": int(benchmark["N_T"]),
                "tracked_transition_pool": int(benchmark.get("tracked_transition_pool", benchmark["N_T"])),
                "integrated_dim": int(benchmark.get("integrated_dim", 0)),
                "max_abs_difference": float(benchmark.get("max_abs_difference", 0.0)),
                "max_population_fraction": float(benchmark.get("max_population_fraction", 0.0)),
                "time_points": int(benchmark.get("time_points", 0)),
                "repetitions": int(benchmark["repetitions"]),
            }
        )
    if not rows:
        raise ValueError(f"No flow-paper median aggregates found in {path}")
    for row in rows:
        if row["model"] != "SECIR":
            continue
        age_groups = int(row["age_groups"])
        compartment_dim = int(row["compartment_dim"])
        flow_dim = int(row["flow_dim"])
        if compartment_dim != 8 * age_groups or flow_dim != 10 * age_groups:
            raise ValueError(
                f"{path} contains SECIR benchmark dimensions "
                f"N_C={compartment_dim} and N_T={flow_dim} for {age_groups} age groups. "
                "Only results from the reduced 8-compartment and 10-transition "
                "SECIR model can be aggregated for this paper."
            )
    return rows


def ensure_equal(rows: list[dict[str, object]], field: str) -> object:
    values = {row[field] for row in rows}
    if len(values) != 1:
        raise ValueError(f"Inconsistent {field}: {sorted(values)}")
    return values.pop()


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows generated for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def config_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        row["category"],
        row["model"],
        row["age_groups"],
        row["method"],
        row["parameterization"],
        row["selection_order"],
        row["tracked_transitions"],
    )


def aggregate_configurations(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(config_key(row), []).append(row)

    output: list[dict[str, object]] = []
    for key, group in grouped.items():
        cpu_values = [float(row["median_cpu_ms"]) for row in group]
        real_values = [float(row["median_real_ms"]) for row in group]
        q10_values = [float(row["cpu_q10_ms"]) for row in group]
        q90_values = [float(row["cpu_q90_ms"]) for row in group]
        category, model, age_groups, method, parameterization, selection_order, tracked_transitions = key
        output.append(
            {
                "category": category,
                "model": model,
                "age_groups": age_groups,
                "method": method,
                "parameterization": parameterization,
                "selection_order": selection_order,
                "tracked_transitions": tracked_transitions,
                "compartment_dim": ensure_equal(group, "compartment_dim"),
                "flow_dim": ensure_equal(group, "flow_dim"),
                "tracked_transition_pool": ensure_equal(group, "tracked_transition_pool"),
                "integrated_dim": ensure_equal(group, "integrated_dim"),
                "max_abs_difference": ensure_equal(group, "max_abs_difference"),
                "max_population_fraction": ensure_equal(group, "max_population_fraction"),
                "median_cpu_ms": statistics.median(cpu_values),
                "median_real_ms": statistics.median(real_values),
                "median_cpu_run_min_ms": min(cpu_values),
                "median_cpu_run_max_ms": max(cpu_values),
                "cpu_q10_ms": statistics.median(q10_values),
                "cpu_q90_ms": statistics.median(q90_values),
                "time_points": ensure_equal(group, "time_points"),
                "repetitions": ensure_equal(group, "repetitions"),
                "median_iterations_per_repetition": statistics.median(
                    float(row["median_iterations_per_repetition"]) for row in group
                ),
                "independent_runs": len(group),
                "run_ids": "|".join(sorted(str(row["run_id"]) for row in group)),
            }
        )
    return sorted(
        output,
        key=lambda row: (
            MODEL_ORDER.get(str(row["model"]), 99),
            int(row["age_groups"]),
            str(row["category"]),
            str(row["parameterization"]),
            str(row["selection_order"]),
            int(row["tracked_transitions"]),
            str(row["method"]),
        ),
    )


def lookup(
    configurations: list[dict[str, object]],
    category: str,
    model: str,
    age_groups: int,
    method: str | None = None,
    parameterization: str | None = None,
) -> list[dict[str, object]]:
    return [
        row
        for row in configurations
        if row["category"] == category
        and row["model"] == model
        and int(row["age_groups"]) == age_groups
        and (method is None or row["method"] == method)
        and (parameterization is None or row["parameterization"] == parameterization)
    ]


def one(rows: list[dict[str, object]], description: str) -> dict[str, object]:
    if len(rows) != 1:
        raise ValueError(f"Expected one {description}, found {len(rows)}")
    return rows[0]


def make_direct_run_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    direct_rows = [row for row in rows if row["category"] == "direct"]
    run_ids = sorted({str(row["run_id"]) for row in direct_rows})
    for run_id in run_ids:
        run_rows = [row for row in direct_rows if row["run_id"] == run_id]
        for model in MODEL_ORDER:
            for age_groups in range(1, 7):
                compartment = one(
                    [
                        row
                        for row in run_rows
                        if row["model"] == model
                        and int(row["age_groups"]) == age_groups
                        and row["method"] == "compartment"
                    ],
                    f"direct compartment benchmark for {run_id}/{model}/{age_groups}",
                )
                flow = one(
                    [
                        row
                        for row in run_rows
                        if row["model"] == model
                        and int(row["age_groups"]) == age_groups
                        and row["method"] == "flow"
                    ],
                    f"direct flow benchmark for {run_id}/{model}/{age_groups}",
                )
                compartment_ms = float(compartment["median_cpu_ms"])
                flow_ms = float(flow["median_cpu_ms"])
                ratio = flow_ms / compartment_ms
                output.append(
                    {
                        "run_id": run_id,
                        "model": model,
                        "age_groups": age_groups,
                        "compartment_median_ms": compartment_ms,
                        "flow_median_ms": flow_ms,
                        "runtime_ratio_median": ratio,
                        "overhead_pct": 100.0 * (ratio - 1.0),
                        "repetitions": compartment["repetitions"],
                    }
                )
    return output


def make_direct_rows(
    configurations: list[dict[str, object]], run_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        for age_groups in range(1, 7):
            compartment = one(
                lookup(configurations, "direct", model, age_groups, "compartment"),
                f"direct compartment benchmark for {model}/{age_groups}",
            )
            flow = one(
                lookup(configurations, "direct", model, age_groups, "flow"),
                f"direct flow benchmark for {model}/{age_groups}",
            )
            compartment_ms = float(compartment["median_cpu_ms"])
            flow_ms = float(flow["median_cpu_ms"])
            configuration_runs = [
                row
                for row in run_rows
                if row["model"] == model and int(row["age_groups"]) == age_groups
            ]
            ratios = [float(row["runtime_ratio_median"]) for row in configuration_runs]
            if len(ratios) != int(compartment["independent_runs"]):
                raise ValueError(f"Incomplete direct run ratios for {model}/{age_groups}")
            ratio = statistics.median(ratios)
            output.append(
                {
                    "model": model,
                    "age_groups": age_groups,
                    "compartment_dim": compartment["compartment_dim"],
                    "flow_dim": compartment["flow_dim"],
                    "compartment_median_ms": compartment_ms,
                    "flow_median_ms": flow_ms,
                    "runtime_ratio_median": ratio,
                    "runtime_ratio_run_q25": quantile(ratios, 0.25),
                    "runtime_ratio_run_q75": quantile(ratios, 0.75),
                    "runtime_ratio_median_run_min": min(ratios),
                    "runtime_ratio_median_run_max": max(ratios),
                    "overhead_pct": 100.0 * (ratio - 1.0),
                    "flow_to_compartment_dim_ratio": float(compartment["flow_dim"])
                    / float(compartment["compartment_dim"]),
                    "max_abs_difference": compartment["max_abs_difference"],
                    "max_population_fraction": compartment["max_population_fraction"],
                    "time_points": compartment["time_points"],
                    "repetitions": compartment["repetitions"],
                    "independent_runs": compartment["independent_runs"],
                    "run_ids": compartment["run_ids"],
                    "compartment_median_run_min": compartment["median_cpu_run_min_ms"],
                    "compartment_median_run_max": compartment["median_cpu_run_max_ms"],
                    "flow_median_run_min": flow["median_cpu_run_min_ms"],
                    "flow_median_run_max": flow["median_cpu_run_max_ms"],
                    "compartment_q10_ms": compartment["cpu_q10_ms"],
                    "compartment_q90_ms": compartment["cpu_q90_ms"],
                    "flow_q10_ms": flow["cpu_q10_ms"],
                    "flow_q90_ms": flow["cpu_q90_ms"],
                }
            )
    return output


def make_auxiliary_run_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    relevant_rows = [row for row in rows if row["category"] in {"direct", "auxiliary_reuse"}]
    run_ids = sorted({str(row["run_id"]) for row in relevant_rows})
    for run_id in run_ids:
        run_rows = [row for row in relevant_rows if row["run_id"] == run_id]
        for model in MODEL_ORDER:
            for age_groups in [1, 3, 6]:
                flow = one(
                    [
                        row
                        for row in run_rows
                        if row["category"] == "direct"
                        and row["model"] == model
                        and int(row["age_groups"]) == age_groups
                        and row["method"] == "flow"
                    ],
                    f"auxiliary flow reference for {run_id}/{model}/{age_groups}",
                )
                flow_ms = float(flow["median_cpu_ms"])
                output.append(
                    {
                        "run_id": run_id,
                        "model": model,
                        "age_groups": age_groups,
                        "method": "Flow based",
                        "tracked_transitions": flow["flow_dim"],
                        "integrated_dim": flow["flow_dim"],
                        "median_ms": flow_ms,
                        "runtime_ratio_median": 1.0,
                        "repetitions": flow["repetitions"],
                    }
                )
                auxiliary_rows = sorted(
                    [
                        row
                        for row in run_rows
                        if row["category"] == "auxiliary_reuse"
                        and row["model"] == model
                        and int(row["age_groups"]) == age_groups
                    ],
                    key=lambda row: int(row["tracked_transitions"]),
                )
                for auxiliary in auxiliary_rows:
                    auxiliary_ms = float(auxiliary["median_cpu_ms"])
                    output.append(
                        {
                            "run_id": run_id,
                            "model": model,
                            "age_groups": age_groups,
                            "method": "Auxiliary ODE",
                            "tracked_transitions": auxiliary["tracked_transitions"],
                            "integrated_dim": auxiliary["integrated_dim"],
                            "median_ms": auxiliary_ms,
                            "runtime_ratio_median": auxiliary_ms / flow_ms,
                            "repetitions": auxiliary["repetitions"],
                        }
                    )
    return output


def make_auxiliary_rows(
    configurations: list[dict[str, object]], run_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        for age_groups in [1, 3, 6]:
            flow = one(
                lookup(configurations, "direct", model, age_groups, "flow"),
                f"flow reference for {model}/{age_groups}",
            )
            flow_ms = float(flow["median_cpu_ms"])
            common = {
                "model": model,
                "age_groups": age_groups,
                "compartment_dim": flow["compartment_dim"],
                "flow_dim": flow["flow_dim"],
                "repetitions": flow["repetitions"],
                "ratio_reference": "Flow based",
                "baseline_median_ms": flow_ms,
                "independent_runs": flow["independent_runs"],
                "run_ids": flow["run_ids"],
            }
            output.append(
                {
                    **common,
                    "method": "Flow based",
                    "tracked_transitions": flow["flow_dim"],
                    "integrated_dim": flow["flow_dim"],
                    "median_ms": flow_ms,
                    "runtime_ratio_median": 1.0,
                    "runtime_ratio_run_q25": 1.0,
                    "runtime_ratio_run_q75": 1.0,
                    "runtime_ratio_run_min": 1.0,
                    "runtime_ratio_run_max": 1.0,
                }
            )
            for auxiliary in lookup(configurations, "auxiliary_reuse", model, age_groups):
                auxiliary_ms = float(auxiliary["median_cpu_ms"])
                tracked_transitions = int(auxiliary["tracked_transitions"])
                method_run_rows = [
                    row
                    for row in run_rows
                    if row["model"] == model
                    and int(row["age_groups"]) == age_groups
                    and row["method"] == "Auxiliary ODE"
                    and int(row["tracked_transitions"]) == tracked_transitions
                ]
                ratios = [float(row["runtime_ratio_median"]) for row in method_run_rows]
                if len(ratios) != int(auxiliary["independent_runs"]):
                    raise ValueError(
                        f"Incomplete auxiliary run ratios for {model}/{age_groups}/{tracked_transitions}"
                    )
                output.append(
                    {
                        **common,
                        "method": "Auxiliary ODE",
                        "tracked_transitions": tracked_transitions,
                        "integrated_dim": auxiliary["integrated_dim"],
                        "median_ms": auxiliary_ms,
                        "runtime_ratio_median": statistics.median(ratios),
                        "runtime_ratio_run_q25": quantile(ratios, 0.25),
                        "runtime_ratio_run_q75": quantile(ratios, 0.75),
                        "runtime_ratio_run_min": min(ratios),
                        "runtime_ratio_run_max": max(ratios),
                    }
                )
    return output


def make_recomputed_auxiliary_run_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    relevant_rows = [row for row in rows if row["category"] in {"direct", "auxiliary_recomputed"}]
    run_ids = sorted({str(row["run_id"]) for row in relevant_rows})
    model = "SECIR"
    for run_id in run_ids:
        run_rows = [row for row in relevant_rows if row["run_id"] == run_id]
        for age_groups in [1, 3, 6]:
            flow = one(
                [
                    row
                    for row in run_rows
                    if row["category"] == "direct"
                    and row["model"] == model
                    and int(row["age_groups"]) == age_groups
                    and row["method"] == "flow"
                ],
                f"recomputed auxiliary flow reference for {run_id}/{model}/{age_groups}",
            )
            flow_ms = float(flow["median_cpu_ms"])
            auxiliary_rows = [
                row
                for row in run_rows
                if row["category"] == "auxiliary_recomputed"
                and row["model"] == model
                and int(row["age_groups"]) == age_groups
            ]
            times_by_selection: dict[tuple[tuple[int, int], ...], list[float]] = {}
            for auxiliary in auxiliary_rows:
                signature = secir_selection_signature(
                    age_groups,
                    str(auxiliary["selection_order"]),
                    int(auxiliary["tracked_transitions"]),
                    int(auxiliary["tracked_transition_pool"]),
                )
                times_by_selection.setdefault(signature, []).append(float(auxiliary["median_cpu_ms"]))

            for auxiliary in auxiliary_rows:
                signature = secir_selection_signature(
                    age_groups,
                    str(auxiliary["selection_order"]),
                    int(auxiliary["tracked_transitions"]),
                    int(auxiliary["tracked_transition_pool"]),
                )
                auxiliary_ms = statistics.median(times_by_selection[signature])
                output.append(
                    {
                        "run_id": run_id,
                        "model": model,
                        "age_groups": age_groups,
                        "selection_order": auxiliary["selection_order"],
                        "tracked_transitions": auxiliary["tracked_transitions"],
                        "tracked_transition_pool": auxiliary["tracked_transition_pool"],
                        "median_ms": auxiliary_ms,
                        "runtime_ratio_median": auxiliary_ms / flow_ms,
                        "repetitions": auxiliary["repetitions"],
                    }
                )
    return output


def make_recomputed_auxiliary_rows(
    configurations: list[dict[str, object]], run_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    model = "SECIR"
    for age_groups in [1, 3, 6]:
        flow = one(
            lookup(configurations, "direct", model, age_groups, "flow"),
            f"flow reference for recomputed SECIR/{age_groups}",
        )
        flow_ms = float(flow["median_cpu_ms"])
        for auxiliary in lookup(configurations, "auxiliary_recomputed", model, age_groups):
            auxiliary_ms = float(auxiliary["median_cpu_ms"])
            tracked_transitions = int(auxiliary["tracked_transitions"])
            selection_order = str(auxiliary["selection_order"])
            method_run_rows = [
                row
                for row in run_rows
                if row["model"] == model
                and int(row["age_groups"]) == age_groups
                and row["selection_order"] == selection_order
                and int(row["tracked_transitions"]) == tracked_transitions
            ]
            ratios = [float(row["runtime_ratio_median"]) for row in method_run_rows]
            if len(ratios) != int(auxiliary["independent_runs"]):
                raise ValueError(
                    f"Incomplete recomputed auxiliary run ratios for "
                    f"{model}/{age_groups}/{selection_order}/{tracked_transitions}"
                )
            output.append(
                {
                    "model": model,
                    "age_groups": age_groups,
                    "method": "Recomputed auxiliary",
                    "selection_order": selection_order,
                    "tracked_transitions": tracked_transitions,
                    "tracked_transition_pool": auxiliary["tracked_transition_pool"],
                    "integrated_dim": auxiliary["integrated_dim"],
                    "compartment_dim": auxiliary["compartment_dim"],
                    "flow_dim": auxiliary["flow_dim"],
                    "median_ms": auxiliary_ms,
                    "repetitions": auxiliary["repetitions"],
                    "baseline_median_ms": flow_ms,
                    "runtime_ratio_median": statistics.median(ratios),
                    "runtime_ratio_run_q25": quantile(ratios, 0.25),
                    "runtime_ratio_run_q75": quantile(ratios, 0.75),
                    "runtime_ratio_run_min": min(ratios),
                    "runtime_ratio_run_max": max(ratios),
                    "independent_runs": auxiliary["independent_runs"],
                    "run_ids": auxiliary["run_ids"],
                }
            )
    return output


def make_primary_state_rows(configurations: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODEL_ORDER:
        for age_groups in [1, 3, 6]:
            flow = one(
                lookup(configurations, "primary_state", model, age_groups, "flow_primary"),
                f"primary flow benchmark for {model}/{age_groups}",
            )
            auxiliary = one(
                lookup(configurations, "primary_state", model, age_groups, "auxiliary_full"),
                f"full auxiliary benchmark for {model}/{age_groups}",
            )
            flow_final = one(
                lookup(configurations, "primary_state", model, age_groups, "flow_final"),
                f"final-state flow benchmark for {model}/{age_groups}",
            )
            auxiliary_final = one(
                lookup(configurations, "primary_state", model, age_groups, "auxiliary_final"),
                f"final-state auxiliary benchmark for {model}/{age_groups}",
            )
            flow_complete = one(
                lookup(configurations, "primary_state", model, age_groups, "flow_complete"),
                f"complete-output flow benchmark for {model}/{age_groups}",
            )
            flow_ms = float(flow["median_cpu_ms"])
            auxiliary_ms = float(auxiliary["median_cpu_ms"])
            flow_complete_ms = float(flow_complete["median_cpu_ms"])
            flow_final_ms = float(flow_final["median_cpu_ms"])
            auxiliary_final_ms = float(auxiliary_final["median_cpu_ms"])
            output.append(
                {
                    "model": model,
                    "age_groups": age_groups,
                    "compartment_dim": flow["compartment_dim"],
                    "flow_dim": flow["flow_dim"],
                    "flow_integrated_dim": flow["integrated_dim"],
                    "auxiliary_integrated_dim": auxiliary["integrated_dim"],
                    "flow_median_ms": flow_ms,
                    "auxiliary_median_ms": auxiliary_ms,
                    "flow_to_auxiliary_runtime_ratio": flow_ms / auxiliary_ms,
                    "flow_runtime_difference_pct": 100.0 * (flow_ms / auxiliary_ms - 1.0),
                    "flow_complete_median_ms": flow_complete_ms,
                    "flow_to_auxiliary_complete_runtime_ratio": flow_complete_ms / auxiliary_ms,
                    "flow_complete_runtime_difference_pct": 100.0 * (flow_complete_ms / auxiliary_ms - 1.0),
                    "flow_final_median_ms": flow_final_ms,
                    "auxiliary_final_median_ms": auxiliary_final_ms,
                    "flow_to_auxiliary_final_runtime_ratio": flow_final_ms / auxiliary_final_ms,
                    "flow_final_runtime_difference_pct": 100.0 * (flow_final_ms / auxiliary_final_ms - 1.0),
                    "repetitions": flow["repetitions"],
                    "independent_runs": flow["independent_runs"],
                    "run_ids": flow["run_ids"],
                }
            )
    return output


def make_rate_reuse_run_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    rate_reuse_rows = [row for row in rows if row["category"] == "rate_reuse"]
    run_ids = sorted({str(row["run_id"]) for row in rate_reuse_rows})
    methods = ["compartment_cached", "compartment_equation_wise", "flow"]

    for run_id in run_ids:
        run_rows = [row for row in rate_reuse_rows if row["run_id"] == run_id]
        for age_groups in range(1, 7):
            flow = one(
                [
                    row
                    for row in run_rows
                    if row["model"] == "SEIR"
                    and int(row["age_groups"]) == age_groups
                    and row["method"] == "flow"
                ],
                f"rate-reuse flow benchmark for {run_id}/SEIR/{age_groups}",
            )
            flow_ms = float(flow["median_cpu_ms"])
            for method in methods:
                row = one(
                    [
                        candidate
                        for candidate in run_rows
                        if candidate["model"] == "SEIR"
                        and int(candidate["age_groups"]) == age_groups
                        and candidate["method"] == method
                    ],
                    f"rate-reuse {method} benchmark for {run_id}/SEIR/{age_groups}",
                )
                median_ms = float(row["median_cpu_ms"])
                ratio = median_ms / flow_ms
                output.append(
                    {
                        "run_id": run_id,
                        "model": "SEIR",
                        "age_groups": age_groups,
                        "method": method,
                        "median_ms": median_ms,
                        "runtime_ratio_to_flow": ratio,
                        "runtime_difference_to_flow_pct": 100.0 * (ratio - 1.0),
                        "repetitions": row["repetitions"],
                    }
                )
    return output


def make_rate_reuse_rows(
    configurations: list[dict[str, object]], run_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    model = "SEIR"
    methods = ["compartment_cached", "compartment_equation_wise", "flow"]
    for age_groups in range(1, 7):
        for method in methods:
            row = one(
                lookup(configurations, "rate_reuse", model, age_groups, method),
                f"rate-reuse {method} benchmark for {model}/{age_groups}",
            )
            median_ms = float(row["median_cpu_ms"])
            method_run_rows = [
                run_row
                for run_row in run_rows
                if run_row["model"] == model
                and int(run_row["age_groups"]) == age_groups
                and run_row["method"] == method
            ]
            runtime_ratios = [float(run_row["runtime_ratio_to_flow"]) for run_row in method_run_rows]
            if len(runtime_ratios) != int(row["independent_runs"]):
                raise ValueError(f"Incomplete rate-reuse run ratios for {model}/{age_groups}/{method}")
            runtime_ratio = statistics.median(runtime_ratios)
            output.append(
                {
                    "model": model,
                    "age_groups": age_groups,
                    "method": method,
                    "compartment_dim": row["compartment_dim"],
                    "flow_dim": row["flow_dim"],
                    "integrated_dim": row["integrated_dim"],
                    "median_ms": median_ms,
                    "runtime_ratio_to_flow": runtime_ratio,
                    "runtime_difference_to_flow_pct": 100.0 * (runtime_ratio - 1.0),
                    "runtime_difference_run_min_pct": 100.0 * (min(runtime_ratios) - 1.0),
                    "runtime_difference_run_max_pct": 100.0 * (max(runtime_ratios) - 1.0),
                    "cpu_q10_ms": row["cpu_q10_ms"],
                    "cpu_q90_ms": row["cpu_q90_ms"],
                    "median_run_min_ms": row["median_cpu_run_min_ms"],
                    "median_run_max_ms": row["median_cpu_run_max_ms"],
                    "max_abs_difference": row["max_abs_difference"],
                    "max_population_fraction": row["max_population_fraction"],
                    "time_points": row["time_points"],
                    "repetitions": row["repetitions"],
                    "independent_runs": row["independent_runs"],
                    "run_ids": row["run_ids"],
                }
            )
    return output


def make_implementation_run_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    implementation_rows = [row for row in rows if row["category"] == "implementation"]
    run_ids = sorted({str(row["run_id"]) for row in implementation_rows})
    methods = ["compartment_cached", "compartment_equation_wise", "flow"]

    for run_id in run_ids:
        run_rows = [row for row in implementation_rows if row["run_id"] == run_id]
        for age_groups in range(1, 7):
            for parameterization in ["times", "rates"]:
                flow = one(
                    [
                        row
                        for row in run_rows
                        if row["model"] == "SECIR"
                        and int(row["age_groups"]) == age_groups
                        and row["parameterization"] == parameterization
                        and row["method"] == "flow"
                    ],
                    f"implementation flow benchmark for {run_id}/SECIR/{age_groups}/{parameterization}",
                )
                flow_ms = float(flow["median_cpu_ms"])
                for method in methods:
                    row = one(
                        [
                            candidate
                            for candidate in run_rows
                            if candidate["model"] == "SECIR"
                            and int(candidate["age_groups"]) == age_groups
                            and candidate["parameterization"] == parameterization
                            and candidate["method"] == method
                        ],
                        f"implementation {method} benchmark for "
                        f"{run_id}/SECIR/{age_groups}/{parameterization}",
                    )
                    median_ms = float(row["median_cpu_ms"])
                    ratio = median_ms / flow_ms
                    output.append(
                        {
                            "run_id": run_id,
                            "model": "SECIR",
                            "age_groups": age_groups,
                            "parameterization": parameterization,
                            "method": method,
                            "median_ms": median_ms,
                            "runtime_ratio_to_flow": ratio,
                            "runtime_difference_to_flow_pct": 100.0 * (ratio - 1.0),
                            "repetitions": row["repetitions"],
                        }
                    )
    return output


def make_implementation_rows(
    configurations: list[dict[str, object]], run_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    model = "SECIR"
    methods = ["compartment_cached", "compartment_equation_wise", "flow"]
    for age_groups in range(1, 7):
        for parameterization in ["times", "rates"]:
            for method in methods:
                row = one(
                    lookup(
                        configurations,
                        "implementation",
                        model,
                        age_groups,
                        method,
                        parameterization,
                    ),
                    f"implementation {method} benchmark for {model}/{age_groups}/{parameterization}",
                )
                median_ms = float(row["median_cpu_ms"])
                method_run_rows = [
                    run_row
                    for run_row in run_rows
                    if run_row["model"] == model
                    and int(run_row["age_groups"]) == age_groups
                    and run_row["parameterization"] == parameterization
                    and run_row["method"] == method
                ]
                runtime_ratios = [float(run_row["runtime_ratio_to_flow"]) for run_row in method_run_rows]
                if len(runtime_ratios) != int(row["independent_runs"]):
                    raise ValueError(
                        f"Incomplete implementation run ratios for "
                        f"{model}/{age_groups}/{parameterization}/{method}"
                    )
                runtime_ratio = statistics.median(runtime_ratios)
                output.append(
                    {
                        "model": model,
                        "age_groups": age_groups,
                        "parameterization": parameterization,
                        "method": method,
                        "compartment_dim": row["compartment_dim"],
                        "flow_dim": row["flow_dim"],
                        "integrated_dim": row["integrated_dim"],
                        "median_ms": median_ms,
                        "runtime_ratio_to_flow": runtime_ratio,
                        "runtime_difference_to_flow_pct": 100.0 * (runtime_ratio - 1.0),
                        "runtime_difference_run_min_pct": 100.0 * (min(runtime_ratios) - 1.0),
                        "runtime_difference_run_max_pct": 100.0 * (max(runtime_ratios) - 1.0),
                        "cpu_q10_ms": row["cpu_q10_ms"],
                        "cpu_q90_ms": row["cpu_q90_ms"],
                        "median_run_min_ms": row["median_cpu_run_min_ms"],
                        "median_run_max_ms": row["median_cpu_run_max_ms"],
                        "max_abs_difference": row["max_abs_difference"],
                        "max_population_fraction": row["max_population_fraction"],
                        "time_points": row["time_points"],
                        "repetitions": row["repetitions"],
                        "median_iterations_per_repetition": row["median_iterations_per_repetition"],
                        "independent_runs": row["independent_runs"],
                        "run_ids": row["run_ids"],
                    }
                )
    return output


def has_complete_direct_grid(configurations: list[dict[str, object]]) -> bool:
    return all(
        len(lookup(configurations, "direct", model, age_groups, method)) == 1
        for model in MODEL_ORDER
        for age_groups in range(1, 7)
        for method in ["compartment", "flow"]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    input_paths = [resolve_json(path) for path in args.inputs]
    raw_rows = [row for path in input_paths for row in read_job(path)]
    configurations = aggregate_configurations(raw_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    categories = {row["category"] for row in configurations}
    if categories == {"rate_reuse"}:
        median_filename = "runtime_google_rate_reuse_medians.csv"
    elif categories == {"implementation"}:
        median_filename = "runtime_google_implementation_medians.csv"
    elif categories == {"primary_state"}:
        median_filename = "runtime_google_core_medians.csv"
    elif categories == {"direct"}:
        median_filename = "runtime_google_direct_medians.csv"
    elif categories == {"direct", "auxiliary_recomputed"}:
        median_filename = "runtime_google_naive_auxiliary_medians.csv"
    else:
        median_filename = "runtime_google_medians.csv"
    write_csv(args.output_dir / median_filename, configurations)
    if "direct" in categories and has_complete_direct_grid(configurations):
        direct_run_rows = make_direct_run_rows(raw_rows)
        write_csv(
            args.output_dir / "runtime_model_overhead.csv",
            make_direct_rows(configurations, direct_run_rows),
        )
        write_csv(args.output_dir / "runtime_direct_runs.csv", direct_run_rows)
    if {"direct", "auxiliary_reuse"}.issubset(categories):
        auxiliary_run_rows = make_auxiliary_run_rows(raw_rows)
        write_csv(
            args.output_dir / "auxiliary_scaling.csv",
            make_auxiliary_rows(configurations, auxiliary_run_rows),
        )
        write_csv(args.output_dir / "runtime_auxiliary_runs.csv", auxiliary_run_rows)
    if {"direct", "auxiliary_recomputed"}.issubset(categories):
        recomputed_auxiliary_run_rows = make_recomputed_auxiliary_run_rows(raw_rows)
        write_csv(
            args.output_dir / "naive_auxiliary_scaling.csv",
            make_recomputed_auxiliary_rows(configurations, recomputed_auxiliary_run_rows),
        )
        write_csv(args.output_dir / "runtime_naive_auxiliary_runs.csv", recomputed_auxiliary_run_rows)
    if "primary_state" in categories:
        write_csv(
            args.output_dir / "runtime_primary_state.csv",
            make_primary_state_rows(configurations),
        )
    if "rate_reuse" in categories:
        rate_reuse_run_rows = make_rate_reuse_run_rows(raw_rows)
        write_csv(
            args.output_dir / "runtime_rate_reuse.csv",
            make_rate_reuse_rows(configurations, rate_reuse_run_rows),
        )
        write_csv(args.output_dir / "runtime_rate_reuse_runs.csv", rate_reuse_run_rows)
    if "implementation" in categories:
        implementation_run_rows = make_implementation_run_rows(raw_rows)
        write_csv(
            args.output_dir / "runtime_implementation.csv",
            make_implementation_rows(configurations, implementation_run_rows),
        )
        write_csv(args.output_dir / "runtime_implementation_runs.csv", implementation_run_rows)
    print(f"Converted {len(input_paths)} Google Benchmark job(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
