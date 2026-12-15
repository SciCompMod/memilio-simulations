#!/usr/bin/env python3
"""Aggregate county-level SECIR initial conditions for the numerical section."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import sys
import types
from pathlib import Path

import memilio.simulation as mio
import memilio.simulation.osecir as osecir


STATE_SOURCES = {
    "Susceptible": ("Susceptible",),
    "Exposed": ("Exposed",),
    "InfectedNoSymptoms": (
        "InfectedNoSymptoms",
        "InfectedNoSymptomsConfirmed",
    ),
    "InfectedSymptoms": (
        "InfectedSymptoms",
        "InfectedSymptomsConfirmed",
    ),
    "InfectedSevere": ("InfectedSevere",),
    "InfectedCritical": ("InfectedCritical",),
    "Recovered": ("Recovered",),
    "Dead": ("Dead",),
}
STATE_NAMES = list(STATE_SOURCES)


def install_plot_stub() -> None:
    """Allow importing the Germany example without optional GIF dependencies."""
    plot_pkg = types.ModuleType("memilio.plot")
    create_gif = types.ModuleType("memilio.plot.createGIF")
    create_gif.create_gif_map_plot = lambda *args, **kwargs: None
    sys.modules.setdefault("memilio.plot", plot_pkg)
    sys.modules.setdefault("memilio.plot.createGIF", create_gif)


def load_germany_example(repo_root: Path):
    install_plot_stub()
    example_path = repo_root / "pycode/examples/simulation/2020_npis_sarscov2_wildtype_germany.py"
    spec = importlib.util.spec_from_file_location("germany_npis_wildtype_2020", example_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {example_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_county_graph(module, data_dir: Path, start_date: dt.date, end_date: dt.date):
    sim = module.Simulation(data_dir=str(data_dir), start_date=start_date, results_dir="/tmp")
    model = module.Model(sim.num_groups)
    sim.set_covid_parameters(model)
    sim.set_contact_matrices(model)
    sim.set_npis(model.parameters, end_date)

    graph = osecir.ModelGraph()
    pydata_dir = data_dir / "Germany" / "pydata"
    population_path = pydata_dir / "county_current_population.json"
    mio.osecir.set_nodes(
        model.parameters,
        mio.Date(start_date.year, start_date.month, start_date.day),
        mio.Date(end_date.year, end_date.month, end_date.day),
        str(pydata_dir),
        str(population_path),
        True,
        graph,
        [2.5] * sim.num_groups,
        1.0,
        7.5 / 100000.0,
        0,
        False,
    )
    return graph, sim.num_groups


def uncertain_value_to_float(value) -> float:
    return float(value.value)


def aggregate_initial_conditions(graph, num_groups: int) -> dict[tuple[int, str], float]:
    totals = {(age, state): 0.0 for age in range(num_groups) for state in STATE_NAMES}
    for node_idx in range(graph.num_nodes):
        populations = graph.get_node(node_idx).property.populations
        for age in range(num_groups):
            age_group = mio.AgeGroup(age)
            for state_name, source_names in STATE_SOURCES.items():
                totals[(age, state_name)] += sum(
                    uncertain_value_to_float(
                        populations[age_group, getattr(osecir.InfectionState, source_name)]
                    )
                    for source_name in source_names
                )
    return totals


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_outputs(output_dir: Path, totals: dict[tuple[int, str], float], num_groups: int, graph, start_date: dt.date,
                  end_date: dt.date) -> None:
    initial_rows = [
        [age, state, f"{totals[(age, state)]:.12g}"]
        for age in range(num_groups)
        for state in STATE_NAMES
    ]
    write_csv(output_dir / "germany_secir_initial_conditions.csv", ["age_group", "state", "value"], initial_rows)

    age_totals = {
        age: sum(totals[(age, state)] for state in STATE_NAMES)
        for age in range(num_groups)
    }
    total_population = sum(age_totals.values())
    state_totals = {
        state: sum(totals[(age, state)] for age in range(num_groups))
        for state in STATE_NAMES
    }

    write_csv(
        output_dir / "germany_secir_initial_by_age.csv",
        ["age_group", "population", "population_share"],
        [[age, f"{age_totals[age]:.12g}", f"{age_totals[age] / total_population:.12g}"] for age in range(num_groups)],
    )
    write_csv(
        output_dir / "germany_secir_initial_by_state.csv",
        ["state", "population", "population_share"],
        [[state, f"{state_totals[state]:.12g}", f"{state_totals[state] / total_population:.12g}"] for state in STATE_NAMES],
    )
    write_csv(
        output_dir / "germany_secir_initial_summary.csv",
        ["key", "value"],
        [
            ["start_date", start_date.isoformat()],
            ["end_date", end_date.isoformat()],
            ["county_nodes", graph.num_nodes],
            ["age_groups", num_groups],
            ["compartments_per_age_group", len(STATE_NAMES)],
            ["transitions_per_age_group", 10],
            ["total_population", f"{total_population:.12g}"],
            ["source_example", "pycode/examples/simulation/2020_npis_sarscov2_wildtype_germany.py"],
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True, help="MEmilio checkout with the input data.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("input_data"))
    parser.add_argument("--start-date", default="2020-10-15")
    parser.add_argument("--end-date", default="2020-12-20")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    start_date = dt.date.fromisoformat(args.start_date)
    end_date = dt.date.fromisoformat(args.end_date)

    mio.set_log_level(mio.LogLevel.Warning)
    module = load_germany_example(repo_root)
    graph, num_groups = build_county_graph(module, repo_root / args.data_dir, start_date, end_date)
    totals = aggregate_initial_conditions(graph, num_groups)
    write_outputs(args.output_dir.resolve(), totals, num_groups, graph, start_date, end_date)
    print(f"Wrote Germany SECIR initial conditions for {graph.num_nodes} counties to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
