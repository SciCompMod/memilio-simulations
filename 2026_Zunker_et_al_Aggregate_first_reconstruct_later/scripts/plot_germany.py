#!/usr/bin/env python3
"""Plot recorded baseline-only Germany SEIR studies.

Example:
  python3 scripts/plot_germany.py --ode ODE_RESULTS \
      --stochastic CTMC_TIMINGS --stochastic-ensemble CTMC_ENSEMBLE --output FIGURES
Both model inputs are optional; at least one is required. A wrapper directory
containing study/ is accepted for the stochastic input. Variability bands are
central 50% and 90% intervals across runs, not confidence intervals for a mean.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parents[1]
DEFAULT_SHAPES = HERE / "data/germany_counties.geojson"
STYLE = {"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 10,
         "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
         "axes.spines.right": False, "axes.linewidth": .7, "lines.linewidth": 1.6, "pdf.fonttype": 42}
# Central/southern seed, central, and northern city; override with --cities.
CITIES = (9162, 6412, 2000)
NAMES = {0: "Germany", 9162: "Munich", 6412: "Frankfurt am Main", 3241: "Region Hannover", 2000: "Hamburg"}
COLORS = {"direct": "#2878b5", "phi": "#c47625", "history": "#c47625"}
LABELS = {"direct": "Direct integration", "phi": r"$\Phi$ reconstruction", "history": "History reconstruction"}
CITY_STYLES = ("-", "--", ":")


def county_shapes(path, key):
    """County outlines from a GeoJSON file whose property `key` holds the five-digit county ID.
    Longitude/latitude are projected to metres (sinusoidal projection about 10.5 degrees east)."""
    shapes = {}
    for feature in json.loads(path.read_text(encoding="utf-8"))["features"]:
        county = feature["properties"][key]
        county = int(county[0] if isinstance(county, list) else county)
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        rings = [np.radians(np.asarray(ring, dtype=float)) for polygon in polygons for ring in polygon]
        vertices = np.concatenate([np.c_[(r[:, 0] - np.radians(10.5)) * np.cos(r[:, 1]), r[:, 1]] for r in rings]) * 6371e3
        codes = np.concatenate([[PlotPath.MOVETO] + [PlotPath.LINETO] * (len(r) - 2) + [PlotPath.CLOSEPOLY] for r in rings])
        if county in shapes:
            raise ValueError(f"Duplicate county ID: {county}")
        shapes[county] = PlotPath(vertices, codes)
    return shapes


def read_json(path):
    return json.loads(path.read_text())


def study_directory(path):
    path = path.resolve()
    if (path / "summary.json").is_file():
        return path
    if (path / "study/summary.json").is_file():
        return path / "study"
    raise ValueError(f"No study summary in {path}")


def rows(path):
    with path.open() as file:
        yield from csv.DictReader(file)


def timing_statistics(folder, methods):
    groups = {}
    for row in rows(folder / "timings.csv"):
        method, fraction = row["method"], float(row["edge_fraction"])
        if method not in methods:
            continue
        value = float(row["seconds"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Timings must be positive and finite")
        for check in ("home_age_conserved", "nonnegative"):
            if check in row and row[check] != "1":
                raise ValueError(f"A recorded simulation failed {check}")
        groups.setdefault((method, fraction), []).append(value)
    result = []
    for (method, fraction), values in sorted(groups.items()):
        result.append(dict(method=method, edge_fraction=fraction, n=len(values),
                           mean_seconds=float(np.mean(values)), median_seconds=float(np.median(values)),
                           sd_seconds=float(np.std(values, ddof=1)) if len(values) > 1 else 0.))
    for method in methods:
        if (method, 1.) not in groups:
            raise ValueError(f"Full-network timing for {method} is missing")
    fractions = {row["edge_fraction"] for row in result}
    if any((method, fraction) not in groups for method in methods for fraction in fractions):
        raise ValueError("Methods have different edge-fraction timing grids")
    return result


def load_ode(path):
    folder = study_directory(path)
    summary = read_json(folder / "summary.json")
    if "first_runs" not in summary:
        raise ValueError("Expected the new baseline-only run_seir_germany_baseline.py study, not an intervention study")
    methods = ("direct", "phi")
    first = {method: folder / summary["first_runs"][f"1_{method}"] for method in methods}
    counties = list(rows(first["direct"] / "counties.csv"))
    ids = np.array([int(row["county"]) for row in counties])
    population = np.array([float(row["population"]) for row in counties])
    index = {county: k for k, county in enumerate(ids)}
    if len(index) != len(ids) or np.any(population <= 0):
        raise ValueError("Expected distinct populated counties")
    days = np.arange(summary["days"] + 1)
    county_states, trajectories = {}, {}
    selected = (0,) + CITIES
    for method in methods:
        states = np.zeros((len(days), len(ids), 4))
        seen = np.zeros((len(days), len(ids), 6), dtype=bool)
        for row in rows(first[method] / "home_trajectories.csv"):
            day, county, age = int(row["day"]), index[int(row["county"])], int(row["age"])
            if seen[day, county, age]:
                raise ValueError("Repeated deterministic county/age/day record")
            seen[day, county, age] = True
            states[day, county] += [float(row[state]) for state in "SEIR"]
        if not seen.all() or not np.isfinite(states).all() or np.min(states) < -1e-7:
            raise ValueError("Incomplete, negative, or nonfinite deterministic trajectories")
        if not np.allclose(states.sum(axis=2), population, rtol=1e-12, atol=1e-6):
            raise ValueError("Deterministic county population changed")
        county_states[method] = states
        trajectories[method] = np.stack([states.sum(axis=1)] + [states[:, index[city]] for city in CITIES], axis=1)[None]
    if not np.allclose(county_states["direct"][0], county_states["phi"][0], rtol=0, atol=1e-8):
        raise ValueError("Deterministic methods have different initial states")
    new_infections = county_states["phi"][0, :, 0] - county_states["phi"][-1, :, 0]
    peak_day = days[np.argmax(county_states["phi"][:, :, 2], axis=0)]
    # Share of residents infected by each map day, excluding the initial exposed and infectious individuals.
    map_days = [d for d in MAP_DAYS if d < days[-1]] + [int(days[-1])]
    infected_share = {d: (county_states["phi"][0, :, 0] - county_states["phi"][d, :, 0]) / population for d in map_days}
    infectious_map = {d: 1e5 * county_states["phi"][d, :, 2] / population for d in map_days}
    return dict(kind="deterministic", folder=folder, summary=summary, methods=methods, ids=ids, peak_day=peak_day,
                infected_share=infected_share, infectious_map=infectious_map,
                population=population, days=days, trajectories=trajectories,
                new_infections=new_infections, timing=timing_statistics(folder, methods),
                selected_counties=selected, map_method="phi", samples={method: 1 for method in methods})


def load_stochastic(path, ensembles=None):
    timing_folder = study_directory(path)
    # Several ensemble jobs (distinct repeat offsets) are pooled into one set of runs.
    folders = [study_directory(e) for e in ensembles] if ensembles else [timing_folder]
    folder = folders[0]
    summary, timing_summary = read_json(folder / "summary.json"), read_json(timing_folder / "summary.json")
    for other in folders:
        other_summary = read_json(other / "summary.json")
        # Sample counts and random seeds may differ; the epidemiological scenario may not.
        for key in ("days", "population", "ages", "seed_county", "exposed", "infected", "latent_days", "infectious_days", "transmission", "away_duration"):
            if key not in other_summary or key not in timing_summary or not np.isclose(other_summary[key], timing_summary[key], rtol=1e-12, atol=1e-12):
                raise ValueError(f"Ensemble and timing scenarios differ in {key}")
        if (other / "integer_population.csv").read_bytes() != (timing_folder / "integer_population.csv").read_bytes():
            raise ValueError("Ensemble and timing runs have different integer initial populations")
    expected_runs = sum(read_json(other / "summary.json")["repeats"] for other in folders)
    population_rows = list(rows(folder / "integer_population.csv"))
    ids = np.array(sorted({int(row["county_id"]) for row in population_rows}))
    index = {county: k for k, county in enumerate(ids)}
    initial = np.zeros((len(ids), 4), dtype=np.int64)
    population = np.zeros(len(ids), dtype=np.int64)
    for row in population_rows:
        h = index[int(row["county_id"])]
        population[h] += int(row["population"])
        initial[h] += [int(row[f"initial_{state}"]) for state in "SEIR"]
    if not np.array_equal(initial.sum(axis=1), population) or population.sum() != summary["population"]:
        raise ValueError("Initial integer population is inconsistent")
    if len(ids) != summary["counties"] or np.any(population <= 0):
        raise ValueError("County population records do not match the study summary")
    methods, days, selected = ("direct", "history"), np.arange(summary["days"] + 1), (0,) + CITIES
    city_index = {city: k for k, city in enumerate(selected)}
    paths, endpoints = {}, {}
    for row in (record for other in folders for record in rows(other / "trajectories.csv")):
        if not np.isclose(float(row["edge_fraction"]), 1.):
            continue
        method, rep, day, county = row["method"], int(row["repeat"]), int(row["day"]), int(row["county_id"])
        if method not in methods:
            continue
        key = method, rep
        if key not in paths:
            paths[key] = np.full((len(days), len(selected), 4), -1, dtype=np.int64)
            endpoints[key] = np.full((len(ids), 4), -1, dtype=np.int64)
        values = np.array([int(row[state]) for state in "SEIR"])
        if county in city_index:
            if np.any(paths[key][day, city_index[county]] >= 0):
                raise ValueError("Repeated stochastic trajectory record")
            paths[key][day, city_index[county]] = values
        if day == days[-1] and county != 0:
            if np.any(endpoints[key][index[county]] >= 0):
                raise ValueError("Repeated stochastic county endpoint")
            endpoints[key][index[county]] = values
    for key, values in paths.items():
        missing = [city for city, k in city_index.items() if np.any(values[:-1, k] < 0)]
        if missing:
            raise ValueError(f"No daily stochastic records for county {missing[0]}; these runs recorded other cities. "
                             "Rerun the ensemble with --cities including it, or choose recorded cities with --cities.")
    trajectories, final = {}, {}
    expected_population = np.r_[population.sum(), [population[index[city]] for city in CITIES]]
    for method in methods:
        keys = sorted(key for key in paths if key[0] == method)
        if len(keys) != expected_runs:
            raise ValueError(f"Missing stochastic runs for {method}")
        trajectories[method] = np.stack([paths[key] for key in keys])
        final[method] = np.stack([endpoints[key] for key in keys])
        values, ends = trajectories[method], final[method]
        if np.min(values) < 0 or np.min(ends) < 0 or not np.all(values.sum(axis=3) == expected_population):
            raise ValueError("Incomplete or unconserved stochastic city trajectories")
        if not np.all(ends.sum(axis=2) == population) or not np.array_equal(ends.sum(axis=1), values[:, -1, 0]):
            raise ValueError("Stochastic county endpoints disagree with the national endpoint")
        expected_initial = np.stack([initial.sum(axis=0)] + [initial[index[city]] for city in CITIES])
        if not np.all(values[:, 0] == expected_initial):
            raise ValueError("Stochastic initial states differ")
    new_infections = initial[:, 0] - final["history"][:, :, 0].mean(axis=0)
    # District snapshots and peak days require ensembles run with --snapshot-days (driver default 30,60).
    if any(not (other / "peak_days.csv").is_file() for other in folders):
        raise ValueError("Ensemble runs lack peak_days.csv and district snapshots; rerun them with the current driver.")
    map_days = [d for d in summary.get("snapshot_days", []) if d < days[-1]] + [int(days[-1])]
    snapshot = {(m, d): {} for m in methods for d in map_days}
    for row in (record for other in folders for record in rows(other / "trajectories.csv")):
        day, county = int(row["day"]), int(row["county_id"])
        if county != 0 and day in map_days and row["method"] in methods and np.isclose(float(row["edge_fraction"]), 1.):
            snapshot[row["method"], day].setdefault(int(row["repeat"]), np.zeros((len(ids), 2)))[index[county]] = \
                (int(row["S"]), int(row["I"]))
    infected_share, infectious_map = {}, {}
    for d in map_days:
        runs = snapshot["history", d]
        if len(runs) != expected_runs:
            raise ValueError(f"Missing district snapshots for day {d}")
        mean = np.mean(list(runs.values()), axis=0)
        infected_share[d] = (initial[:, 0] - mean[:, 0]) / population
        infectious_map[d] = 1e5 * mean[:, 1] / population
    peak = {m: {} for m in methods}
    for row in (record for other in folders for record in rows(other / "peak_days.csv")):
        if np.isclose(float(row["edge_fraction"]), 1.) and row["method"] in methods:
            peak[row["method"]].setdefault(int(row["repeat"]), np.zeros(len(ids)))[index[int(row["county_id"])]] = int(row["peak_day"])
    if any(len(peak[m]) != expected_runs for m in methods):
        raise ValueError("Incomplete peak-day records")
    peak_day = np.mean(list(peak["history"].values()), axis=0)
    return dict(kind="stochastic", infected_share=infected_share, infectious_map=infectious_map, peak_day=peak_day, folder=folders[0] if len(folders) == 1 else [str(f) for f in folders], timing_folder=timing_folder, summary=summary,
                county_final={method: final[method] for method in methods}, initial=initial,
                methods=methods, ids=ids, population=population, days=days, trajectories=trajectories,
                new_infections=new_infections, timing=timing_statistics(timing_folder, methods),
                selected_counties=selected, map_method="history", samples={m: len(trajectories[m]) for m in methods})


def curve_statistics(values):
    result = {"mean": values.mean(axis=0).tolist(), "samples": len(values)}
    for probability, label in ((.05, "q05"), (.25, "q25"), (.75, "q75"), (.95, "q95")):
        result[label] = np.quantile(values, probability, axis=0).tolist()
    return result


def empirical_cdf(ax, values, color, linestyle):
    x, counts = np.unique(values, return_counts=True)
    x = np.r_[x[0] - .5, x, x[-1] + .5]
    y = np.r_[0., np.cumsum(counts) / len(values), 1.]
    ax.step(x, y, where="post", color=color, linestyle=linestyle, linewidth=1.45)


MAP_DAYS = (30, 60)
MAP_BOUNDS = (.2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # infectious per 100,000


def short_name(city):
    return NAMES[city].replace("Region ", "").replace(" am Main", "")


def centroid(path):
    vertices = path.vertices
    return vertices[:, 0].mean(), vertices[:, 1].mean()


def draw_map(ax, shapes, ids, values, norm, cmap, cities):
    """District map with the three cities marked; the colorbar is shared and drawn by the caller."""
    collection = PatchCollection([PathPatch(shapes[int(county)]) for county in ids], cmap=cmap, norm=norm,
                                 edgecolors=(1., 1., 1., .4), linewidths=.12)
    collection.set_array(np.asarray(values, dtype=float))
    ax.add_collection(collection)
    vertices = np.concatenate([shapes[int(county)].vertices for county in ids])
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    ax.set_xlim(low[0] - 8000, high[0] + 8000)
    ax.set_ylim(low[1] - 8000, high[1] + 8000)
    ax.set_aspect("equal")
    ax.set_axis_off()
    offsets = {9162: (14000, -38000), 6412: (16000, 22000), 3241: (16000, 26000), 2000: (16000, 22000)}
    for city in cities:
        x, y = centroid(shapes[city])
        ax.plot(x, y, marker="*" if city == 9162 else "o", markersize=6.5 if city == 9162 else 3.4,
                color=".1", markeredgecolor="white", markeredgewidth=.6, zorder=5)
        dx, dy = offsets.get(city, (14000, 14000))
        text = ax.text(x + dx, y + dy, short_name(city), fontsize=7.5, ha="left", va="center", color=".1", zorder=6)
        text.set_path_effects([path_effects.Stroke(linewidth=2.2, foreground="white"), path_effects.Normal()])
    return collection


@plt.rc_context(STYLE)
def plot(data, shapes, output):
    methods, days = data["methods"], data["days"]
    stochastic = data["kind"] == "stochastic"
    names = dict(LABELS, direct="Direct CTMC" if stochastic else "Direct integration")
    if set(data["ids"]) - set(shapes):
        raise ValueError("District shapes are missing for the recorded population")
    fig = plt.figure(figsize=(6.8, 7.6))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.3, 1, 1], hspace=.72, left=.085, right=.985, top=.9, bottom=.07)
    top = outer[0].subgridspec(1, 3, wspace=.04)
    middle = outer[1].subgridspec(1, 3, wspace=.62)
    bottom = outer[2].subgridspec(1, 3, wspace=.5)
    statistics = dict(kind=data["kind"], source=str(data["folder"]), timing_source=str(data.get("timing_folder", data["folder"])),
                      days=days.tolist(), samples=data["samples"], timing=data["timing"],
                      interval_interpretation="Central 50% (25th-75th percentiles) and 90% (5th-95th) pointwise variability across independent runs; not confidence intervals for the mean.",
                      edge_fraction_definition="Requested fraction of positive directed input edges retained, strongest counts first; integer zero routes need not remain active.",
                      trajectories={}, study_summary=data["summary"])

    def title(ax, letter, text, pad=7):
        ax.set_title(f"({letter}) {text}", loc="left", pad=pad)

    def grid(ax, axis="y"):
        ax.grid(axis=axis, color=".9", linewidth=.5)
        ax.set_axisbelow(True)

    # (a-c) The wave on three days: infectious individuals per 100,000 residents, one logarithmic scale
    # for all maps. Unlike the cumulative share, these values are of similar size on all three days.
    maps = data["infectious_map"]
    values = {d: maps[d] for d in sorted(maps)}
    # Discrete classes on the 1-2-5 grid make small regional differences visible on every day.
    # Fixed bounds keep the deterministic and stochastic maps directly comparable.
    bounds = list(MAP_BOUNDS)
    low = float(min(v.min() for v in values.values())); high = float(max(v.max() for v in values.values()))
    if low < bounds[0] or high > bounds[-1]:
        raise ValueError(f"Map values {low:g}-{high:g} lie outside the fixed classes {bounds[0]:g}-{bounds[-1]:g}")
    cmap = ListedColormap(plt.get_cmap("YlOrRd")(np.linspace(.04, .98, len(bounds) - 1)))
    norm = BoundaryNorm(bounds, cmap.N)
    collection = None
    for column, (letter, day) in enumerate(zip("abc", values)):
        ax = fig.add_subplot(top[column])
        title(ax, letter, f"Day {day}")
        collection = draw_map(ax, shapes, data["ids"], values[day], norm, cmap, CITIES)
    first, last = fig.axes[0].get_position(), fig.axes[2].get_position()
    cax = fig.add_axes([first.x0 + .16 * (last.x1 - first.x0), first.y0 - .03, .68 * (last.x1 - first.x0), .011])
    bar = fig.colorbar(collection, cax=cax, orientation="horizontal", ticks=bounds, spacing="uniform")
    bar.ax.set_xticklabels([f"{t:g}" for t in bounds])
    bar.ax.tick_params(labelsize=7.5, length=2)
    bar.outline.set_linewidth(.4)
    bar.set_label("Mean infectious per 100,000" if stochastic else "Infectious per 100,000", fontsize=8.5, labelpad=2)
    statistics["map_scale"] = dict(kind="classes", bounds=bounds)
    statistics["infectious_per_100k"] = {str(d): dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()),
                                                       max_district=int(data["ids"][int(v.argmax())]),
                                                       min_district=int(data["ids"][int(v.argmin())]))
                                         for d, v in values.items()}
    statistics["infected_share_percent"] = {str(d): dict(min=float(100 * v.min()), max=float(100 * v.max()),
                                                          national=float(100 * (v * data["population"]).sum() / data["population"].sum()))
                                            for d, v in data["infected_share"].items()}

    # (d) Germany.
    ax = fig.add_subplot(middle[0])
    title(ax, "d", "Germany")
    raw = {m: data["trajectories"][m][:, :, 0, 2] / 1e6 for m in methods}
    for method in methods:
        series = raw[method]
        if stochastic and len(series) > 1:
            q05, q25, q75, q95 = np.quantile(series, [.05, .25, .75, .95], axis=0)
            ax.fill_between(days, q05, q95, color=COLORS[method], alpha=.15, linewidth=0)
            ax.fill_between(days, q25, q75, color=COLORS[method], alpha=.3, linewidth=0)
        ax.plot(days, series.mean(axis=0), color=COLORS[method], linestyle="-" if method == "direct" else "--",
                linewidth=1.5 if method == "direct" else 1.3)
        statistics["trajectories"]["0"] = {m: curve_statistics(data["trajectories"][m][:, :, 0, 2]) for m in methods}
    ax.set_xlim(0, days[-1]); ax.set_ylim(bottom=0); ax.set_xticks(np.linspace(0, days[-1], 4))
    ax.set_xlabel("Time (days)"); ax.set_ylabel(r"Infectious ($10^6$)")
    grid(ax)

    # (e) Cities on one scale: infectious per 100,000 residents; line style marks the city.
    ax = fig.add_subplot(middle[1:])
    title(ax, "e", "Cities")
    population = dict(zip(data["ids"], data["population"]))
    for city, linestyle in zip(CITIES, CITY_STYLES):
        k = data["selected_counties"].index(city)
        statistics["trajectories"][str(city)] = {m: curve_statistics(data["trajectories"][m][:, :, k, 2]) for m in methods}
        for method in methods:
            mean = 1e5 * data["trajectories"][method][:, :, k, 2].mean(axis=0) / population[city]
            ax.plot(days, mean, color=COLORS[method], linestyle=linestyle, linewidth=1.5 if method == "direct" else 1.2,
                    alpha=1 if method == "direct" else .9)
        peak = int(np.argmax(mean))
        ax.annotate(short_name(city), (days[peak], mean[peak]), xytext={9162: (-6, 2), 6412: (-8, 6), 2000: (8, 2)}.get(city, (6, 2)),
                    textcoords="offset points", fontsize=7.8, color=".2",
                    ha="right" if city in (9162, 6412) else "left", va="bottom")
    ax.set_xlim(0, days[-1]); ax.set_ylim(bottom=0); ax.set_xticks(np.linspace(0, days[-1], 7))
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Infectious per 100,000")
    ax.legend(handles=[Line2D([], [], color=".3", linestyle=style, label=short_name(city)) for city, style in zip(CITIES, CITY_STYLES)],
              loc="upper left", frameon=False, fontsize=7.8, handlelength=2.2)
    grid(ax)

    # (f) Runtime and speedup.
    ax = fig.add_subplot(bottom[0])
    title(ax, "f", "Runtime")
    rows_by_method = {m: sorted((r for r in data["timing"] if r["method"] == m), key=lambda r: r["edge_fraction"]) for m in methods}
    for method in methods:
        selected = rows_by_method[method]
        ax.plot([100 * r["edge_fraction"] for r in selected], [r["mean_seconds"] for r in selected],
                color=COLORS[method], marker="o" if method == "direct" else "s", markersize=4.3,
                markeredgecolor="white", markeredgewidth=.4, linestyle="-" if method == "direct" else "--")
    for direct_row, aggregate_row in zip(rows_by_method["direct"], rows_by_method[methods[1]]):
        x = 100 * direct_row["edge_fraction"]
        ax.plot([x, x], [aggregate_row["mean_seconds"], direct_row["mean_seconds"]], color=".8", linewidth=.8, zorder=1)
        ax.text(x, np.sqrt(direct_row["mean_seconds"] * aggregate_row["mean_seconds"]),
                f"×{direct_row['mean_seconds'] / aggregate_row['mean_seconds']:.0f}", ha="center", va="center",
                fontsize=7.8, color=".25", bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor="none"))
    ax.set_yscale("log")
    ax.set_xticks(sorted({100 * r["edge_fraction"] for r in data["timing"]}))
    ax.set_xlim(17, 108)
    ax.set_xlabel("Connections (%)"); ax.set_ylabel("Mean runtime (s)")
    grid(ax, "both")
    statistics["speedups"] = {str(d["edge_fraction"]): d["mean_seconds"] / a["mean_seconds"]
                              for d, a in zip(rows_by_method["direct"], rows_by_method[methods[1]])}

    # (g) Accuracy (deterministic) or city distributions (stochastic).
    ax = fig.add_subplot(bottom[1])
    if stochastic:
        pooled = np.concatenate([data["trajectories"][m][:, :, 0, 2] for m in methods])
        peak = int(np.argmax(pooled.mean(axis=0)))
        title(ax, "g", f"Cities, day {days[peak]}")
        comparisons, smallest, largest = [], np.inf, 0
        for city, linestyle in zip(CITIES, CITY_STYLES):
            k = data["selected_counties"].index(city)
            # Absolute counts: per capita, Frankfurt and Hamburg would coincide and hide each other.
            samples = [data["trajectories"][m][:, peak, k, 2] / 1000 for m in methods]
            for method, sample in zip(methods, samples):
                empirical_cdf(ax, sample, COLORS[method], linestyle)
            smallest, largest = min(smallest, min(map(np.min, samples))), max(largest, max(map(np.max, samples)))
            comparisons.append(dict(county=city, day=int(days[peak]),
                                    direct_mean=float(data["trajectories"]["direct"][:, peak, k, 2].mean()),
                                    history_mean=float(data["trajectories"]["history"][:, peak, k, 2].mean())))
        left, right = .97 * smallest, 1.03 * largest
        for line in ax.lines:
            x, y = line.get_data()
            x = np.asarray(x, dtype=float); x[0], x[-1] = left, right
            line.set_data(x, y)
        ax.set_xlim(left, right); ax.set_ylim(-.02, 1.04); ax.set_yticks([0, .5, 1])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel(r"Infectious ($10^3$)"); ax.set_ylabel("CDF")
        ax.legend(handles=[Line2D([], [], color=".3", linestyle=style, label=short_name(city))
                           for city, style in zip(CITIES, CITY_STYLES)],
                  loc="center", bbox_to_anchor=(.55, .5), frameon=False, fontsize=7.5, handlelength=1.8, handletextpad=.4)
        grid(ax, "both")
        statistics["distribution_comparison"] = comparisons
    else:
        title(ax, "g", "Numerical accuracy")
        reference_dt = data["summary"].get("reference_dt")
        records = data["summary"].get("reference_errors", [])
        usable = [r for r in records if reference_dt is not None and r["dt"] > reference_dt and r["max_abs"] > 0]
        for method in methods:
            selected = sorted((r for r in usable if r["method"] == method), key=lambda r: r["dt"])
            ax.loglog([r["dt"] for r in selected], [r["max_abs"] for r in selected], color=COLORS[method],
                      linestyle="-" if method == "direct" else "--", marker="o" if method == "direct" else "s",
                      markersize=4.3, markerfacecolor=COLORS[method] if method == "direct" else "white")
        ticks = sorted({r["dt"] for r in usable})
        anchor = max((r for r in usable if r["method"] == "direct"), key=lambda r: r["dt"])
        guide = np.array([min(ticks) / 1.05, max(ticks) * 1.05])
        ax.loglog(guide, 3 * anchor["max_abs"] * (guide / anchor["dt"]) ** 4, color=".6", linewidth=.9, linestyle="--")
        ax.text(guide[0] * 1.02, 3 * anchor["max_abs"] * (guide[0] / anchor["dt"]) ** 4 * 2.2, r"$\Delta t^4$",
                fontsize=7.8, color=".4")
        matched = max(r["max_abs"] for r in data["summary"].get("matched_method_errors", [{"max_abs": np.nan}]))
        ax.axhline(matched, color=".45", linewidth=.9, linestyle=":")
        ax.text(.98, matched * 3, r"Direct vs. $\Phi$", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=7.8, color=".3")
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(min(ticks) / 1.1, max(ticks) * 1.1)
        ax.set_xlabel("RK4 step (days)"); ax.set_ylabel("Max. difference")
        grid(ax, "both")
        statistics["reference_dt"] = reference_dt
        statistics["reference_errors"] = records
        statistics["matched_method_errors"] = data["summary"].get("matched_method_errors", [])

    # (h) Spread from Munich: peak day of each district against its distance from Munich.
    ax = fig.add_subplot(bottom[2])
    title(ax, "h", "Spread from Munich")
    munich = np.array(centroid(shapes[9162]))
    distance = np.array([np.hypot(*(np.array(centroid(shapes[int(c)])) - munich)) / 1000 for c in data["ids"]])
    peak = data["peak_day"]
    ax.scatter(distance, peak, s=7, color=".55", edgecolors="white", linewidths=.25, zorder=2)
    for city in CITIES:
        k = int(np.where(data["ids"] == city)[0][0])
        ax.scatter(distance[k], peak[k], s=26, color=".1", marker="*" if city == 9162 else "o", zorder=3,
                   edgecolors="white", linewidths=.5)
        offset = {9162: (7, -3), 3241: (-6, 7), 6412: (-6, 7), 2000: (4, -11)}.get(city, (5, 5))
        text = ax.annotate(short_name(city), (distance[k], peak[k]), xytext=offset, textcoords="offset points",
                           fontsize=7.8, color=".15", ha="right" if offset[0] < 0 else "left")
        text.set_path_effects([path_effects.Stroke(linewidth=2.2, foreground="white"), path_effects.Normal()])
    ax.set_xlabel("Distance from Munich (km)")
    ax.set_ylabel("Mean peak day" if stochastic else "Peak day")
    grid(ax, "both")
    statistics["peak_day"] = dict(minimum=float(peak.min()), maximum=float(peak.max()))
    statistics["peak_day_distance_correlation"] = float(np.corrcoef(distance, peak)[0, 1])

    fig.legend(handles=[Line2D([], [], color=COLORS[m], linestyle="-" if m == "direct" else "--", label=names[m])
                        for m in methods], loc="upper center", bbox_to_anchor=(.53, 1.0), ncol=2,
               frameon=False, handlelength=2.2, columnspacing=2.3)
    output.mkdir(parents=True, exist_ok=True)
    name = f"seir_germany_{data['kind']}"
    for extension in ("pdf", "png"):
        target = output / f"{name}.{extension}"
        fig.savefig(target, bbox_inches="tight", pad_inches=.08, dpi=220)
        print("Saved:", target)
    plt.close(fig)
    (output / f"{name}_plot.json").write_text(json.dumps(statistics, indent=2) + "\n")


def main():
    global CITIES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ode", type=Path)
    parser.add_argument("--stochastic", type=Path)
    parser.add_argument("--stochastic-ensemble", type=Path, nargs="+",
                        help="One or more ensemble job directories with distinct --repeat-offset values.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", type=Path, default=DEFAULT_SHAPES, help="GeoJSON with the county outlines")
    parser.add_argument("--shapes-key", default="county_id", help="GeoJSON property with the county ID")
    parser.add_argument("--cities", default=",".join(map(str, CITIES)),
                        help="Three county IDs for panels (e-g); stochastic runs must have recorded them daily.")
    args = parser.parse_args()
    CITIES = tuple(int(c) for c in args.cities.split(","))
    if len(CITIES) != 3 or any(c not in NAMES for c in CITIES):
        parser.error("Expected three known county IDs: " + ", ".join(map(str, NAMES)))
    if args.ode is None and args.stochastic is None:
        parser.error("Supply --ode and/or --stochastic")
    if args.stochastic_ensemble and not args.stochastic:
        parser.error("--stochastic-ensemble requires a separate --stochastic timing input")
    shapes = county_shapes(args.shapes, args.shapes_key)
    if args.ode:
        plot(load_ode(args.ode), shapes, args.output)
    if args.stochastic:
        plot(load_stochastic(args.stochastic, args.stochastic_ensemble), shapes, args.output)


if __name__ == "__main__":
    main()
