#!/usr/bin/env python3
"""Benchmark figures: seir_benchmark and secirts_benchmark (--ode), sir_stochastic_scaling (--sir).

Median and quartiles are computed from the raw timings written by run_benchmarks.py.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
OUTPUT = BASE / "figures"
T_MAX = 10.0
COLORS = ("#2878b5", "#c47625", "#27947d", "#8055a6", "#b65370")
MARKERS = ("o", "s", "^", "D", "v")
MODELS = {
    "seir": ("lagrange_rk4", "stage-aligned(RK4)",
             "matrix_phi_reconstruction(RK4)", "matrix_phi_blockdiag(RK4)", "matrix_phi_blocktri(RK4)"),
    "secirts": ("lagrange_rk4", "stage-aligned(RK4)",
                "matrix_phi(RK4)", "matrix_phi_blockdiag(RK4)"),
}
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 9.5, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.dpi": 220,
}

def heatmap_scale(grids):
    """Use the measured range, with white at one and most space for speedups."""
    values = np.concatenate([grid[2].ravel() for grid in grids])
    lower_unit = 10. ** (np.floor(np.log10(values.min())) - 1)
    upper_unit = 10. ** np.floor(np.log10(values.max())) / 2
    lower = np.floor(values.min() / lower_unit) * lower_unit
    upper = np.ceil(values.max() / upper_unit) * upper_unit
    norm = LogNorm(vmin=lower, vmax=upper)
    neutral = float(norm(1.))
    cmap = LinearSegmentedColormap.from_list("speedup", [
        (0., COLORS[1]), (neutral, "#f7f4ef"),
        (neutral + .45 * (1 - neutral), "#9ecae1"),
        (neutral + .75 * (1 - neutral), "#4292c6"), (1., "#08519c")], N=2048)
    return norm, cmap


def summarize(values):
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return dict(median=float(median), q25=float(q25), q75=float(q75))


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def load_results(rows, model, series):
    """Total CPU seconds for all G locations: median and quartiles of the 21 recorded runs."""
    cases = {}
    for r in rows:
        if r["model"] == model and int(r["series"]) == series:
            key = r["variant"], int(r["commuters"]), int(r["ages"]), float(r["dt"])
            cases.setdefault(key, []).append(float(r["cpu_us"]))
    result = []
    for (method, commuters, ages, dt), values in cases.items():
        stats = summarize(values)
        result.append(dict(method=method, commuters=commuters, ages=ages, steps=T_MAX / dt,
                           cpu_s=stats["median"] / 1e6, q25_s=stats["q25"] / 1e6, q75_s=stats["q75"] / 1e6))
    return result


def legend_handles(model):
    labels = ("Direct integration", "Stage-aligned", r"Full $\Phi$", r"Block diag. $\Phi$", r"Block tri. $\Phi$")
    return [Line2D([], [], color=color, marker=marker, markersize=4.3,
                   markeredgecolor="white", markeredgewidth=.4, label=label)
            for color, marker, label in zip(COLORS, MARKERS, labels[:len(MODELS[model])])]


def speedup_grid(rows, reference, target):
    """Match configurations before dividing reference time by target time."""
    ref = {(r["ages"], r["commuters"]): r["cpu_s"] for r in rows if r["method"] == reference}
    tgt = {(r["ages"], r["commuters"]): r["cpu_s"] for r in rows if r["method"] == target}
    if not ref or ref.keys() != tgt.keys():
        raise ValueError(f"Unmatched configurations: {reference}, {target}")
    ages = sorted({key[0] for key in ref})
    commuters = sorted({key[1] for key in ref})
    values = np.array([[ref[a, c] / tgt[a, c] for c in commuters] for a in ages])
    return ages, commuters, values


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", pad=9)


def runtime_grid(ax):
    """Shared grid styling for deterministic and stochastic runtime panels."""
    ax.grid(which="major", axis="both", color=".88", linewidth=.5)
    ax.grid(which="minor", axis="y", color=".94", linewidth=.3)
    ax.set_axisbelow(True)


def plot_lines(ax, rows, methods, x_key):
    for method, color, marker in zip(methods, COLORS, MARKERS):
        selected = sorted((r for r in rows if r["method"] == method), key=lambda r: r[x_key])
        if not selected:
            raise ValueError(f"Missing series: {method}")
        ax.plot([r[x_key] for r in selected], [r["cpu_s"] for r in selected],
                color=color, marker=marker, markersize=4.3,
                markeredgecolor="white", markeredgewidth=.4, zorder=3)
        ax.fill_between([r[x_key] for r in selected], [r["q25_s"] for r in selected],
                        [r["q75_s"] for r in selected], color=color, alpha=.15, linewidth=0)
    ax.set_yscale("log")
    ax.set_ylabel("Total CPU time (s)")
    runtime_grid(ax)


def plot_group_scaling(ax, rows, methods):
    selected = [r for r in rows if r["ages"] == 6]
    plot_lines(ax, selected, methods, "commuters")
    ax.set_xscale("log", base=2)
    ax.set_xlim(.8, 1280)
    # Label a subset, but retain every measured power of two as a tick and point.
    ax.set_xticks([1, 8, 64, 1024], ["1", "8", "64", "1024"])
    ax.set_xticks([2, 4, 16, 32, 128, 256, 512], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_xlabel(r"Commuter groups $G-1$")
    ax.text(.03, .97, r"$N_A=6$", transform=ax.transAxes,
            va="top", fontsize=8.5, color=".35")
    title(ax, "a", "Group scaling")


def plot_step_scaling(ax, rows, methods):
    configurations = {(r["commuters"], r["ages"]) for r in rows}
    if configurations != {(512, 6)}:
        raise ValueError("The step-count panel expects 512 commuter groups and six age groups.")
    plot_lines(ax, rows, methods, "steps")
    ax.set_xscale("log")
    ax.set_xlim(4, 250)
    ax.set_xticks([5, 20, 200], ["5", "20", "200"])
    ax.set_xticks([10, 50, 100], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.set_xlabel("Integration steps")
    ax.text(.03, .97, "$G-1=512$\n$N_A=6$", transform=ax.transAxes,
            va="top", fontsize=8.5, color=".35")
    title(ax, "b", "Step count")


def plot_speedup_distribution(ax, grids):
    rng = np.random.default_rng(4)
    positions = list(reversed(range(len(grids))))
    for y, (_, _, values), color in zip(positions, grids, COLORS):
        # Match the original commuter-major ordering of the jittered points.
        values = values.T.ravel()
        ax.scatter(values, y + rng.normal(0., .06, len(values)), s=12,
                   color=color, alpha=.25, edgecolors="none", zorder=2)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        ax.hlines(y, values.min(), values.max(), color=color, alpha=.2, linewidth=1)
        ax.hlines(y, q25, q75, color=color, linewidth=4.5, alpha=.8, zorder=3)
        ax.scatter(median, y, color=color, s=35, edgecolor="white", linewidth=.6, zorder=4)
        ax.annotate(f"{median:.1f}×", (median, y), xytext=(3 if median < 1.5 else 0, 9),
                    textcoords="offset points", ha="left" if median < 1.5 else "center", color=color, fontsize=8.5)
    ax.axvline(1., color=".3", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    lower, upper = ax.get_xlim()
    ax.set_xticks(10. ** np.arange(np.ceil(np.log10(lower)), np.floor(np.log10(upper)) + 1))
    ax.set_ylim(-.6, len(grids) - .4)
    ax.set_yticks(positions, ["vs Direct", "vs Stage", r"vs Full $\Phi$", "vs Block diag."][:len(grids)])
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xlabel("Speedup")
    ax.grid(axis="x", which="major", color=".9", linewidth=.5)
    ax.set_axisbelow(True)
    title(ax, "c", "Speedups")


def format_speedup(value):
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def plot_heatmap(ax, grid, norm, cmap, letter, reference, show_ylabel):
    ages, commuters, values = grid
    im = ax.pcolormesh(values, cmap=cmap, norm=norm,
                       edgecolors=(1, 1, 1, .25), linewidth=.4)
    for (i, j), value in np.ndenumerate(values):
        rgb = np.array(cmap(norm(value))[:3])
        color = "white" if rgb @ [.299, .587, .114] < .48 else ".1"
        ax.text(j + .5, i + .5, format_speedup(value), ha="center", va="center",
                fontsize=7, color=color)
    ax.set_xticks(np.arange(len(commuters)) + .5, commuters, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(ages)) + .5, ages)
    ax.set_xlabel(r"Commuter groups $G-1$")
    if show_ylabel:
        ax.set_ylabel(r"Age groups $N_A$")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.4)
    if reference == "stage-aligned":
        title(ax, letter, r"Speedup over $\it{stage}$-$\it{aligned}$")
    else:
        title(ax, letter, f"Speedup over {reference}")
    return im


@plt.rc_context(STYLE)
def plot_model(raw, model, output):
    methods = MODELS[model]
    rows = load_results(raw, model, 1)
    steps = load_results(raw, model, 2)
    grids = [speedup_grid(rows, reference, methods[-1]) for reference in methods[:-1]]
    norm, cmap = heatmap_scale(grids[:2])
    structured = r"Block tri. $\Phi$" if model == "seir" else r"Block diag. $\Phi$"
    fig = plt.figure(figsize=(6.8, 7.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.1], hspace=.65,
                            left=.095, right=.92, top=.93, bottom=.20)
    top = outer[0].subgridspec(1, 3, width_ratios=[1, 1, .85], wspace=.60)
    bottom = outer[1].subgridspec(1, 2, wspace=.28)
    ax_a, ax_b, ax_c = [fig.add_subplot(top[0, i]) for i in range(3)]
    ax_d, ax_e = [fig.add_subplot(bottom[0, i]) for i in range(2)]
    # The heatmaps use the space reserved for the cloud's right-hand labels above.
    for ax, left in zip((ax_d, ax_e), (.095, .565)):
        position = ax.get_position()
        ax.set_position([left, position.y0, .415, position.height])
    plot_group_scaling(ax_a, rows, methods)
    plot_step_scaling(ax_b, steps, methods)
    plot_speedup_distribution(ax_c, grids)
    plot_heatmap(ax_d, grids[0], norm, cmap, "d", "direct integration", True)
    im = plot_heatmap(ax_e, grids[1], norm, cmap, "e", "stage-aligned", False)

    handles = legend_handles(model)
    pos_a, pos_b, pos_d = ax_a.get_position(), ax_b.get_position(), ax_d.get_position()
    legend_x = .53
    legend_y = (pos_a.y0 + pos_d.y1) / 2 - .015
    legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(legend_x, legend_y),
                        ncol=3, frameon=False, handlelength=1.5, columnspacing=1.1)
    for label in legend.get_texts():
        if label.get_text() == "Stage-aligned":
            label.set_fontstyle("italic")
    cax = fig.add_axes([pos_d.x0, .065, ax_e.get_position().x1 - pos_d.x0, .017])
    ticks = [v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
             if norm.vmin <= v <= norm.vmax]
    if model == "seir":
        ticks.insert(0, norm.vmin)
    colorbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks,
                            format=FuncFormatter(lambda value, _: f"{value:g}"))
    colorbar.set_label(f"Speedup of {structured[0].lower() + structured[1:]}", fontsize=9.5)
    colorbar.ax.axvline(1., color=".2", linewidth=.7)

    for extension in ("pdf", "png"):
        path = output / f"{model}_benchmark.{extension}"
        fig.savefig(path, bbox_inches="tight", pad_inches=.08)
        print(f"Saved: {path}")
    plt.close(fig)


# Stochastic SIR scaling (sir_stochastic_scaling).
DIRECT, HISTORY = '#2878b5', '#c47625'
SIR_METHODS = [('direct', 0., DIRECT, 'o', '-', 'Direct CTMC'),
               ('history', 0., HISTORY, 's', '-', 'History reconstruction'),
               ('tau', .0078125, '#8055a6', 'D', '-.', r'History $\tau$-leaping, $\tau=1/128$ day')]


def marker_style(method, color):
    return dict(markersize=4.3, markerfacecolor=color, markeredgecolor='white', markeredgewidth=.4)


def load_sir_stage(job, stage):
    """Median and quartiles (ms) per case of one stage (groups or ages) of the SIR timing job."""
    cases = {}
    for r in read_rows(next((job / stage).rglob('sir_stochastic_benchmarks.csv'))):
        key = r['scenario'], int(r.get('ages') or 1), int(r['groups']), r['method'], float(r['tau'])
        cases.setdefault(key, []).append(float(r['seconds']))
    return [dict(scenario=s, ages=a, groups=g, method=m, tau=t, **{k + '_ms': v * 1000 for k, v in summarize(values).items()})
            for (s, a, g, m, t), values in cases.items()]


def sir_title(ax, letter, text):
    ax.set_title(f'({letter}) {text}', loc='left', pad=9)
    ax.set_axisbelow(True)


def runtime(ax, rows, key, methods):
    for method, tau, color, marker, linestyle, label in methods:
        selected = sorted((r for r in rows if r['method'] == method and r['tau'] == tau), key=lambda r:r[key])
        if not selected:
            raise ValueError(f'Missing timing series: {method}, {tau}')
        xs = np.array([r[key] for r in selected])
        ax.plot(xs, [r['median_ms'] for r in selected], color=color, marker=marker,
                linestyle=linestyle, zorder=3, **marker_style(method, color))
        ax.fill_between(xs, [r['q25_ms'] for r in selected], [r['q75_ms'] for r in selected], color=color, alpha=.15, linewidth=0)
    ax.set_yscale('log')
    ax.set_ylabel('Total runtime (ms)')
    runtime_grid(ax)
    if key == 'groups':
        ax.set_xscale('log', base=2)
        ax.set_xlim(.8,1280)
        ax.set_xticks([1,8,64,1024], ['1','8','64','1024'])
        ax.set_xticks([2,4,16,32,128,256,512], minor=True)
        ax.tick_params(axis='x', which='minor', labelbottom=False)
        ax.set_xlabel(r'Origin groups $G$')
    else:
        ax.set_xticks(range(1,7))
        ax.set_xlabel(r'Age groups $N_A$')


@plt.rc_context(STYLE)
def plot_sir_scaling(job, results, output):
    cluster, ages = load_sir_stage(job, 'groups'), load_sir_stage(job, 'ages')
    # Only the exact pair and the step size that is indistinguishable from the exact solution
    # (sir_tau_accuracy, panel d); group-resolved tau leaping is discussed in the text.
    methods = SIR_METHODS
    accuracy = json.loads((results/'sir_tau_analysis.json').read_text())
    fig = plt.figure(figsize=(6.8, 8.0))
    grid = fig.add_gridspec(4,2, height_ratios=[1,.2,1,1.15], left=.12,right=.98,top=.96,bottom=.15,hspace=.70,wspace=.47)
    a,b = fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])
    c,d = fig.add_subplot(grid[2,0]),fig.add_subplot(grid[2,1])
    e = fig.add_subplot(grid[3,:])
    legend = fig.add_subplot(grid[1,:]); legend.set_axis_off()
    sir_title(a,'a','SIR: group scaling')
    runtime(a,[r for r in cluster if r['scenario']=='scaling'],'groups',methods)
    sir_title(b,'b','Age-structured SIR')
    runtime(b,[r for r in ages if r['ages']==6],'groups',SIR_METHODS[:2])
    b.text(.03,.97,r'$N_A=6$',transform=b.transAxes,va='top',fontsize=8.5,color='.35')
    handles=[Line2D([],[],color=color,marker=marker,linestyle=ls,label=label,**marker_style(method,color))
             for method,_,color,marker,ls,label in methods]
    legend.legend(handles=handles,loc='center',ncol=3,frameon=False,columnspacing=1.,handlelength=2.4,fontsize=8.5)
    sir_title(c,'c','Age scaling')
    runtime(c,[r for r in ages if r['groups']==1024],'ages',SIR_METHODS[:2])
    c.text(.03,.97,r'$G=1024$',transform=c.transAxes,va='top',fontsize=8.5,color='.35')
    sir_title(d,'d',r'Accuracy and runtime ($G=10$)')
    cases=[r for r in cluster if r['scenario']=='accuracy']
    steps=np.array([r['tau'] for r in accuracy['accuracy']])
    costs=[next(r['median_ms'] for r in cases if r['method']=='tau' and r['tau']==dt) for dt in steps]
    errors=[r['max_cdf_gap'] for r in accuracy['accuracy']]
    d.plot(costs,errors,'o-',color='.2',markersize=4,label='History')
    # Sampling noise of two exact samples of the same size (sir_stochastic, panel c).
    null=json.loads((results/'sir_null_gaps.json').read_text())
    noise=null['sizes'][str(accuracy['samples_per_tau_and_time'])]['null_quantiles']
    d.axhspan(noise['0.05'],noise['0.95'],color='.82',linewidth=0,zorder=0)
    d.text(.97,noise['0.05']*.82,'Sampling noise',transform=d.get_yaxis_transform(),ha='right',va='top',fontsize=8,color='.35')
    history=next(r for r in cases if r['method']=='history')
    d.plot(history['median_ms'],accuracy['exact_vs_exact_max_cdf_gap'],'s',color=HISTORY)
    labels=[(1.,(5,-12),'left'),(.125,(6,-3),'left'),(.0078125,(-7,3),'right')]
    for dt,offset,align in labels:
        idx=int(np.where(steps==dt)[0][0]); label='1' if dt==1 else f'1/{round(1/dt)}'
        d.annotate(label,(costs[idx],errors[idx]),xytext=offset,textcoords='offset points',fontsize=8.5,ha=align)
    d.set_xscale('log');d.set_xlabel('Total runtime (ms)');d.set_ylabel('Max. CDF difference')
    d.set_yscale('log'); d.set_ylim(.01,1.4)
    d.grid(which='major',axis='both',color='.88',linewidth=.5)
    # These are the age-structured implementation's timings, including N_A=1.
    age_values=sorted({r['ages'] for r in ages});groups=sorted({r['groups'] for r in ages})
    timing={(r['ages'],r['groups'],r['method']):r['median_ms'] for r in ages if r['method'] in ('direct','history')}
    speedups=np.array([[timing[ag,g,'direct']/timing[ag,g,'history'] for g in groups] for ag in age_values])
    norm,cmap=heatmap_scale([(age_values,groups,speedups)])
    sir_title(e,'e','History speedup over direct CTMC')
    e.grid(False)
    im=e.pcolormesh(speedups,cmap=cmap,norm=norm,edgecolors=(1,1,1,.3),linewidth=.4)
    for (row,col),value in np.ndenumerate(speedups):
        color='white' if np.array(cmap(norm(value))[:3]) @ [.299,.587,.114] < .48 else '.1'
        e.text(col+.5,row+.5,format_speedup(value),ha='center',va='center',fontsize=8.3,color=color)
    e.set_xticks(np.arange(len(groups))+.5,groups);e.set_yticks(np.arange(len(age_values))+.5,age_values)
    e.set_xlabel(r'Origin groups $G$');e.set_ylabel(r'Age groups $N_A$')
    for spine in e.spines.values(): spine.set_visible(True);spine.set_linewidth(.4)
    cax=fig.add_axes([.12,.052,.86,.014])
    ticks=[v for v in [.5,1,2,5,10,20,50,100] if norm.vmin<=v<=norm.vmax]
    cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks,format=FuncFormatter(lambda x,_:f'{x:g}'))
    cb.set_label('Direct CTMC / history runtime');cb.ax.axvline(1,color='.2',linewidth=.7)
    output.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf','png'):
        path=output/f'sir_stochastic_scaling.{ext}'
        fig.savefig(path,bbox_inches='tight',pad_inches=.08);print(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ode", type=Path, help="Job folder of run_benchmarks.py ode, e.g. results/benchmarks_ode/JOB")
    parser.add_argument("--sir", type=Path, help="Job folder of run_benchmarks.py sir, e.g. results/benchmarks_sir/JOB")
    parser.add_argument("--results", type=Path, default=RESULTS, help="Folder with sir_tau_analysis.json and sir_null_gaps.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not args.ode and not args.sir:
        parser.error("Supply --ode and/or --sir")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.ode:
        raw = read_rows(args.ode / "ode_raw.csv")
        for model in MODELS:
            plot_model(raw, model, args.output)
    if args.sir:
        plot_sir_scaling(args.sir, args.results, args.output)
