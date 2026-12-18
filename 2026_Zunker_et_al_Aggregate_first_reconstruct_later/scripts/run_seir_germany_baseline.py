#!/usr/bin/env python3
"""Deterministic Germany SEIR: wall times of direct vs. Phi for several mobility-edge fractions
and RK4 accuracy against dt/2 and dt/4 (on one pinned core). Plot: plot_germany.py --ode OUTPUT."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def differences(first, second):
    maximum, total, n = 0., 0., 0
    with first.open() as fa, second.open() as fb:
        for a, b in itertools.zip_longest(csv.DictReader(fa), csv.DictReader(fb)):
            if a is None or b is None or any(a[k] != b[k] for k in ('day', 'county', 'age')):
                raise ValueError('Unmatched deterministic outputs')
            for state in 'SEIR':
                d = abs(float(a[state]) - float(b[state])); maximum = max(maximum, d); total += d; n += 1
    return dict(max_abs=maximum, mean_abs=total / n, counts_compared=n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/seir_germany_baseline')
    parser.add_argument('--repeats', type=int, default=21)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--edge-fractions', default='.25,.5,.75,1')
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--dt', type=float, default=.1)
    args = parser.parse_args()
    fractions = [float(x) for x in args.edge_fractions.split(',')]
    executable, output = args.build.resolve() / 'bin/seir_germany', args.output.resolve()
    if output.exists():
        parser.error('Output directory must be new')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    output.mkdir(parents=True)
    # Influenza-like illustration without interventions; inputs from data/Germany (relative to ROOT).
    common = ['--integer-inputs', '--scenario', 'baseline', '--days', args.days, '--seed-county', 9162, '--latent-days', 1.6,
              '--infectious-days', 1., '--r0', 1.4, '--exposed', 100, '--infected', 20]
    records, first, network, refinements = [], {}, {}, {}
    tasks = [(f, method, r) for r in range(-args.warmup, args.repeats) for f in fractions for method in ('direct', 'phi')]
    warm, measured = [t for t in tasks if t[2] < 0], [t for t in tasks if t[2] >= 0]
    random.Random(20260925).shuffle(measured)
    with (output / 'run.log').open('w') as log:
        def run(*arguments):
            command = list(map(str, [executable, *common, *arguments]))
            log.write('COMMAND ' + repr(command) + '\n'); log.flush()
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

        for f, method, repeat in warm + measured:
            folder = output / 'cases' / f'f{f:g}_{method}_r{repeat}'
            run('--edge-fraction', f, '--dt', args.dt, '--method', method, '--output', folder,
                '--detailed-output' if repeat == 0 else '--summary-only')
            info = json.loads((folder / 'summary.json').read_text())
            if repeat >= 0:
                records.append(dict(edge_fraction=f, method=method, repeat=repeat, seconds=info['runs'][0]['wall_seconds']))
                network[str(f)] = {k: info[k] for k in ('positive_mobility_edges', 'input_positive_edges', 'actual_intercounty_group_routes',
                                                        'actual_commuters_per_departure', 'input_commuters_per_departure')}
            if repeat == 0:
                first[f, method] = folder
        for dt in (args.dt / 2, args.dt / 4):
            for method in ('direct', 'phi'):
                refinements[dt, method] = output / 'cases' / f'reference_dt{dt:g}_{method}'
                run('--edge-fraction', 1, '--dt', dt, '--method', method, '--output', refinements[dt, method], '--detailed-output')
    with (output / 'timings.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    benchmarks = []
    for f in fractions:
        for method in ('direct', 'phi'):
            values = [r['seconds'] for r in records if r['edge_fraction'] == f and r['method'] == method]
            benchmarks.append(dict(edge_fraction=f, method=method, n=len(values), mean_seconds=statistics.mean(values),
                                   sd_seconds=statistics.stdev(values) if len(values) > 1 else 0., median_seconds=statistics.median(values)))
    trajectories = lambda folder: folder / 'home_trajectories.csv'
    reference = []
    for dt in (args.dt, args.dt / 2, args.dt / 4):
        for method in ('direct', 'phi'):
            folder = first.get((1., method)) if dt == args.dt else refinements[dt, method]
            if folder:
                reference.append(dict(dt=dt, method=method, **differences(trajectories(folder), trajectories(refinements[args.dt / 4, 'direct']))))
    summary = dict(edge_fractions=fractions, days=args.days, dt=args.dt, repeats=args.repeats, warmup=args.warmup,
                   benchmarks=benchmarks, networks=network, reference_errors=reference, reference_dt=args.dt / 4,
                   matched_method_errors=[dict(edge_fraction=f, **differences(trajectories(first[f, 'direct']), trajectories(first[f, 'phi'])))
                                          for f in fractions],
                   first_runs={f'{f:g}_{m}': str(p.relative_to(output)) for (f, m), p in first.items()})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Complete:', output)


if __name__ == '__main__':
    main()
