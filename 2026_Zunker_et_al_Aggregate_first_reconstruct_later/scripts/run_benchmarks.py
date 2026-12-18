#!/usr/bin/env python3
"""Serial runtime benchmarks of the paper (Release build of this folder, one pinned core).

ode: deterministic SEIR and SECIRTS series (Google Benchmark, first of 22 repetitions discarded)
     -> OUTPUT/ode_raw.csv
sir: stochastic SIR, G = 1..1024 groups, without (stage groups) and with ages (stage ages),
     one warmup and 21 recorded runs per case -> OUTPUT/<stage>/sir_stochastic_benchmarks.csv
Cases run in random order. Plots: plot_benchmarks.py --ode OUTPUT or --sir OUTPUT.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DT = [.05, .1, .2, .5, 1., 2.]
TARGETS = {'seir': 'ode_seir_benchmark_w_sim', 'secirts': 'ode_secirts_benchmark_stage_aligned'}
GROUPS = [2**i for i in range(11)]


def ode_cases():
    result = []
    for model in TARGETS:
        variants = ['lagrange_rk4', 'stage-aligned(RK4)', 'matrix_phi_blockdiag(RK4)',
                    'matrix_phi_reconstruction(RK4)' if model == 'seir' else 'matrix_phi(RK4)']
        if model == 'seir':
            variants += ['matrix_phi_blocktri(RK4)']
        for variant in variants:
            for commuters in GROUPS:
                for ages in ([1, 2, 3, 4, 5, 6, 8, 12, 16] if model == 'seir' else range(1, 7)):
                    result.append(dict(model=model, series=1, variant=variant, commuters=commuters,
                                       ages=ages, dt=1., name=f'{variant}/{commuters}/{ages}'))
            for k, dt in enumerate(DT):
                result.append(dict(model=model, series=2, variant=variant, commuters=512,
                                   ages=6, dt=dt, name=f'{variant}/dt/512/6/{k}'))
    return result


def sir_cases(stage):
    cases = [('scaling', g, method, tau) for g in GROUPS for method in ('direct', 'history', 'tau')
             for tau in ((.125, .0078125) if method == 'tau' else (0.,))]
    cases += [('accuracy', 10, 'direct', 0.), ('accuracy', 10, 'history', 0.)]
    cases += [('accuracy', 10, 'tau', tau) for tau in (1., .5, .25, .125, .03125, .0078125)]
    cases += [(scenario, g, 'tau_direct', tau) for scenario, g, method, tau in cases if method == 'tau']
    if stage == 'ages':
        return [(*case, age) for case in cases if case[0] == 'scaling' for age in range(1, 7)]
    return [(*case, None) for case in cases]


def run(command, **kwargs):
    print(' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def run_ode(build, output):
    grid = ode_cases()
    random.Random(20260917).shuffle(grid)
    raw = output / 'deterministic'
    raw.mkdir()
    with (output / 'ode_raw.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=[*grid[0], 'rep', 'iterations', 'cpu_us', 'wall_us'])
        writer.writeheader()
        for i, case in enumerate(grid):
            path = raw / f'{i:04d}.json'
            with (raw / f'{i:04d}.log').open('w') as log:
                run([build / 'bin' / TARGETS[case['model']], '--benchmark_filter=^' + re.escape(case['name']) + '$',
                     '--benchmark_out_format=json', '--benchmark_report_aggregates_only=false',
                     '--benchmark_repetitions=22', f'--benchmark_out={path}'], stdout=log, stderr=subprocess.STDOUT)
            rows = [r for r in json.loads(path.read_text())['benchmarks'] if r.get('run_type', 'iteration') == 'iteration']
            if len(rows) != 22 or any(r.get('error_occurred') or r['iterations'] < 1 or r['time_unit'] != 'us' for r in rows):
                raise RuntimeError(f'Unexpected benchmark records: {case}')
            for rep, row in enumerate(rows[1:]):
                writer.writerow(dict(case, rep=rep, iterations=row['iterations'], cpu_us=row['cpu_time'], wall_us=row['real_time']))
            f.flush()


def run_sir(build, output):
    for stage in ('groups', 'ages'):
        (output / stage).mkdir()
        timings = output / stage / 'sir_stochastic_benchmarks.csv'
        timings.write_text('scenario,method,groups,tau,rep,seconds,events,peak_rss_kib,seed,rng_rep'
                           + (',ages' if stage == 'ages' else '') + '\n')
        # The group-resolved tau kernel must reproduce production history tau leaping draw for draw.
        run([build / 'bin/sir_tau_study', 'check'])
        if stage == 'ages':
            run([build / 'bin/check_sir_age'])
        cases = sir_cases(stage)
        random.Random(20260917).shuffle(cases)
        for scenario, groups, method, tau, age in cases:
            run([build / 'bin/sir_tau_study', 'benchmark', method, groups, tau, 21, scenario, timings,
                 *([] if age is None else [age])])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('suite', choices=['ode', 'sir'])
    parser.add_argument('--output', type=Path, required=True, help='fresh directory')
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    args = parser.parse_args()
    build, output = args.build.resolve(), args.output.resolve()
    if not re.search(r'^CMAKE_BUILD_TYPE:\w+=Release$', (build / 'CMakeCache.txt').read_text(), re.M):
        parser.error(f'Timings require a Release build: {build}')
    if output.exists():
        parser.error('Use a fresh output directory to prevent mixed results.')
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    output.mkdir(parents=True)
    (run_ode if args.suite == 'ode' else run_sir)(build, output)
    (output / 'COMPLETE').write_text('All requested timing cases completed.\n')


if __name__ == '__main__':
    main()
