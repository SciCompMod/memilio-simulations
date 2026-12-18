"""python -m ctsurv <command>

    check     runs/<name>.toml                validate the run file and its experiment directory
    seeds     runs/<name>.toml                print the seed indices (for scripts)
    preflight runs/<name>.toml                the checks generation must pass
    validate  runs/<name>.toml                within-host predictions against published values
    generate  runs/<name>.toml --seed K [--task i/n] [--workers N]
    missing   runs/<name>.toml --seed K       number of blocks of the pool still to generate
    burnin    runs/<name>.toml --seed K       stationarity (open) or synchronisation (closed)
                                             check on a complete pool; --all-windows (closed)
                                             also measures windows before first_window
    analyse   results/<name>/seed_<k> [--models ...] [--run-dir DIR] [--members M] [--samples N]
              [--part k/K] [--wsd-patience P] [--reuse ANALYSIS_DIR [--train-channels ct]]
              [--ct-view VIEW] [--report-ct CT] [--summary-dim D] [--batch-size B]
              [--learning-rate LR] [--r0-below R0] [--targets theta|pathogen]
    targets   runs/<name>.toml --seed K       the pathogen targets of every run (ctsurv.targets)
"""

import argparse
import sys

from . import experiment


def main(argv=None):
    """Parse `argv` (default: sys.argv) and run the command; returns the exit status. Without --seed
    the run file's first seed is used."""
    p = argparse.ArgumentParser(prog="python -m ctsurv", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "seeds", "preflight", "validate", "generate",
                                       "missing", "burnin", "analyse", "targets"])
    p.add_argument("target", help="a run file, or for `analyse` a pool directory")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--all-windows", action="store_true",
                   help="burnin (closed): also measure windows before [analysis] first_window")
    p.add_argument("--task", default=None, help="i/n: this array task's share of the blocks")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--models", nargs="+", default=None, help="data configurations (pool.CONFIGS)")
    p.add_argument("--samples", type=int, default=500, help="posterior draws per calibration row")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--members", type=int, default=1,
                   help="networks per channel (an ensemble), trained under warmup-stable-decay, one "
                        "process each; the budget is chosen per channel on ensemble validation loss")
    p.add_argument("--wsd-patience", type=int, default=None,
                   help="stop the stable run after this many consecutive checkpoints worse than "
                        "the best (default wsd.PATIENCE); 0 runs the whole grid")
    p.add_argument("--part", default=None, metavar="k/K",
                   help="train and validate on part k (1-based) of K disjoint parts of the pool; "
                        "evaluate on the whole pool's test runs")
    p.add_argument("--reuse", default=None, metavar="ANALYSIS_DIR",
                   help="evaluate the networks saved in a finished analysis of this pool (e.g. "
                        "analyses/final_01) instead of training")
    p.add_argument("--train-channels", nargs="+", choices=("ct", "bin"), default=None,
                   help="with --reuse: train these channels anew and reuse the others")
    p.add_argument("--ct-view", default="histogram",
                   choices=("histogram", "moments", "quantiles", "placebo"),
                   help="what the Ct channel shows (pool.CT_VIEWS): the histogram, per-day moments or "
                        "quantiles of Ct, or a placebo whose true Delta is zero")
    p.add_argument("--report-ct", type=float, default=None,
                   help="a laboratory's reporting cutoff: positives whose Ct rounds to ceil(REPORT_CT) or above "
                        "count as negative")
    p.add_argument("--r0-below", type=float, default=None,
                   help="train, validate and test only on runs whose implied R0 is below this")
    p.add_argument("--targets", default="theta", choices=("theta", "pathogen"),
                   help="what the networks infer: the parameters theta or the pathogen quantities "
                        "(analyse.TARGETS)")
    # network settings: defaults in ctsurv.networks
    p.add_argument("--summary-dim", type=int, default=None, help="summary size of the networks trained")
    p.add_argument("--batch-size", type=int, default=None, help="batch size of the networks trained")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="peak learning rate of the networks trained")
    a = p.parse_args(argv)

    if a.command == "analyse":
        from . import analyse, pool
        part = None
        if a.part:
            k, K = a.part.split("/")
            part = (int(k) - 1, int(K))
        settings = {k: v for k, v in (("summary_dim", a.summary_dim), ("batch_size", a.batch_size),
                                      ("learning_rate", a.learning_rate)) if v is not None}
        analyse.run(a.target, configs=tuple(a.models or pool.CONFIGS), run_dir=a.run_dir,
                    n_samples=a.samples, members=a.members, ct_view=a.ct_view, report_ct=a.report_ct,
                    r0_below=a.r0_below,
                    reuse=a.reuse, train_channels=a.train_channels, wsd_patience=a.wsd_patience,
                    part=part, targets=a.targets, **settings)
        return 0

    exp = experiment.load(a.target)
    seed = a.seed if a.seed is not None else exp.seeds[0]
    if a.command == "check":
        from . import pool
        pool.claim(exp, create=False)
        print(f"{exp.name}: model {exp.model.name}, regime {exp.regime.name}, prior "
              f"{exp.prior_setting}, N = {exp.population:,}, rates {exp.rate_lo:g}-{exp.rate_hi:g} "
              f"per 100k per day, cadences {exp.periods}\n  pool {exp.pool_runs:,} runs, seeds "
              f"{exp.seeds}; analysis { {k: 'all' if v is None else v for k, v in exp.sizes.items()} }; "
              f"windows {list(exp.window_starts)}")
    elif a.command == "seeds":
        print(" ".join(map(str, exp.seeds)))
    elif a.command == "preflight":
        from . import simulate
        print("\n".join(simulate.preflight(exp)))
    elif a.command == "validate":
        from . import validate
        print("\n".join(validate.report(exp)))
    elif a.command == "generate":
        from . import pool
        task = tuple(int(x) for x in a.task.split("/")) if a.task else None
        pool.generate(exp, seed, workers=a.workers, task=task)
    elif a.command == "missing":
        from . import pool
        print(len(pool.missing_blocks(exp, seed)))
    elif a.command == "burnin":
        from . import burnin
        ok, message = burnin.check(exp, seed, all_windows=a.all_windows)
        print(message)
        return 0 if ok else 1
    elif a.command == "targets":
        from . import targets
        print(targets.write(exp, seed, workers=a.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
