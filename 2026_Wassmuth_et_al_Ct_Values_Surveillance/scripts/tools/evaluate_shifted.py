"""Evaluate trained networks on a pool from ANOTHER generator: misspecification.

    python scripts/tools/evaluate_shifted.py results/misspec_low_peak_closed/seed_1 \\
        [--source results/closed_full_100k/seed_1/analyses/final_01] [--configs survey concat ...]
        [--splits test] [--samples 500]

The networks of `--source` (default: the target's regime's full, final_01) were trained on the
full model. Here they see data from the target pool, whose generator differs in one value while
theta is drawn from the same prior. Per data
configuration, written to <target>/evaluations/<source tag>/<configuration>/:

  per_row.npz    R_ct, R_bin (log q - log p at the true theta, the source's prior) per window, with
                 run_id, prevalence, detected positives, the laboratory offset, the window offset and
                 the run's implied R0 (those the pool stores)
  summary.json   Delta and both channels' R with run-clustered SEs, next to the source's own
                 in-distribution values; HPD and marginal 90% coverage and claimed-minus-delivered
                 information (K - R) on one window per run, from `--samples` posterior draws

A configuration whose summary.json exists is skipped.

Under misspecification Delta is no longer an information about the target generator: it measures
how much better the Ct-channel network's density at the truth is than the count channel's when both
are wrong in the same way. Coverage says whether either becomes overconfident.

Generator pools reuse the full model's run identifiers, and a run's draws depend only on (seed,
run_id): run n of a generator has the same theta, design, offset, arrivals and simulator seed as
full-model run n. So only the generator's TEST runs may be used (`--splits test`, the default) --
their twins are full-model test runs no network was trained on -- and each window is also compared
with its twin, the same run and window in the full model (`paired` in summary.json: the change in
each channel's R and in Delta, run-clustered), which removes the variation between runs from the
comparison.
"""

import argparse
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctsurv import analyse, networks, pool                            # noqa: E402
from ctsurv.analyse import CHANNELS, network_seed, prior_logpdf  # noqa: E402
from ctsurv.experiment import of_pool                                 # noqa: E402
from ctsurv.model import THETA                                        # noqa: E402
from ctsurv.stats import clustered_se, coverage, hpd_coverage         # noqa: E402

#: Per-window columns copied from the pool into per_row.npz (those present).
KEEP = ("run_id", "prevalence", "detected_positives", "ct_offset", "window_offset", "implied_r0")


def _concat(parts):
    """The arrays of several pool loads joined key by key (keys of the first)."""
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def load(exp, seed, cfg, splits, one_window=False):
    """Configuration `cfg`'s windows (one per run if `one_window`) of pool `exp`/`seed` over `splits`,
    as one pool.load dict (rows concatenated over the splits); splits without runs are left out (none at all raises IndexError)."""
    parts = []
    for split in splits:
        n = pool.split_runs(exp.pool_dir(seed), split)
        if n:
            parts.append(pool.load(exp, seed, split, n, cfg, one_window=one_window))
    return _concat(parts)


def ms(v, rid):
    """{"value": mean, "se": SE clustered by run id `rid`} over the finite entries of `v`; both per
    row (rows,)."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return {"value": float(v[ok].mean()), "se": float(clustered_se(v[ok], rid[ok]))}


def _paired(src_rows, data, R):
    """Each target window against its twin in the source analysis (same run_id and window_offset):
    `src_rows` is its per_row.npz (run_id, window_offset, R_ct, R_bin used, each (source rows,)),
    `data` the target's pool.load dict and `R` {channel: (rows,)} its R per window. Returns
    the mean change in R per channel and in Delta, with run-clustered SEs, over the windows found in
    both. None when the source has no per_row.npz or it lacks the windows (e.g. other splits)."""
    if not Path(src_rows).is_file():
        return None
    z = np.load(src_rows)
    # one integer per (run_id, window_offset)
    key = lambda rid, wo: rid.astype(np.int64) * 100_000 + wo.astype(np.int64)   # noqa: E731
    src = {k: i for i, k in enumerate(key(z["run_id"].ravel(), z["window_offset"].ravel()))}
    tk = key(np.asarray(data["run_id"]).ravel(), np.asarray(data["window_offset"]).ravel())
    hit = np.array([k in src for k in tk])
    if not hit.any():
        return None
    j = np.array([src[k] for k in tk[hit]])
    rid = np.asarray(data["run_id"]).ravel()[hit]
    ch = {c: np.asarray(R[c])[hit] - z[f"R_{c}"].ravel()[j] for c in ("ct", "bin")}
    return {"windows": int(hit.sum()), "windows_without_twin": int((~hit).sum()),
            "change_R": {c: ms(v, rid) for c, v in ch.items()},
            "change_delta": ms(ch["ct"] - ch["bin"], rid)}


def evaluate(target, source, cfg, splits, n_samples, out_dir):
    """Evaluate the networks of analysis `source` (its ensemble members) for
    configuration `cfg` on pool `target`'s `splits`; write per_row.npz and summary.json
    (module docstring) to `out_dir` and return the summary. Coverage and K - R use one window per run
    and `n_samples` posterior draws."""
    exp_t, seed_t = of_pool(target)
    exp_s, _ = of_pool(Path(source).parents[1])
    src = Path(source) / cfg
    data = load(exp_t, seed_t, cfg, splits)
    cal = load(exp_t, seed_t, cfg, splits, one_window=True)
    logp = prior_logpdf(exp_s.priors, {k: data[k].ravel() for k in THETA})
    logp_cal = prior_logpdf(exp_s.priors, {k: cal[k].ravel() for k in THETA})
    R, chans = {}, {}
    for ch, key in CHANNELS:
        draws_seed = network_seed(seed_t, cfg, ch, "draws")
        members = analyse.load_networks(src, key, len(glob.glob(str(src / f"{key}_m*.keras"))), draws_seed)
        ev = analyse.evaluate(members, data, cal, key, n_samples, exp_s.priors, seed=draws_seed)
        R[ch] = networks.mixture(ev["lq_test"]) - logp
        chans[ch] = {"R": ms(R[ch], data["run_id"]),
                     "hpd_coverage": hpd_coverage(ev["hpd"], n_samples),
                     "marginal_coverage_90": {k: coverage(ev["ranks"][k], n_samples)["90"] for k in THETA},
                     "overclaim": float(np.nanmean(ev["K"] - (ev["lq_true"] - logp_cal)))}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "per_row.npz", R_ct=R["ct"], R_bin=R["bin"],
                        **{k: np.asarray(data[k]).ravel() for k in KEEP if k in data})
    own = json.loads((src / "summary.json").read_text())
    paired = _paired(src / "per_row.npz", data, R)
    summary = {"target": str(target), "target_model": exp_t.model.name, "source": str(source),
               "configuration": cfg, "splits": list(splits), "rows": int(len(R["ct"])),
               "runs": int(len(np.unique(data["run_id"]))), "samples": n_samples,
               "delta": ms(R["ct"] - R["bin"], data["run_id"]), "channels": chans,
               "paired": paired,
               "source_in_distribution": {"delta": own["delta"],
                                          "R": {ch: own["channels"][ch]["R"] for ch in ("ct", "bin")}},
               "finished": datetime.now().isoformat()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    analyse.log(f"{exp_t.name} {cfg}: Delta {summary['delta']['value']:+.3f} +/- {summary['delta']['se']:.3f} "
                f"(in distribution {own['delta']['value']:+.3f}); HPD90 ct {chans['ct']['hpd_coverage']['90']:.3f} "
                f"count {chans['bin']['hpd_coverage']['90']:.3f}")
    return summary


def main(argv=None):
    """Evaluate every requested configuration not yet evaluated; exits if the target pool is incomplete
    or the source has no trained configuration."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="results/<experiment>/seed_<k> of the generator to evaluate on")
    p.add_argument("--source", default=None, help="the trained analysis (default: the regime's full model, final_01)")
    p.add_argument("--configs", nargs="+", default=None,
                   help="data configurations (default: every one the source analysis trained)")
    p.add_argument("--splits", nargs="+", default=["test"],
                   help="default test: the other splits' twins are full-model training runs")
    p.add_argument("--samples", type=int, default=500)
    a = p.parse_args(argv)
    target = Path(a.target)
    exp_t, seed_t = of_pool(target)
    if pool.missing_blocks(exp_t, seed_t):
        raise SystemExit(f"{target}: pool incomplete ({len(pool.missing_blocks(exp_t, seed_t))} blocks missing)")
    source = Path(a.source or target.parents[1] / f"{exp_t.regime.name}_full_100k" / "seed_1"
                  / "analyses" / "final_01")
    tag = f"{source.parents[2].name}_{source.name}"
    configs = a.configs or [c for c in pool.CONFIGS if (source / c / "summary.json").is_file()]
    if not configs:
        raise SystemExit(f"{source}: no trained configuration (no <configuration>/summary.json)")
    for cfg in configs:
        out = target / "evaluations" / tag / cfg
        if (out / "summary.json").is_file():
            analyse.log(f"{out} exists; skipped")
            continue
        evaluate(target, source, cfg, a.splits, a.samples, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
