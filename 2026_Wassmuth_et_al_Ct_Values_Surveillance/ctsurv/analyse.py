"""For each data configuration (pool.CONFIGS), train the Ct and the count network (an ensemble of
`members` under warmup-stable-decay, one process each; q is their mixture) and evaluate them on the
test runs.

Per test row (every window):         R = log q(theta* | x) - log p(theta*); Delta = R_ct - R_bin
Per calibration row (one per run):   K = E_q[log q(theta | x) - log p(theta)], the HPD rank of theta*
                                     and each parameter's marginal rank
For a correct posterior E[R] = E[K] and the ranks are uniform.

With targets "pathogen" the networks infer the run's pathogen quantities (pool.PATHOGEN, from the
pool's targets file: python -m ctsurv targets) in place of theta, on the windows where all are
finite. They have no prior: p is a Gaussian fitted to the training targets (meta.json "reference"),
which shifts R and K of both channels alike and leaves Delta unchanged.

    results/<name>/seed_<k>/analyses/run_NN/<config>/    (run_NN or final_NN)
        meta.json  history.json  summary.json  per_row.npz  calibration.npz  draws.npz
        histogram_<channel>_m<i>.keras per ensemble member

Arrays stored (rows: test windows; cal: calibration rows, one per test run; kept: the first
min(KEEP_ROWS, cal) calibration rows; channel ct or bin):
    per_row.npz      run_id, R_ct, R_bin and the COVARIATES (rows,); R_<channel>_members (members, rows)
    calibration.npz  run_id, K_<channel>, R_<channel>, hpd_<channel>, rank_<channel>_<parameter> and
                     the COVARIATES (cal,); n_samples a scalar
    draws.npz        run_id and truth_<parameter> (kept,); <channel>_<parameter> (kept, KEEP_DRAWS)
                     float32; theta (P,) the parameter names
"""

import contextlib
import fcntl
import json
import re
import shutil
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

from . import budget, marginal, networks, pool, wsd
from . import members as members_mod
from .experiment import OBSERVED_DAYS, of_pool
from .model import THETA, Prior
from .stats import clustered_se, coverage, hpd_coverage, log_gamma_from_ranks

#: (label, input key) of the two channels.
CHANNELS = (("ct", "histogram_ct"), ("bin", "histogram_bin"))
#: Per-row labels stored with per_row.npz and calibration.npz.
COVARIATES = ("window_offset", "rate", "period", "growth_rate", "prevalence",
              "detected_positives", "survey_positivity", "implied_r0", "ct_offset",
              "n_ever_infected", "seeded", "import_rate")
#: Posterior draws stored in draws.npz: calibration rows and draws per row.
KEEP_ROWS, KEEP_DRAWS = 2000, 250
#: What the networks infer: the parameters, or the run's pathogen quantities.
TARGETS = {"theta": THETA, "pathogen": pool.PATHOGEN}


def log(msg):
    """Print `msg` with the time of day."""
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def next_run_dir(pool_dir):
    """analyses/run_NN, NN one above the highest run_NN or final_NN in use."""
    root = Path(pool_dir) / "analyses"
    used = [int(m.group(1)) for d in (root.iterdir() if root.is_dir() else [])
            if (m := re.fullmatch(r"(?:run|final)_(\d+)", d.name))]
    return root / f"run_{max(used, default=0) + 1:02d}"


def _net_name(x_key, i):
    """Ensemble member i's file stem."""
    return f"{x_key}_m{i}"


def prior_logpdf(priors, values, keys=THETA):
    """log p, summed over `keys`, of {key: values} (any common shape) under {key: Prior}."""
    return sum(priors[k].logpdf(values[k]) for k in keys)


def _true_theta(data, keys=THETA):
    """{key: (rows,) true value} of loaded rows (pool.load stores theta as (rows, 1))."""
    return {k: data[k].ravel() for k in keys}


def _kept_draws(draws, n_samples, rows, rng, keys=THETA):
    """{key: (len(rows), KEEP_DRAWS) float32}: `rows` of the draws {key: (cal, n_samples)},
    KEEP_DRAWS random draws each, the same columns for every row (a prefix would be one member's)."""
    keep = rng.choice(n_samples, min(KEEP_DRAWS, n_samples), replace=False)
    return {k: draws[k][np.ix_(rows, keep)].astype(np.float32) for k in keys}


def target_rows(data, keys):
    """The rows of a pool.load dict whose targets `keys` are all finite, with each target also as a
    (rows, 1) column, as theta is."""
    ok = np.logical_and.reduce([np.isfinite(data[k]) for k in keys])
    out = {k: v[ok] for k, v in data.items()}
    return out | {k: out[k].reshape(-1, 1) for k in keys}


def reference(train, keys):
    """{key: Prior}: a Gaussian per target, fitted to the training rows."""
    return {k: Prior("normal", float(np.mean(train[k])), float(np.std(train[k]))) for k in keys}


def network_seed(seed, config, label, member, part=None):
    """A 31-bit seed from what identifies a network (or its draws)."""
    return zlib.crc32(f"{seed}/{config}/{label}/{member}/{part}".encode()) & 0x7FFFFFFF


@contextlib.contextmanager
def _pool_lock(pool_dir):
    """An exclusive lock per pool, so that pool loads and evaluations (the memory peaks) of
    concurrent analyses run one at a time."""
    with open(Path(pool_dir) / ".load.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def evaluate(wf, test, cal, x_key, n_samples, priors, seed, keys=THETA):
    """One channel's networks `wf` (a list) on the test and calibration rows (pool.load dicts):
    {lq_test, draws, K, lq_true, hpd, ranks}. lq_test (members, rows) is each network's log q at the
    truth of the test rows; draws {parameter, "log_q": (cal, n_samples)} come from the mixture, seeded
    with `seed`, and K (cal,) is their mean log q - log p (non-finite draws left out) under `priors`
    {parameter: Prior}; lq_true (cal,) is the mixture's log q at the calibration truth, hpd (cal,) the
    number of draws denser than it, ranks {parameter: (cal,)} the number of draws below the truth.
    `keys` are the networks' targets."""
    lq_test = networks.log_prob(wf, test, x_key, keys=keys)
    networks.set_seed(seed)
    draws = networks.sample(wf, cal, x_key, n_samples, keys=keys)
    diff = draws["log_q"] - prior_logpdf(priors, draws, keys)
    lq_true = networks.mixture(networks.log_prob(wf, cal, x_key, keys=keys))
    return {"lq_test": lq_test, "draws": draws,
            "K": np.nanmean(np.where(np.isfinite(diff), diff, np.nan), axis=1), "lq_true": lq_true,
            "hpd": (draws["log_q"] > lq_true[:, None]).sum(1),
            "ranks": {k: (draws[k] < cal[k].ravel()[:, None]).sum(1) for k in keys}}


def _reuse_source(reuse, exp, seed, config, targets):
    """The finished analysis `reuse` of this pool and configuration: {dir, meta, history, summary}."""
    reuse = Path(reuse)
    source = {"dir": reuse, **{k: json.loads((reuse / f"{k}.json").read_text())
                               for k in ("meta", "history", "summary")}}
    if source["meta"]["identity"] != pool.identity(exp, seed) or source["meta"]["model"] != config:
        raise SystemExit(f"--reuse {reuse}: another pool or configuration")
    if source["meta"].get("targets", "theta") != targets:
        raise SystemExit(f"--reuse {reuse}: networks of other targets")
    if source["meta"].get("observed_days", OBSERVED_DAYS) != OBSERVED_DAYS:
        raise SystemExit(f"--reuse {reuse}: networks of another window length")
    return source


def _load_splits(exp, seed, config, sizes, retrain, run_range, ct_view, report_ct, targets, r0_below=None):
    """(train, val, test, cal) as pool.load dicts; train and val are None unless `retrain`. With
    targets other than theta, only the rows target_rows keeps."""
    kw = {"ct_view": ct_view, "report_ct": report_ct, "r0_below": r0_below}
    with _pool_lock(exp.pool_dir(seed)):
        train, val = ((pool.load(exp, seed, split, sizes[split], config, run_range=run_range, **kw)
                       for split in ("train", "val")) if retrain else (None, None))
        test = pool.load(exp, seed, "test", sizes["test"], config, **kw)
        cal = pool.load(exp, seed, "test", sizes["test"], config, one_window=True, **kw)
    if targets == "pathogen":
        from . import targets as targets_mod
        for d in (train, val, test, cal):
            if d is not None:
                d.update(targets_mod.of_runs(exp.pool_dir(seed), d["run_id"]))
    if targets != "theta":
        train, val, test, cal = (d if d is None else target_rows(d, TARGETS[targets])
                                 for d in (train, val, test, cal))
    return train, val, test, cal


def _train_channel(exp, seed, config, label, x_key, out_dir, shared, members, part, patience,
                   summary_dim, batch_size, learning_rate, keys):
    """Train (or, after an interruption, pick up) one channel's ensemble and save the chosen branch.
    Returns (history per member, budget selection)."""
    spec = {"pool_dir": str(exp.pool_dir(seed)), "out_dir": str(out_dir), "label": label,
            "x_key": x_key, "keys": list(keys), "n_totals": pool.n_totals(config), "learning_rate": learning_rate,
            "batch_size": batch_size, "summary_dim": summary_dim}
    sync = out_dir / ".members" / label
    runs = members_mod.finished(sync, out_dir, x_key, members)
    if runs:
        log(f"{config}/{label}: resuming {members} trained networks from {sync}")
        history, selection = wsd.select(runs, x_key)
        members_mod.check_chosen(sync, selection["chosen"], members)
    else:
        runs, procs = members_mod.train(
            spec, members, lambda i: network_seed(seed, config, label, i, part),
            lambda i, c: network_seed(seed, config, label, f"{i}@{c}", part),
            shared / "train", shared / "val", sync, out_dir / "members", patience=patience)
        history, selection = wsd.select(runs, x_key)
        members_mod.save(procs, sync, selection["chosen"])
    log(f"{config}/{label}: budget {selection['chosen']} on ensemble validation log q "
        + ", ".join(f"{b}: {v:.3f}" for b, v in selection["val_log_q"].items()))
    return history, selection


def load_networks(directory, x_key, n, seed):
    """The `n` networks of channel `x_key` saved in `directory`, loaded under `seed`: a loaded
    network seeds its sampler from Python's random module, so the draws depend on it."""
    networks.set_seed(seed)
    return [networks.load(Path(directory) / f"{_net_name(x_key, i)}.keras") for i in range(n)]


def _evaluate_channel(exp, seed, config, label, x_key, net_dir, n, test, cal, n_samples, part, rows,
                      priors, keys):
    """One channel's `n` networks in `net_dir` on the test and calibration rows: {R_members, R, K, hpd,
    ranks, R_cal, kept}. `priors` {key: Prior} of the targets `keys`."""
    draws_seed = network_seed(seed, config, label, "draws", part)
    with _pool_lock(exp.pool_dir(seed)):
        ev = evaluate(load_networks(net_dir, x_key, n, draws_seed), test, cal, x_key, n_samples,
                      priors, seed=draws_seed, keys=keys)
        R_members = ev["lq_test"] - prior_logpdf(priors, _true_theta(test, keys), keys)   # (members, rows)
        # log p is common to the members, so the mixture of their R is R of the mixture
        return {"R_members": R_members, "R": networks.mixture(R_members), "K": ev["K"],
                "hpd": ev["hpd"], "ranks": ev["ranks"],
                "R_cal": ev["lq_true"] - prior_logpdf(priors, _true_theta(cal, keys), keys),
                "kept": _kept_draws(ev["draws"], n_samples, rows, np.random.default_rng(seed), keys)}


def _write_arrays(out_dir, ch, test, cal, rows, n_samples, keys):
    """per_row.npz, draws.npz and calibration.npz from the channels' results `ch` for the targets
    `keys`; returns the stored draws (draws.npz's arrays but run_id and theta, which names `keys`)."""
    np.savez_compressed(out_dir / "per_row.npz", run_id=test["run_id"], R_ct=ch["ct"]["R"],
                        R_bin=ch["bin"]["R"], R_ct_members=ch["ct"]["R_members"],
                        R_bin_members=ch["bin"]["R_members"], **{k: test[k].ravel() for k in COVARIATES})
    stored = {f"{label}_{k}": ch[label]["kept"][k] for label in ch for k in keys}
    stored |= {f"truth_{k}": cal[k].ravel()[rows].astype(np.float32) for k in keys}
    np.savez_compressed(out_dir / "draws.npz", run_id=cal["run_id"][rows], theta=np.array(keys),
                        **stored)
    np.savez_compressed(out_dir / "calibration.npz", run_id=cal["run_id"], n_samples=n_samples,
                        K_ct=ch["ct"]["K"], K_bin=ch["bin"]["K"], R_ct=ch["ct"]["R_cal"],
                        R_bin=ch["bin"]["R_cal"], hpd_ct=ch["ct"]["hpd"], hpd_bin=ch["bin"]["hpd"],
                        **{f"rank_{c}_{k}": ch[c]["ranks"][k] for c in ch for k in keys},
                        **{k: cal[k].ravel() for k in COVARIATES})
    return stored


def _summary(seed, config, ch, test, cal, stored, n_samples, priors, keys):
    """summary.json's content from the channels' results `ch` (with history, selection, members) for
    the targets `keys` under {key: Prior}."""
    d_R = ch["ct"]["R"] - ch["bin"]["R"]
    # BayesFlow's rank test on every calibration row
    gamma_all = {label: log_gamma_from_ranks(ch[label]["ranks"], n_samples, seed) for label in ch}
    per_param = marginal.per_parameter(stored, priors, keys=keys)
    equivalence = budget.equivalence({"rate": test["rate"], "run_id": test["run_id"],
                                      "R_ct": ch["ct"]["R"], "R_bin": ch["bin"]["R"]}, config=config)
    claimed = ch["ct"]["K"] - ch["bin"]["K"]
    return {
        # marginal, so they do not add up to the joint Delta (ctsurv/marginal.py)
        "delta_by_parameter": {k: {"value": v["delta"], "se": v["se"], "gain_ct": v["gain_ct"],
                                   "gain_bin": v["gain_bin"]} for k, v in per_param.items()},
        "budget_equivalence": equivalence,
        "delta": {"value": float(np.nanmean(d_R)), "se": clustered_se(d_R, test["run_id"]),
                  "rows": int(np.isfinite(d_R).sum()), "runs": int(len(np.unique(test["run_id"])))},
        "claimed_delta": {"value": float(np.nanmean(claimed)), "se": clustered_se(claimed, cal["run_id"])},
        "channels": {label: {
            "R": float(np.nanmean(c["R"])), "K": float(np.nanmean(c["K"])),
            "nonfinite_rows": {"R": int((~np.isfinite(c["R"])).sum()), "K": int((~np.isfinite(c["K"])).sum())},
            # claimed minus realised information on the calibration rows
            "overclaim": float(np.nanmean(c["K"] - c["R_cal"])),
            "hpd_coverage": hpd_coverage(c["hpd"], n_samples),
            "log_gamma_all": gamma_all[label],
            "marginal_calibrated": {k: bool(v >= 0) for k, v in gamma_all[label].items()},
            "marginal_coverage_90": {k: coverage(c["ranks"][k], n_samples)["90"] for k in keys},
            "members": c["members"],
            "member_R": [float(r) for r in np.nanmean(c["R_members"], axis=1)],
            "best_epoch": [h["best_epoch"] for h in c["history"]],
            "epochs_run": [h["epochs_run"] for h in c["history"]],
            "budget_selection": c["selection"],
        } for label, c in ch.items()},
        "finished": datetime.now().isoformat(),
    }


def _reused_members(source, label):
    """How many networks channel `label` of the reuse source (_reuse_source) has. Exits when the source
    did not train them itself, since its directory then holds none."""
    meta = source["meta"]
    if meta.get("reuse") and label not in (meta.get("train_channels") or ()):
        raise SystemExit(f"--reuse {source['dir']}: its {label} networks are reused from {meta['reuse']}; "
                         "reuse that analysis")
    return source["summary"]["channels"][label].get("members", meta["members"])


def analyse_model(exp, seed, config, out_dir, n_samples=500, members=1, ct_view="histogram",
                  report_ct=None, reuse=None, train_channels=None, wsd_patience=None, part=None,
                  summary_dim=networks.SUMMARY_DIM, batch_size=networks.BATCH_SIZE, learning_rate=None,
                  targets="theta", r0_below=None):
    """Train and evaluate one data configuration into `out_dir`; returns the summary.

    `reuse`: a finished analysis of the same pool and configuration whose networks are evaluated
    instead of trained (with its own ensemble size); `train_channels` (with `reuse`) are trained
    anew, with `members` networks each. `summary_dim`, `batch_size`, `learning_rate` (peak; default
    networks.LEARNING_RATE): settings of the trained networks.
    `part=(k, K)`: train and validate on part k (0-based) of K (pool.part_range), test on the whole
    pool. `targets`: a key of TARGETS. `r0_below`: train, validate and test only on runs whose implied
    R0 is below it. Writes meta.json, history.json, summary.json, per_row.npz, calibration.npz, draws.npz and
    the networks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    learning_rate = learning_rate or networks.LEARNING_RATE
    patience = wsd.PATIENCE if wsd_patience is None else wsd_patience
    sizes = pool.resolve_sizes(exp.pool_dir(seed), exp.sizes)
    run_range = None
    if part is not None:
        run_range = pool.part_range(exp.pool_runs, *part)
        sizes = dict(sizes, train=None, val=None)          # every train / val run of the part
    keys = TARGETS[targets]
    source = _reuse_source(reuse, exp, seed, config, targets) if reuse else None
    trained = [label for label, _ in CHANNELS if not source or label in (train_channels or ())]
    n_of = {label: members if label in trained else _reused_members(source, label) for label, _ in CHANNELS}
    same = len(set(n_of.values())) == 1
    # everything that distinguishes this analysis: the pool's identity and the fit's settings
    meta = {"experiment": exp.name, "seed": seed, "model": config, "sizes": sizes,
            "n_samples": n_samples, "members": n_of["ct"] if same else n_of, "batch_size": batch_size,
            "learning_rate": learning_rate,
            "summary_dim": {label: summary_dim if label in trained else source["meta"]["summary_dim"][label]
                            for label, _ in CHANNELS},
            "targets": targets, "ct_view": ct_view, "report_ct": report_ct, "r0_below": r0_below,
            "reuse": str(reuse) if reuse else None,
            "train_channels": train_channels,
            "part": list(part) if part else None, "run_range": list(run_range) if run_range else None,
            "decay": wsd.DECAY, "wsd_patience": patience, "wsd_min_checkpoints": wsd.MIN_CHECKPOINTS,
            "checkpoints_default": list(wsd.CHECKPOINTS),
            "windows": list(exp.window_starts), "observed_days": OBSERVED_DAYS, "kept": {"rows": KEEP_ROWS, "draws": KEEP_DRAWS},
            "identity": pool.identity(exp, seed), "assembly": pool.ASSEMBLY,
            "started": datetime.now().isoformat()}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    train, val, test, cal = _load_splits(exp, seed, config, sizes, bool(trained), run_range,
                                         ct_view, report_ct, targets, r0_below)
    priors = exp.priors
    if targets != "theta":
        priors = reference(train, keys) if trained else {
            k: Prior(*v) for k, v in source["meta"]["reference"].items()}
        meta["reference"] = {k: [p.family, p.loc, p.scale] for k, p in priors.items()}
    # members train in their own processes (ctsurv.members), mapping the splits from files
    shared = out_dir / ".shared"
    if trained:
        train, val = members_mod.share(train, shared / "train"), members_mod.share(val, shared / "val")

    def n_runs(d):
        return int(len(np.unique(d["run_id"]))) if d is not None else 0

    log(f"{config}: {n_runs(train):,} train, {n_runs(val):,} val, {sizes['test']:,} test runs"
        + (f" (part {part[0] + 1} of {part[1]}, runs {run_range[0]:,}-{run_range[1]:,})" if part else ""))
    meta["sizes"] = dict(sizes, train=n_runs(train), val=n_runs(val))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    rows = np.arange(min(KEEP_ROWS, len(cal["run_id"])))

    ch = {}
    for label, x_key in CHANNELS:
        n = n_of[label]
        if label in trained:
            log(f"{config}/{label}: training {n} networks in lockstep on "
                f"{len(train['run_id']):,} rows, one process each")
            history, selection = _train_channel(exp, seed, config, label, x_key, out_dir, shared, n,
                                                part, patience, summary_dim, batch_size, learning_rate,
                                                keys)
            net_dir = out_dir
        else:
            history = source["history"][label]
            selection = source["summary"]["channels"][label]["budget_selection"]
            net_dir = source["dir"]
            log(f"{config}/{label}: reusing {n} networks from {net_dir}")
        ch[label] = {"history": history, "selection": selection, "members": n,
                     **_evaluate_channel(exp, seed, config, label, x_key, net_dir, n, test, cal,
                                         n_samples, part, rows, priors, keys)}
        c = ch[label]
        epochs_log = ", ".join(f"{h['best_epoch']} of {h['epochs_run']}" for h in history)
        members_log = (f", members R {' '.join(f'{r:.3f}' for r in np.nanmean(c['R_members'], 1))}"
                       if n > 1 else "")
        log(f"{config}/{label}: R {np.nanmean(c['R']):.3f}, K {np.nanmean(c['K']):.3f}"
            f"{members_log}, best epoch {epochs_log}")
        bad = int((~np.isfinite(c["R"])).sum()), int((~np.isfinite(c["K"])).sum())
        if any(bad):
            log(f"{config}/{label}: WARNING {bad[0]} non-finite R rows, {bad[1]} non-finite K rows, "
                "left out of the means")

    train = val = None
    stored = _write_arrays(out_dir, ch, test, cal, rows, n_samples, keys)
    (out_dir / "history.json").write_text(json.dumps({label: c["history"] for label, c in ch.items()},
                                                     indent=2))
    summary = _summary(seed, config, ch, test, cal, stored, n_samples, priors, keys)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if trained:                          # last, so that a failure before the summary can resume
        shutil.rmtree(shared, ignore_errors=True)
        shutil.rmtree(out_dir / ".members", ignore_errors=True)
    log(f"{config}: Delta {summary['delta']['value']:+.3f} +/- {summary['delta']['se']:.3f} "
        f"(claimed {summary['claimed_delta']['value']:+.3f}); length at edge "
        + " ".join(f"{c}={(summary['channels'][c]['budget_selection'] or {}).get('at_edge')}"
                   for c in ("ct", "bin")))
    return summary


def run(pool_dir, configs=tuple(pool.CONFIGS), run_dir=None, **kwargs):
    """Analyse every configuration in `configs` of the pool at `pool_dir` into one analysis directory
    (default: next_run_dir); `kwargs` go to analyse_model."""
    exp, seed = of_pool(pool_dir)
    # a part uses all it holds; only test is checked
    pool.check_size(exp.pool_dir(seed), {"test": exp.sizes["test"]} if kwargs.get("part") else exp.sizes)
    run_dir = Path(run_dir) if run_dir else next_run_dir(exp.pool_dir(seed))
    log(f"{exp.name} seed {seed} -> {run_dir}")
    # `reuse` names a whole analysis; each configuration reuses its own subdirectory
    reuse = kwargs.pop("reuse", None)
    return {c: analyse_model(exp, seed, c, run_dir / c, reuse=Path(reuse) / c if reuse else None,
                             **kwargs) for c in configs}
