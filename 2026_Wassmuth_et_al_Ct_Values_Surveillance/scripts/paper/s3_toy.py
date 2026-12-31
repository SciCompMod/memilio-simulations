"""The linear-Gaussian toy of S3 Appendix, where every quantity is known exactly, and the estimator
checks on it (sections kde and control of s3_training.py, whose docstring describes the toy)."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))      # tests load this file by path
import geometry as geom                                                # noqa: E402
import lib as L                                                        # noqa: E402
from lib import THETA, clustered_se                                    # noqa: E402
from ctsurv import marginal                                            # noqa: E402
from ctsurv.model import Prior                                         # noqa: E402

#: The toy's dimensions: parameters, days per window, Ct bins per day; its sampling periods (days).
P, DAYS, BINS = len(THETA), 14, 8
PERIODS = (1, 2, 7)
PRIORS = {k: Prior("normal", 0.0, 1.0) for k in THETA}
EXP = SimpleNamespace(priors=PRIORS)
N_CAL, N_DRAWS, N_KEPT = 2000, 500, 250            # as analyse.py: KEEP_ROWS, n_samples, KEEP_DRAWS


def toy(seed=0, count_scale=0.2, shape_scale=0.1):
    """The toy's fixed loadings: {"A": (a_t) (DAYS, P), "UD": U'D_t (DAYS, BINS-1, P), "U": (BINS, BINS-1)},
    with a_t and D_t drawn once from N(0, count_scale^2) and N(0, shape_scale^2)."""
    rng = np.random.default_rng(seed)
    # orthonormal basis of the zero-sum directions
    U = np.linalg.svd(np.eye(BINS) - 1.0 / BINS)[0][:, :BINS - 1]
    A = rng.normal(0, count_scale, (DAYS, P))
    D = rng.normal(0, shape_scale, (DAYS, BINS, P))
    return {"A": A, "UD": np.einsum("kj,tkp->tjp", U, D), "U": U}


def design(rows, rng):
    """Random designs for `rows` datasets: log budget uniform on [log 1e3, log 1e5], a sampling period from
    PERIODS, the noise SD sigma = sqrt(1e4 / budget), and the (rows, DAYS) mask of sampled days."""
    log_budget = rng.uniform(np.log(1e3), np.log(1e5), rows)
    period = rng.choice(PERIODS, rows)
    sigma = np.sqrt(1e4 / np.exp(log_budget))                        # 0.32 to 3.2
    observed = (np.arange(DAYS)[None, :] % period[:, None]) == 0      # (rows, DAYS)
    return log_budget, period, sigma, observed


def precisions(loadings, sigma, observed, informative=True):
    """(count, Ct) posterior precision matrices, each (rows, P, P), for toy `loadings`, noise SDs
    `sigma` (rows,) and the sampled-day mask `observed` (rows, DAYS); informative=False: the placebo."""
    m = observed.astype(float)
    # information: sum over sampled days of a_t a_t' (count) and of (U'D_t)'(U'D_t) (shape; 0 for the placebo)
    count = np.einsum("rt,tp,tq->rpq", m, loadings["A"], loadings["A"])
    shape = np.einsum("rt,tjp,tjq->rpq", m, loadings["UD"], loadings["UD"]) if informative else 0 * count
    s2 = (sigma ** 2)[:, None, None]
    eye = np.eye(P)[None]
    # posterior precision = prior precision I + information / sigma^2
    return eye + count / s2, eye + (count + shape) / s2


def simulate(loadings, rows, rng):
    """`rows` toy datasets with both Ct channels (positive and placebo) on the same parameters and
    counts: (data, theta, post, truth, marg).
    data   network inputs: histogram_bin (rows, DAYS, 2), histogram_positive and histogram_placebo
           (rows, DAYS, BINS + 1), the test total last; log_budget, frequency and each parameter (rows, 1)
    theta  (rows, P)
    post   {"bin" | "positive" | "placebo": (mean (rows, P), covariance (rows, P, P))}, exact
    truth, marg  {"positive" | "placebo": exact Delta (rows,)} and Delta_i (rows, P)"""
    log_budget, period, sigma, observed = design(rows, rng)
    theta = rng.normal(size=(rows, P))
    m = observed.astype(float)
    # s_t = a_t . theta + sigma e_t, zero on days not sampled
    s = (theta @ loadings["A"].T + sigma[:, None] * rng.normal(size=(rows, DAYS))) * m
    noise = sigma[:, None, None] * rng.normal(size=(rows, DAYS, BINS - 1))
    # z_t = U'D_t theta + sigma n_t; the placebo's shape is the noise alone
    z = {"positive": (np.einsum("tjp,rp->rtj", loadings["UD"], theta) + noise) * m[:, :, None],
         "placebo": noise * m[:, :, None]}
    totals = (np.exp(log_budget) / DAYS)[:, None] * period[:, None] * m      # tests per sampled day
    data = {"log_budget": log_budget.reshape(-1, 1).astype(np.float32),
            "frequency": (1.0 / period).reshape(-1, 1).astype(np.float32),
            # expm1 of the counts (the adapter's log1p undoes it) and the day's test total
            "histogram_bin": np.stack([np.expm1(s), totals], -1).astype(np.float32),
            **{k: theta[:, [i]].astype(np.float32) for i, k in enumerate(THETA)}}
    post = {}
    lam_count, lam_ct = precisions(loadings, sigma, observed)
    cov_count = np.linalg.inv(lam_count)
    # sum over sampled days of s_t a_t / sigma^2; the posterior mean is the covariance times it
    rhs = np.einsum("rt,tp->rp", s, loadings["A"]) / sigma[:, None] ** 2
    post["bin"] = (np.einsum("rpq,rq->rp", cov_count, rhs), cov_count)
    for view, informative in (("positive", True), ("placebo", False)):
        # y_t = s_t / BINS + U z_t
        y = s[:, :, None] / BINS + np.einsum("kj,rtj->rtk", loadings["U"], z[view])
        data[f"histogram_{view}"] = np.concatenate([np.expm1(y), totals[:, :, None]], -1).astype(np.float32)
        lam = precisions(loadings, sigma, observed, informative)[1]
        cov = np.linalg.inv(lam)
        # the Ct channel adds sum_t (U'D_t)' z_t / sigma^2; the placebo's shape carries no theta
        r = rhs + (np.einsum("rtj,tjp->rp", z[view], loadings["UD"]) / sigma[:, None] ** 2
                   if informative else 0)
        post[view] = (np.einsum("rpq,rq->rp", cov, r), cov)
    truth = {view: 0.5 * (np.linalg.slogdet(post["bin"][1])[1] - np.linalg.slogdet(post[view][1])[1])
             for view in ("positive", "placebo")}
    marg = {view: 0.5 * np.log(np.diagonal(post["bin"][1], axis1=1, axis2=2)
                               / np.diagonal(post[view][1], axis1=1, axis2=2))
            for view in ("positive", "placebo")}
    return data, theta, post, truth, marg


def mvn_logpdf(x, mean, cov):
    """log N(x; mean, cov) per row, mean (rows, P) and cov (rows, P, P); x is (rows, P) (result (rows,))
    or (rows, n, P) (result (rows, n))."""
    chol = np.linalg.cholesky(cov)
    d = x - (mean if x.ndim == 2 else mean[:, None])
    sol = np.linalg.solve(chol[:, None] if x.ndim == 3 else chol, d[..., None])[..., 0]
    logdet = 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
    if x.ndim == 3:
        logdet = logdet[:, None]
    return -0.5 * (sol ** 2).sum(-1) - 0.5 * logdet - 0.5 * P * np.log(2 * np.pi)


def exact_draws(mean, cov, n, rng):
    """`n` draws per row from N(mean, cov), shape (rows, n, P)."""
    chol = np.linalg.cholesky(cov)
    return mean[:, None] + np.einsum("rpq,rnq->rnp", chol, rng.normal(size=(len(mean), n, P)))


def gaussian_delta(draws_count, draws_ct):
    """Per row, the Gaussian Delta of two (rows, n, P) draw arrays as in geometry.geometry: half the
    count channel's sample covariance log-determinant minus the Ct channel's."""
    return 0.5 * (np.linalg.slogdet(geom.cov(draws_count))[1] - np.linalg.slogdet(geom.cov(draws_ct))[1])


def logdet_bias(n, d=P):
    """E log det S - log det Sigma for the sample covariance of n Gaussian draws in d dimensions."""
    from scipy.special import digamma
    # sum_i digamma((n-i)/2) + d log(2/(n-1)), free of Sigma
    return float(sum(digamma((n - i) / 2) for i in range(1, d + 1)) + d * np.log(2 / (n - 1)))


def stored(draws, theta):
    """{channel: (rows, n, P) draws} and the (rows, P) truths in the layout of draws.npz that
    marginal.per_parameter reads (<channel>_<parameter> (rows, n), truth_<parameter> (rows,))."""
    out = {f"{c}_{k}": draws[c][:, :, i] for c in draws for i, k in enumerate(THETA)}
    return out | {f"truth_{k}": theta[:, i] for i, k in enumerate(THETA)}


# ---- kde: the per-parameter estimator from exact posteriors -----------------------------------

def kde_replicate(loadings, rng, view="positive", rows=N_CAL, n=N_KEPT, bandwidth=1.0):
    """One study of exact-posterior estimates, as means over rows: Delta_i by KDE (kde), by the exact
    marginal densities on the same draws and truths (exact_density) and exact (analytic), each (P,);
    the per-channel KDE bias (P,); the Gaussian (from the n kept draws), claimed (K from all N_DRAWS)
    and R-based joint Delta, and the exact joint Delta."""
    _, theta, post, truth, marg = simulate(loadings, rows, rng)
    draws = {"ct": exact_draws(*post[view], N_DRAWS, rng), "bin": exact_draws(*post["bin"], N_DRAWS, rng)}
    # as analyse.py keeps KEEP_DRAWS
    keep = rng.choice(N_DRAWS, n, replace=False)
    kept = {c: d[:, keep] for c, d in draws.items()}
    pp = marginal.per_parameter(stored(kept, theta), PRIORS, bandwidth)
    kde = np.array([pp[k]["delta"] for k in THETA])
    exact_lq = {c: stats.norm.logpdf(theta, post[v][0], np.sqrt(np.diagonal(post[v][1], axis1=1, axis2=2)))
                for c, v in (("ct", view), ("bin", "bin"))}
    kde_lq = {c: np.stack([marginal.kde_log_density(kept[c][:, :, i], theta[:, i], bandwidth)
                           for i in range(P)], 1) for c in kept}
    logp = stats.norm.logpdf(theta).sum(1)
    R = {c: mvn_logpdf(theta, *post[v]) - logp for c, v in (("ct", view), ("bin", "bin"))}
    # K: mean over the posterior's own draws of log q - log p
    K = {c: (mvn_logpdf(draws[c], *post[v]) - stats.norm.logpdf(draws[c]).sum(-1)).mean(1)
         for c, v in (("ct", view), ("bin", "bin"))}
    return {"kde": kde, "exact_density": (exact_lq["ct"] - exact_lq["bin"]).mean(0),
            "analytic": marg[view].mean(0),
            "channel_bias": {c: (kde_lq[c] - exact_lq[c]).mean(0) for c in kept},
            "gaussian": gaussian_delta(kept["bin"], kept["ct"]).mean(),
            "claimed": (K["ct"] - K["bin"]).mean(), "R": (R["ct"] - R["bin"]).mean(),
            "joint_analytic": truth[view].mean()}


def shape_bias(rng, shape, n=N_KEPT, rows=20000, bandwidth=1.0):
    """(mean, SE) of the per-channel KDE bias E[log kde(theta*) - log q(theta*)], theta* drawn from the
    posterior q itself, for a one-dimensional posterior of the given shape (unit scale). Delta_i
    carries the difference of this between the two channels' marginal shapes."""
    dist = {"gaussian": stats.norm(), "skew-normal a=3": stats.skewnorm(3),
            "skew-normal a=10": stats.skewnorm(10), "student t5": stats.t(5),
            "student t3": stats.t(3)}.get(shape)
    if shape == "bimodal":                        # 1/2 N(-1, 0.5^2) + 1/2 N(1, 0.5^2)
        def draw(size):
            return rng.normal(0, 0.5, size) + rng.choice([-1.0, 1.0], size)
        def logpdf(x):
            return np.logaddexp(stats.norm.logpdf(x, -1, 0.5), stats.norm.logpdf(x, 1, 0.5)) - np.log(2)
    else:
        def draw(size):
            return dist.rvs(size=size, random_state=rng)
        logpdf = dist.logpdf
    x = draw(rows)
    d = draw((rows, n))
    b = marginal.kde_log_density(d, x, bandwidth) - logpdf(x)
    return float(b.mean()), float(b.std(ddof=1) / np.sqrt(rows))


def run_kde(out, reps=100, seed=1):
    """<out>/kde.json, printed: kde_replicate over `reps` studies for 250 draws, 125 draws and 1.5 times
    the bandwidth (KDE bias and error of Delta_i, per-channel bias), the joint estimators' errors (250
    draws only), and shape_bias per posterior shape; returns the dict written."""
    t0 = time.time()
    loadings = toy()
    rng = np.random.default_rng(seed)
    res = {}
    for label, kw in (("250 draws", {}), ("125 draws", {"n": 125}), ("250 draws, bandwidth x1.5",
                                                                     {"bandwidth": 1.5})):
        reps_out = [kde_replicate(loadings, rng, **kw) for _ in range(reps)]
        get = lambda key: np.array([r[key] for r in reps_out])           # (reps, ...) of one result
        kde, ex, an = get("kde"), get("exact_density"), get("analytic")
        res[label] = {
            "delta_i_analytic": dict(zip(THETA, an.mean(0).round(4).tolist())),
            # KDE minus exact density on the same draws and truths: the kernel's own bias.
            "kde_bias": dict(zip(THETA, (kde - ex).mean(0).round(4).tolist())),
            "kde_bias_se": dict(zip(THETA, ((kde - ex).std(0, ddof=1) / np.sqrt(reps)).round(4).tolist())),
            # Total error of one study's estimate against the analytic value, and its spread.
            "error_mean": dict(zip(THETA, (kde - an).mean(0).round(4).tolist())),
            "error_sd_per_study": dict(zip(THETA, (kde - an).std(0, ddof=1).round(4).tolist())),
            "exact_density_sd_per_study": dict(zip(THETA, (ex - an).std(0, ddof=1).round(4).tolist())),
            "channel_bias": {n: float(np.mean([r["channel_bias"][c] for r in reps_out]))
                             for n, c in L.CHANNEL_KEYS.items()},
        }
        if label == "250 draws":
            joint = {"analytic": float(get("joint_analytic").mean())}
            for key in ("R", "claimed", "gaussian"):
                e = get(key) - get("joint_analytic")
                joint[key] = {"error_mean": float(e.mean()), "error_se": float(e.std(ddof=1) / np.sqrt(reps)),
                              "error_sd_per_study": float(e.std(ddof=1))}
            # expected bias of one channel's half sample log-det; equal in both channels, so it cancels
            joint["logdet_bias_per_channel"] = 0.5 * logdet_bias(N_KEPT)
            res["joint"] = joint
    res["shape_bias"] = {sh: dict(zip(("bias", "se"), shape_bias(rng, sh)))
                         for sh in ("gaussian", "skew-normal a=3", "skew-normal a=10", "student t5",
                                    "student t3", "bimodal")}
    res["reps"], res["rows"], res["seconds"] = reps, N_CAL, round(time.time() - t0, 1)
    (out / "kde.json").write_text(json.dumps(res, indent=2))
    base = res["250 draws"]
    print(f"KDE check ({reps} studies of {N_CAL} datasets, {res['seconds']} s)")
    print("  parameter       analytic  kde bias (se)     error  sd/study")
    for k in THETA:
        print(f"  {k:16} {base['delta_i_analytic'][k]:7.3f}  {base['kde_bias'][k]:+.4f} "
              f"({base['kde_bias_se'][k]:.4f})"
              f"  {base['error_mean'][k]:+.4f}  {base['error_sd_per_study'][k]:.4f}")
    for label in ("125 draws", "250 draws, bandwidth x1.5"):
        bias = res[label]["kde_bias"]
        print(f"  {label}: kde bias {min(bias.values()):+.4f} to {max(bias.values()):+.4f}")
    print("  per-channel bias (gain_ct, gain_count): "
          + ", ".join(f"{c} {v:+.4f}" for c, v in base["channel_bias"].items()))
    print("  per-channel bias by posterior shape: "
          + ", ".join(f"{s} {v['bias']:+.4f}" for s, v in res["shape_bias"].items()))
    j = res["joint"]
    print(f"  joint Delta {j['analytic']:.3f}: " + ", ".join(
        f"{key} {j[key]['error_mean']:+.4f} ({j[key]['error_se']:.4f})"
        for key in ("R", "claimed", "gaussian")))
    return res


# ---- control: the paper's networks trained on the toy -----------------------------------------

#: Validation rows of the control (at least; a tenth of the training rows otherwise) and test rows.
CONTROL_MIN_VAL, CONTROL_TEST = 2000, 10_000


def run_control(out, train_rows, members=3, seed=2):
    """<out>/control.json, printed: count, positive and placebo ensembles of `members` networks, trained
    as in the study (ctsurv.wsd, one process) on `train_rows` toy datasets; per ensemble R, K and the
    exact values, and per Ct channel the R-based, exact-posterior, claimed and Gaussian Delta and the
    KDE Delta_i against the analytic ones; returns the dict written."""
    from ctsurv import networks, wsd
    from ctsurv.analyse import network_seed

    t0 = time.time()
    loadings = toy()
    rng = np.random.default_rng(seed)
    train, *_ = simulate(loadings, train_rows, rng)
    val, *_ = simulate(loadings, max(train_rows // 10, CONTROL_MIN_VAL), rng)
    test, theta, post, truth, marg = simulate(loadings, CONTROL_TEST, rng)
    # the first N_CAL test rows act as calibration rows: draws are taken only there
    cal_rows = np.arange(N_CAL)
    cal = {k: v[cal_rows] for k, v in test.items()}
    logp = stats.norm.logpdf(theta).sum(1)
    # each test dataset its own cluster
    run_id = np.arange(len(theta))
    res = {"train_rows": train_rows, "members": members, "test_rows": len(theta)}

    fitted = {}
    for view in ("bin", "positive", "placebo"):
        x_key = f"histogram_{view}"
        workflow = []
        for m in range(members):
            networks.set_seed(network_seed(seed, "toy", view, m))
            workflow.append(networks.build(EXP, x_key, n_totals=1))    # the test total is the last column
        t_fit = time.time()
        keys = (*THETA, *networks.CONDITIONS, x_key)
        history, selection = wsd.fit_ensemble(
            workflow, {k: train[k] for k in keys}, {k: val[k] for k in keys}, x_key,
            lambda m, c: network_seed(seed, "toy", view, f"{m}@{c}"))
        R = networks.mixture(networks.log_prob(workflow, test, x_key)) - logp
        networks.set_seed(network_seed(seed, "toy", view, "draws"))
        draws = networks.sample(workflow, cal, x_key, N_DRAWS)
        X = np.stack([draws[k] for k in THETA], -1)                  # (N_CAL, N_DRAWS, P)
        K = (draws["log_q"] - stats.norm.logpdf(X).sum(-1)).mean(1)
        keep = np.random.default_rng(seed).choice(N_DRAWS, N_KEPT, replace=False)
        exact = post[view]
        fitted[view] = {"R": R, "K": K, "kept": X[:, keep],
                        "R_exact": mvn_logpdf(theta, *exact) - logp}
        name = "count" if view == "bin" else view                   # the output's name for the count network
        res[name] = {"budget": selection["chosen"], "at_edge": selection["at_edge"],
                     "val_log_q": selection["val_log_q"],
                     "best_epoch": [h["best_epoch"] for h in history],
                     "minutes": round((time.time() - t_fit) / 60, 1),
                     "R": float(R.mean()), "R_exact_posterior": float(fitted[view]["R_exact"].mean()),
                     # I(theta; x) per dataset: half log-det of the posterior precision
                     "I_analytic": float(0.5 * np.linalg.slogdet(np.linalg.inv(exact[1]))[1].mean()),
                     "K": float(K.mean()), "K_minus_R_cal": float((K - R[cal_rows]).mean())}
        print(f"{name}: R {res[name]['R']:.3f} (exact posterior {res[name]['R_exact_posterior']:.3f}, "
              f"analytic {res[name]['I_analytic']:.3f}), K {res[name]['K']:.3f}, "
              f"{res[name]['minutes']} min", flush=True)

    count_fit = fitted["bin"]
    for view in ("positive", "placebo"):
        ct_fit = fitted[view]
        d_R, d_exact = ct_fit["R"] - count_fit["R"], ct_fit["R_exact"] - count_fit["R_exact"]
        pp = marginal.per_parameter(stored({"ct": ct_fit["kept"], "bin": count_fit["kept"]}, theta[cal_rows]),
                                    PRIORS)
        res[f"delta_{view}"] = {
            "analytic": float(truth[view].mean()),
            "analytic_range": [float(truth[view].min()), float(truth[view].max())],
            "R": float(d_R.mean()), "R_se": clustered_se(d_R, run_id),
            # The same estimator with the exact posteriors: what is left is sampling noise alone.
            "R_exact_posterior": float(d_exact.mean()), "R_exact_posterior_se": clustered_se(d_exact, run_id),
            # the networks' shortfall, paired on the same datasets
            "R_minus_exact": float((d_R - d_exact).mean()),
            "R_minus_exact_se": clustered_se(d_R - d_exact, run_id),
            "claimed": float((ct_fit["K"] - count_fit["K"]).mean()),
            "claimed_se": clustered_se(ct_fit["K"] - count_fit["K"], cal_rows),
            "gaussian": float(gaussian_delta(count_fit["kept"], ct_fit["kept"]).mean()),
            "analytic_cal_rows": float(truth[view][cal_rows].mean()),
            "delta_i": {k: {"estimate": pp[k]["delta"], "se": pp[k]["se"],
                            "analytic": float(marg[view][cal_rows, i].mean())}
                        for i, k in enumerate(THETA)}}
        di = res[f"delta_{view}"]["delta_i"]
        res[f"delta_{view}"]["delta_i_max_error"] = max(abs(v["estimate"] - v["analytic"]) for v in di.values())
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "control.json").write_text(json.dumps(res, indent=2))
    for view in ("positive", "placebo"):
        d = res[f"delta_{view}"]
        print(f"Delta {view}: analytic {d['analytic']:.3f}; R-based {d['R']:+.3f} ({d['R_se']:.3f}), "
              f"exact posteriors {d['R_exact_posterior']:+.3f} ({d['R_exact_posterior_se']:.3f}); "
              f"on the {N_CAL} calibration rows analytic {d['analytic_cal_rows']:.3f}, claimed "
              f"{d['claimed']:+.3f} ({d['claimed_se']:.3f}), Gaussian {d['gaussian']:+.3f}")
        print("  Delta_i estimate/analytic: " + ", ".join(
            f"{k} {v['estimate']:+.3f}/{v['analytic']:.3f}" for k, v in d["delta_i"].items()))
    print(f"total {res['minutes']} min")
    return res
