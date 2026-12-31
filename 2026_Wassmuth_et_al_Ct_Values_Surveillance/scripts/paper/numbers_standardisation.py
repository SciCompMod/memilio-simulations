"""The standardisation section of main_numbers.py: the band weights and Kish's effective rows of
the regimes and of the models standardised on observed positives."""

import numpy as np

import lib as L
from lib import CONFIGS, SHARED_CONFIGS, POS_EDGES, REGIMES, MODELS, load_npz, pool_positives, rnd


def full_rows(a):
    """{regime: {config: the full model's per_row as a dict}} for the configurations that have it, under
    --root, --seed, --analysis."""
    return {reg: {c: z
                  for c in CONFIGS
                  if (z := load_npz(a.root, reg, "full", a.seed, a.analysis, c)) is not None}
            for reg in REGIMES}


def kish_observed(per, edges=POS_EDGES, reference=None):
    """Band weights of lib.standardised_on_positives over the analyses in `per` ({label: per_row}), or of
    `per[reference]` alone, normalised over the bands kept, and per analysis Kish's effective number
    of rows under them, (sum w)^2 / sum w^2 with a row's weight its band's weight over the band's row
    count; also as a fraction of the rows inside `edges`."""
    mix = [L.observed_support(per[reference])] if reference else [z["detected_positives"] for z in per.values()]
    weights = L.observed_weights(mix, [L.observed_support(z) for z in per.values()], edges)
    weights = weights / weights.sum()
    rec = {"band_weights": [rnd(x, 3) for x in weights]}
    for label, z in per.items():
        positives = z["detected_positives"]
        row_w = np.zeros(len(positives))
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            m = L.band(positives, lo, hi, hi == edges[-1])
            if weights[i] > 0 and m.any():
                row_w[m] = weights[i] / m.sum()
        n_eff = row_w.sum() ** 2 / (row_w ** 2).sum()
        inside = int(L.band(positives, edges[0], edges[-1], True).sum())
        rec[label] = {"rows": inside, "kish_effective_rows": int(n_eff), "kish_fraction": rnd(n_eff / inside, 3)}
    return rec


def test_positives(a, reg, model, c):
    """{"detected_positives": (rows,), ...} of the test windows of one regime, model and configuration:
    the analysis' per_row, or from the pool when the model is not analysed yet; None without the pool."""
    z = load_npz(a.root, reg, model, a.seed, a.analysis, c)
    if z is not None:
        return z
    positives = pool_positives(str(a.root), reg, model, a.seed, c)
    return None if positives is None else {"detected_positives": positives}


def sec_standardisation(a, run, out):
    """Section standardisation: the band weights and Kish effective rows of open against closed and of
    the four models at the full model's positives, per shared configuration (kish_observed); writes
    standardisation.json."""
    full = full_rows(a)
    models = {}
    for reg in REGIMES:
        for c in SHARED_CONFIGS:
            per = {model: test_positives(a, reg, model, c) for model in MODELS}
            if None not in per.values():
                models[f"{reg} {c}"] = run(f"standardisation: model weights {reg} {c}", kish_observed, per,
                                           POS_EDGES, "full")
    res = {"observed_regime_weights": {c: run(f"standardisation: regime weights {c}", kish_observed,
                                              {reg: full[reg][c] for reg in REGIMES})
                                       for c in SHARED_CONFIGS if all(c in full[reg] for reg in REGIMES)},
           "observed_model_weights": models}
    L.dump(out, "standardisation.json", res, default=float)
