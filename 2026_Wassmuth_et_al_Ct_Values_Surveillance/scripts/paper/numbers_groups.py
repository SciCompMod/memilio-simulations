"""The groups section of main_numbers.py: the files people read (headline.csv, checks.csv,
strata_<axis>.csv, fits_*.csv, setting.csv; described in main_numbers.py's docstring), assembled from
what the other sections computed (numbers.json and the section JSONs in --out), without new
computation. Every file is keyed by lib.KEY; strata rows are lib.strata_row's."""

import functools

import lib as L
from lib import group_key as key


def headline(num, out):
    """headline.csv rows: one per numbers.json headline row (num: numbers.json), with the
    regime-standardised Delta, Delta at the median rate and per Ct view where those exist."""
    std = {(r["regime"], r["configuration"]): r for r in num["regime_standardised"]}
    budget = {(r["regime"], r["configuration"]): r for r in num["budget"]}
    views = {}
    for r in num["views_cutoffs"]:
        if r["check"] != "placebo":
            views.setdefault((r["regime"], r["configuration"]), {})[r["check"]] = (r["delta"], r["delta_se"])
    rows = []
    for h in num["headline"]:
        reg, model, c = h["regime"], h["noise_model"], h["configuration"]
        row = {**key(reg, model, c), **{k: h[k] for k in ("delta", "delta_se", "R_ct", "R_count", "datasets", "runs")}}
        full = model == "full"
        # regime-standardised (full model): this regime's Delta at the pooled mix of both regimes
        if full and (s := std.get((reg, c))):
            row.update({"delta_regime_std": s["delta_obs"], "delta_regime_std_se": s["delta_obs_se"]})
        if full and (b := budget.get((reg, c))):
            row["delta_median_rate"] = b["delta_at_median_rate"]
        for check, (v, se) in (views.get((reg, c), {}) if full else {}).items():
            row[f"delta_{check}"], row[f"delta_{check}_se"] = v, se
        rows.append(row)
    return rows


def checks(num, out):
    """checks.csv rows: one per numbers.json headline row, with the estimator checks of numbers.json and of
    subsets.json and standardisation.json in `out` (full model only for the per-member, placebo, training
    length and Kish columns)."""
    subsets = _read(out, "subsets.json").get("per_configuration", {})
    train_len = {(r["regime"], r["configuration"]): r for r in num.get("training_length", [])}
    kish = _read(out, "standardisation.json").get("observed_regime_weights", {})
    placebo = {(r["regime"], r["configuration"]): r for r in num["views_cutoffs"] if r["check"] == "placebo"}
    gauss = {(r["regime"], r["noise_model"], r["configuration"]): r for r in num["gaussian_delta"]}
    cols = ("claimed_delta", "K_minus_R_ct", "K_minus_R_count", "K_minus_R_diff", "hpd90_ct", "hpd90_count",
            "rank_fails_ct", "rank_fails_count", "rank_fail_params", "member_spread_ct", "member_spread_count")
    train = ("epochs_ct", "epochs_count", "budget_at_edge_ct", "budget_at_edge_count")
    rows = []
    for h in num["headline"]:
        reg, model, c = h["regime"], h["noise_model"], h["configuration"]
        row = {**key(reg, model, c), "delta": h["delta"], **{k: h[k] for k in cols}}
        if model == "full" and (s := subsets.get(f"{reg} {c}")):
            # Delta of each member: member i's Ct network against member i's count network
            row.update({f"delta_member_{i + 1}": v for i, v in enumerate(s["delta_by_members"]["one"])})
            zero = s["zero_positive_windows"]
            row["zero_positive_share"] = zero["share_of_windows"]
            row["zero_positive_delta"], row["zero_positive_delta_se"] = zero["delta"] or (None, None)
        if model == "full" and (pl := placebo.get((reg, c))):
            row["placebo_delta"], row["placebo_delta_se"] = pl["delta"], pl["delta_se"]
        g = gauss.get((reg, model, c), {})
        row |= {"gaussian_delta": g.get("value"), **{k: g.get(k) for k in
                ("mahalanobis_ct", "mahalanobis_count", "mahalanobis_expected")}}
        row.update({k: h[k] for k in train})
        if model == "full" and (t := train_len.get((reg, c))):
            row["training_length_change_min"], row["training_length_change_max"] = t["change_min"], t["change_max"]
        if model == "full" and (w := kish.get(c, {}).get(reg)):
            row["regime_std_kish_rows"] = w["kish_effective_rows"]
            row["regime_std_kish_fraction"] = w["kish_fraction"]
        rows.append(row)
    return rows


def fits_budget(num, out):
    """fits_budget.csv rows: the budget table (numbers_tables.budget) and, from budget_bootstrap.json, the
    bootstrap point and 95% interval (boot_*, *_lo, *_hi) and each channel's gain per doubling below and
    above the median rate with its SE."""
    boot = _read(out, "budget_bootstrap.json")
    rows = []
    for b in num["budget"]:
        reg, c = b["regime"], b["configuration"]
        row = {**key(reg, "full", c), **{k: v for k, v in b.items() if k not in ("regime", "configuration")}}
        if (bb := boot.get(f"{reg} {c}")):
            for name in ("gain_ct", "gain_count", "delta_at_median", "doublings"):
                row[f"boot_{name}"], row[f"boot_{name}_lo"], row[f"boot_{name}_hi"] = bb[name]
            for name in ("gain_ct_lower_half", "gain_ct_upper_half", "gain_count_lower_half", "gain_count_upper_half"):
                row[name], row[f"{name}_se"] = bb[name]
        rows.append(row)
    return rows


def fits_offset(num, out):
    """fits_offset.csv rows. kind loss: each channel's loss from |offset| < 1 to the comparison's offsets
    (lab_offset_summary), on all runs (subset all) and, open regime, in runs with R0_run below or above 1
    (r0_split.json, |offset| > 3). kind positives: positives against what prevalence predicts, per
    offset bin (comparison lo..hi) or band (lab_offset_positives)."""
    rows = []
    for s in num["lab_offset_summary"]:
        lo, hi = s["ratio_ci95"]
        rows.append({**key(s["regime"], s["noise_model"], s["configuration"]), "kind": "loss",
                     "comparison": s["comparison"], "subset": "all", "runs": s["runs"],
                     **{k: s[k] for k in ("loss_ct", "loss_ct_se", "loss_count", "loss_count_se",
                                          "ratio_count_over_ct")},
                     "ratio_ci95_lo": lo, "ratio_ci95_hi": hi, "share_ct_loss_le_0": s["share_ct_loss_le_0"]})
    for e in _read(out, "r0_split.json").get("open_by_r0") or []:
        for r0_class, name in (("subcritical", "r0_below_1"), ("supercritical", "r0_above_1")):
            if (x := e.get(r0_class)):
                rows.append({**key("open", "full", e["configuration"]), "kind": "loss",
                             "comparison": "abs_lt_1_vs_abs_gt_3", "subset": name, "loss_ct": x["lab_loss_ct"],
                             "loss_ct_se": x["lab_loss_ct_se"], "loss_count": x["lab_loss_count"],
                             "loss_count_se": x["lab_loss_count_se"], "ratio_count_over_ct": x["lab_ratio"]})
    for p in num["lab_offset_positives"]:
        rows.append({**key(p["regime"], p["noise_model"], p["configuration"]), "kind": "positives",
                     "comparison": p.get("band") or f"{p['offset_lo']:g}..{p['offset_hi']:g}", "subset": "all",
                     "runs": p["runs"], "offset_lo": p["offset_lo"], "offset_hi": p["offset_hi"],
                     "median_offset": p.get("median_offset"), "positives_ratio": p["positives_ratio"],
                     "positives_ratio_se": p["positives_ratio_se"]})
    return rows


def fits_learning(num, out):
    """fits_learning.csv rows (full model). kind mean: Delta and R per channel at one training size, the
    mean over its parts, with the SD between them; kind part: one part; kind spread: the SD of this
    Delta between the halves, thirds and quarters, and the change from the halves' mean to the whole pool;
    kind slope: gain per doubling of the training set."""
    rows = []
    for r in num["learning_curve"]:
        rows.append({**key(r["regime"], "full", r["configuration"]), "kind": "mean", "parts": r["parts"],
                     **{k: r[k] for k in ("delta", "delta_sd_between_parts", "R_ct", "R_count")}})
    for r in num["parts"]:
        rows.append({**key(r["regime"], "full", r["configuration"]), "kind": "part", "parts": r["parts"],
                     "part": r["part"], **{k: r[k] for k in ("delta", "R_ct", "R_count")}})
    for f in num["parts_spread"]:
        rows.append({**key(f["regime"], "full", f["configuration"]), "kind": "spread",
                     **{c: f[c] for c in ("s_halves", "s_thirds", "s_quarters", "delta_half_to_whole",
                                         "R_ct_half_to_whole", "R_count_half_to_whole")}})
    for r in num["learning_slopes"]:
        lo, hi = r["n_train_range"]
        rows.append({**key(r["regime"], "full", r["configuration"]), "kind": "slope",
                     "n_train_lo": lo, "n_train_hi": hi,
                     **{k: r[k] for k in ("delta_per_doubling", "R_ct_per_doubling", "R_count_per_doubling")}})
    return rows


#: setting.csv rows from numbers.json "setting" pcr_translation: name -> (unit, description).
PCR = {"cycles_per_tenfold": ("cycles", "assay slope b: cycles per tenfold change in viral load"),
       "load_factor_per_cycle": ("factor", "viral-load factor per cycle, 10^(1/b)"),
       "peak_ct": ("Ct", "Ct at the mean peak load"),
       "switch_ct": ("Ct", "Ct where the slow tail starts"),
       "floor_ct": ("Ct", "Ct at the nominal limit of detection"),
       "decline_cycles_per_day": ("cycles/day", "Ct rise per day on the fast decline at the prior medians"),
       "rise_cycles_per_day": ("cycles/day", "Ct fall per day on the rise at the prior medians"),
       "days_per_cycle_decline": ("days", "infection age per cycle on the fast decline at the prior medians")}
#: Runs with R0_run below or above 1: name suffix and text of setting.csv's prevalence rows.
R0_CLASS = {"subcritical": ("r0_below_1", "R0_run < 1"), "supercritical": ("r0_above_1", "R0_run >= 1")}


def setting(num, out):
    """setting.csv rows: name, regime, model, value, unit, description, from numbers.json's "setting" and
    the section JSONs in `out`; facts whose value is missing are left out."""
    rows = []

    def add(name, value, unit, desc, regime="", model=""):
        if value is not None:
            rows.append({"name": name, "regime": regime, "model": model, "value": value, "unit": unit,
                         "description": desc})
    st = num.get("setting", {})
    r0 = _read(out, "r0_split.json")
    for reg, v in r0.get("r0_share", {}).items():
        add("r0_run_share_above_1", v["share_r0_above_1"], "share", "share of test runs with R0_run >= 1", reg, "full")
        add("r0_run_median", v["median_r0"], "", "median R0_run over the test runs", reg, "full")
    for k, q in r0.get("prior_r0_quantiles_5_25_50_75_95", {}).items():
        reg, model = k.split()
        for pct, x in zip((5, 25, 50, 75, 95), q):
            add(f"r0_run_q{pct:02d}", x, "", f"{pct}% quantile of R0_run over the test runs (survey analysis)",
                reg, model)
    for reg, v in st.get("prevalence_by_r0", {}).items():
        for r0_class, x in v.items():
            suffix, text = R0_CLASS[r0_class]
            add(f"share_of_runs_{suffix}", x["share_of_runs"], "share",
                f"share of windows (the same number per run, so of runs) with {text}", reg, "full")
            for name, val in (("median", x["median_pct"]), ("q05", x["q05_q95_pct"][0]), ("q95", x["q05_q95_pct"][1]),
                              ("q99", x["q99_pct"]), ("max", x["max_pct"])):
                add(f"prevalence_{name}_pct_{suffix}", val, "%",
                    f"latent prevalence per window, runs with {text}: {name}", reg, "full")
    for reg, v in st.get("lab_offset_max_abs", {}).items():
        add("lab_offset_max_abs", v, "cycles", "largest |laboratory offset| over the test runs", reg, "full")
    for reg, v in st.get("stream_volumes", {}).items():
        for what in ("tests", "positives"):
            for stat, unit, desc in (("survey_median", "count", "median survey {w} per analysed window"),
                                     ("diagnostic_median", "count", "median diagnostic {w} per analysed window"),
                                     ("ratio_median", "ratio", "median survey over diagnostic {w} per window"),
                                     ("survey_more_share", "share", "share of windows with more survey {w}")):
                add(f"{what}_{stat}", v.get(f"{what}_{stat}"), unit, desc.format(w=what), reg, "full")
    for name, (unit, desc) in PCR.items():
        add(name, st.get("pcr_translation", {}).get(name), unit, desc, "", "full")
    prior_pred = _read(out, "prior_predictive.json").get("prior_predictive", {})
    for pct, x in zip((5, 50, 95), prior_pred.get("quantities_inside_per_draw_q05_q50_q95", [])):
        add(f"prior_draw_quantities_inside_q{pct:02d}", x, "count",
            f"validation quantities inside their target range per prior draw: {pct}% quantile", "closed", "full")
    for reg, v in _read(out, "subsets.json").get("full_vs_imperfect_test_paired", {}).items():
        if v:
            lo, hi = v["final_size_ratio_iqr"]
            for name, val in (("final_size_ratio_median", v["final_size_ratio_median"]),
                              ("final_size_ratio_q25", lo), ("final_size_ratio_q75", hi),
                              ("last_window_prevalence_ratio_median", v["last_window_prevalence_ratio_median"])):
                add(name, val, "ratio", f"full over imperfect-test model, paired by run ({v['runs']} runs): {name}",
                    reg, "full")
    return rows


#: r0_split.json's descriptors of the open regime's sub- and supercritical windows, added to strata_r0.
R0_DESCRIPTORS = ("median_prevalence", "share_near_stationary", "median_imported_share")


def strata(num, out):
    """{axis: rows} for the strata files: numbers.json's strata, then subsets.json's, each axis in that
    order; r0 rows of the open full model get R0_DESCRIPTORS from r0_split.json."""
    # (key values..., bin) -> r0_split.json record of that class of runs
    r0_desc = {}
    for e in _read(out, "r0_split.json").get("open_by_r0") or []:
        for r0_class, name in (("subcritical", "below_1"), ("supercritical", "above_1")):
            if e.get(r0_class):
                r0_desc[(*key("open", "full", e["configuration"]).values(), name)] = e[r0_class]
    res = {}
    for r in num["strata"] + _read(out, "subsets.json").get("strata", []):
        if r["axis"] == "r0" and (d := r0_desc.get((*(r[k] for k in L.KEY), r["bin"]))):
            r = {**r, **{k: d.get(k) for k in R0_DESCRIPTORS}}
        res.setdefault(r["axis"], []).append(r)
    return res


def _read(out, name):
    """A section JSON from --out, or {} when that section has not run (L.section_json, against
    numbers.json's source)."""
    return L.section_json(out, name, _numbers_source(out))


@functools.lru_cache(maxsize=None)
def _numbers_source(out):
    """What numbers.json in `out` was computed from: root, analysis, seed and its stamp's settings."""
    return {**L.stamp_source(out, "numbers.json"), **L.read_json(out / "numbers.json")["source"]}


def sec_groups(a, run, out):
    """Section groups: headline.csv, checks.csv, fits_*.csv, setting.csv and strata_<axis>.csv from
    numbers.json and the section JSONs in --out."""
    f = out / "numbers.json"
    if not f.is_file():
        raise L.Missing(f"{f}: run the tables section first")
    num = L.read_json(f)
    for name, fn in (("headline", headline), ("checks", checks), ("fits_budget", fits_budget),
                     ("fits_offset", fits_offset), ("fits_learning", fits_learning), ("setting", setting)):
        got = run(f"groups: {name}", fn, num, out)
        if got is not None:
            L.write_csv(out / f"{name}.csv", got)
    axes = run("groups: strata", strata, num, out)
    if axes is not None:
        # an axis no longer produced leaves no file behind that could pass for current
        for f in out.glob("strata_*.csv"):
            if f.stem.removeprefix("strata_") not in axes:
                L.write_csv(f, [])
        for axis, rows in axes.items():
            L.write_csv(out / f"strata_{axis}.csv", rows)
