"""Every analysis under results/, with the settings that produced it. One row per configuration.

    python scripts/tools/analyses.py                       # everything
    python scripts/tools/analyses.py --config concat       # one configuration across all runs
    python scripts/tools/analyses.py closed_full_100k      # experiments whose name contains this

A pool can carry any number of analyses (final_NN, one per step of scripts/run/train/; run_NN for
trials), which differ only in the fit, epoch budget, ensemble size and network settings. Reads
<root>/<experiment>/seed_*/analyses/{run_*,final_*}/<config>/summary.json and meta.json (optional).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ctsurv.pool import CONFIGS                                      # noqa: E402


#: The settings of the main analyses; only values that differ are listed.
DEFAULTS = {"batch_size": 64, "learning_rate": 0.0005, "summary_dim": 16}


def _settings(meta):
    """{setting: value} of meta.json's network settings that differ from DEFAULTS; summary_dim as one
    number when both channels share it, else "ct:bin"."""
    out = {}
    for k, default in DEFAULTS.items():
        v = meta.get(k)
        if isinstance(v, dict):
            v = v["ct"] if v["ct"] == v["bin"] else f"{v['ct']}:{v['bin']}"
        if v is not None and v != default:
            out[k] = v
    return out


def rows(root, experiment=None, config=None):
    """Yield one dict per analysed configuration under `root`, sorted by summary path: experiment, seed,
    analysis, configuration, epochs ("ct:bin" when the channels differ: the chosen budget in
    epochs), ensemble size, network settings that differ from DEFAULTS,
    Delta and its SE, each channel's R, the Ct channel's K - R and member spread of R, which channels'
    budget selection chose an edge checkpoint, and the finishing time. `experiment` keeps experiment names
    containing it, `config` one configuration. Without meta.json or a budget selection, epochs is "0"
    and members None."""
    paths = [q for pattern in ("run_*", "final_*")
             for q in Path(root).glob(f"*/seed_*/analyses/{pattern}/*/summary.json")]
    for summary_path in sorted(paths):
        cfg_dir = summary_path.parent
        if config and cfg_dir.name != config:
            continue
        exp = cfg_dir.parents[3].name
        if experiment and experiment not in exp:
            continue
        summary = json.loads(summary_path.read_text())
        meta_path = cfg_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        ch = summary["channels"]
        # chosen training length at the first or last checkpoint (budget selection)
        edge = {label: (ch[label].get("budget_selection") or {}).get("at_edge") for label in ("ct", "bin")}
        # the chosen budget in epochs (WSD)
        epochs = {label: (ch[label].get("budget_selection") or {}).get("chosen") for label in ("ct", "bin")}
        if None in epochs.values():
            epochs = None
        # range of R over the ensemble members (0 for a single network)
        spread = {label: (max(ch[label]["member_R"]) - min(ch[label]["member_R"])
                          if ch[label].get("member_R") else 0.0) for label in ("ct", "bin")}
        yield {
            "experiment": exp, "seed": cfg_dir.parents[2].name.replace("seed_", ""),
            "run": cfg_dir.parent.name, "config": cfg_dir.name,
            "epochs": (str(epochs["ct"]) if epochs["ct"] == epochs["bin"] else f"{epochs['ct']}:{epochs['bin']}")
                      if isinstance(epochs, dict) else str(epochs or 0),
            "members": meta.get("members"),
            "network": _settings(meta),
            "delta": summary["delta"]["value"], "se": summary["delta"]["se"],
            "R_ct": ch["ct"]["R"], "R_bin": ch["bin"]["R"],
            "over_ct": ch["ct"].get("overclaim", ch["ct"]["K"] - ch["ct"]["R"]), "spread_ct": spread["ct"],
            "at_edge": edge, "finished": summary.get("finished", "")[:16].replace("T", " "),
        }


def main(argv=None):
    """Print the table of rows(), network settings appended to each line; an error if nothing matches."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", nargs="?", default=None, help="substring of the experiment name")
    p.add_argument("--root", default="results")
    p.add_argument("--config", default=None, choices=tuple(CONFIGS))
    a = p.parse_args(argv)

    got = list(rows(a.root, a.experiment, a.config))
    if not got:
        raise SystemExit("no analysis matched")
    width = max(len(r["experiment"]) for r in got)
    print(f"{'experiment':<{width}} {'sd':>2} {'analysis':<8} {'config':<13} {'ep':>7} "
          f"{'mem':>3} {'Delta':>8} {'se':>6} {'R_ct':>7} {'R_bin':>7} {'K-R':>7} {'spread':>7} "
          f"{'at edge':>8}  finished")
    for r in got:
        flags = "".join(k for k, v in r["at_edge"].items() if v) or "-"
        extra = " " + " ".join(f"{k}={v}" for k, v in r["network"].items()) if r["network"] else ""
        print(f"{r['experiment']:<{width}} {r['seed']:>2} {r['run']:<8} {r['config']:<13} "
              f"{r['epochs']:>7} {r['members'] or 0:>3} "
              f"{r['delta']:>+8.3f} {r['se']:>6.3f} {r['R_ct']:>7.3f} {r['R_bin']:>7.3f} "
              f"{r['over_ct']:>+7.3f} {r['spread_ct']:>7.3f} {flags:>8}  {r['finished']}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
