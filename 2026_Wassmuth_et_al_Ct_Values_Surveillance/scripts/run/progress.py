"""Progress of one step of scripts/run/, as a bar on a terminal or one line per change in a log file.

    python scripts/run/progress.py analysis results/<pool>/seed_1/analyses/final_NN [--pid PID]
    python scripts/run/progress.py evaluation results/<pool>/seed_1 <source analysis> [--pid PID]
    python scripts/run/progress.py blocks <pool name>... [--pid PID]
    python scripts/run/progress.py training results/<pool>/seed_1/analyses/final_NN   # a table per configuration
    add --once for a single line and no waiting (exit 0 if the step is complete, 1 if not)

Without --once it redraws until the step is complete, or until process PID has ended. A training
run stops when its validation loss stops improving, so its length is not known in advance: the bar
counts milestones (per configuration: Ct channel trained, evaluated; count channel trained or
reused, evaluated; Delta), and the line names the epoch (of this training set) each running channel has reached.
"""

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

#: as pool.CONFIGS and ALL in scripts/train.sh (not imported: a status line should not load ctsurv)
CONFIGS = ("survey", "survey_quest", "diagnostic", "pooled", "concat", "concat_quest")
#: per configuration, the log lines that mark its milestones, in order
MILESTONES = (r"{c}/ct: (budget|reusing)", r"{c}/ct: R ", r"{c}/bin: (budget|reusing)", r"{c}/bin: R ", r"{c}: Delta")
FAILED = re.compile(r"Traceback|Error:")
#: as wsd.PATIENCE and wsd.TIE
PATIENCE, TIE = 2, 0.005
#: a finished epoch in a member's log
EPOCH_LINE = re.compile(r" - (\d+)s - .*loss: ([-\d.]+) - val_loss: ([-\d.]+)")


def _alive(pid):
    """Whether process `pid` still runs (None: no process to watch)."""
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def analysis(final):
    """(done, total, detail) of an analysis directory, from each configuration's log."""
    final = Path(final)
    done, running, failed = 0, [], []
    for c in CONFIGS:
        log = final / f"{c}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        reached = sum(bool(re.search(m.format(c=c), text)) for m in MILESTONES)
        done += reached
        if FAILED.search(text):
            failed.append(c)
        elif text and reached < len(MILESTONES):
            phase = ("ct training", "ct evaluating", "count training", "count evaluating", "Delta")[reached]
            if reached in (0, 2):
                # the highest checkpoint epoch any member has reached, in this training set's epochs
                channel = "ct" if reached == 0 else "bin"
                epochs = [int(m.group(1)) for p in (final / c / ".members" / channel).glob("m*_c*.pkl")
                          if (m := re.search(r"_c(\d+)\.pkl$", p.name))]
                phase += f" epoch {max(epochs)}" if epochs else ""
            running.append(f"{c}: {phase}")
    detail = ", ".join(running) + (f"; FAILED: {', '.join(failed)}" if failed else "")
    return done, len(CONFIGS) * len(MILESTONES), detail


def evaluation(target, source):
    """(done, total, detail) of the evaluation of analysis `source`'s networks on pool `target`
    (evaluate_shifted.py): configurations with a summary."""
    source = Path(source)
    tag = f"{source.parents[2].name}_{source.name}"
    done = len(list(Path(target).glob(f"evaluations/{tag}/*/summary.json")))
    return done, len(CONFIGS), ""


def _member_position(log):
    """Where a member's log (members/<channel>_m<i>.log) stands: {segment, length, done, loss, val,
    seconds, stable}, or None before its first segment. Segments alternate stable run, decay branch;
    `length` is 0 until the segment prints its first epoch, `stable` is the epochs of the stable run
    so far (the current segment included), `seconds` those of the last epoch."""
    text = log.read_text(errors="replace").rsplit("Using backend", 1)[-1]
    segments = text.split("Fitting on dataset")[1:]
    if not segments:
        return None
    lengths = []
    for s in segments:
        header = re.findall(r"^Epoch \d+/(\d+)", s, re.M)
        lengths.append(int(header[-1]) if header else int(bool(EPOCH_LINE.search(s))))
    finished = [EPOCH_LINE.search(line) for line in segments[-1].splitlines()]
    finished = [m for m in finished if m]
    last = finished[-1] if finished else None
    return {"segment": len(segments) - 1, "length": lengths[-1], "done": len(finished),
            "seconds": int(last[1]) if last else None, "loss": float(last[2]) if last else None,
            "val": float(last[3]) if last else None, "stable": sum(lengths[::2])}


def _checkpoint_scores(sync, cache={}):
    """{checkpoint epoch: mean validation log q of the ensemble} of the checkpoints all members have
    finished in `sync` (.members/<channel>), as wsd.Stop computes it."""
    import pickle
    import numpy as np
    files = {}
    for path in sync.glob("m*_c*.pkl"):
        m = re.fullmatch(r"m(\d+)_c(\d+)\.pkl", path.name)
        if m:
            files.setdefault(int(m[2]), []).append(path)
    members = max((len(v) for v in files.values()), default=0)
    scores = {}
    for c, paths in sorted(files.items()):
        if len(paths) == members and (sync, c, members) not in cache:
            lps = np.stack([pickle.loads(p.read_bytes())[str(c)] for p in paths])
            cache[sync, c, members] = float(np.nanmean(np.logaddexp.reduce(lps, axis=0) - np.log(members)))
        if (sync, c, members) in cache:
            scores[c] = cache[sync, c, members]
    return scores


def _worse_in_a_row(scores):
    """Consecutive latest checkpoints below the best so far by more than TIE (the stop rule's count)."""
    best, worse = float("-inf"), 0
    for s in scores.values():
        worse = worse + 1 if s < best - TIE else 0
        best = max(best, s)
    return worse


def _training_row(final, c, phase):
    """Table cells of a configuration training channel `phase` ("ct" or "bin")."""
    channel = "ct" if phase == "ct" else "bin"
    logs = sorted((final / c / "members").glob(f"{channel}_m*.log"))
    positions = [p for p in map(_member_position, logs) if p]
    name = "Ct" if channel == "ct" else "count"
    if not positions:
        return f"{name} starting", "", "", "", "", ""
    slowest = min(positions, key=lambda p: (p["segment"], p["done"]))
    end, length = slowest["stable"], slowest["length"]
    if slowest["segment"] % 2 == 0:
        stage = f"{name} stable {end - length}->{end}"
    else:
        stage = f"{name} decay after {end}"
    running = min(slowest["done"] + 1, length)
    finished = [p for p in positions if p["loss"] is not None]
    mean = lambda key: sum(p[key] for p in finished) / len(finished)
    seconds = slowest["seconds"]
    left = f"{(length - slowest['done']) * seconds / 60:.0f} min" if seconds else ""
    scores = _checkpoint_scores(final / c / ".members" / channel)
    best = max(scores, key=scores.get) if scores else None
    shown = "  ".join(f"{k}: {v:.3f}{'*' if k == best else ''}" for k, v in list(scores.items())[-3:])
    if best is not None and best not in list(scores)[-3:]:
        shown += f"  (best {best}: {scores[best]:.3f})"
    worse = f"{_worse_in_a_row(scores)}/{PATIENCE}" if scores else ""
    return (stage, f"{running}/{length}" if length else "", left,
            f"{mean('loss'):.3f}" if finished else "", f"{mean('val'):.3f}" if finished else "", shown, worse)


def training_table(final):
    """Lines of the per-configuration table of a running analysis, and whether it is complete."""
    final = Path(final)
    head = ("configuration", "stage", "epoch", "segment left", "loss", "val loss", "val log q at checkpoints", "worse")
    rows, complete = [], True
    phases = ("ct", "Ct evaluating", "bin", "count evaluating", "writing Delta")
    for c in CONFIGS:
        log = final / f"{c}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        reached = sum(bool(re.search(m.format(c=c), text)) for m in MILESTONES)
        complete &= reached == len(MILESTONES)
        if FAILED.search(text):
            cells = ("FAILED", )
        elif not text:
            cells = ("not started", )
        elif reached == len(MILESTONES):
            cells = ("done", )
        elif phases[reached] in ("ct", "bin"):
            cells = _training_row(final, c, phases[reached])
        else:
            cells = (phases[reached], )
        rows.append((c, *cells) + ("",) * (len(head) - 1 - len(cells)))
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    fmt = lambda r: "  ".join(f"{str(v):<{w}}" for v, w in zip(r, widths)).rstrip()
    return [f"{final}   {time.strftime('%F %H:%M:%S')}", "", fmt(head), fmt(["-" * w for w in widths]),
            *map(fmt, rows), "",
            "epoch: the epoch running in the slowest of the three members; loss, val loss: last finished epoch, mean over members",
            f"val log q: ensemble, after each checkpoint's decay branch (higher is better; * best); "
            f"worse: checkpoints in a row below the best by more than {TIE}, training stops at {PATIENCE}/{PATIENCE}, not before the 7th checkpoint"], complete


def watch_training(final, once, every):
    """Print the table once or redraw it until the analysis is complete; 0 when complete."""
    while True:
        lines, complete = training_table(final)
        if once or not sys.stdout.isatty():
            print("\n".join(lines))
            return 0 if complete else 1
        print("\033[H\033[J" + "\n".join(lines), flush=True)
        if complete:
            return 0
        time.sleep(every)


def blocks(names):
    """(done, total, detail) of pools: complete blocks here against the run files' pool sizes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ctsurv import experiment, pool
    done = total = 0
    parts = []
    for name in names:
        exp = experiment.load(f"runs/{name}.toml")
        want = exp.pool_runs // pool.BLOCK_RUNS
        have = want - len(pool.missing_blocks(exp, 1))
        done, total = done + have, total + want
        parts.append(f"{name} {have}/{want}")
    return done, total, ", ".join(parts)


def line(done, total, detail, start, width):
    """One status line: bar, count, elapsed time and detail, cut to `width` characters."""
    elapsed = int(time.time() - start)
    clock = f"{elapsed // 3600}:{elapsed % 3600 // 60:02d}:{elapsed % 60:02d}"
    n = 30
    filled = round(n * done / total) if total else 0
    text = f"[{'#' * filled}{'-' * (n - filled)}] {done}/{total}  {clock}  {detail}"
    return text[:width]


def main(argv=None):
    global CONFIGS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=("analysis", "evaluation", "blocks", "training"))
    p.add_argument("paths", nargs="+", help="analysis directory, pool directory, or pool names")
    p.add_argument("--pid", type=int, default=None, help="stop when this process has ended")
    p.add_argument("--once", action="store_true")
    p.add_argument("--configs", nargs="+", default=None, help="an analysis of only these configurations")
    p.add_argument("--every", type=float, default=20, help="seconds between redraws")
    a = p.parse_args(argv)
    CONFIGS = tuple(a.configs or CONFIGS)
    if a.kind == "training":
        return watch_training(a.paths[0], a.once, a.every)
    measure = {"analysis": lambda: analysis(a.paths[0]), "evaluation": lambda: evaluation(*a.paths[:2]),
               "blocks": lambda: blocks(a.paths)}[a.kind]
    if a.once:
        done, total, detail = measure()
        print(f"{done}/{total}" + (f"  {detail}" if detail else ""))
        return 0 if done >= total else 1
    tty = sys.stdout.isatty()
    start, last = time.time(), None
    while True:
        done, total, detail = measure()
        if tty:
            width = shutil.get_terminal_size((120, 20)).columns - 1
            print("\r" + line(done, total, detail, start, width).ljust(width), end="", flush=True)
        elif (done, detail) != last:
            print(time.strftime("[%F %T] ") + line(done, total, detail, start, 200), flush=True)
            last = (done, detail)
        if done >= total or not _alive(a.pid):
            break
        time.sleep(a.every)
    if tty:
        print()
    return 0 if done >= total else 1


if __name__ == "__main__":
    sys.exit(main())
