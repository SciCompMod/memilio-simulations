"""A WSD ensemble with one process per member, the members in lockstep (wsd.Run per member,
wsd.Stop over the ensemble).

The parent writes the train and val splits to .npy files that every member maps read-only, and
coordinates through pickles in a sync directory: per checkpoint, each member's validation log q
(m<i>_c<c>.pkl) and the parent's go/stop (go_m<i>_c<c>.pkl); at the end each member's result
(m<i>_result.pkl) and the chosen branch (chosen_m<i>.pkl), which the member then saves.

    python -m ctsurv.members SPEC.json          # a member process; the parent starts it
"""

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

POLL = 2.0                                       # seconds between polls of the sync files


def share(data, directory):
    """Write a split's arrays (a pool.load dict) to `directory`/<key>.npy and return it memory-mapped
    read-only (open_shared)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for k, v in data.items():
        np.save(directory / f"{k}.npy", v)
    return open_shared(directory)


def open_shared(directory):
    """A split written by `share`, memory-mapped."""
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(Path(directory).glob("*.npy"))}


def _put(path, obj):
    """Pickle `obj` to `path` atomically."""
    tmp = Path(f"{path}.tmp")
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, path)


def _wait(path, procs=(), parent=None):
    """Wait for `path` and unpickle it; raise if a member process in `procs` exits (with any status)
    while `path` is missing or, in a member, if the parent `parent` is gone."""
    path = Path(path)
    while not path.exists():
        if parent is not None and os.getppid() != parent:
            raise SystemExit("parent process gone")
        exited = [(i, p.returncode) for i, p in enumerate(procs) if p.poll() is not None]
        # the file may have been written just before the exit
        if exited and not path.exists():
            i, code = exited[0]
            raise RuntimeError(f"member process {i} exited with {code} before writing {path.name}; "
                               "see its log")
        time.sleep(POLL)
    return pickle.loads(path.read_bytes())


def _core_groups(members):
    """This process's cores split into one group per member (shared when too few)."""
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) >= members:
        return [list(g) for g in np.array_split(cores, members)]
    return [[cores[i % len(cores)]] for i in range(members)]


def train(spec, members, build_seed_of, seed_of, train_dir, val_dir, sync_dir, log_dir, patience):
    """Start `members` member processes, run the stop rule (wsd.Stop with `patience`) over their
    checkpoints and return (one wsd.Run.result per member, processes). `spec` holds pool_dir, out_dir,
    label, x_key, keys (the targets), n_totals, learning_rate, batch_size and summary_dim; `train_dir`,
    `val_dir` are written by `share`; `sync_dir` is emptied first; member logs go to
    `log_dir`/<label>_m<i>.log.
    `build_seed_of(member)` seeds the build, `seed_of(member, checkpoint)` each segment. The caller chooses the branch and calls `save`;
    on any error the member processes are killed."""
    from . import wsd
    sync_dir, log_dir = Path(sync_dir), Path(log_dir)
    for d in (sync_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    for f in sync_dir.glob("*"):
        f.unlink()
    n_rows = int(np.load(Path(train_dir) / f"{spec['x_key']}.npy", mmap_mode="r").shape[0])
    plan = wsd.plan(n_rows, spec["batch_size"])
    checkpoints = plan[2]
    procs = []
    for i, cores in enumerate(_core_groups(members)):
        s = dict(spec, member=i, parent=os.getpid(), name=f"{spec['x_key']}_m{i}", build_seed=int(build_seed_of(i)),
                 train_dir=str(train_dir), val_dir=str(val_dir),
                 sync_dir=str(sync_dir), plan=plan,
                 segment_seeds=[int(seed_of(i, c)) for c in checkpoints])
        path = sync_dir / f"spec_m{i}.json"
        path.write_text(json.dumps(s))
        # threads per member: one per core of its group
        n = str(len(cores))
        # put the repository on the member's path
        root = str(Path(__file__).resolve().parent.parent)
        env = dict(os.environ, OMP_NUM_THREADS=n,
                   PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])),
                   XLA_FLAGS=f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={n}")
        with open(log_dir / f"{spec['label']}_m{i}.log", "w") as out:
            procs.append(subprocess.Popen(
                ["taskset", "-c", ",".join(map(str, cores)), sys.executable, "-m", "ctsurv.members",
                 str(path)], env=env, stdout=out, stderr=subprocess.STDOUT))
    try:
        stop = wsd.Stop(patience)
        for c in checkpoints:
            lps = [_wait(sync_dir / f"m{i}_c{c}.pkl", procs) for i in range(members)]
            done = stop.update(lps) or c == checkpoints[-1]     # the last checkpoint always stops
            for i in range(members):
                _put(sync_dir / f"go_m{i}_c{c}.pkl", "stop" if done else "go")
            if done:
                break
        return [_wait(sync_dir / f"m{i}_result.pkl", procs) for i in range(members)], procs
    except BaseException:
        for p in procs:
            p.kill()
        raise


def save(procs, sync_dir, chosen):
    """Have every member process save the chosen branch and wait for them to exit."""
    sync_dir = Path(sync_dir)
    for i in range(len(procs)):
        _put(sync_dir / f"chosen_m{i}.pkl", chosen)
    for i, p in enumerate(procs):
        if p.wait() != 0:
            raise RuntimeError(f"member process {i} exited with {p.returncode}; see its log")


def finished(sync_dir, out_dir, x_key, members):
    """The members' results if every member of this channel saved its chosen branch (resuming an
    interrupted analysis), else None."""
    sync_dir, out_dir = Path(sync_dir), Path(out_dir)
    needed = [p for i in range(members) for p in (sync_dir / f"m{i}_result.pkl",
                                                   sync_dir / f"chosen_m{i}.pkl",
                                                   out_dir / f"{x_key}_m{i}.keras")]
    if not all(p.exists() for p in needed):
        return None
    return [pickle.loads((sync_dir / f"m{i}_result.pkl").read_bytes()) for i in range(members)]


def check_chosen(sync_dir, chosen, members):
    """Raise unless every saved member holds the branch `chosen`."""
    for i in range(members):
        saved = pickle.loads((Path(sync_dir) / f"chosen_m{i}.pkl").read_bytes())
        if saved != chosen:
            raise RuntimeError(f"member {i} saved branch {saved}, but its results choose {chosen}")


def member(spec):
    """A member process: build, train checkpoint by checkpoint, report each checkpoint's validation
    log q, and save the branch the parent names to `out_dir`/<x_key>_m<i>.keras. `spec` is the
    parent's spec (see `train`) plus member, parent, name, build_seed, train_dir, val_dir, sync_dir,
    plan (wsd.plan) and segment_seeds."""
    from . import networks, wsd
    from .experiment import of_pool
    keras = networks.keras
    # receive SIGTERM when the parent dies
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)       # PR_SET_PDEATHSIG
    parent = spec["parent"]
    if os.getppid() != parent:                   # parent died before prctl
        raise SystemExit("parent process gone")
    i, sync = spec["member"], Path(spec["sync_dir"])
    exp, _ = of_pool(spec["pool_dir"])
    train, val = open_shared(spec["train_dir"]), open_shared(spec["val_dir"])
    keras.utils.set_random_seed(spec["build_seed"])
    keys = tuple(spec["keys"])
    wf = networks.build(exp, spec["x_key"], n_totals=spec["n_totals"],
                        summary_dim=spec["summary_dim"], keys=keys)
    nb, scale, checkpoints, warmup_epochs = spec["plan"]
    run = wsd.Run(wf, nb, spec["learning_rate"], warmup_epochs * nb, spec["batch_size"], keys)
    for c, seed in zip(checkpoints, spec["segment_seeds"]):
        keras.utils.set_random_seed(seed)
        _put(sync / f"m{i}_c{c}.pkl", run.advance(c, train, val, spec["x_key"]))
        if _wait(sync / f"go_m{i}_c{c}.pkl", parent=parent) == "stop":
            break
    result = run.result(scale, warmup_epochs)
    _put(sync / f"m{i}_result.pkl", result)
    chosen = _wait(sync / f"chosen_m{i}.pkl", parent=parent)
    wf.approximator.set_weights(result["branches"][chosen]["weights"])
    wf.approximator.save(str(Path(spec["out_dir"]) / f"{spec['name']}.keras"))


if __name__ == "__main__":
    member(json.loads(Path(sys.argv[1]).read_text()))
