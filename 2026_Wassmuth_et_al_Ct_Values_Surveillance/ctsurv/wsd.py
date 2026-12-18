"""Warmup-stable-decay training: the schedule, one network's run checkpoint by checkpoint, the stop
rule over an ensemble and the choice of a training length.

A stable run at a constant rate passes the checkpoints; at each, a decay branch leaves it and anneals
the rate linearly to zero over DECAY of the epochs so far, keeping its best validation epoch. The
ensemble stops after PATIENCE checkpoints in a row worse than the best by more than TIE (not before
MIN_CHECKPOINTS), and the shortest branch within TIE of the best ensemble validation log q is chosen.
Members run in their own processes (ctsurv.members) or in turn in one process (`fit_ensemble`).
"""

import numpy as np

from . import networks
from .model import THETA
from .networks import WSD, keras

#: Budgets (reference epochs) at which a decay branch leaves the stable run.
CHECKPOINTS = (5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640)
#: Decay length as a share of the budget.
DECAY = 0.3
#: Budgets within this of the best ensemble validation log q tie; the shortest is chosen.
TIE = 0.005
#: Stop after this many consecutive checkpoints worse than the best by more than TIE (0: never).
PATIENCE = 2
#: Never stop before this many checkpoints.
MIN_CHECKPOINTS = 7
#: Training rows of one reference epoch; checkpoints and warmup keep their number of gradient steps
#: at other training sizes (plan).
REFERENCE_ROWS = 189_000
#: Warmup in reference epochs.
WARMUP_EPOCHS = 5


def _adamw(schedule):
    """AdamW as BayesFlow configures it offline (weight decay 5e-3, clipnorm 1.5) on `schedule`."""
    return keras.optimizers.AdamW(learning_rate=schedule, weight_decay=5e-3, clipnorm=1.5)


def _release_compiled():
    """Clear JAX's compilation cache, which otherwise grows with every recompiling fit (~1.2 GB/h),
    and collect garbage."""
    import gc
    import jax
    jax.clear_caches()
    gc.collect()


def plan(n_rows, batch_size, checkpoints=None, warmup_epochs=WARMUP_EPOCHS,
         reference_rows=REFERENCE_ROWS):
    """(batches per epoch, scale, checkpoints, warmup epochs) of a run on `n_rows` training rows.
    `checkpoints` (default CHECKPOINTS) and `warmup_epochs` are in reference epochs
    (`reference_rows` rows) and are converted to this training set's epochs, keeping the number of
    steps."""
    nb = -(-n_rows // batch_size)                                    # as OfflineDataset.num_batches
    scale = reference_rows / n_rows
    checkpoints = sorted({max(1, int(round(c * scale))) for c in (checkpoints or CHECKPOINTS)})
    warmup_epochs = max(1, int(round(warmup_epochs * scale)))
    return nb, scale, checkpoints, warmup_epochs


class Run:
    """One network's run, advanced checkpoint by checkpoint. `nb` is batches per epoch and
    `warmup_steps` the warmup in optimizer steps; checkpoints are in this training set's epochs.
    `keys` are the network's targets."""

    def __init__(self, workflow, nb, learning_rate, warmup_steps, batch_size, keys=THETA):
        self.wf, self.nb, self.lr, self.warmup, self.bs = workflow, nb, learning_rate, warmup_steps, batch_size
        self.keys = keys
        self.opt = _adamw(WSD(learning_rate, warmup_steps))
        self.main, self.branches, self.done = {"loss": [], "val_loss": []}, {}, 0

    def advance(self, c, train, val, x_key):
        """Train the stable run to checkpoint `c`, then its decay branch (DECAY of `c`) from its
        weights and optimizer state, keeping the branch's best epoch; the stable run resumes from its
        own snapshot. Returns {str(c): (rows,) validation log q at the true theta}."""
        wf, approx = self.wf, self.wf.approximator
        wf.optimizer = self.opt
        wf._needs_compile = True                 # recompile with the swapped optimizer
        hist = wf.fit_offline(data=train, epochs=c - self.done, batch_size=self.bs,
                              keep_optimizer=True, validation_data=val, verbose=2).history
        _release_compiled()
        self.main["loss"] += [float(v) for v in hist["loss"]]
        self.main["val_loss"] += [float(v) for v in hist["val_loss"]]
        self.done = c
        # snapshot of the stable run, restored after the branch
        weights, state = approx.get_weights(), [np.array(v) for v in self.opt.variables]
        d = max(1, round(DECAY * c))
        opt = _adamw(WSD(self.lr, self.warmup, decay_start=c * self.nb, decay_steps=d * self.nb))
        opt.build(approx.trainable_variables)
        if len(opt.variables) != len(state):
            raise RuntimeError(f"optimizer state of {len(state)} variables, branch has "
                               f"{len(opt.variables)}")
        for v, st in zip(opt.variables, state):
            v.assign(st)
        wf.optimizer = opt
        wf._needs_compile = True
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=d, restore_best_weights=True)
        hist = wf.fit_offline(data=train, epochs=d, batch_size=self.bs, keep_optimizer=True,
                              validation_data=val, callbacks=[stop], verbose=2).history
        val_loss = [float(v) for v in hist["val_loss"]]
        lp = networks.log_prob(wf, val, x_key, keys=self.keys)[0]
        _release_compiled()
        key = str(c)
        self.branches[key] = {
            "budget": c, "decay": DECAY,
            "loss": [float(v) for v in hist["loss"]], "val_loss": val_loss,
            "best_epoch": c + 1 + int(np.argmin(val_loss)), "epochs_run": c + d,
            "weights": approx.get_weights(), "val_log_prob": lp}
        approx.set_weights(weights)
        return {key: lp}

    def result(self, scale, warmup_epochs):
        """{main: {loss, val_loss}, branches: {budget: {budget, decay, loss, val_loss, best_epoch,
        epochs_run, weights, val_log_prob}}, last, scale, warmup_epochs}; `last` is the last checkpoint
        trained. Detaches the optimizer so the workflow can be saved."""
        self.wf.optimizer = None
        self.wf._needs_compile = True
        return {"main": self.main, "branches": self.branches, "last": self.done, "scale": scale,
                "warmup_epochs": warmup_epochs}


def _finite_mean(mix):
    """Mean of the finite entries of `mix` (rows,); -inf when none is finite."""
    finite = mix[np.isfinite(mix)]
    return float(finite.mean()) if finite.size else -np.inf


def ensemble_score(member_log_probs):
    """Mean validation log q of the members' mixture over the rows where it is finite, from
    (members, rows) or a list of (rows,)."""
    return _finite_mean(networks.mixture(np.stack(member_log_probs)))


class Stop:
    """Stop rule, fed each member's {budget: (rows,) val log q} per checkpoint: stop after
    `patience` consecutive checkpoints whose best ensemble score is below the best so far by more
    than TIE, not before MIN_CHECKPOINTS checkpoints. Inactive with patience 0."""

    def __init__(self, patience=PATIENCE):
        self.patience = patience
        self.best, self.worse, self.seen = -np.inf, 0, 0

    def update(self, lps):
        """True when the run stops after this checkpoint; `lps` is one dict per member."""
        if not self.patience:
            return False
        score = max(ensemble_score([lp[k] for lp in lps]) for k in lps[0])
        self.worse = self.worse + 1 if score < self.best - TIE else 0
        self.best = max(self.best, score)
        self.seen += 1
        return self.worse >= self.patience and self.seen >= MIN_CHECKPOINTS


def select(runs, x_key):
    """Choose a channel's branch from `runs` (one Run.result per member): the shortest within TIE
    of the best ensemble validation log q. Returns (history per member: the stable run up to the
    budget followed by the chosen branch, selection: {chosen, val_log_q per budget, at_edge, best,
    ...})."""
    branches = runs[0]["branches"]
    budgets = list(branches)
    mix = {b: networks.mixture(np.stack([r["branches"][b]["val_log_prob"] for r in runs])) for b in budgets}
    score = {b: _finite_mean(m) for b, m in mix.items()}
    bad = {b: int((~np.isfinite(m)).sum()) for b, m in mix.items() if (~np.isfinite(m)).any()}
    if bad:
        print(f"  {x_key}: WARNING non-finite validation rows left out of the budget choice: {bad}", flush=True)
    best = max(score.values())
    tied = [b for b in budgets if score[b] >= best - TIE]
    chosen = min(tied, key=lambda b: (branches[b]["epochs_run"], -score[b]))
    history = []
    for r in runs:
        br = r["branches"][chosen]
        history.append({
            "loss": r["main"]["loss"][:br["budget"]] + br["loss"],
            "val_loss": r["main"]["val_loss"][:br["budget"]] + br["val_loss"],
            "best_epoch": br["best_epoch"], "epochs_run": br["epochs_run"],
            "stable": r["main"],
            "branches": {b: {k: v for k, v in r["branches"][b].items()
                             if k not in ("weights", "val_log_prob")} for b in budgets}})
    # a chosen or best budget at either end of the budgets tried
    ends = (min(br["budget"] for br in branches.values()), max(br["budget"] for br in branches.values()))
    best_budget = max(budgets, key=lambda b: score[b])
    return history, {"chosen": chosen, "val_log_q": score, "tie": TIE,
                     "at_edge": branches[chosen]["budget"] in ends,
                     "best": best_budget, "best_at_edge": branches[best_budget]["budget"] in ends,
                     "last": runs[0]["last"], "scale": runs[0]["scale"],
                     # in reference epochs
                     "chosen_reference": int(round(branches[chosen]["budget"] / runs[0]["scale"]))}


def fit_ensemble(workflows, train, val, x_key, segment_seeds, batch_size=networks.BATCH_SIZE,
                 learning_rate=networks.LEARNING_RATE, patience=PATIENCE, keys=THETA):
    """Train `workflows` (one per member) in turn within one process, in lockstep over the
    checkpoints as ctsurv.members does, and set each to the chosen branch. `segment_seeds(i, c)` seeds
    member i's segment to checkpoint c. Returns select's (history, selection)."""
    nb, scale, checkpoints, warmup_epochs = plan(len(train[x_key]), batch_size)
    runs = [Run(wf, nb, learning_rate, warmup_epochs * nb, batch_size, keys) for wf in workflows]
    stop = Stop(patience)
    for c in checkpoints:
        lps = []
        for i, run in enumerate(runs):
            keras.utils.set_random_seed(segment_seeds(i, c))
            lps.append(run.advance(c, train, val, x_key))
        if stop.update(lps):
            break
    results = [run.result(scale, warmup_epochs) for run in runs]
    history, selection = select(results, x_key)
    for wf, r in zip(workflows, results):
        wf.approximator.set_weights(r["branches"][selection["chosen"]]["weights"])
    return history, selection
