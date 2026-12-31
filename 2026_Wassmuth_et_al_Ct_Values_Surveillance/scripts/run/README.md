# Reproducing the results: one script per step

The steps are grouped by kind, one folder each, and numbered in run order across the folders.
`generate` simulates one pool of runs, `train` trains the networks of one analysis on a pool,
`evaluate` applies trained networks to another pool, and `paper` computes the paper's numbers and
figures from what exists. Run them in the order of their numbers, on one machine.

| Scripts | Step | Needs | Writes |
|---|---|---|---|
| `generate/01-02` | full model, open and closed regime | | `results/{open,closed}_full_100k/seed_1/data`, 130,000 runs each |
| `generate/03-08` | the models perfect_assay, single_course and imperfect_test | | their pools, 130,000 runs each |
| `generate/09-10` | full model under cohort-width priors | | `results/{open,closed}_full_cohort/seed_1/data`, 130,000 runs each |
| `generate/11-26` | misspecification, one generator and regime each | | `results/misspec_<generator>_<regime>/seed_1/data`, 6,000 runs each |
| `train/27-28` | full model, whole pool, all six configurations | 01-02 | `final_01`: most of the paper |
| `train/29-46` | halves, thirds and quarters of the pool | 01-02 | `final_61`-`final_69`: spread between trainings, learning curve |
| `train/47-52` | the other three models, whole pool | 03-08 | their `final_01` |
| `train/53-58` | the Ct channel as placebo, moments or quantiles | 27-28 | `final_51`-`final_53` |
| `train/59-62` | positives reported only below Ct 37 or 40 | 01-02 | `final_54`, `final_55` |
| `train/63-64` | 28-day windows | 01-02 | `final_81` (open), `final_80` (closed) |
| `train/65-66` | the pathogen quantities as targets in place of the parameters (`ctsurv/targets.py`) | 01-02 | `targets.npz` of the pool, `final_94` (open), `final_95` (closed) |
| `train/67-68` | cohort-width priors, whole pool | 09-10 | their `final_01` |
| `train/69-70` | cohort-width priors with positives reported only below Ct 37; in the open regime only runs with an implied R0 below 1 | 09-10 | their `final_02` |
| `train/71-72` | network settings: closed regime, pooled configuration, one member, summary size 32 or batch size 256 | 02 | `final_78`, `final_79` |
| `evaluate/73-88` | the networks of 27-28 on each misspecification pool | 27-28, 11-26 | `results/misspec_*/seed_1/evaluations` |
| `paper/89` | every number and figure | all | `results/paper_numbers/`, `docs/figures/` (created if missing) |

All training steps but 27 and 28 use the four configurations without the questionnaire (survey,
diagnostic, pooled, concat), and 71 and 72 only the pooled one. The analysis numbers (`final_NN`)
are fixed by the step scripts and are not the step numbers.

Any order that respects "Needs" gives the same results: a run's draws depend only on the pool's
seed and the run's identifier, every analysis has a fixed number, and no step reads another's
output except as listed.

## Running a step

```bash
./scripts/run/train/47_open_perfect_assay.sh          # run it: a progress bar here, output in results/logs/<step>.log
./scripts/run/train/47_open_perfect_assay.sh status   # done, running, incomplete or not started
./scripts/run/train/47_open_perfect_assay.sh watch    # the bar of a step already running
./scripts/run/train/47_open_perfect_assay.sh detail   # live table: position, losses and scores of the last checkpoints
./scripts/run/status.sh                               # every step; status.sh generate open_full for some
DRY=1 ./scripts/run/<kind>/<step>.sh                  # the commands only
RESUME=1 ./scripts/run/train/<step>.sh                # continue an interrupted analysis in its own directory
```

- **One at a time.** A step waits for any other one (lock `results/.step.lock`) and for any
  generation or training still running, so several can be started in a row and run in turn.
  The paper step is the exception: it runs beside them on cores 24-29 (trainings use 0-23), so the
  numbers can be updated after any step. Sections whose inputs do not exist yet are skipped.
- **Ctrl-C or a closed terminal stops only the bar.** The step runs on, and `watch` shows the bar
  again.
- **A step that reads a pool refuses to start** until every block of it is present and readable,
  and names the generation step to run.
- **A step that is done says so and exits.** An interrupted generation is continued by running it
  again (only missing blocks are generated). To redo an analysis, move its `final_NN` aside first.
- **Progress.** Generation counts blocks of 2,000 runs. A network stops training when its
  validation loss stops improving, so the length of a training is not known in advance. Its bar
  counts milestones (per configuration: Ct channel trained and evaluated, count channel trained or
  reused and evaluated, Delta), and the line names the epoch that each channel in training has
  reached.
- **Generation** (`scripts/generate.sh`) checks the run file and the build, runs the preflight and
  the within-host validation, generates the missing blocks with 24 workers and then runs the
  burn-in check, all in the step's log.

Measured times: a pool of 130,000 runs 3.5 to 5 days on 24 cores, a whole-pool analysis about a
day per regime on 24 cores, a Ct view or reporting cutoff 13 to 20 hours, and the paper step about
4 hours on six cores.

## Deviations from the scripts

Every step ran as its script runs it, with these exceptions.

- The pools were generated by `scripts/generate.sh` as in the generation steps, an open and a
  closed pool side by side on one node. The perfect_assay pools extend pools of 40,000 runs. With
  the same seed and run identifiers the runs are the same.
- `train/27_open_full`: the open regime's `final_01` was assembled from a first attempt plus count
  channels trained anew. `results/open_full_100k/seed_1/analyses/final_01/README.md` in the data
  archive has the provenance. The step script runs the same protocol in one go.
- The stop rule's floor (`wsd.MIN_CHECKPOINTS`, no stop before the 7th checkpoint) was added after
  two count channels had stopped at the 4th and 5th checkpoint, the diagnostic configuration of
  `train/48_closed_perfect_assay` and the concat configuration of `train/29_open_full_half1`. Both
  were retrained with the Ct networks reused (`--reuse final_NN --train-channels bin`) and replaced
  the short trainings. The first was retrained over all checkpoints (`--wsd-patience 0`), which
  gives the same length as the floor. Every other channel stopped at the 8th checkpoint or later,
  where the floor changes nothing.
- `train/68_closed_full_cohort`: this analysis used the six windows from day 58, and the run file
  `runs/closed_full_cohort.toml` now starts at day 86, where this pool passes the burn-in check
  (four windows). The step script would train on the four windows. `train/70_closed_cohort_ct37`
  used the four windows.
