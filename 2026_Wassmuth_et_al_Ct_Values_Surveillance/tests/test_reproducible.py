"""The simulator is reproducible from (seed, run_id): runs 3-5 of closed_full_100k seed 1, simulated in
another order, match the digests of every forward_pass output array recorded per compiler.

With one compiler and standard library the runs are identical across processes, run order and worker
counts. Across standard libraries the pools differ: the draws go through libstdc++'s
std::normal/poisson/lognormal_distribution and std::shuffle, whose algorithms belong to the library,
not the C++ standard. A failure with "matches no reference" on another toolchain therefore means a
different realisation of the same model, not an error. Run after every rebuild (it simulates three
full runs):

    CTSURV_SLOW=1 pytest tests/test_reproducible.py
"""
import hashlib
import os

import numpy as np
import pytest

pytest.importorskip("memilio.simulation.abm", reason="needs the compiled simulator")
from ctsurv import experiment, simulate

pytestmark = pytest.mark.skipif(not os.environ.get("CTSURV_SLOW"), reason="simulates three full runs; set CTSURV_SLOW=1")

#: digests of runs 3, 4, 5; each toolchain reproduces itself with 1 and 3 workers. The archived pools
#: were generated with GCC 12.3.
REFERENCES = {
    "GCC 15.2 and its libstdc++": {3: "933d736141b4df6a", 4: "d6192ead63cf69ec", 5: "fc73ff5d7ae610c9"},
    "GCC 12.3 and its libstdc++": {3: "7537da3c0215d60c", 4: "7e01b4383abdb0c8", 5: "9ae10ed6f8539e28"},
}
RUNS = (3, 4, 5)


def digest(result):
    h = hashlib.sha256()
    for k in sorted(result):
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(result[k], float)).tobytes())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("workers", [1, 3])
def test_matches_a_platform_reference(workers):
    exp = experiment.load(experiment.RUNS / "closed_full_100k.toml")
    ids = sorted(RUNS, reverse=True)                       # another order than the reference runs
    res = simulate.simulate(exp, simulate.population(exp), [simulate.draw_run(exp, 1, i) for i in ids],
                            workers=workers, progress=False)
    got = {i: digest(r) for i, r in zip(ids, res)}
    assert any(all(got[i] == ref[i] for i in RUNS) for ref in REFERENCES.values()), \
        f"build {simulate.BUILD}: {got} matches no reference ({'; '.join(REFERENCES)}): another toolchain, or a change"
