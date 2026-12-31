# Sourced by every script: the repository root and the Python that has MEmilio's compiled extension.
# Override with CTSURV_PYTHON=/path/to/python.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CTSURV_PYTHON="${CTSURV_PYTHON:-$REPO/build/venv/bin/python}"
[[ -x "$CTSURV_PYTHON" ]] || { echo "no Python at $CTSURV_PYTHON: build the environment (README.md) or set CTSURV_PYTHON" >&2; exit 1; }
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# Train on the CPU, even where a CUDA build of JAX is installed. The summary network is a small GRU
# over 14 time steps, for which a GPU is slower (measured: 13 ms per training step on 8 CPU cores,
# 20.7 ms on an RTX 3080 Ti), and several trainings side by side would each preallocate most of the
# card's memory. JAX_PLATFORMS= overrides this.
export JAX_PLATFORMS="${JAX_PLATFORMS-cpu}"
PY="$CTSURV_PYTHON"
cd "$REPO"
