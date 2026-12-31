#!/bin/bash
# Run by CMake in build/: a virtual environment with the patched memilio-simulation and the
# packages of requirements.txt.

# A pool records the build that generated it as "<revision>+<hash of the ABM sources>". The
# revision is set to the one the archived pools record. The source hash is computed from the
# patched sources and differs from theirs (unused code removed, three corrections without effect
# under the study's settings); ctsurv/pool.py lists the two builds as equivalent, and
# tests/test_reproducible.py compares their output.
export MIO_ABM_BUILD_REV=83b025ca-dirty
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+local

# Installed once; remove build/venv to install again.
[[ -f venv/.installed ]] && { echo "build/venv is already installed"; exit 0; }

# PYTHON chooses the interpreter (3.11 or later), e.g. PYTHON=python3.12 cmake --build .
"${PYTHON:-python3}" -m venv --clear venv && \
source venv/bin/activate && \
python -m pip install scikit-build && \
python -m pip install -r ../requirements.txt && \
touch venv/.installed
