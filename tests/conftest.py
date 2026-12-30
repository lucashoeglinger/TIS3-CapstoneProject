"""Test setup: stop torch and LightGBM from crashing each other on macOS.

Usage
-----
pytest loads this file automatically. From the repository root::

    uv run --locked pytest tests/ -v

Why it is needed
----------------
LightGBM loads Homebrew's OpenMP library (libomp), torch loads its own bundled copy.
With both in one process, pytest dies with a segmentation fault. Two things are
needed together, and both must happen before any test file imports torch:

* OMP_NUM_THREADS=1, so the two libraries do not both start thread pools,
* importing LightGBM before torch.

This only affects the tests. No model script or notebook uses torch and LightGBM together.
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import os
import sys


# ----------------------------------------------------------------------------
# macOS OpenMP workaround
# ----------------------------------------------------------------------------
if sys.platform == "darwin":
    os.environ["OMP_NUM_THREADS"] = "1"
    import lightgbm  # noqa: F401
