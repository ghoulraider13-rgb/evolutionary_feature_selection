"""Shared fixtures and path setup for the test suite."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def toy_split():
    """A tiny separable dataset where only column 0 carries the signal.

    Columns 1 and 2 are pure noise, so a chromosome selecting column 0 must
    score higher than one selecting only noise columns.
    """
    rng = np.random.default_rng(0)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    signal = y.astype(float) * 10.0
    noise = rng.normal(size=(8, 2))
    X = np.column_stack([signal, noise])
    return X, X.copy(), y, y.copy()
