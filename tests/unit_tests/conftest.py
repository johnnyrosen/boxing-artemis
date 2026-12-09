"""Fixtures for unit tests."""

import numpy as np
import pytest


@pytest.fixture()
def log_distance():
    """Create a synthetic log distance array."""
    return np.linspace(0, 9, 10)


@pytest.fixture()
def angles():
    """Create a synthetic angles array."""
    return np.linspace(0, 360, 360, endpoint=False)
