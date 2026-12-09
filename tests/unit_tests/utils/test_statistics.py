"""Unit tests for the statistics utilities."""

import numpy as np
import pytest

from boxing_artemis.utils.statistics import estimate_eps


def test_estimate_eps_valid_input():
    """Test estimate_eps with valid input data."""
    rng = np.random.default_rng(42)  # Set a random seed for reproducibility
    coords_array = rng.random((100, 2))  # Generate 100 random 2D coordinates)
    eps = estimate_eps(coords_array, k=2)

    assert eps is not None, "Eps should not be None for valid input."
    assert eps > 0, "Eps should be greater than 0 for valid input."


def test_estimate_eps_single_point():
    """Test estimate_eps with a single point."""
    with pytest.raises(ValueError):
        coords_array = np.array([[1, 2]])
        estimate_eps(coords_array, k=2)


def test_estimate_eps_empty_array():
    """Test estimate_eps with an empty array."""
    coords_array = np.array([])
    with pytest.raises(ValueError):
        estimate_eps(coords_array, k=2)


def test_estimate_eps_1d_array():
    """Test estimate_eps with a 1D array."""
    coords_array = np.array([1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        estimate_eps(coords_array, k=2)


def test_estimate_eps_high_k():
    """Test estimate_eps with k greater than the number of points."""
    coords_array = np.array([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        estimate_eps(coords_array, k=3)


if __name__ == "__main__":
    pytest.main([__file__])
