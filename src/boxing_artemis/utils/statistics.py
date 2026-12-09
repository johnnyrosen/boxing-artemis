"""Statistics utilities for boxing data analysis."""

import logging

import numpy as np
from kneed import KneeLocator
from sklearn.neighbors import NearestNeighbors


def estimate_eps(coords_array: np.ndarray, k: int = 2) -> float | None:
    """
    Estimate the eps parameter for DBSCAN using the k-distance graph.

    Parameters
    ----------
    coords_array : np.ndarray
        The coordinates of the points to cluster.

    Returns
    -------
    eps : float
        The estimated eps value.
    """
    # Fit the NearestNeighbors model
    neigh = NearestNeighbors(n_neighbors=k, metric="minkowski")
    if coords_array.ndim < 2:  # noqa: PLR2004
        logging.debug("coords_array is not 2D")
        raise ValueError("coords_array must be a 2D array with shape (n_samples, n_features)")
    neigh.fit(coords_array)

    distances, _ = neigh.kneighbors(coords_array)
    k_distances_sorted = np.sort(distances[:, k - 1])

    # Use the KneeLocator to find the "elbow" point
    kneedle = KneeLocator(
        range(len(k_distances_sorted)),
        k_distances_sorted,
        curve="convex",
        direction="increasing",
    )
    eps = kneedle.knee_y

    return eps
