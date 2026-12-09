"""Utility functions to deal with 2D arrays."""

import numpy as np
import xarray as xr

from boxing_artemis.utils.box_operations import get_box_indices
from boxing_artemis.utils.coordinates import ToolCoordinates, adjust_coordinates_with_wraparound


def get_subarray(array: np.ndarray, bounds: tuple[int, int, int, int], threshold: int = 0) -> np.ndarray:
    """
    Select a subarray from a 2D array, allowing for wrap-around indices.

    Parameters
    ----------
    bounds : tuple
        A tuple (start_row, start_col, end_row, end_col) defining the subarray bounds.
        If start_row > end_row or start_col > end_col, wrap-around is applied.
    array : np.ndarray
        The input 2D array.
    threshold : int
        The minimum number of points required between the coordinates. The array will be expanded
        to meet this threshold if necessary.


    Returns
    -------
    np.ndarray
        The selected subarray with wrap-around behavior.
    """
    start_row, start_col, end_row, end_col = bounds

    threshold = min(threshold, array.size)

    # Handle row wrap-around
    if start_row > end_row:
        row_indices = np.r_[start_row : array.shape[0], 0 : end_row + 1]
    else:
        row_indices = np.r_[start_row : end_row + 1]

    # Handle column wrap-around
    if start_col > end_col:
        col_indices = np.r_[start_col : array.shape[1], 0 : end_col + 1]
    else:
        col_indices = np.r_[start_col : end_col + 1]

    # Select the subarray using advanced indexing
    subarray = array[np.ix_(row_indices, col_indices)]

    # Check if the subarray meets the threshold
    if threshold > 0:
        # Calculate the number of points in the subarray
        num_points = subarray.size
        if num_points < threshold:
            # Expand the subarray to meet the threshold
            row_start, col_start, row_end, col_end = adjust_coordinates_with_wraparound(array.shape, bounds, threshold)
            subarray = get_subarray(array, (row_start, col_start, row_end, col_end), threshold)

    return subarray


def get_subarray_from_coords(
    array: np.ndarray, box: ToolCoordinates, log_distance: np.ndarray, angles: np.ndarray
) -> np.ndarray:
    """
    Get the coordinates of a subarray from a ToolCoordinates object.

    Parameters
    ----------
    box : ToolCoordinates
        The ToolCoordinates object representing the box.
    log_distance : np.ndarray
        The log distance array.
    angles : np.ndarray
        The angles array.

    Returns
    -------
    np.ndarray
        The subarray corresponding to the box coordinates.

    """
    indices = get_box_indices(box, log_distance, angles)
    data = get_subarray(array, indices)

    return data


def get_subarray_peak(array: np.ndarray, box: ToolCoordinates, log_distance: np.ndarray, angles: np.ndarray) -> tuple:
    """Get the peak of a subarray.

    Parameters
    ----------
    box : ToolCoordinates
        The box to get the peak from.

    Returns
    -------
        tuple
            A tuple containing the distance, angle, and depth of the peak.
    """
    subarray = get_subarray_from_coords(array, box, log_distance, angles)
    box_indices = get_box_indices(box, log_distance, angles)
    angle_start = box_indices[1]
    peak = np.unravel_index(np.argmax(subarray), subarray.shape)
    distance = log_distance[box_indices[0] + peak[0]]
    try:
        angle = angles[angle_start + peak[1]]
    except IndexError:
        angle = angles[box_indices[1] + peak[1] - subarray.shape[1]]
    depth = np.max(subarray)

    return (distance, angle, depth)


def find_new_peaks(
    profile: xr.DataArray,
    blank_boxes: list[ToolCoordinates],
    peak_boxes: list[ToolCoordinates],
) -> list[ToolCoordinates]:
    """
    Blank out pixels under the first list of boxes and retrieve peak values under the second list of boxes.

    Parameters
    ----------
    profile
        Dataarray containing profile with it's dimensions
    blank_boxes
        List of ToolCoordinates to blank out (set to 0) in the array.
    peak_boxes
        List of ToolCoordinates to retrieve peak values from the array.

    Returns
    -------
    list[ToolCoordinates]
        List of ToolCoordinates with updated peak values
    """
    # Blank out pixels under the first list of boxes
    for box in blank_boxes:
        coords = get_box_indices(box, profile.log_distance.data, profile.angles.data)
        profile.data[coords[0] : coords[2], coords[1] : coords[3]] = 0

    # Retrieve peak values under the second list of boxes
    for box in peak_boxes:
        sp_dist, sp_angle, sp_depth = get_subarray_peak(
            profile.data, box, profile.log_distance.data, profile.angles.data
        )
        box.sp_distance = sp_dist
        box.sp_angle = sp_angle
        box.sp_depth = sp_depth / 100

    return peak_boxes
