"""Test for the array operations utils."""

import numpy as np
import xarray as xr
import pytest

from boxing_artemis.utils.array_operations import (
    find_new_peaks,
    get_subarray,
    get_subarray_from_coords,
    get_subarray_peak,
)
from boxing_artemis.utils.coordinates import ToolCoordinates


@pytest.fixture()
def array():
    """Create a synthetic 2D array for testing."""
    array = np.zeros((10, 360))
    array[2:5, 3:6] = 10  # Add a region with value 10
    array[7, 8] = 20  # Add a peak value
    return array


@pytest.fixture()
def dataarray(array, log_distance, angles):
    """Create a synthetic 2D DataArray for testing."""
    return xr.DataArray(
        array,
        dims=["log_distance", "angles"],
        coords={
            "log_distance": log_distance,
            "angles": angles,
        },
    )


@pytest.fixture()
def blank_boxes(log_distance, angles):
    """Create a list of ToolCoordinates for blank regions."""
    return [
        ToolCoordinates(
            x_min=log_distance[2],
            angle_min=angles[3],
            x_max=log_distance[5],
            angle_max=angles[6],
            tool_top=0,
        )
    ]


@pytest.fixture()
def peak_boxes(log_distance, angles):
    """Create a list of ToolCoordinates for peak regions."""
    return [
        ToolCoordinates(
            x_min=log_distance[6],
            angle_min=angles[7],
            x_max=log_distance[8],
            angle_max=angles[9],
            tool_top=0,
        )
    ]


def test_find_new_peaks(dataarray: xr.DataArray, blank_boxes: list[ToolCoordinates], peak_boxes: list[ToolCoordinates], log_distance, angles):
    """Test the process_array_with_boxes function."""
    # Call the function
    peak_boxes = find_new_peaks(dataarray, blank_boxes, peak_boxes)

    # Assert that the blanked-out region is set to 0
    assert np.all(dataarray.data[1:5, 2:6] == 0), "Blanked region is not set to 0."

    # Assert that the peak value is correctly retrieved
    assert peak_boxes[0].sp_depth == [20 / 100], "Peak value is not correctly retrieved."


def test_get_subarray_peak(array: np.ndarray, log_distance: np.ndarray, angles: np.ndarray):
    """Test the get_subarray_peak function."""
    # Define a box that includes the peak
    test_box = ToolCoordinates(
        x_min=log_distance[6],
        angle_min=angles[7],
        x_max=log_distance[9],
        angle_max=angles[9],
        tool_top=0,
    )

    # Call the function
    peak_distance, peak_angle, peak_depth = get_subarray_peak(array, test_box, log_distance, angles)

    # Assert that the peak matches the expected values
    assert peak_distance == log_distance[7], "Peak distance does not match."
    assert peak_angle == angles[8], "Peak angle does not match."
    assert peak_depth == 20, "Peak depth does not match."


def test_get_subarray():
    """Test that get_subarray runs without errors."""
    # Test with a simple 2D array
    data = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]])
    expected_subarray = np.array([[1, 2, 3], [6, 7, 8], [11, 12, 13]])

    subarray = get_subarray(data, (0, 0, 2, 2))

    np.testing.assert_array_equal(subarray, expected_subarray)


def test_get_subarray_wrap_around():
    """Test that get_subarray handles wrap around correctly."""
    # Test wrap around
    data = np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]])
    expected_subarray = np.array([[13, 14, 15, 11], [18, 19, 20, 16], [3, 4, 5, 1]])

    subarray = get_subarray(data, (2, 2, 0, 0))

    np.testing.assert_array_equal(subarray, expected_subarray)


def test_get_subarray_small_box():
    """Test the get_subarray_from_coords function with a very small box."""
    # Create a synthetic 2D array
    data = np.random.rand(1, 100) * 100  # Random values
    # Define a very small ToolCoordinates box
    box = (0, 0, 0, 1)
    # Define the expected subarray
    expected_subarray = data[0:1, 0:2]

    # Call the function
    subarray = get_subarray(data, box)
    print(expected_subarray.shape)
    print(subarray.shape)

    # Assert that the subarray matches the expected result
    np.testing.assert_array_equal(subarray, expected_subarray, "Subarray for small box does not match the expected result.")


def test_get_subarray_threshold():
    """Test the get_subarray_from_coords function with a very small box."""
    # Create a synthetic 2D array
    data = np.arange(1, 21).reshape(-1, 4).T  # Predictable values
    # Define a very small ToolCoordinates box
    box = (0, 0, 1, 1)
    # Define the expected subarray
    expected_subarray = np.roll(data, (3, 2), axis=(0, 1))

    # Call the function
    subarray = get_subarray(data, box, threshold=500)

    # Assert that the subarray matches the expected result
    np.testing.assert_array_equal(subarray, expected_subarray, "Subarray for small box does not match the expected result.")


def test_get_subarray_from_coords(log_distance, angles):
    """Test the get_subarray_from_coords function."""
    # Create a synthetic 2D array
    data = np.arange(100).reshape(10, 10)  # 10x10 array with values from 0 to 99
    # Define a ToolCoordinates box
    box = ToolCoordinates(
        x_min=log_distance[2], angle_min=angles[3], x_max=log_distance[5], angle_max=angles[6], tool_top=0
    )
    # Define the expected subarray
    expected_subarray = data[2:6, 3:7]

    # Call the function
    subarray = get_subarray_from_coords(data, box, log_distance, angles)

    # Assert that the subarray matches the expected result
    np.testing.assert_array_equal(subarray, expected_subarray, "Subarray does not match the expected result.")


def test_get_subarray_from_coords_wraparound(log_distance, angles):
    """Test the get_subarray_from_coords function with wraparound angles."""
    # Create a synthetic 2D array
    data = np.arange(100).reshape(10, 10)  # 10x10 array with values from 0 to 99
    # Define a ToolCoordinates box with wraparound angles
    box = ToolCoordinates(
        x_min=log_distance[7], angle_min=angles[8], x_max=log_distance[9], angle_max=angles[2], tool_top=0
    )
    # Define the expected subarray
    expected_subarray = np.hstack((data[7:10, 8:], data[7:10, :3]))

    # Call the function
    subarray = get_subarray_from_coords(data, box, log_distance, angles)

    # Assert that the subarray matches the expected result
    np.testing.assert_array_equal(
        subarray, expected_subarray, "Subarray with wraparound does not match the expected result."
    )


if __name__ == "__main__":
    pytest.main([__file__], exit=False)
