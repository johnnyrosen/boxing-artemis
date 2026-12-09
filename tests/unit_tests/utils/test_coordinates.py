"""Tests for coordinate conversions and related functions."""

import numpy as np
import pytest

from boxing_artemis.utils.coordinates import (
    ToolCoordinates,
    PipeCoordinates,
    get_feature_bounds,
)


def to_tuple(pipe_coordinates: PipeCoordinates) -> tuple:
    """Convert the coordinates to a tuple."""
    return (pipe_coordinates.x_min, pipe_coordinates.angle_min, pipe_coordinates.x_max, pipe_coordinates.angle_max)


@pytest.fixture()
def diameter():
    """Fixture to provide a diameter for testing."""
    return 1.0


@pytest.fixture()
def pipe_coord() -> PipeCoordinates:
    """Fixture to provide a PipeCoordinates instance for testing."""
    return PipeCoordinates(x_min=5, angle_min=30, x_max=15, angle_max=120)


def test_pipe_to_tool_coordinates(pipe_coord: PipeCoordinates):
    """Test conversion from PipeCoordinates to ToolCoordinates."""
    pipe_coord.tool_top = 10.0
    tool_coord = pipe_coord.to_tool_coordinates()
    reconvert = tool_coord.to_pipe_coordinates()

    # Assert that the conversion produces the same boxes
    assert to_tuple(pipe_coord) == pytest.approx(to_tuple(reconvert), rel=1e-5)

    # Assert that pipe_boxes and tool_boxes are equal up to a certain decimal point
    assert to_tuple(pipe_coord) == pytest.approx(to_tuple(tool_coord.to_pipe_coordinates()), rel=1e-5)


def test_pipe_coordinates_affected_surface_defaults_to_none():
    """PipeCoordinates.affected_surface must default to None when not explicitly set."""
    box = PipeCoordinates(x_min=0.0, angle_min=0.0, x_max=1.0, angle_max=10.0)

    assert box.affected_surface is None


def test_pipe_coordinates_affected_surface_can_be_set():
    """PipeCoordinates.affected_surface must be settable like sp_distance/type_name."""
    box = PipeCoordinates(x_min=0.0, angle_min=0.0, x_max=1.0, angle_max=10.0)

    box.affected_surface = 1

    assert box.affected_surface == 1


def test_get_feature_bounds():
    """Test that get_feature_bounds runs without errors."""
    # Test with a simple 2D array
    test_arr = np.zeros((1000, 1000))
    test_arr[60:65, 500:525] = 1
    expected_bounds = (60, 500, 64, 524)
    bounds = get_feature_bounds(test_arr, feature=1)
    assert bounds == expected_bounds


def test_get_feature_bounds_buffer_clamps_axial_rows():
    """Buffered bounds should clamp rows to array edges instead of wrapping."""
    test_arr = np.zeros((10, 20), dtype=int)
    test_arr[1:3, 10:13] = 1

    min_row, min_col, max_row, max_col = get_feature_bounds(test_arr, feature=1, buffer=(5, 2))

    assert min_row == 0
    assert max_row == 7
    assert 0 <= min_row <= max_row < test_arr.shape[0]
    assert 0 <= min_col < test_arr.shape[1]
    assert 0 <= max_col < test_arr.shape[1]


def test_get_feature_bounds_zero_size():
    """Test that get_feature_bounds returns None for zero-size array."""
    test_arr = np.array([[], []])
    bounds = get_feature_bounds(test_arr, feature=1)
    assert bounds == (-1, -1, -1, -1), "Expected bounds for zero-size array should be (-1, -1, -1, -1)."


def test_get_feature_bounds_size_with_no_feature():
    """Test that get_feature_bounds returns None for an array with no search feature."""
    test_arr = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0]])
    bounds = get_feature_bounds(test_arr, feature=2)
    assert bounds == (-1, -1, -1, -1), "Expected bounds for zero-size array should be (-1, -1, -1, -1)."


@pytest.mark.parametrize(
    "angle,closed",
    [
        (31, False),
        (60, False),
        (119, False),
        (390, True),  # Equivalent to 30 degrees (wraparound)
        (30, True),  # Edge case, should be within the arc
        (120, True),  # Edge case, should be within the arc
    ],
)
def test_in_arc(angle: int, closed: bool, pipe_coord: PipeCoordinates):
    """Test the in_arc function for values inside the arc."""
    assert pipe_coord.in_arc(angle, closed), f"Angle {angle} should be within the arc."


@pytest.mark.parametrize(
    "angle",
    [
        30,
        120,
        29.999,  # Just outside the arc
        120.001,  # Just outside the arc
        0,  # Outside the arc
        150,  # Outside the arc
        490,  # Equivalent to 130 degrees, outside the arc
    ],
)
def test_in_arc_false(angle: float, pipe_coord: PipeCoordinates):
    """Test the in_arc for values outside the arc."""
    assert not pipe_coord.in_arc(angle), f"Angle {angle} should NOT be within the arc."


def test_in_arc_full_circle():
    """Test the in_arc function with a full circle."""
    full_circle_coord = PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=360)
    assert full_circle_coord.in_arc(0, closed=True), "Angle 0 should be within the full-circle arc."
    assert full_circle_coord.in_arc(180), "Angle 180 should be within the full-circle arc."
    assert full_circle_coord.in_arc(360, closed=True), "Angle 360 should be within the full-circle arc."
    assert full_circle_coord.in_arc(720, closed=True), (
        "Angle 720 (equivalent to 360) should be within the full-circle arc."
    )


def test_in_arc_wraparound():
    """Test the in_arc function with wraparound angles."""
    wraparound_coord = PipeCoordinates(x_min=0, angle_min=350, x_max=10, angle_max=10)

    assert wraparound_coord.in_arc(355), "Angle 355 should be within the wraparound arc."
    assert wraparound_coord.in_arc(5), "Angle 5 should be within the wraparound arc."
    assert not wraparound_coord.in_arc(340), "Angle 340 should not be within the wraparound arc."
    assert not wraparound_coord.in_arc(15), "Angle 15 should not be within the wraparound arc."


@pytest.mark.parametrize(
    "value, closed",
    [
        (6, False),  # Within the range
        (10, False),  # Within the range
        (14, False),  # Within the range
        (5.0, True),  # Edge case, should be within the closed range
        (15.0, True),  # Edge case, should be within the closed range
    ],
)
def test_in_distance(pipe_coord: PipeCoordinates, value: float, closed: bool):  # TODO - Refactor into multiple tests
    """Test the in_distance function for values within the range."""
    assert pipe_coord.in_distance(value, closed=closed), f"Distance {value} should be within the range."


@pytest.mark.parametrize(
    "value",
    [
        4,
        4.999,  # Just outside the lower bound
        5.0,  # Edge case
        15.001,  # Just outside the upper bound
        15.0,  # Edge case
        16,
    ],
)
def test_in_distance_false(pipe_coord: PipeCoordinates, value: float):
    """Test the in_distance function for values outside the range."""
    assert not pipe_coord.in_distance(value), f"Distance {value} should NOT be within the range."


def test_in_distance_single_point():
    """Test the in_distance function with a single-point range."""
    single_point_coord = PipeCoordinates(x_min=10, angle_min=30, x_max=10, angle_max=120)
    assert single_point_coord.in_distance(10, closed=True), "Distance 10 should be within the single-point range."
    assert not single_point_coord.in_distance(9.999), "Distance 9.999 should not be within the single-point range."
    assert not single_point_coord.in_distance(10.001), "Distance 10.001 should not be within the single-point range."


def test_in_distance_reversed():
    """Test the in_distance function with reversed coordinates."""
    reversed_coord = PipeCoordinates(x_min=15, angle_min=30, x_max=5, angle_max=120)
    assert not reversed_coord.in_distance(10), "Distance 10 should not be within the reversed range."
    assert not reversed_coord.in_distance(5, closed=True), "Distance 5 should not be within the reversed range."
    assert not reversed_coord.in_distance(15), "Distance 15 should not be within the reversed range."


def test_in_distance_large_range():
    """Test the in_distance function with a large range."""
    large_range_coord = PipeCoordinates(x_min=0, angle_min=0, x_max=1e6, angle_max=360)
    assert large_range_coord.in_distance(1e5), "Distance 1e5 should be within the large range."
    assert large_range_coord.in_distance(1e6, closed=True), "Distance 1e6 should be within the large range."
    assert not large_range_coord.in_distance(1e6 + 1), "Distance 1e6+1 should not be within the large range."


def test_tool_to_pipe_coordinates_sp_angle():
    """Test that converting ToolCoordinates with sp_angle preserves angle bounds in PipeCoordinates."""

    tool_coord = ToolCoordinates(
        x_min=5, x_max=15, angle_min=30, angle_max=120, tool_top=10.0
    )
    tool_coord.sp_angle = 75
    pipe_coord = tool_coord.to_pipe_coordinates()
    # Check that sp_angle is between angle_min and angle_max (inclusive)
    angle_min = pipe_coord.angle_min
    angle_max = pipe_coord.angle_max
    sp_angle = pipe_coord.sp_angle
    if angle_min <= angle_max:
        assert angle_min <= sp_angle <= angle_max, f"sp_angle {sp_angle} not between {angle_min} and {angle_max}"
    else:
        assert sp_angle >= angle_min or sp_angle <= angle_max, f"sp_angle {sp_angle} not in wraparound arc {angle_min} to {angle_max}"


def test_pipe_to_tool_coordinates_sp_angle():
    """Test that converting PipeCoordinates with sp_angle preserves angle bounds in ToolCoordinates."""
    pipe_coord = PipeCoordinates(
        x_min=5, angle_min=30, x_max=15, angle_max=120, tool_top=10.0
    )
    pipe_coord.sp_angle = 75
    tool_coord = pipe_coord.to_tool_coordinates()
    # Check that sp_angle is between angle_min and angle_max (inclusive)
    angle_min = tool_coord.angle_min
    angle_max = tool_coord.angle_max
    sp_angle = tool_coord.sp_angle
    if angle_min <= angle_max:
        assert angle_min <= sp_angle <= angle_max, f"sp_angle {sp_angle} not between {angle_min} and {angle_max}"
    else:
        assert sp_angle >= angle_min or sp_angle <= angle_max, f"sp_angle {sp_angle} not in wraparound arc {angle_min} to {angle_max}"


def test_adjust_coordinates_with_wraparound_threshold():
    """Test that adjust_coordinates_with_wraparound returns coordinates meeting the threshold."""
    from boxing_artemis.utils.coordinates import adjust_coordinates_with_wraparound

    array_shape = (10, 10)
    coords = (2, 2, 4, 4)  # covers 3x3 = 9 points
    threshold = 20

    new_coords = adjust_coordinates_with_wraparound(array_shape, coords, threshold)
    print(coords)
    print(new_coords)
    row_start, col_start, row_end, col_end = new_coords

    # Calculate the number of points covered by the new coordinates, accounting for wrap-around
    row_distance = (row_end - row_start + array_shape[0]) % array_shape[0] + 1
    col_distance = (col_end - col_start + array_shape[1]) % array_shape[1] + 1
    total_points = row_distance * col_distance

    assert total_points >= threshold, (
        f"Total points {total_points} does not meet threshold {threshold}. "
        f"Coords: {new_coords}, Shape: {array_shape}"
    )



if __name__ == "__main__":
    pytest.main([__file__])
