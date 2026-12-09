"""Classes for representing coordinates in different systems."""

import math

import numpy as np


class PipeCoordinates:
    """Represents a box in pipe coordinates (meters and degrees)."""

    __slots__ = (
        "affected_surface",
        "angle_max",
        "angle_min",
        "sp_angle",
        "sp_depth",
        "sp_distance",
        "tool_top",
        "type_name",
        "x_max",
        "x_min",
    )

    def __init__(
        self,
        x_min: float,
        angle_min: float,
        x_max: float,
        angle_max: float,
        tool_top: float = 0.0,
    ):
        self.x_min: float = x_min
        self.angle_min: float = angle_min
        self.x_max: float = x_max
        self.angle_max: float = angle_max if angle_max >= angle_min else angle_max + 360
        self.tool_top: float = tool_top
        self.sp_angle: float | None = None
        self.sp_distance: float | None = None
        self.sp_depth: float | None = None
        self.type_name: str | None = None
        self.affected_surface: int | str | None = None

    def to_tool_coordinates(self) -> "ToolCoordinates":
        """
        Convert pipe coordinates to tool coordinates.

        Parameters
        ----------
        tool_top : float
            The tool top offset in degrees.

        Returns
        -------
        ToolCoordinates
            The converted tool coordinates.
        """
        return ToolCoordinates.from_pipe_coordinates(self)

    def in_arc(self, angle: float, closed: bool = False) -> bool:
        """Check if an angle is within the arc defined by this ToolCoordinates.

        This does not count boxes that are touching just on the edges. There must be overlap.
        """
        # Normalize the angle to be within [0, 360)
        angle = angle % 360
        # Normalize the angles to be within [0, 360)
        angle_min = self.angle_min % 360
        angle_max = self.angle_max % 360

        # Check if the angle is within the range of angles defined by this ToolCoordinates
        if closed:
            # If closed, we need to check if the angle is within the range
            if angle_min < angle_max:
                return angle_min <= angle <= angle_max
            else:
                return angle >= angle_min or angle <= angle_max

        if angle_min < angle_max:
            return angle_min < angle < angle_max
        else:
            return angle > angle_min or angle < angle_max

    def in_distance(self, distance: float, closed: bool = False) -> bool:
        """Check if a distance is within the range defined by this PipeCoordinates.

        This does not count boxes that are touching just on the edges. There must be overlap.
        """
        if closed:
            # If closed, we need to check if the distance is within the range
            return self.x_min <= distance <= self.x_max
        return self.x_min < distance < self.x_max

    def __eq__(self, other: "PipeCoordinates") -> bool:
        """Check if two PipeCoordinates are equal."""
        tolerance = 1e-6
        return (
            abs(self.x_min - other.x_min) < tolerance
            and abs((self.angle_min % 360) - (other.angle_min % 360)) < tolerance
            and abs(self.x_max - other.x_max) < tolerance
            and abs((self.angle_max % 360) - (other.angle_max % 360)) < tolerance
            and abs(self.tool_top - other.tool_top) < tolerance
        )

    def __hash__(self):
        """Hash function for PipeCoordinates."""
        return hash((self.x_min, self.angle_min, self.x_max, self.angle_max, self.tool_top))


class ToolCoordinates:
    """Represents a box in tool coordinates (meters and degrees)."""

    __slots__ = ("angle_max", "angle_min", "sp_angle", "sp_depth", "sp_distance", "tool_top", "x_max", "x_min")

    def __init__(
        self,
        x_min: float,
        angle_min: float,
        x_max: float,
        angle_max: float,
        tool_top: float,
    ):
        self.x_min: float = x_min
        self.angle_min: float = angle_min
        self.x_max: float = x_max
        self.angle_max: float = angle_max
        self.tool_top: float = tool_top
        self.sp_angle: float | None = None
        self.sp_distance: float | None = None
        self.sp_depth: float | None = None

    @classmethod
    def from_pipe_coordinates(cls, coords: PipeCoordinates) -> "ToolCoordinates":
        """
        Create from pipe coordinates.

        Parameters
        ----------
        coords : PipeCoordinates
            The pipe coordinates to convert.

        Returns
        -------
        ToolCoordinates
            The converted tool coordinates.
        """
        width = coords.angle_max - coords.angle_min
        angle_min_tool = (coords.angle_min - 360 + coords.tool_top) % 360
        angle_max_tool = angle_min_tool + width
        output = cls(coords.x_min, angle_min_tool, coords.x_max, angle_max_tool, coords.tool_top)
        output.sp_distance = coords.sp_distance
        if coords.sp_angle is not None:
            output.sp_angle = angle_min_tool + np.abs(coords.sp_angle - coords.angle_min)
        output.sp_depth = coords.sp_depth

        return output

    def to_pipe_coordinates(self) -> "PipeCoordinates":
        """
        Convert tool coordinates to pipe coordinates.

        Parameters
        ----------
        tool_top : float
            The tool top offset in degrees.

        Returns
        -------
        PipeCoordinates
            The converted pipe coordinates.
        """
        width = self.angle_max - self.angle_min
        angle_min_pipe = self.angle_min + 360 - self.tool_top
        angle_max_pipe = angle_min_pipe + width
        if angle_min_pipe > 360:  # noqa: PLR2004
            # IF the min value is greater than 360, wrap them both around
            angle_min_pipe -= 360
            angle_max_pipe -= 360
        output = PipeCoordinates(self.x_min, angle_min_pipe, self.x_max, angle_max_pipe, self.tool_top)

        output.sp_distance = self.sp_distance
        if self.sp_angle is not None:
            output.sp_angle = angle_min_pipe + np.abs(self.sp_angle - self.angle_min)
        output.sp_depth = self.sp_depth
        return output

    def __eq__(self, other: "ToolCoordinates") -> bool:
        """Check if two ToolCoordinates are equal."""
        return (
            self.x_min == other.x_min
            and self.angle_min == other.angle_min
            and self.x_max == other.x_max
            and self.angle_max == other.angle_max
            and self.tool_top == other.tool_top
        )

    def __hash__(self):
        """Hash function for ToolCoordinates."""
        return hash((self.x_min, self.angle_min, self.x_max, self.angle_max, self.tool_top))

    def __ne__(self, other: "ToolCoordinates") -> bool:
        """Check if two ToolCoordinates are not equal."""
        return not self.__eq__(other)

    def in_arc(self, angle: float) -> bool:
        """Check if an angle is within the arc defined by this ToolCoordinates."""
        # Normalize the angle to be within [0, 360)
        angle = angle % 360
        # Normalize the angles to be within [0, 360)
        angle_min = self.angle_min % 360
        angle_max = self.angle_max % 360

        # Check if the angle is within the range of angles defined by this ToolCoordinates
        if self.angle_min < self.angle_max:
            return angle_min <= angle <= angle_max
        else:
            return angle >= angle_min or angle <= angle_max

    def in_distance(self, distance: float) -> bool:
        """Check if a distance is within the range defined by this ToolCoordinates."""
        return self.x_min <= distance <= self.x_max


def convert_angle_to_meters(angle, diameter):
    """
    Convert a angle coordinate to meters.

    Parameters
    ----------
    angle
        The angle to convert.
    diameter : float
        The diameter of the pipe in meters.

    Returns
    -------
    converted_box : tuple
        A tuple containing the box with all coordinates in meters.
    """
    radius = diameter / 2
    meters = radius * np.radians(angle)
    return meters


def adjust_coordinates_with_wraparound(
    array_shape: tuple[int, int], coords: tuple[int, int, int, int], threshold: int
) -> tuple[int, int, int, int]:
    """Ensure 2d array coordinates meet a threshold.

    Adjust coordinates in a 2D array to ensure the number of points between them meets a threshold,
    accounting for wrap-around behavior.

    Parameters
    ----------
    array_shape : tuple[int, int]
        The shape of the 2D array (rows, cols).
    coords : tuple[int, int, int, int]
        The coordinates (row_start, col_start, row_end, col_end).
    threshold : int
        The minimum number of points required between the coordinates.

    Returns
    -------
    tuple[int, int, int, int]
        Adjusted coordinates (row_start, col_start, row_end, col_end).
    """
    row_start, col_start, row_end, col_end = coords
    rows, cols = array_shape

    threshold = min(threshold, rows * cols)  # Cap threshold to the size of the array

    # Calculate the number of points between the coordinates, accounting for wrap-around
    row_distance = (row_end - row_start + rows) % rows + 1
    col_distance = (col_end - col_start + cols) % cols + 1

    # If the total number of points is already >= threshold, return the original coordinates
    if row_distance * col_distance >= threshold:
        return row_start, col_start, row_end, col_end

    # Calculate the required expansion
    required_points = threshold - (row_distance * col_distance)
    row_expand = col_expand = 0

    # Caculate how much to expand each dimension
    # We do some simple logic if we don't have enough space in one dimension
    if row_distance < col_distance:
        row_expand = math.ceil(required_points / col_distance)
        if row_expand + row_distance > rows:
            row_expand = rows - row_distance
            # Recalculate col_expand based on the new row_expand
            if row_distance + row_expand > 0:
                col_expand = math.ceil(required_points / (row_distance + row_expand))
            else:
                col_expand = 0
    else:
        col_expand = math.ceil(required_points / row_distance)
        if col_expand + col_distance > cols:
            col_expand = cols - col_distance
            # Recalculate row_expand based on the new col_expand
            if col_distance + col_expand > 0:
                row_expand = math.ceil(required_points / (col_distance + col_expand))
            else:
                row_expand = 0

    # Adjust the coordinates, ensuring wrap-around
    row_start = (row_start - math.ceil(row_expand / 2)) % rows
    row_end = (row_end + (row_expand // 2)) % rows
    col_start = (col_start - math.ceil(col_expand / 2)) % cols
    col_end = (col_end + (col_expand // 2)) % cols

    return row_start, col_start, row_end, col_end


def get_feature_bounds(
    labeled_array: np.ndarray,
    feature: int,
    axis: int = 0,
    buffer: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Get feature founds from a labeled array.

    This function extracts a feature from a binary array and returns the coordinates of the feature.
    It also checks for wrap-around behavior along the specified axis.

    Parameters
    ----------
    binary_array : np.ndarray
        A 2D binary array (values are 0 or 1).
    feature : int
        The feature to extract from the binary array.
    buffer : tuple[int, int] | None
        Optional (row_buffer, col_buffer) expansion to apply to the final bounds.

    Returns
    -------
        tuple
        A tuple (min_row, max_row, min_col, max_col) representing the bounding
        indices of the feature.
    """
    # Extract the feature
    feat = np.zeros_like(labeled_array)
    coords = np.argwhere(labeled_array == feature)

    if len(coords) == 0:
        # Not sure how best to handle this, basically there is no actual feature
        return -1, -1, -1, -1

    min_row, min_col = coords.min(axis=0)
    max_row, max_col = coords.max(axis=0)

    feat[coords[:, 0], coords[:, 1]] = 1
    empty_spaces = np.max(feat, axis=axis)
    start = 0
    end = len(empty_spaces) - 1
    rows, cols = labeled_array.shape

    if empty_spaces[0] == 1 and empty_spaces[-1] == 1:
        # We have wrap around
        if np.isin(0, empty_spaces):
            # We have a gap in the middle
            end = np.nonzero(empty_spaces == 0)[0][0] - 1
            start = np.nonzero(empty_spaces == 0)[0][-1] + 1
        if axis == 0:
            min_col, max_col = start, end
        else:
            min_row, max_row = start, end

    if buffer is not None:
        row_buffer, col_buffer = buffer
        # Axial (row) bounds should stay inside the array; only circumferential
        # (column) bounds are allowed to wrap.
        min_row = max(0, min_row - row_buffer)
        max_row = min(rows - 1, max_row + row_buffer)
        min_col = (min_col - col_buffer) % cols
        max_col = (max_col + col_buffer) % cols

    return min_row, min_col, max_row, max_col
