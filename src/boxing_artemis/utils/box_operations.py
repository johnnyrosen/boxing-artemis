"""Utility functions for box operations."""

import itertools

import numpy as np

from boxing_artemis.utils.coordinates import PipeCoordinates, ToolCoordinates


def overlap(pipe_box_1: PipeCoordinates, pipe_box_2: PipeCoordinates) -> bool:
    """Check if two boxes overlap. Boxes that only touch along an edge do not overlap.

    Parameters
    ----------
        pipe_box_1 : PipeCoordinates
            The first box to check.
        pipe_box_2 : PipeCoordinates
            The second box to check.

    Returns
    -------
        True if the boxes overlap, False otherwise.
    """
    distance_overlap = pipe_box_1.x_min < pipe_box_2.x_max and pipe_box_2.x_min < pipe_box_1.x_max
    if not distance_overlap:
        return False

    # Two circular arcs overlap if either one's start lies within the other
    start_1 = pipe_box_1.angle_min % 360
    start_2 = pipe_box_2.angle_min % 360
    width_1 = pipe_box_1.angle_max - pipe_box_1.angle_min
    width_2 = pipe_box_2.angle_max - pipe_box_2.angle_min
    return (start_2 - start_1) % 360 < width_1 or (start_1 - start_2) % 360 < width_2


def _remove_uncovered_arcs(uncovered_arcs: list[tuple], angle_min, angle_max) -> tuple[float, float]:
    """Remove uncovered arcs from the angle range."""
    if len(uncovered_arcs) == 0:
        return angle_min, angle_max

    rads = np.radians(np.array(uncovered_arcs))
    i = np.argmax(np.arccos(np.cos(rads[:, 0] - rads[:, 1])))
    angle_max, angle_min = uncovered_arcs[i]
    if angle_max < angle_min:
        angle_max += 360

    return angle_min, angle_max


def combine_unique_types(types: list) -> str:
    """
    Combine a list of types into a semicolon-separated string of unique types, preserving order.

    Parameters
    ----------
    types : list
        A list of types or values to be combined.

    Returns
    -------
    str
        A semicolon-separated string containing the unique types from the input list, in their original order.
    """
    unique_types = list(dict.fromkeys(types))
    return ";".join(str(t) for t in unique_types)


def combine_boxes(boxes: list[PipeCoordinates]) -> PipeCoordinates:
    """Combine boxes into a single box."""
    if len(boxes) == 0:
        raise ValueError("No boxes to combine")
    tool_boxes = boxes

    x_min = min(box.x_min for box in tool_boxes)
    x_max = max(box.x_max for box in tool_boxes)
    # Start with a full circ box
    angle_min = 0
    angle_max = 360

    uncovered_arcs = []
    all_angles = list(set([box.angle_min % 360 for box in tool_boxes] + [box.angle_max % 360 for box in tool_boxes]))
    all_angles.sort()
    all_angles = [*all_angles, all_angles[0] + 360]  # Close the circle by adding the first angle + 360
    for interval_start, interval_end in itertools.pairwise(all_angles):
        midpoint = (interval_start + (interval_end - interval_start + 360) % 360 / 2) % 360
        # Check if the midpoint is covered by any box
        if not np.any([box.in_arc(midpoint) for box in tool_boxes]):
            uncovered_arcs.append((interval_start, interval_end % 360))

    angle_min, angle_max = _remove_uncovered_arcs(uncovered_arcs, angle_min, angle_max)

    peak_idx = np.argmax(anom.sp_depth for anom in boxes)

    new_box = PipeCoordinates(x_min, angle_min, x_max, angle_max, boxes[peak_idx].tool_top)
    new_box.sp_distance = boxes[peak_idx].sp_distance
    if boxes[peak_idx].sp_angle is not None:
        new_box.sp_angle = new_box.angle_min + np.abs(boxes[peak_idx].sp_angle - boxes[peak_idx].angle_min)
    new_box.sp_depth = boxes[peak_idx].sp_depth
    new_box.type_name = combine_unique_types([box.type_name for box in boxes if box.type_name is not None])
    new_box.affected_surface = (
        combine_unique_types([box.affected_surface for box in boxes if box.affected_surface is not None]) or None
    )
    return new_box


def merge_overlapping_boxes(
    boxes: list[PipeCoordinates],
) -> list[PipeCoordinates]:
    """Merge overlapping boxes into larger boxes.

    Parameters
    ----------
    boxes : list of tuples
        A list of tuples, where each tuple contains four coordinates (x_min, y_min, x_max, y_max)
        representing the corners of each box.

    Returns
    -------
    merged_boxes : list of tuples
        A list of tuples containing the coordinates of the merged boxes.
    """
    boxes_to_merge = boxes.copy()
    merged_boxes = []
    while boxes_to_merge:
        box = boxes_to_merge.pop(0)
        no_merge = True
        for mbox in boxes_to_merge:
            if overlap(mbox, box) or overlap(box, mbox):
                boxes_to_merge.remove(mbox)
                boxes_to_merge.append(combine_boxes([box, mbox]))
                no_merge = False
                break
        if no_merge:
            merged_boxes.append(box)  # Make sure to add the box back if no merge occurred

    return merged_boxes


def get_box_indices(tool_box: ToolCoordinates, log_distance: np.ndarray, angles: np.ndarray) -> tuple:
    """
    Get the indices of the box.

    Parameters
    ----------
    tool_box : ToolCoordinates
        The box.

    Returns
    -------
    indices : tuple
        The indices of the box.
    """
    lower_x_ind = np.argmin(abs(log_distance - tool_box.x_min))
    upper_x_ind = np.argmin(abs(log_distance - tool_box.x_max))

    lower_angle = tool_box.angle_min % 360
    upper_angle = tool_box.angle_max % 360
    lower_y_ind = np.argmin(abs(angles - lower_angle))
    upper_y_ind = np.argmin(abs(angles - upper_angle))

    index_box = (lower_x_ind, lower_y_ind, upper_x_ind, upper_y_ind)

    return index_box


def convert_to_coords_box(indices_box: tuple, log_distance: np.ndarray, angles: np.ndarray) -> tuple:
    """
    Get the indices of the box.

    This function converts the indices of a box in a 2D array to the actual coordinates
    in the log distance and angle arrays. It uses the indices to find the corresponding
    values in the log distance and angle arrays, and returns a tuple containing the
    coordinates of the box.

    Parameters
    ----------
    box : tuple
        The box.

    Returns
    -------
    indices : tuple
        The indices of the box.
    """
    log_indices = np.arange(len(log_distance))
    angle_indices = np.arange(len(angles))
    lower_dist = log_distance[np.argmin(abs(log_indices - indices_box[0]))]
    lower_angle = angles[np.argmin(abs(angle_indices - indices_box[1]))]
    upper_dist = log_distance[np.argmin(abs(log_indices - indices_box[2]))]
    upper_angle = angles[np.argmin(abs(angle_indices - indices_box[3]))]
    coord_box = (lower_dist, lower_angle, upper_dist, upper_angle)

    return coord_box
