"""Collection of utility functions which can help with debugging the boxing algorithms."""

from __future__ import annotations

# ruff: noqa: I001

import random

import numpy as np
import ropc

from boxing_artemis.utils.anomalies import get_boxes_in_pipe_coordinates_from_mfl_anomalies
from boxing_artemis.utils.coordinates import ToolCoordinates


def _require_matplotlib():
    """Import matplotlib lazily so optional plotting dependencies are not required at import time."""
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from matplotlib.patches import Rectangle  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised indirectly in tests
        raise ModuleNotFoundError("matplotlib is required for debug plotting utilities.") from exc
    return plt, Rectangle


_COLUMN_VECTOR_NDIM = 2


def _get_rectangles_for_tool_box(tube_rect: ToolCoordinates, colour="r") -> list:
    """Build one or two rectangle patches for a tool box, handling angle wrap-around."""
    _, Rectangle = _require_matplotlib()
    linewidth = 2
    box = (tube_rect.x_min, tube_rect.angle_min, tube_rect.x_max, tube_rect.angle_max)
    length = box[2] - box[0]
    if box[3] < box[1]:
        box = box[0], box[1], box[2], box[3] + 360
    width = np.abs(box[3] - box[1])
    start_angle = min(box[1], box[3])
    start_dist = min(box[2], box[0])

    if width + start_angle > 360:  # noqa: PLR2004
        rect1 = Rectangle(
            (start_dist, start_angle),
            length,
            (360 - start_angle),
            linewidth=linewidth,
            edgecolor=colour,
            facecolor="none",
        )
        rect2 = Rectangle(
            (start_dist, 0),
            length,
            width + start_angle - 360,
            linewidth=linewidth,
            edgecolor=colour,
            facecolor="none",
        )
        return [rect1, rect2]

    return [
        Rectangle(
            (start_dist, start_angle),
            length,
            width,
            linewidth=linewidth,
            edgecolor=colour,
            facecolor="none",
        )
    ]


def _setup_heatmap_axes(
    array: np.ndarray,
    x_coords: np.ndarray | None = None,
    y_coords: np.ndarray | None = None,
):
    """Create a heatmap plot with common axis labels and colorbar."""
    plt, _ = _require_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 6))
    imshow_kwargs = {
        "aspect": "auto",
        "origin": "lower",
        "cmap": "jet",
    }
    if x_coords is not None and y_coords is not None:
        imshow_kwargs["extent"] = [x_coords.min(), x_coords.max(), y_coords.min(), y_coords.max()]

    cax = ax.imshow(array, **imshow_kwargs)
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    fig.colorbar(cax, ax=ax, orientation="vertical")
    return fig, ax


def display_array_with_coordinates(  # noqa PLR0913. PLR0917
    array: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    boxes_list: list[list[ropc.rpc.MflAnomaly]],
    top: np.ndarray,
    title: str = "2D Numpy Array with Coordinates",
):
    """
    Display a 2D NumPy array using matplotlib's imshow with specified axis coordinates.

    Parameters
    ----------
    array : np.ndarray
        The 2D NumPy array to display.
    x_coords : np.ndarray
        The 1D array representing the x-axis coordinates.
    y_coords : np.ndarray
        The 1D array representing the y-axis coordinates.
    """
    plt, _ = _require_matplotlib()
    _, ax = _setup_heatmap_axes(array, x_coords, y_coords)
    rand_colour = [1, 0, 0]
    count = 0

    for anomalies in boxes_list:
        pipe_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(anomalies)
        count += len(pipe_boxes)
        for pipe_box in pipe_boxes:
            tool_box = pipe_box.to_tool_coordinates()
            rects = _get_rectangles_for_tool_box(tool_box, rand_colour)
            for rect in rects:
                ax.add_patch(rect)

        # Get a new colour if we draw again
        rand_colour = [random.random() for _ in range(3)]  # noqa:S311

    # Plot the top line
    top_x = x_coords
    top_y = top[:, 0] if np.asarray(top).ndim == _COLUMN_VECTOR_NDIM else top
    ax.plot(top_x, top_y, color="purple", linewidth=2, label="Top Line")

    ax.set_title(f"{title} with {count} boxes")
    plt.show()


def display_array(
    array: np.ndarray,
    title: str = "2D Numpy",
):
    """
    Display a 2D NumPy array using matplotlib's imshow with specified axis coordinates.

    Parameters
    ----------
    array : np.ndarray
        The 2D NumPy array to display.
    """
    plt, _ = _require_matplotlib()
    _, ax = _setup_heatmap_axes(array)

    # Plot the top line
    ax.set_title(f"{title}")
    plt.show()


def display_array_with_dots(
    array: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    dots_list: list[list[tuple[float, float]]],
    title: str = "2D Numpy Array with Dots",
):
    """
    Display a 2D NumPy array using matplotlib's imshow with specified axis coordinates and dots.

    Parameters
    ----------
    array : np.ndarray
        The 2D NumPy array to display.
    x_coords : np.ndarray
        The 1D array representing the x-axis coordinates.
    y_coords : np.ndarray
        The 1D array representing the y-axis coordinates.
    dots_list : list of lists of tuples
        A list of lists, where each inner list contains tuples representing the (x, y) coordinates of the dots to plot.
    title : str, optional
        The title of the plot (default is "2D Numpy Array with Dots").
    """
    plt, _ = _require_matplotlib()
    _, ax = _setup_heatmap_axes(array, x_coords, y_coords)

    # Plot each list of dots with a different color
    for dots in dots_list:
        color = [random.random() for _ in range(3)]  # noqa:S311 Generate a random color
        for dot in dots:
            ax.plot(dot[0], dot[1], "o", color=color, markersize=5)

    ax.set_title(f"{title} with {sum(len(dots) for dots in dots_list)} dots")
    plt.show()
