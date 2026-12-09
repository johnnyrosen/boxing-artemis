"""Debug helpers for extract array visualization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from boxing_artemis.utils.anomalies import get_boxes_in_pipe_coordinates_from_mfl_anomalies
from boxing_artemis.utils.coordinates import ToolCoordinates
from boxing_artemis.utils.debug.split_debugging import get_split_debug_output_dir
from boxing_artemis.utils.image_manipulation import pixelate


@dataclass(frozen=True)
class SplitDebugInputs:
    """Grouped inputs for split-debug plotting."""

    pixelized_data: np.ndarray
    pixelized_raw: np.ndarray
    logdistance: np.ndarray
    angles: np.ndarray
    pre_split_boxes: list[ToolCoordinates]
    boxes: list[ToolCoordinates]


@dataclass(frozen=True)
class ExtractDebugInputs:
    """Grouped inputs for extract debug plotting."""

    current_data: np.ndarray
    extract_data: np.ndarray
    log_distance: np.ndarray
    angles: np.ndarray
    feature_anomalies: list
    output_dir: Path | str | None
    contour_block_size: tuple[int, int]
    contour_threshold: float


def _require_matplotlib():
    """Import matplotlib lazily so the plotting helpers remain optional at import time."""
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from matplotlib.patches import Rectangle  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised via import-time regression tests
        raise ModuleNotFoundError("matplotlib is required for debug plotting utilities.") from exc
    return plt, Rectangle


logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("PIL.PngImagePlugin").setLevel(logging.WARNING)

PLOT_LOG_DISTANCE_LABEL = "Log distance"
PLOT_ANGLE_LABEL = "Angle"


def _get_rectangles_for_tool_box(tool_box: ToolCoordinates, color: str = "white") -> list:
    """Build one or two rectangle patches for a tool box, handling angle wrap-around."""
    _, Rectangle = _require_matplotlib()
    full_circle = 360.0
    linewidth = 1.5

    x_min = float(tool_box.x_min)
    x_max = float(tool_box.x_max)
    angle_min = float(tool_box.angle_min)
    angle_max = float(tool_box.angle_max)

    if angle_max < angle_min:
        angle_max += full_circle

    length = x_max - x_min
    width = float(np.abs(angle_max - angle_min))
    start_angle = min(angle_min, angle_max)
    start_dist = min(x_min, x_max)

    if width + start_angle > full_circle:
        rect1 = Rectangle(
            (start_dist, start_angle),
            length,
            full_circle - start_angle,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        rect2 = Rectangle(
            (start_dist, 0),
            length,
            width + start_angle - full_circle,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        return [rect1, rect2]

    return [
        Rectangle(
            (start_dist, start_angle),
            length,
            width,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
    ]


def save_array_plot_with_coordinates(
    array: np.ndarray,
    log_distance: np.ndarray,
    angles: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """Save a heatmap plot for an array using log distance and angle coordinates."""
    plt, _ = _require_matplotlib()
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(
        array,
        aspect="auto",
        origin="lower",
        cmap="jet",
        extent=[float(log_distance.min()), float(log_distance.max()), float(angles.min()), float(angles.max())],
    )
    axis.set_xlabel(PLOT_LOG_DISTANCE_LABEL)
    axis.set_ylabel(PLOT_ANGLE_LABEL)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, orientation="vertical")
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def save_array_plot_with_coordinates_and_boxes(
    array: np.ndarray,
    coordinates: tuple[np.ndarray, np.ndarray],
    anomalies: list,
    output_path: Path,
    title: str,
) -> None:
    """Save a heatmap with anomaly bounding boxes overlaid in tool coordinates."""
    plt, _ = _require_matplotlib()
    log_distance, angles = coordinates
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(
        array,
        aspect="auto",
        origin="lower",
        cmap="jet",
        extent=[float(log_distance.min()), float(log_distance.max()), float(angles.min()), float(angles.max())],
    )

    for box in get_boxes_in_pipe_coordinates_from_mfl_anomalies(anomalies):
        for rectangle in _get_rectangles_for_tool_box(box.to_tool_coordinates()):
            axis.add_patch(rectangle)

    axis.set_xlabel(PLOT_LOG_DISTANCE_LABEL)
    axis.set_ylabel(PLOT_ANGLE_LABEL)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, orientation="vertical")
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def save_array_plot_with_coordinates_and_tool_boxes(
    array: np.ndarray,
    coordinates: tuple[np.ndarray, np.ndarray],
    boxes: list[ToolCoordinates],
    output_path: Path,
    title: str,
) -> None:
    """Save a heatmap with ToolCoordinates boxes overlaid."""
    plt, _ = _require_matplotlib()
    log_distance, angles = coordinates
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(
        array,
        aspect="auto",
        origin="lower",
        cmap="jet",
        extent=[float(log_distance.min()), float(log_distance.max()), float(angles.min()), float(angles.max())],
    )

    for box in boxes:
        for rectangle in _get_rectangles_for_tool_box(box):
            axis.add_patch(rectangle)

    axis.set_xlabel(PLOT_LOG_DISTANCE_LABEL)
    axis.set_ylabel(PLOT_ANGLE_LABEL)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, orientation="vertical")
    figure.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(figure)


def save_extract_debug_plots(inputs: ExtractDebugInputs) -> None:
    """Save before/pixelated/after extract debug plots for a chunk."""
    if inputs.output_dir is None:
        return

    output_dir = Path(inputs.output_dir)
    chunk_label = f"{float(inputs.log_distance[0]):.3f}_{float(inputs.log_distance[-1]):.3f}".replace(".", "p")
    pixelated_current_data = pixelate(
        inputs.current_data,
        inputs.contour_block_size,
        threshold=inputs.contour_threshold,
    )

    before_plot_path = output_dir / f"profile_before_{chunk_label}.png"
    pixelated_plot_path = output_dir / f"profile_pixelated_{chunk_label}.png"
    after_plot_path = output_dir / f"extract_after_{chunk_label}.png"

    save_array_plot_with_coordinates(
        inputs.current_data,
        inputs.log_distance,
        inputs.angles,
        before_plot_path,
        f"Input profile {chunk_label}",
    )
    save_array_plot_with_coordinates_and_boxes(
        pixelated_current_data.T,
        (inputs.log_distance, inputs.angles),
        inputs.feature_anomalies,
        pixelated_plot_path,
        f"Pixelated profile {chunk_label}",
    )
    save_array_plot_with_coordinates_and_boxes(
        inputs.extract_data.T,
        (inputs.log_distance, inputs.angles),
        inputs.feature_anomalies,
        after_plot_path,
        f"Output extract {chunk_label}",
    )


def save_split_pixelized_debug_plots(
    inputs: SplitDebugInputs,
    output_dir: str | None,
) -> None:
    """Save split pixelized debug plots into the split debug output directory."""
    debug_root = get_split_debug_output_dir(output_dir)
    chunk_prefix = output_dir if output_dir is not None else "pixelized"
    file_prefix = Path(chunk_prefix).name
    coordinates = (inputs.logdistance, inputs.angles)

    save_array_plot_with_coordinates(
        inputs.pixelized_data.T,
        inputs.logdistance,
        inputs.angles,
        debug_root / f"{file_prefix}_pixelized_data.png",
        "pixelized_data",
    )
    save_array_plot_with_coordinates(
        inputs.pixelized_raw.T,
        inputs.logdistance,
        inputs.angles,
        debug_root / f"{file_prefix}_pixelized_raw.png",
        "pixelized_raw",
    )
    save_array_plot_with_coordinates_and_tool_boxes(
        inputs.pixelized_raw.T,
        coordinates,
        inputs.pre_split_boxes,
        debug_root / f"{file_prefix}_pixelized_raw_unsplit_boxes.png",
        "pixelized_raw with unsplit boxes",
    )
    save_array_plot_with_coordinates_and_tool_boxes(
        inputs.pixelized_raw.T,
        coordinates,
        inputs.boxes,
        debug_root / f"{file_prefix}_pixelized_raw_split_boxes.png",
        "pixelized_raw with split boxes",
    )
