"""Debug visualization helpers for pixel splitting."""

from __future__ import annotations

import json
import logging
import tempfile
import textwrap
from pathlib import Path

import numpy as np

from boxing_artemis.utils.coordinates import ToolCoordinates, get_feature_bounds

try:
    import matplotlib

    matplotlib.use("Agg", force=True)
except ImportError:
    matplotlib = None

logger = logging.getLogger(__name__)


def get_feature_boxes_before_splitting(
    labeled_array: np.ndarray,
    num_features: int,
    build_tool_box,
) -> list[ToolCoordinates]:
    """Build one tool box per connected component before split processing starts."""
    feature_boxes: list[ToolCoordinates] = []

    for feature_index in range(num_features):
        min_row, min_col, max_row, max_col = get_feature_bounds(labeled_array, feature=feature_index + 1, buffer=(0, 0))
        feature_mask = np.zeros_like(labeled_array)
        feature_mask[labeled_array == feature_index + 1] = 1
        feature_boxes.append(build_tool_box((min_row, min_col, max_row, max_col), feature_mask))

    return feature_boxes


def get_split_debug_output_dir(output_dir: str | None = None) -> Path:
    """Resolve and create the output directory for split debug artifacts."""
    if output_dir is None:
        debug_root = Path(tempfile.gettempdir()) / "boxing_artemis" / "pixel_split_debug"
    else:
        debug_root = Path(output_dir)
    debug_root.mkdir(parents=True, exist_ok=True)
    return debug_root


def save_split_debug_image(  # noqa: PLR0913, C901, PLR0912, PLR0915
    feature_array: np.ndarray,
    *,
    feature_index: int,
    step_index: int,
    event: str,
    current_box: tuple[int, int, int, int] | None = None,
    split_axis: int | None = None,
    split_idx: int | None = None,
    boxes_to_draw: list[tuple[tuple[int, int, int, int], str]] | None = None,
    reason: str = "",
    output_dir: str | None = None,
    global_row_offset: int = 0,
    global_col_offset: int = 0,
    logdistance: np.ndarray | None = None,
    angles: np.ndarray | None = None,
) -> str | None:
    """Save a debug image for a split step.

    Parameters
    ----------
    feature_array : np.ndarray
        The feature array in local coordinates for the current connected component.
    feature_index : int
        The zero-based connected component index.
    step_index : int
        The split-loop step index.
    event : str
        A short event label such as ``split``, ``finalize``, or ``feature_start``.
    current_box : tuple[int, int, int, int] | None
        The active local box represented as ``(row_min, col_min, row_max, col_max)``.
    split_axis : int | None
        Axis of the split line (0 row-wise, 1 column-wise).
    split_idx : int | None
        Local split index inside ``current_box``.
    boxes_to_draw : list[tuple[tuple[int, int, int, int], str]] | None
        List of boxes and a status label (``accepted``, ``rejected``, ``finalized``).
    reason : str
        Human-readable reason for the decision rendered in an annotation box on the chart.
    output_dir : str | None
        Directory where debug images are written. Defaults to a temporary directory.
    global_row_offset : int
        Row offset of the feature box within the original labeled array.
    global_col_offset : int
        Column offset of the feature box within the original labeled array.
    logdistance : np.ndarray | None
        Global distance coordinates for y-axis labeling.
    angles : np.ndarray | None
        Global angle coordinates for x-axis labeling.

    Returns
    -------
    str | None
        Saved image path, or ``None`` if plotting dependencies are unavailable.
    """
    try:
        if matplotlib is None:
            raise ImportError
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from matplotlib.patches import Rectangle  # noqa: PLC0415
    except ImportError:
        logger.warning("Debug plotting skipped because matplotlib is not installed.")
        return None

    debug_root = get_split_debug_output_dir(output_dir)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(feature_array, origin="lower", aspect="auto", cmap="Greys")

    row_count = len(logdistance) if logdistance is not None else feature_array.shape[0]
    col_count = len(angles) if angles is not None else feature_array.shape[1]

    def to_global_row(local_row: int) -> int:
        return (global_row_offset + local_row) % max(row_count, 1)

    def to_global_col(local_col: int) -> int:
        return (global_col_offset + local_col) % max(col_count, 1)

    def draw_box(box: tuple[int, int, int, int], color: str, label: str) -> None:
        row_min, col_min, row_max, col_max = box
        rect = Rectangle(
            (col_min - 0.5, row_min - 0.5),
            col_max - col_min + 1,
            row_max - row_min + 1,
            edgecolor=color,
            facecolor="none",
            linewidth=2,
            label=label,
        )
        ax.add_patch(rect)

    if current_box is not None:
        draw_box(current_box, "#ffcc00", "current")

    if boxes_to_draw is not None:
        status_color = {
            "accepted": "#2ca02c",
            "rejected": "#d62728",
            "finalized": "#1f77b4",
            "candidate": "#9467bd",
        }
        for box, status in boxes_to_draw:
            draw_box(box, status_color.get(status, "#17becf"), status)

    if current_box is not None and split_axis is not None and split_idx is not None and split_idx >= 0:
        row_min, col_min, _, _ = current_box
        if split_axis == 0:
            split_row = row_min + split_idx - 0.5
            ax.axhline(split_row, color="#00cfe8", linestyle="--", linewidth=2)
        else:
            split_col = col_min + split_idx - 0.5
            ax.axvline(split_col, color="#00cfe8", linestyle="--", linewidth=2)

    tick_rows = sorted({0, feature_array.shape[0] // 2, feature_array.shape[0] - 1})
    tick_cols = sorted({0, feature_array.shape[1] // 2, feature_array.shape[1] - 1})

    if logdistance is not None and len(logdistance) > 0:
        row_labels = [f"{float(logdistance[to_global_row(tick)]):.2f}" for tick in tick_rows]
        ax.set_yticks(tick_rows)
        ax.set_yticklabels(row_labels)
        ax.set_ylabel("distance (m)")
    else:
        ax.set_ylabel("row")

    if angles is not None and len(angles) > 0:
        col_labels = [f"{float(angles[to_global_col(tick)]):.1f}" for tick in tick_cols]
        ax.set_xticks(tick_cols)
        ax.set_xticklabels(col_labels)
        ax.set_xlabel("angle (deg)")
    else:
        ax.set_xlabel("column")

    global_box_label = ""
    if current_box is not None:
        row_min, col_min, row_max, col_max = current_box
        row_min_global = to_global_row(row_min)
        row_max_global = to_global_row(row_max)
        col_min_global = to_global_col(col_min)
        col_max_global = to_global_col(col_max)
        if logdistance is not None and len(logdistance) > 0 and angles is not None and len(angles) > 0:
            global_box_label = (
                " | global_box="
                f"(x:{float(logdistance[row_min_global]):.2f}->{float(logdistance[row_max_global]):.2f}, "
                f"ang:{float(angles[col_min_global]):.1f}->{float(angles[col_max_global]):.1f})"
            )

    ax.set_title(f"feature={feature_index} step={step_index} event={event}")

    event_message = f"{reason}{global_box_label}".strip()
    if event_message:
        wrapped_message = textwrap.fill(event_message, width=95)
        ax.text(
            0.01,
            0.99,
            wrapped_message,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="black",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2},
            zorder=10,
        )

    output_path = debug_root / f"feature_{feature_index:03d}_step_{step_index:04d}_{event}.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)

    return str(output_path)


def save_labeled_overview_image(  # noqa: PLR0913
    labeled_array: np.ndarray,
    *,
    feature_bounds: list[tuple[int, int, int, int, int]],
    output_dir: str | None = None,
    chunk_label: str | None = None,
    logdistance: np.ndarray | None = None,
    angles: np.ndarray | None = None,
) -> str | None:
    """Save a full-array overview image with labeled features and feature bounds."""
    try:
        if matplotlib is None:
            raise ImportError
        import matplotlib.pyplot as plt  # noqa: PLC0415
        from matplotlib.patches import Rectangle  # noqa: PLC0415
    except ImportError:
        logger.warning("Labeled overview plotting skipped because matplotlib is not installed.")
        return None

    debug_root = get_split_debug_output_dir(output_dir)

    fig, ax = plt.subplots(figsize=(12, 6))
    image = ax.imshow(labeled_array, origin="lower", aspect="auto", cmap="tab20")
    fig.colorbar(image, ax=ax, orientation="vertical", label="feature label")

    for feature_index, min_row, min_col, max_row, max_col in feature_bounds:
        rect = Rectangle(
            (min_col - 0.5, min_row - 0.5),
            max_col - min_col + 1,
            max_row - min_row + 1,
            edgecolor="white",
            facecolor="none",
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(
            min_col,
            max_row,
            f"F{feature_index}",
            color="white",
            fontsize=8,
            ha="left",
            va="bottom",
            bbox={"facecolor": "black", "alpha": 0.4, "pad": 1},
        )

    tick_rows = sorted({0, labeled_array.shape[0] // 2, labeled_array.shape[0] - 1})
    tick_cols = sorted({0, labeled_array.shape[1] // 2, labeled_array.shape[1] - 1})

    if logdistance is not None and len(logdistance) > 0:
        row_labels = [f"{float(logdistance[tick % len(logdistance)]):.2f}" for tick in tick_rows]
        ax.set_yticks(tick_rows)
        ax.set_yticklabels(row_labels)
        ax.set_ylabel("distance (m)")
    else:
        ax.set_ylabel("row")

    if angles is not None and len(angles) > 0:
        col_labels = [f"{float(angles[tick % len(angles)]):.1f}" for tick in tick_cols]
        ax.set_xticks(tick_cols)
        ax.set_xticklabels(col_labels)
        ax.set_xlabel("angle (deg)")
    else:
        ax.set_xlabel("column")

    ax.set_title("Labeled array overview with feature bounds")
    if chunk_label:
        output_path = debug_root / f"labeled_array_overview_{chunk_label}.png"
    else:
        output_path = debug_root / "labeled_array_overview.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)

    return str(output_path)


def write_split_debug_manifest(
    events: list[dict],
    *,
    output_dir: str | None = None,
    run_metadata: dict | None = None,
) -> str:
    """Write a JSON manifest summarizing split debug events."""
    debug_root = get_split_debug_output_dir(output_dir)

    per_feature_summary: dict[str, dict[str, int]] = {}
    for event in events:
        feature = event.get("feature")
        event_name = event.get("event")
        if feature is None or event_name is None:
            continue

        feature_key = str(feature)
        if feature_key not in per_feature_summary:
            per_feature_summary[feature_key] = {
                "total_events": 0,
                "split_candidate": 0,
                "split_result": 0,
                "finalize": 0,
                "feature_start": 0,
                "feature_preserved": 0,
                "other": 0,
            }

        per_feature_summary[feature_key]["total_events"] += 1
        if event_name in per_feature_summary[feature_key]:
            per_feature_summary[feature_key][event_name] += 1
        else:
            per_feature_summary[feature_key]["other"] += 1

    payload = {
        "run_metadata": run_metadata or {},
        "event_count": len(events),
        "per_feature_summary": per_feature_summary,
        "events": events,
    }

    class _NumpyEncoder(json.JSONEncoder):
        def default(self, o: object) -> object:
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    manifest_path = debug_root / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, cls=_NumpyEncoder), encoding="utf-8")
    return str(manifest_path)
