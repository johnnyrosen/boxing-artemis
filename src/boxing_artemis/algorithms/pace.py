"""Algorithm for running PACE routine."""

import logging

import xarray as xr

from boxing_artemis.algorithms.pixel_boxing import PixelBoxing
from boxing_artemis.utils.coordinates import ToolCoordinates


def _separate_welds_from_joint(
    full_joint_data: xr.Dataset, previous_joint_data: xr.Dataset, overlap: int
) -> tuple[xr.Dataset, xr.Dataset]:
    """Separate welds from joint data based on previous joint data."""
    if previous_joint_data is None:
        weld_data = full_joint_data.isel(log_distance=slice(0, overlap))
    else:
        weld_data = xr.concat(
            [previous_joint_data, full_joint_data.isel(log_distance=slice(0, overlap))], dim="log_distance"
        )
    reduced_joint_data = full_joint_data.isel(log_distance=slice(overlap, -overlap))

    full_log = full_joint_data.log_distance.data
    weld_log = weld_data.log_distance.data
    joint_log = reduced_joint_data.log_distance.data
    logging.debug(
        (
            "Split ranges with overlap=%s px | full=[%.6f, %.6f] (n=%s) | "
            "weld=[%.6f, %.6f] (n=%s) | joint=[%.6f, %.6f] (n=%s)"
        ),
        overlap,
        float(full_log[0]),
        float(full_log[-1]),
        len(full_log),
        float(weld_log[0]),
        float(weld_log[-1]),
        len(weld_log),
        float(joint_log[0]),
        float(joint_log[-1]),
        len(joint_log),
    )

    return weld_data, reduced_joint_data


def generate_clusters_from_profile(  # noqa PLR0913, PLR0917
    diameter: float,
    full_joint_data: xr.Dataset,
    previous_joint_data: xr.Dataset | None = None,
    overlap: int = 0,
    debug: bool = False,
    debug_output_dir: str | None = None,
    use_density_separation: bool = True,
    pixel_depth_threshold: float | None = None,
    start_index: int = 0,
) -> tuple[list[ToolCoordinates], list[ToolCoordinates]]:
    """Get clusters and boxes from a profile based on the initial boxes.

    ``start_index`` is the global row of ``full_joint_data``'s first sample.
    """
    joint_debug_output_dir = debug_output_dir
    weld_debug_output_dir = None
    if debug and debug_output_dir is not None:
        weld_debug_output_dir = f"{debug_output_dir}/weld"
        joint_debug_output_dir = f"{debug_output_dir}/joint"

    if overlap > 0:
        weld_data, joint_data = _separate_welds_from_joint(full_joint_data, previous_joint_data, overlap)

        if previous_joint_data is not None:
            prev_log = previous_joint_data.log_distance.data
            logging.debug(
                "Previous chunk tail used for weld=[%.6f, %.6f] (n=%s)",
                float(prev_log[0]),
                float(prev_log[-1]),
                len(prev_log),
            )

        weld_start = (
            start_index if previous_joint_data is None else start_index - previous_joint_data.sizes["log_distance"]
        )
        weld_boxing = PixelBoxing(weld_data, diameter, start_index=weld_start)
        weld_boxing.debug = debug
        weld_boxing.debug_output_dir = weld_debug_output_dir
        if pixel_depth_threshold is None:
            weld_boxing.depth_threshold = 15  # Use a higher threshold for welds
        else:
            weld_boxing.depth_threshold = pixel_depth_threshold + 5.0
        weld_boxing.scale = 10  # And a smaller scale. Will result in fewer and smaller boxes

        weld_boxes = weld_boxing.find_anomalies(
            use_density_separation=use_density_separation,
        )
    else:
        joint_data = full_joint_data
        weld_boxes = []

    joint_boxing = PixelBoxing(joint_data, diameter, start_index=start_index + overlap)
    joint_boxing.debug = debug
    joint_boxing.debug_output_dir = joint_debug_output_dir
    if pixel_depth_threshold is not None:
        joint_boxing.depth_threshold = pixel_depth_threshold

    pixel_boxes = joint_boxing.find_anomalies(
        use_density_separation=use_density_separation,
    )

    logging.debug("%d joint boxes found, %d weld boxes found by PixelBoxing", len(pixel_boxes), len(weld_boxes))
    pixel_boxes += weld_boxes

    logging.debug("%d boxes found by PixelBoxing", len(pixel_boxes))

    return pixel_boxes
