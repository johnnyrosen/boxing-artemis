"""Utility functions to convert between MFL anomalies and boxing coordinates."""

import logging
import uuid

import ropc

from boxing_artemis.utils.coordinates import PipeCoordinates, ToolCoordinates

logger = logging.getLogger(__name__)

_AFFECTED_SURFACE_NAMES = ("not_applicable", "wall_internal", "wall_mid", "wall_external")


def _affected_surface_name(value: int) -> str | None:
    """Return the ``ropc.rpc.AffectedSurface`` member name for an integer value, or None if unknown."""
    for name in _AFFECTED_SURFACE_NAMES:
        if getattr(ropc.rpc.AffectedSurface, name) == value:
            return name
    logger.warning("Unrecognized affected surface value: %s", value)
    return None


def get_boxes_in_pipe_coordinates_from_mfl_anomalies(anomalies: list[ropc.rpc.MflAnomaly]) -> list[PipeCoordinates]:
    """Get the box coordinates from the anomalies."""
    boxes = []
    for mfl_anomaly in anomalies:
        distances = mfl_anomaly.sp_anomaly.rectangle.distances
        angles = mfl_anomaly.sp_anomaly.rectangle.angles
        top = (mfl_anomaly.sp_anomaly.tool_sig_pos - mfl_anomaly.sp_anomaly.sp_angle) % 360
        box = PipeCoordinates(
            x_min=distances.lower,
            angle_min=angles.lower,
            x_max=distances.upper,
            angle_max=angles.upper,
            tool_top=top,
        )
        box.sp_distance = mfl_anomaly.sp_anomaly.sp_distance
        box.sp_angle = mfl_anomaly.sp_anomaly.sp_angle
        box.sp_depth = mfl_anomaly.sp_anomaly.sp_depth
        box.type_name = mfl_anomaly.sp_anomaly.type_name
        box.affected_surface = mfl_anomaly.sp_anomaly.affected_surface
        boxes.append(box)

    return boxes


def convert_mfl_anomaly_to_feature(anomaly: ropc.rpc.MflAnomaly) -> dict[str, float | str | None]:
    """Convert an MFL anomaly into the dict shape consumed by ``ExtractDataPreparer``.

    The returned mapping includes the fields used by feature, nothing, and duplicate-removal
    paths in ``ExtractDataPreparer``.
    """
    rectangle = anomaly.sp_anomaly.rectangle
    distances = rectangle.distances
    angles = rectangle.angles

    anomaly_type_name = anomaly.sp_anomaly.type_name
    anomaly_type = "Noth" if anomaly_type_name == "MELO-NOTC" else anomaly_type_name

    angle_lower = float(angles.lower)
    angle_upper = float(angles.upper)
    angle_span = angle_upper - angle_lower

    affected_surface = getattr(anomaly.sp_anomaly, "affected_surface", None)

    surface_name = None
    if affected_surface is not None:
        if isinstance(affected_surface, str):
            surface_name = affected_surface
        else:
            surface_name = _affected_surface_name(int(affected_surface))

    return {
        "Anomaly_Type": anomaly_type,
        "anomaly_log_distance": float(distances.lower),
        "anomaly_length": (float(distances.upper) - float(distances.lower)) * 1000.0,
        "anomaly_ccw_angle": angle_lower,  # (360 - angle_lower - tool_top) % 360,
        "anomaly_span_angle": angle_span,
        "significant_point_distance": float(anomaly.sp_anomaly.sp_distance),
        "significant_point_ccw_angle": float(anomaly.sp_anomaly.sp_angle),
        "tool_signal_angle": float(anomaly.sp_anomaly.tool_sig_pos),
        "anomaly_relative_depth": float(anomaly.sp_anomaly.sp_depth),
        "affected_surface": surface_name,
    }


def convert_boxes_to_mflanomaly(boxes: list[PipeCoordinates]) -> list[ropc.rpc.MflAnomaly]:
    """Convert PipeCoordinates boxes to MFL anomalies."""
    return get_mfl_anomalies_from_boxes_in_tool_coordinates(
        [box.to_tool_coordinates() for box in boxes], type_name="MELO-NOTC"
    )


def get_mfl_anomalies_from_boxes_in_tool_coordinates(
    boxes: list[ToolCoordinates], type_name: str = "MELO-NOTC"
) -> list[ropc.rpc.MflAnomaly]:
    """Convert boxes to MFL anomalies."""
    anomalies = []
    for box in boxes:
        pipe_coordinates = box.to_pipe_coordinates()
        if pipe_coordinates.angle_min > pipe_coordinates.angle_max:
            # If the angle is wrapped around, we need to adjust the coordinates
            # ROPC does not like angle_max < angle_min
            pipe_coordinates.angle_max += 360
        distances = ropc.rpc.Interval(pipe_coordinates.x_min, pipe_coordinates.x_max)
        angles = ropc.rpc.Interval(pipe_coordinates.angle_min, pipe_coordinates.angle_max)

        sp_dist = pipe_coordinates.sp_distance
        if sp_dist is None:
            # If we're still none just use the middle
            sp_dist = pipe_coordinates.x_min + (pipe_coordinates.x_max - pipe_coordinates.x_min) / 2

        sp_angle = pipe_coordinates.sp_angle
        if sp_angle is None:
            # If we're still none just use the middle
            sp_angle = pipe_coordinates.angle_min + (pipe_coordinates.angle_max - pipe_coordinates.angle_min) / 2

        sp_angle = sp_angle % 360

        sp_depth = pipe_coordinates.sp_depth
        if sp_depth is None:
            sp_depth = 0

        top = 0
        if pipe_coordinates.tool_top is not None:
            top = sp_angle + pipe_coordinates.tool_top

        sp_anom = ropc.rpc.SignificantPointAnomaly(
            anomaly_id=str(uuid.uuid4()),
            rectangle=ropc.rpc.TubeRectangle(distances, angles),
            type_name=type_name,
            sp_distance=sp_dist,
            sp_angle=sp_angle,
            sp_depth=sp_depth,
            tool_sig_pos=top,
            comment="",
        )

        anomalies.append(
            ropc.rpc.MflAnomaly(sp_anomaly=sp_anom, calculated_rectangle=ropc.rpc.TubeRectangle(distances, angles))
        )

    return anomalies
