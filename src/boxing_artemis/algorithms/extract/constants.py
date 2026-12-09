"""Shared defaults and fixed literals for the extract pipeline."""

from __future__ import annotations


class ExtractorConstants:
    """Centralises extractor defaults and repeated literals."""

    DEFAULT_CONTOUR_THRESHOLD = 10.0
    DEFAULT_CONTOUR_BLOCK_SIZE: tuple[int, int] = (5, 5)
    DEFAULT_CONTOUR_SCALE = 25
    AXIAL_SCALING_FACTOR = 0.9144
    FULL_CIRCLE_DEGREES = 360.0
    DISTANCE_TOLERANCE = 1e-10
    WIDTH_TOLERANCE = 0.01
    LENGTH_TOLERANCE = 1e-5  # metres (0.01 mm)
    # IF depth is given as float32, we need to account for that (29 can read back as 28.999999)
    DEPTH_TOLERANCE = 1e-3  # % wall thickness
    NOTHING_TYPE = "noth"
    ANOMALY_TYPE_KEYS = (
        "Anomaly_Type",
        "anomaly_type",
        "type_name",
        "Type",
        "type",
    )
