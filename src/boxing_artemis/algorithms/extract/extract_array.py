"""Prepare masked extract arrays and request parameters for burst pressure services."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy.ndimage import label

from boxing_artemis.algorithms.extract.constants import ExtractorConstants
from boxing_artemis.utils.image_manipulation import global_row_origin, pixelate_rows_aligned

logger = logging.getLogger(__name__)


class ExtractDataPreparer:
    """Build arrays and parameter payloads for burst pressure calculations."""

    @staticmethod
    def _extract_surface_vars(profile_dataset: Any) -> dict[str, np.ndarray]:
        keys = profile_dataset.data_vars if hasattr(profile_dataset, "data_vars") else profile_dataset
        surface_vars = {
            str(key): profile_dataset[key].data
            for key in keys
            if str(key) not in {"tool_top", "log_distance", "angles"}
        }
        if not surface_vars and "profile" in profile_dataset:
            surface_vars = {"profile": profile_dataset["profile"].data}
        if not surface_vars:
            msg = "profile_dataset must contain at least one data variable"
            raise ValueError(msg)
        return surface_vars

    @staticmethod
    def _calculate_contour_block_size(
        contour_block_size: tuple[int, int] | None,
        diameter: float | None,
        contour_scale: int,
    ) -> tuple[int, int]:
        if contour_block_size is not None:
            return contour_block_size
        if diameter is not None:
            axial_scaling_factor = ExtractorConstants.AXIAL_SCALING_FACTOR
            return (
                contour_scale,
                round(contour_scale * diameter / axial_scaling_factor),
            )
        return ExtractorConstants.DEFAULT_CONTOUR_BLOCK_SIZE

    def _validate_inputs(self) -> None:
        if self.logdistance.ndim != 1:
            raise ValueError("logdistance must be a 1D array")
        if self.angles.ndim != 1:
            raise ValueError("angles must be a 1D array")
        if self.top.shape[0] != self.logdistance.shape[0]:
            raise ValueError("top length must match logdistance length")

        for surface_data in self.data_by_surface.values():
            if surface_data.ndim != 2:  # noqa: PLR2004
                raise ValueError("data must be a 2D array")
            if surface_data.shape[0] != self.logdistance.shape[0]:
                raise ValueError("data row count must match logdistance length")
            if surface_data.shape[1] != self.angles.shape[0]:
                raise ValueError("data column count must match angles length")

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        profile_dataset: xr.Dataset,
        contour_threshold: float = ExtractorConstants.DEFAULT_CONTOUR_THRESHOLD,
        contour_block_size: tuple[int, int] | None = None,
        logging_directory: Path | str | None = None,
        diameter: float | None = None,
        contour_scale: int = ExtractorConstants.DEFAULT_CONTOUR_SCALE,
    ):
        self.data_by_surface = self._extract_surface_vars(profile_dataset)
        # Choose the primary data array, preferring "profile", then "wall_external", then any available surface.
        # Only kept for backwards compatibility, profile should not be present in newer datasets
        self.data = self.data_by_surface.get(
            "profile",
            self.data_by_surface.get("wall_external", next(iter(self.data_by_surface.values()))),
        )
        self.logdistance = profile_dataset.log_distance.data
        self.angles = profile_dataset.angles.data
        self.top = profile_dataset["tool_top"].data.reshape(-1)
        self.contour_threshold = contour_threshold
        self.contour_block_size = self._calculate_contour_block_size(contour_block_size, diameter, contour_scale)

        self.logging_directory = Path(logging_directory) if logging_directory is not None else None
        if self.logging_directory is not None:
            self.logging_directory.mkdir(parents=True, exist_ok=True)

        self._validate_inputs()
        self._sample_step = float(np.median(np.diff(self.logdistance))) if len(self.logdistance) > 1 else np.inf
        # Global row of data[0], derived from distance so every chunk shares one pixelation grid.
        self._row_origin = global_row_origin(self.logdistance)

    def get_log_path(self, filename: str) -> Path:
        """Return a path inside the configured logging directory."""
        if self.logging_directory is None:
            msg = "logging_directory is not configured"
            raise ValueError(msg)
        return self.logging_directory / filename

    @staticmethod
    def _value(item: Any, key: str) -> Any:
        """Read a value from dict-like rows or objects."""
        try:
            return item[key]
        except (TypeError, KeyError, IndexError):
            pass

        if hasattr(item, key):
            return getattr(item, key)

        raise KeyError(f"Missing key '{key}' in item")

    def _find_logdistance_index(self, distance: float) -> int:
        """Return the last sample at or before ``distance``, matching the burst pressure reader's row lookup."""
        index = int(np.searchsorted(self.logdistance, distance + ExtractorConstants.DISTANCE_TOLERANCE, side="right"))
        return min(max(index - 1, 0), len(self.logdistance) - 1)

    def _find_angle_index(self, angle: float) -> int:
        return int(np.argmin(np.abs(self.angles - angle)))

    @staticmethod
    def _ranges_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
        return max(start_a, start_b) <= min(end_a, end_b)

    @staticmethod
    def _split_wrapped_interval(start: int, end: int, size: int) -> list[tuple[int, int]]:
        if start <= end:
            return [(start, end)]
        return [(start, size - 1), (0, end)]

    @classmethod
    def _wrapped_overlap(cls, start_a: int, end_a: int, start_b: int, end_b: int, size: int) -> bool:
        segments_a = cls._split_wrapped_interval(start_a, end_a, size)
        segments_b = cls._split_wrapped_interval(start_b, end_b, size)
        for seg_a_start, seg_a_end in segments_a:
            for seg_b_start, seg_b_end in segments_b:
                if cls._ranges_overlap(seg_a_start, seg_a_end, seg_b_start, seg_b_end):
                    return True
        return False

    @classmethod
    def bounds_overlap(
        cls,
        cluster_bounds: tuple[int, int, int, int],
        box_bounds: tuple[int, int, int, int],
        circ_size: int,
    ) -> bool:
        """Check overlap between two feature bounds tuples (end indices are treated as exclusive)."""
        cluster_row_start = int(cluster_bounds[0])
        cluster_row_end = int(cluster_bounds[2]) - 1
        cluster_col_start = int(cluster_bounds[1])
        cluster_col_end = int(cluster_bounds[3]) - 1

        box_row_start = int(box_bounds[0])
        box_row_end = int(box_bounds[2]) - 1
        box_col_start = int(box_bounds[1])
        box_col_end = int(box_bounds[3]) - 1

        if not cls._ranges_overlap(cluster_row_start, cluster_row_end, box_row_start, box_row_end):
            return False

        return cls._wrapped_overlap(cluster_col_start, cluster_col_end, box_col_start, box_col_end, circ_size)

    def get_feature_bounds(self, feature: Any) -> tuple[int, int, int, int]:
        """Calculate feature bounds in data-index coordinates."""
        distance = float(self._value(feature, "anomaly_log_distance"))
        length = float(self._value(feature, "anomaly_length")) / 1000
        tool_angle_start = float(self._value(feature, "anomaly_ccw_angle"))
        angle_span = float(self._value(feature, "anomaly_span_angle"))
        top_distance = float(self._value(feature, "significant_point_distance"))

        log_start_idx = self._find_logdistance_index(min(distance, distance + length))
        # Rows never exceed the feature length; the tolerance only absorbs float error (33.999 mm -> 34 rows).
        row_count = max(1, math.floor((abs(length) + ExtractorConstants.LENGTH_TOLERANCE) / self._sample_step))
        log_end_idx = min(log_start_idx + row_count, len(self.logdistance) - 1)

        top_index = self._find_logdistance_index(top_distance)
        top = float(self.top[top_index])

        angle_start = (tool_angle_start + top) % ExtractorConstants.FULL_CIRCLE_DEGREES
        angle_start_idx = self._find_angle_index(angle_start)
        # Round the width up to whole columns, like the burst pressure reader.
        column_step = ExtractorConstants.FULL_CIRCLE_DEGREES / len(self.angles)
        width = max(1, math.ceil(angle_span / column_step - ExtractorConstants.WIDTH_TOLERANCE))
        angle_end_idx = (angle_start_idx + width) % len(self.angles)

        return log_start_idx, angle_start_idx, log_end_idx, angle_end_idx

    def get_significant_point(self, feature: Any) -> tuple[int, int]:
        """Calculate significant point indices in data-index coordinates."""
        distance = float(self._value(feature, "significant_point_distance"))
        angle_value = float(self._value(feature, "tool_signal_angle"))

        axial_index = self._find_logdistance_index(distance)
        angle_index = self._find_angle_index(angle_value)

        return axial_index, angle_index

    @staticmethod
    def _get_wrapped_indices(
        shape: tuple[int, int],
        bounds: tuple[int, int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the wrapped row and column index arrays for an inclusive bound tuple."""
        start_row, start_col, end_row, end_col = bounds

        row_indices = (
            np.r_[start_row : shape[0], 0 : end_row + 1] if start_row > end_row else np.r_[start_row : end_row + 1]
        )
        col_indices = (
            np.r_[start_col : shape[1], 0 : end_col + 1] if start_col > end_col else np.r_[start_col : end_col + 1]
        )

        return row_indices, col_indices

    @staticmethod
    def get_subarray(array: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
        """Select a wrapped 2D subarray from an inclusive bound tuple."""
        row_indices, col_indices = ExtractDataPreparer._get_wrapped_indices(array.shape, bounds)
        return array[np.ix_(row_indices, col_indices)]

    @staticmethod
    def set_subarray(
        array: np.ndarray,
        subarray: np.ndarray,
        bounds: tuple[int, int, int, int],
        merge: bool = False,
    ) -> None:
        """Write a wrapped 2D subarray into an array."""
        row_indices, col_indices = ExtractDataPreparer._get_wrapped_indices(array.shape, bounds)

        if merge:
            array[np.ix_(row_indices, col_indices)] |= subarray
        else:
            array[np.ix_(row_indices, col_indices)] = subarray

    @staticmethod
    def _at_or_below_depth(values: Any, depth: float) -> Any:
        """Return ``values <= depth``, treating values within ``DEPTH_TOLERANCE`` of the depth as equal."""
        return values <= depth * 100 + ExtractorConstants.DEPTH_TOLERANCE

    @staticmethod
    def _index_in_wrapped_interval(point: int, start: int, end: int, size: int) -> int | None:
        if start <= end:
            if start <= point <= end:
                return point - start
            return None

        if point >= start:
            return point - start
        if point <= end:
            return (size - start) + point
        return None

    @classmethod
    def get_component_mask_from_peak(
        cls,
        contour_mask: np.ndarray,
        sub_bounds: tuple[int, int, int, int],
        peak_coords: tuple[int, int],
    ) -> np.ndarray | None:
        """Return connected contour component containing the peak within bounds."""
        sub_mask = cls.get_subarray(contour_mask, sub_bounds)
        if not np.any(sub_mask):
            return None

        start_row, start_col, end_row, end_col = sub_bounds
        peak_row, peak_col = peak_coords
        local_row = cls._index_in_wrapped_interval(peak_row, start_row, end_row, contour_mask.shape[0])
        local_col = cls._index_in_wrapped_interval(peak_col, start_col, end_col, contour_mask.shape[1])
        if local_row is None or local_col is None:
            return None

        if not sub_mask[local_row, local_col]:
            return None

        labels, _ = label(sub_mask)
        component_label = labels[local_row, local_col]
        if component_label == 0:
            return None

        return labels == component_label

    @classmethod
    def find_contour_component_by_peak_depth_in_bounds(
        cls,
        contour_mask: np.ndarray,
        source_array: np.ndarray,
        sub_bounds: tuple[int, int, int, int],
        expected_depth: float,
    ) -> np.ndarray | None:
        """Find the contour component with the closest peak depth to expected_depth."""
        expected_depth = float(expected_depth * 100)
        sub_mask = cls.get_subarray(contour_mask, sub_bounds)
        if not np.any(sub_mask):
            return None

        sub_values = cls.get_subarray(source_array, sub_bounds)
        contour_labels, contour_count = label(sub_mask)
        best_component = None
        best_depth_delta = None

        for component_label in range(1, contour_count + 1):
            component_mask = contour_labels == component_label
            if not np.any(component_mask):
                continue

            peak_depth = float(np.max(sub_values[component_mask]))
            depth_delta = abs(peak_depth - expected_depth)

            if round(peak_depth) == round(expected_depth):
                return component_mask

            if best_depth_delta is None or depth_delta < best_depth_delta:
                best_component = component_mask
                best_depth_delta = depth_delta

        return best_component

    def _box_contour(
        self,
        full_array: np.ndarray,
        sub_bounds: tuple[int, int, int, int],
        peak_coords: tuple[int, int],
        data_start_idx: int = 0,
        data_array: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
        """Pixelate the box on the global block grid, padding its rows to whole blocks as the reader does."""
        box = self.get_subarray(full_array, sub_bounds)
        start_row, start_col, end_row, end_col = sub_bounds
        # Without the chunk array, row padding is limited to full_array.
        source, row_offset = (full_array, 0) if data_array is None else (data_array, data_start_idx)
        contour_rows = pixelate_rows_aligned(
            source,
            row_offset + start_row,
            row_offset + end_row,
            self.contour_block_size,
            threshold=self.contour_threshold,
            row_origin=self._row_origin + data_start_idx - row_offset,
        )
        box_contour = self.get_subarray(contour_rows, (0, start_col, contour_rows.shape[0] - 1, end_col))
        local_row = self._index_in_wrapped_interval(peak_coords[0], start_row, end_row, full_array.shape[0])
        local_col = self._index_in_wrapped_interval(peak_coords[1], start_col, end_col, full_array.shape[1])
        local_peak = (local_row, local_col) if local_row is not None and local_col is not None else (-1, -1)
        local_bounds = (0, 0, box.shape[0] - 1, box.shape[1] - 1)
        return box, box_contour, local_bounds, local_peak

    def _extract_feature_component(
        self,
        feature: Any,
        full_array: np.ndarray,
        data_start_idx: int,
        data_array: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
        feature_bounds = self.get_feature_bounds(feature)
        peak = self.get_significant_point(feature)
        peak_box_coords = (peak[0] - data_start_idx, peak[1])

        log_start_idx = max(feature_bounds[0] - data_start_idx, 0)
        log_end_idx = min(feature_bounds[2] - data_start_idx - 1, full_array.shape[0] - 1)
        angle_start_idx = feature_bounds[1]
        angle_end_idx = feature_bounds[3] - 1
        sub_bounds = (log_start_idx, angle_start_idx, log_end_idx, angle_end_idx)

        feature_depth = float(full_array[peak_box_coords])
        anomaly_relative_depth = float(self._value(feature, "anomaly_relative_depth"))
        if not self._at_or_below_depth(feature_depth, anomaly_relative_depth):
            return None, sub_bounds

        box, box_contour, local_bounds, local_peak = self._box_contour(
            full_array, sub_bounds, peak_box_coords, data_start_idx, data_array
        )
        sub_contour_array = self.get_component_mask_from_peak(box_contour, local_bounds, local_peak)
        if sub_contour_array is None:
            sub_contour_array = self.find_contour_component_by_peak_depth_in_bounds(
                box_contour,
                box,
                local_bounds,
                anomaly_relative_depth,
            )
        elif np.any(sub_contour_array):
            contour_peak_value = float(np.max(box[sub_contour_array]))
            peak_value = float(full_array[peak_box_coords])
            if not np.isclose(contour_peak_value, peak_value):
                sub_contour_array = self.find_contour_component_by_peak_depth_in_bounds(
                    box_contour,
                    box,
                    local_bounds,
                    anomaly_relative_depth,
                )
        else:
            return None, sub_bounds

        return sub_contour_array, sub_bounds

    def _get_data_array(self, surface: str | None = None) -> np.ndarray:
        if surface is not None and surface in self.data_by_surface:
            return self.data_by_surface[surface]
        return self.data

    def _build_full_array(
        self,
        data_start: int,
        data_end: int,
        surface: str | None = None,
        data_array: np.ndarray | None = None,
    ) -> np.ndarray:
        """Build the local full-array slice."""
        if data_array is None:
            data_array = self._get_data_array(surface)
        return data_array[data_start : data_end + 1, :]

    def _apply_anomaly_mask(  # noqa: PLR0913, PLR0917
        self,
        anomaly: Any,
        anomaly_bounds: tuple[int, int, int, int],
        full_array: np.ndarray,
        data_start_idx: int,
        mask_array: np.ndarray,
        depth_threshold: float,
        data_array: np.ndarray | None = None,
    ) -> None:
        """Apply a contour mask for a single anomaly if it peaks deeper than the threshold."""
        peak = self.get_significant_point(anomaly)
        peak_box_coords = (peak[0] - data_start_idx, peak[1])

        log_start_idx = max(anomaly_bounds[0] - data_start_idx, 0)
        log_end_idx = min(anomaly_bounds[2] - data_start_idx - 1, full_array.shape[0] - 1)
        angle_start_idx = anomaly_bounds[1]
        angle_end_idx = anomaly_bounds[3] - 1

        sub_bounds = (log_start_idx, angle_start_idx, log_end_idx, angle_end_idx)
        if self._at_or_below_depth(float(full_array[peak_box_coords]), depth_threshold):
            return

        _, box_contour, local_bounds, local_peak = self._box_contour(
            full_array, sub_bounds, peak_box_coords, data_start_idx, data_array
        )
        sub_component = self.get_component_mask_from_peak(box_contour, local_bounds, local_peak)
        if sub_component is None:
            return

        self.set_subarray(mask_array, sub_component, sub_bounds, merge=True)

    @staticmethod
    def _apply_feature_and_nothing_masks(
        full_array: np.ndarray,
        features_mask_array: np.ndarray,
        nothings_mask_array: np.ndarray | None,
        depth_threshold: float,
        feature_boxes_mask: np.ndarray,
    ) -> np.ndarray:
        """Return a zero-initialised array holding only the values selected by a mask.

        Intentionally never copies the whole array. Pixels inside feature contours are kept.
        ``feature_boxes_mask`` marks the boxes of features without a contour; their pixels
        are kept too, except those above depth_threshold.
        """
        masked_array = np.zeros_like(full_array)
        np.copyto(masked_array, full_array, where=features_mask_array)
        fallback_mask = (
            feature_boxes_mask
            & ~features_mask_array
            & ExtractDataPreparer._at_or_below_depth(full_array, depth_threshold)
        )
        np.copyto(masked_array, full_array, where=fallback_mask)
        if nothings_mask_array is not None:
            masked_array[nothings_mask_array] = 0
        return masked_array

    @classmethod
    def _fill_empty_feature_boxes(
        cls,
        masked_array: np.ndarray,
        full_array: np.ndarray,
        feature_regions: list[tuple[tuple[int, int, int, int], float]],
    ) -> None:
        """Fill each all-zero feature box with its raw pixels at or below the feature's relative depth."""
        for sub_bounds, relative_depth in feature_regions:
            if np.any(cls.get_subarray(masked_array, sub_bounds)):
                continue
            raw = cls.get_subarray(full_array, sub_bounds)
            cls.set_subarray(masked_array, np.where(cls._at_or_below_depth(raw, relative_depth), raw, 0), sub_bounds)

    @staticmethod
    def _inclusive_bounds(bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Convert end-exclusive feature bounds to inclusive bounds spanning at least one row and column."""
        row_start, col_start, row_end, col_end = bounds
        inclusive_row_end = max(row_end - 1, row_start)
        # A negative column end wraps to the last column in get_subarray/set_subarray.
        inclusive_col_end = col_start if col_end == col_start else col_end - 1
        return row_start, col_start, inclusive_row_end, inclusive_col_end

    @classmethod
    def _crop_circumferential(
        cls,
        array: np.ndarray,
        bounds: tuple[int, int, int, int],
        angle_span: float,
    ) -> np.ndarray:
        # Equal exclusive start and end columns mean the width wrapped to every column.
        if angle_span < ExtractorConstants.FULL_CIRCLE_DEGREES and bounds[3] != bounds[1]:
            _, col_start, _, col_end = cls._inclusive_bounds(bounds)
            circ_bounds = (0, col_start, array.shape[0] - 1, col_end)
            return cls.get_subarray(array, circ_bounds)
        return array

    @classmethod
    def remove_duplicates(cls, features: Any, nothings: Any, cluster_no: int | None = None) -> Any:
        """Remove NOTH rows that share significant point with feature rows."""
        feature_distance_col = "significant_point_distance"
        feature_angle_col = "significant_point_ccw_angle"
        nothing_distance_col = "significant_point_distance"
        nothing_angle_col = "significant_point_ccw_angle"

        feature_points = {
            (cls._value(feature, feature_distance_col), cls._value(feature, feature_angle_col)) for feature in features
        }
        kept_nothings = [
            nothing
            for nothing in nothings
            if (cls._value(nothing, nothing_distance_col), cls._value(nothing, nothing_angle_col)) not in feature_points
        ]
        removed_count = len(nothings) - len(kept_nothings)
        if removed_count > 0:
            if cluster_no is not None:
                logger.debug(
                    "Removed %d nothings rows identical to features for cluster %s",
                    removed_count,
                    cluster_no,
                )
            else:
                logger.debug("Removed %d nothings rows identical to features", removed_count)

        return kept_nothings

    def _optional_value(self, item: Any, key: str) -> Any:
        try:
            return self._value(item, key)
        except (KeyError, TypeError, IndexError):
            return None

    def prepare_request(  # noqa: PLR0913, PLR0917
        self,
        cluster: Any,
        features: Any,
        nothings: Any,
        prune_nothings_by_overlap: bool = True,
        surface: str | None = None,
        data_array: np.ndarray | None = None,
    ) -> np.ndarray:
        """Prepare a masked request array for a cluster."""
        return self._prepare_masked_region(
            cluster_bounds=self.get_feature_bounds(cluster),
            cluster_depth=float(self._value(cluster, "anomaly_relative_depth")),
            angle_span=float(self._value(cluster, "anomaly_span_angle")),
            features=features,
            nothings=nothings,
            prune_nothings_by_overlap=prune_nothings_by_overlap,
            surface=surface,
            data_array=data_array,
            cluster_no=self._optional_value(cluster, "cluster_no"),
        )

    def _prepare_masked_region(  # noqa: PLR0913
        self,
        *,
        cluster_bounds: tuple[int, int, int, int],
        cluster_depth: float,
        angle_span: float,
        features: Any,
        nothings: Any,
        prune_nothings_by_overlap: bool,
        surface: str | None,
        data_array: np.ndarray | None,
        cluster_no: Any,
    ) -> np.ndarray:
        """Mask features/NOTHs within explicit bounds (end indices exclusive) and return that region."""
        nothing_rows = self.remove_duplicates(features, nothings, cluster_no=cluster_no)

        data_start = cluster_bounds[0]
        data_end = cluster_bounds[2]

        circ_size = len(self.angles)
        nothing_bounds_list = []
        kept_nothing_rows = []

        all_nothing_bounds = [self.get_feature_bounds(nothing) for nothing in nothing_rows]

        for nothing, nothing_bounds in zip(nothing_rows, all_nothing_bounds, strict=True):
            if prune_nothings_by_overlap and not self.bounds_overlap(cluster_bounds, nothing_bounds, circ_size):
                continue

            kept_nothing_rows.append(nothing)
            nothing_bounds_list.append(nothing_bounds)
            data_start = min(data_start, nothing_bounds[0])
            data_end = max(data_end, nothing_bounds[2])

        nothing_rows = kept_nothing_rows

        if data_array is None:
            data_array = self._get_data_array(surface)
        full_array = self._build_full_array(data_start, data_end, surface=surface, data_array=data_array)

        features_mask_array = np.zeros(full_array.shape, dtype=bool)
        nothings_mask_array = np.zeros(full_array.shape, dtype=bool)
        feature_boxes_mask = np.zeros(full_array.shape, dtype=bool)

        cluster_start_rel = cluster_bounds[0] - data_start
        cluster_end_rel = self._inclusive_bounds(cluster_bounds)[2] - data_start

        features_with_contours = 0
        feature_regions = []
        for feature in features:
            sub_contour_array, sub_bounds = self._extract_feature_component(
                feature,
                full_array,
                data_start,
                data_array,
            )
            feature_regions.append((sub_bounds, float(self._value(feature, "anomaly_relative_depth"))))
            if sub_contour_array is None:
                self.set_subarray(feature_boxes_mask, True, sub_bounds, merge=True)
                continue

            features_with_contours += 1
            self.set_subarray(features_mask_array, sub_contour_array, sub_bounds, merge=True)

        logger.debug(
            "prepare_request: found contours for %d/%d features in cluster %s (log distance min %.3f, max %.3f)",
            features_with_contours,
            len(features),
            cluster_no,
            self.logdistance[cluster_bounds[0]],
            self.logdistance[min(cluster_bounds[2], len(self.logdistance)) - 1],
        )

        for nothing, nothing_bounds in zip(nothing_rows, nothing_bounds_list, strict=True):
            self._apply_anomaly_mask(
                nothing,
                nothing_bounds,
                full_array,
                data_start,
                nothings_mask_array,
                cluster_depth,
                data_array,
            )

        masked_array = self._apply_feature_and_nothing_masks(
            full_array,
            features_mask_array,
            nothings_mask_array,
            cluster_depth,
            feature_boxes_mask,
        )
        self._fill_empty_feature_boxes(masked_array, full_array, feature_regions)

        cluster_axial_bounds = (cluster_start_rel, 0, cluster_end_rel, full_array.shape[1] - 1)
        masked_cluster = self.get_subarray(masked_array, cluster_axial_bounds)

        return self._crop_circumferential(masked_cluster, cluster_bounds, angle_span)

    def prepare_request_individual(
        self,
        feature: Any,
        nothings: Any | None = None,
        surface: str | None = None,
        data_array: np.ndarray | None = None,
    ) -> np.ndarray:
        """Prepare a masked request array for a single feature."""
        if surface is None:
            surface = self._optional_value(feature, "affected_surface")
        feature_bounds = self.get_feature_bounds(feature)
        data_start = feature_bounds[0]
        data_end = feature_bounds[2]

        if data_array is None:
            data_array = self._get_data_array(surface)
        full_array = self._build_full_array(data_start, data_end, surface=surface, data_array=data_array)

        features_mask_array = np.zeros(full_array.shape, dtype=bool)

        sub_contour_array, sub_bounds = self._extract_feature_component(
            feature,
            full_array,
            data_start,
            data_array,
        )

        feature_boxes_mask = np.zeros(full_array.shape, dtype=bool)
        if sub_contour_array is not None:
            self.set_subarray(features_mask_array, sub_contour_array, sub_bounds, merge=True)
        else:
            self.set_subarray(feature_boxes_mask, True, sub_bounds, merge=True)

        feature_depth = float(self._value(feature, "anomaly_relative_depth"))
        nothings_mask_array = None
        if nothings is not None:
            nothings_mask_array = np.zeros(full_array.shape, dtype=bool)
            nothing_rows = list(nothings)
            circ_size = len(self.angles)

            for nothing in nothing_rows:
                nothing_bounds = self.get_feature_bounds(nothing)
                if not self.bounds_overlap(feature_bounds, nothing_bounds, circ_size):
                    continue

                self._apply_anomaly_mask(
                    nothing,
                    nothing_bounds,
                    full_array,
                    data_start,
                    nothings_mask_array,
                    feature_depth,
                    data_array,
                )

        masked_array = self._apply_feature_and_nothing_masks(
            full_array,
            features_mask_array,
            nothings_mask_array,
            feature_depth,
            feature_boxes_mask,
        )
        self._fill_empty_feature_boxes(masked_array, full_array, [(sub_bounds, feature_depth)])

        row_start, _, row_end, _ = self._inclusive_bounds(feature_bounds)
        masked_array = masked_array[: row_end - row_start + 1]

        angle_span = float(self._value(feature, "anomaly_span_angle"))
        array = self._crop_circumferential(masked_array, feature_bounds, angle_span)

        return array

    @classmethod
    def _split_anomalies_by_type(cls, anomalies: list[Any]) -> tuple[list[Any], list[Any]]:
        """Split anomalies into feature rows and NOTH rows."""

        def _get_anomaly_type(anomaly: Any) -> str:
            for key in ExtractorConstants.ANOMALY_TYPE_KEYS:
                try:
                    value = cls._value(anomaly, key)
                except KeyError:
                    continue
                return str(value)
            return ""

        nothings = [
            anomaly
            for anomaly in anomalies
            if _get_anomaly_type(anomaly).strip().lower() == ExtractorConstants.NOTHING_TYPE
        ]
        features = [
            anomaly
            for anomaly in anomalies
            if _get_anomaly_type(anomaly).strip().lower() != ExtractorConstants.NOTHING_TYPE
        ]
        return features, nothings

    @classmethod
    def _to_records(cls, rows: list[Any], columns: list[str]) -> list[dict[str, Any]]:
        """Convert anomaly rows/objects into dicts with a stable schema."""
        records = []
        for row in rows:
            record = {}
            for column in columns:
                try:
                    record[column] = cls._value(row, column)
                except KeyError:
                    record[column] = np.nan
            records.append(record)

        return records

    def _filter_surface_anomalies(
        self,
        features: list[Any],
        nothings: list[Any],
        surface_name: str,
        primary_surface: str,
    ) -> tuple[list[Any], list[Any]]:
        # If there is only one surface and it is "profile", return all features and nothings as-is.
        if len(self.data_by_surface) == 1 and surface_name == "profile":
            return features, nothings

        # Helper functions to determine if an anomaly matches the current surface or is considered "nothing" for this surface.
        def _matches_surface(item: Any) -> bool:
            surface = self._optional_value(item, "affected_surface")
            return surface == surface_name or (surface_name == primary_surface and surface not in self.data_by_surface)

        # An anomaly matches the current surface if its affected_surface is the same as the surface_name,
        # or if the surface_name is the primary surface and the anomaly's affected_surface is not present in the data_by_surface.
        def _matches_nothing(item: Any) -> bool:
            surface = self._optional_value(item, "affected_surface")
            return surface in (surface_name, None) or (
                surface_name == primary_surface and surface not in self.data_by_surface
            )

        if surface_name == primary_surface:
            unknown = [
                self._optional_value(f, "affected_surface")
                for f in features
                if self._optional_value(f, "affected_surface") not in self.data_by_surface
            ]
            if unknown:
                logger.warning(
                    "%d anomalies have an unknown or missing affected_surface (%s); routing to primary surface '%s'",
                    len(unknown),
                    sorted({str(s) for s in unknown}),
                    primary_surface,
                )

        return [f for f in features if _matches_surface(f)], [n for n in nothings if _matches_nothing(n)]

    def prune_data(self, anomalies: list[Any]) -> np.ndarray:
        """Prune the profile data in one pass over the full data extent.

        This method separates feature and NOTH anomalies, routes features to their
        corresponding affected_surface data arrays (e.g., wall_external, wall_internal),
        and masks each surface across the whole array before merging with element-wise maximum.
        """
        if len(anomalies) == 0:
            logger.debug("prune_data: no anomalies provided; returning zero output")
            return np.zeros_like(self.data)

        features, nothings = self._split_anomalies_by_type(anomalies)
        logger.debug("prune_data: %d features, %d nothings", len(features), len(nothings))

        frame_columns = [
            "anomaly_log_distance",
            "anomaly_length",
            "anomaly_ccw_angle",
            "anomaly_span_angle",
            "significant_point_distance",
            "significant_point_ccw_angle",
            "tool_signal_angle",
            "anomaly_relative_depth",
            "affected_surface",
        ]

        full_bounds = (0, 0, len(self.logdistance), len(self.angles))

        primary_surface = next(iter(self.data_by_surface))
        combined_extract = np.zeros_like(self.data)

        for surface_name in self.data_by_surface:
            surface_features, surface_nothings = self._filter_surface_anomalies(
                features, nothings, surface_name, primary_surface
            )

            if not surface_features:
                logger.debug("prune_data: no features for surface '%s'", surface_name)
                continue

            feature_records = self._to_records(surface_features, frame_columns)
            nothing_records = self._to_records(surface_nothings, frame_columns)

            depths = [float(record["anomaly_relative_depth"]) for record in feature_records]
            max_feature_depth = float(np.nanmax(depths)) if not np.all(np.isnan(depths)) else 0.0

            surface_extract = self._prepare_masked_region(
                cluster_bounds=full_bounds,
                cluster_depth=max_feature_depth,
                angle_span=ExtractorConstants.FULL_CIRCLE_DEGREES,
                features=feature_records,
                nothings=nothing_records,
                prune_nothings_by_overlap=False,
                surface=surface_name,
                data_array=None,
                cluster_no=f"prune_data_{surface_name}",
            )
            combined_extract = np.maximum(combined_extract, surface_extract)

        return combined_extract

    def prepare_requests_and_write_back(self, anomalies: list[Any]) -> np.ndarray:
        """Prepare individual requests for non-NOTH anomalies and write them back into ``self.data``.

        This method writes data for individual features, removing contributions from NOTH anomalies as
        appropriate. NOTH must match the affected surface of the features it is intended to negate. NOTHs
        that have no surface will be removed from all features.

        Parameters
        ----------
        anomalies
            Mixed list of anomalies containing both feature and NOTH rows/objects.
        """
        logger.debug("prepare_requests_and_write_back: received %d anomalies", len(anomalies))
        features, nothings = self._split_anomalies_by_type(anomalies)
        logger.debug(
            "prepare_requests_and_write_back: %d features, %d nothings",
            len(features),
            len(nothings),
        )

        if len(features) == 0:
            logger.debug("prepare_requests_and_write_back: no feature anomalies found; returning zero output")

        output_array = np.zeros_like(self.data)

        for feature_index, feature in enumerate(features):
            surface = self._optional_value(feature, "affected_surface")
            matching_nothings = (
                [noth for noth in nothings if self._optional_value(noth, "affected_surface") in (surface, None)]
                if nothings
                else None
            )
            prepared_array = self.prepare_request_individual(
                feature,
                matching_nothings,
            )
            feature_bounds = self.get_feature_bounds(feature)
            row_start, col_start, row_end, col_end = self._inclusive_bounds(feature_bounds)

            prepared_nonzero = int(np.count_nonzero(prepared_array))
            prepared_max = float(np.max(prepared_array)) if prepared_array.size > 0 else 0.0
            logger.debug(
                "prepare_requests_and_write_back: feature %d bounds=%s shape=%s nonzero=%d max=%.3f",
                feature_index,
                feature_bounds,
                prepared_array.shape,
                prepared_nonzero,
                prepared_max,
            )

            if prepared_nonzero == 0:
                logger.debug(
                    "prepare_requests_and_write_back: feature %d produced an all-zero prepared array",
                    feature_index,
                )

            if prepared_array.shape[1] == output_array.shape[1]:
                output_array[row_start : row_end + 1, :] = np.maximum(
                    output_array[row_start : row_end + 1, :], prepared_array
                )
                logger.debug(
                    "prepare_requests_and_write_back: feature %d written as full-width rows [%d:%d]",
                    feature_index,
                    row_start,
                    row_end,
                )
            else:
                current_sub = self.get_subarray(output_array, (row_start, col_start, row_end, col_end))
                merged_sub = np.maximum(current_sub, prepared_array)
                self.set_subarray(
                    output_array,
                    merged_sub,
                    (row_start, col_start, row_end, col_end),
                    merge=False,
                )
                logger.debug(
                    "prepare_requests_and_write_back: feature %d written as wrapped subarray with bounds=%s",
                    feature_index,
                    (row_start, col_start, row_end, col_end),
                )

        output_nonzero = int(np.count_nonzero(output_array))
        output_max = float(np.max(output_array)) if output_array.size > 0 else 0.0
        logger.debug(
            "prepare_requests_and_write_back: output summary nonzero=%d max=%.3f shape=%s",
            output_nonzero,
            output_max,
            output_array.shape,
        )

        return output_array
