"""Tests for extract request preparation."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from boxing_artemis.algorithms.extract.constants import ExtractorConstants
from boxing_artemis.algorithms.extract.extract_array import ExtractDataPreparer


def test_extractor_constants_are_importable():
    """The shared constants container should be importable and expose the expected config names."""
    assert hasattr(ExtractorConstants, "DEFAULT_CONTOUR_THRESHOLD")
    assert hasattr(ExtractorConstants, "DEFAULT_CONTOUR_BLOCK_SIZE")
    assert hasattr(ExtractorConstants, "DEFAULT_CONTOUR_SCALE")
    assert hasattr(ExtractorConstants, "AXIAL_SCALING_FACTOR")
    assert hasattr(ExtractorConstants, "FULL_CIRCLE_DEGREES")
    assert hasattr(ExtractorConstants, "NOTHING_TYPE")
    assert hasattr(ExtractorConstants, "ANOMALY_TYPE_KEYS")


def _build_preparer() -> ExtractDataPreparer:
    profile = np.array([[12.0, 2.0], [3.0, 4.0]])
    dataset = xr.Dataset(
        {
            "profile": (("log_distance", "angles"), profile),
            "tool_top": ("log_distance", np.array([0.0, 0.0])),
        },
        coords={
            "log_distance": np.array([0.0, 1.0]),
            "angles": np.array([0.0, 180.0]),
        },
    )
    return ExtractDataPreparer(dataset)


def test_prepare_request_individual_masks_overlapping_nothings(monkeypatch):
    """Overlapping nothings above feature depth are removed from feature mask."""
    preparer = _build_preparer()
    feature = {
        "anomaly_relative_depth": 0.1,
        "anomaly_span_angle": 360.0,
    }
    nothing = SimpleNamespace()

    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 1, 1))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "bounds_overlap", lambda *_args: True)
    monkeypatch.setattr(
        preparer,
        "_extract_feature_component",
        lambda *_args: (np.array([[True]]), (0, 0, 0, 0)),
    )
    monkeypatch.setattr(
        preparer,
        "get_component_mask_from_peak",
        lambda *_args: np.array([[True]]),
    )

    result = preparer.prepare_request_individual(feature, [nothing])

    assert result[0, 0] == 0.0


def test_prepare_request_individual_keeps_feature_when_no_overlap(monkeypatch):
    """Feature mask remains when nothings do not overlap the feature bounds."""
    preparer = _build_preparer()
    feature = {
        "anomaly_relative_depth": 0.1,
        "anomaly_span_angle": 360.0,
    }
    nothing = SimpleNamespace()

    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 1, 1))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "bounds_overlap", lambda *_args: False)
    monkeypatch.setattr(
        preparer,
        "_extract_feature_component",
        lambda *_args: (np.array([[True]]), (0, 0, 0, 0)),
    )

    result = preparer.prepare_request_individual(feature, [nothing])

    assert result[0, 0] == 12.0


def test_prepare_requests_and_write_back_splits_noth_and_updates_feature_rows(monkeypatch):
    """Feature arrays are prepared with nothings list and written into a fresh output array."""
    preparer = _build_preparer()
    original_data = preparer.data.copy()

    feature = SimpleNamespace(Anomaly_Type="Feat")
    nothing = SimpleNamespace(Anomaly_Type="Noth")

    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 2, 2))

    calls: list[list] = []

    def _fake_prepare_request_individual(input_feature, input_nothings):
        calls.append(list(input_nothings))
        assert input_feature is feature
        return np.array([[7.0, 7.0], [8.0, 8.0]])

    monkeypatch.setattr(preparer, "prepare_request_individual", _fake_prepare_request_individual)

    result = preparer.prepare_requests_and_write_back([feature, nothing])

    assert len(calls) == 1
    assert calls[0] == [nothing]
    assert np.array_equal(result[0:2, :], np.array([[7.0, 7.0], [8.0, 8.0]]))
    assert np.array_equal(preparer.data, original_data)


def test_get_log_path_returns_joined_path(tmp_path):
    """get_log_path returns a file path rooted at logging_directory."""
    preparer = _build_preparer()
    preparer.logging_directory = tmp_path

    result = preparer.get_log_path("sample.png")

    assert result == tmp_path / "sample.png"


def test_get_log_path_raises_when_directory_not_configured():
    """get_log_path fails fast when no logging directory is configured."""
    preparer = _build_preparer()

    with pytest.raises(ValueError, match="logging_directory is not configured"):
        preparer.get_log_path("sample.png")


def test_value_reads_dict_and_object_fields():
    """_value should support both mapping keys and object attributes."""

    class Example:
        value = 7

    assert ExtractDataPreparer._value({"value": 3}, "value") == 3
    assert ExtractDataPreparer._value(Example(), "value") == 7

    with pytest.raises(KeyError, match="Missing key 'missing'"):
        ExtractDataPreparer._value(object(), "missing")


def test_wrapped_overlap_and_index_helpers():
    """Wrapped interval helpers should recognize overlap and map wrapped points correctly."""
    assert ExtractDataPreparer._split_wrapped_interval(5, 2, 10) == [(5, 9), (0, 2)]
    assert ExtractDataPreparer._wrapped_overlap(4, 1, 0, 1, 5) is True
    assert ExtractDataPreparer._wrapped_overlap(4, 1, 2, 3, 5) is False
    assert ExtractDataPreparer._index_in_wrapped_interval(0, 2, 0, 5) == 3
    assert ExtractDataPreparer._index_in_wrapped_interval(2, 2, 0, 5) == 0
    assert ExtractDataPreparer._index_in_wrapped_interval(4, 2, 0, 5) == 2


def test_get_component_mask_from_peak_handles_wrapped_sub_bounds():
    """Peak extraction should work when the wrapped bounds cross the angular seam."""
    contour_mask = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 0, 0],
        ],
        dtype=bool,
    )

    result = ExtractDataPreparer.get_component_mask_from_peak(contour_mask, (0, 2, 2, 0), (1, 0))

    assert result is not None
    assert np.array_equal(result, np.array([[0, 0], [1, 1], [0, 0]], dtype=bool))


def test_extract_feature_component_returns_component_for_matching_peak():
    """A valid feature should return the contour component matching the peak and the local bounds."""
    preparer = _build_preparer()
    feature = {"anomaly_relative_depth": 0.1}
    full_array = np.array([[0.0, 10.0], [7.0, 3.0]])
    contour_array = np.array([[False, True], [True, True]], dtype=bool)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 2, 2))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "get_component_mask_from_peak", lambda *_args: np.array([[True, False], [False, False]]))
    monkeypatch.setattr(preparer, "find_contour_component_by_peak_depth_in_bounds", lambda *_args: None)
    monkeypatch.setattr(preparer, "_value", lambda _item, key: 10.0 if key == "anomaly_relative_depth" else None)

    result, bounds = preparer._extract_feature_component(feature, full_array, 0)

    assert result is not None
    assert np.array_equal(result, np.array([[True, False], [False, False]], dtype=bool))
    assert bounds == (0, 0, 1, 1)
    monkeypatch.undo()


def test_extract_feature_component_returns_none_when_peak_exceeds_relative_depth():
    """Features whose peak is deeper than the relative-depth threshold should be rejected."""
    preparer = _build_preparer()
    feature = {"anomaly_relative_depth": 0.05}
    full_array = np.array([[10.0, 1.0], [7.0, 3.0]])

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 2, 2))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "_value", lambda _item, key: 0.05 if key == "anomaly_relative_depth" else None)

    result, bounds = preparer._extract_feature_component(feature, full_array, 0)

    assert result is None
    assert bounds == (0, 0, 1, 1)
    monkeypatch.undo()


# Reported depth of a 29 %wt feature after a float32 round trip.
_FLOAT32_DEPTH_29 = float(np.float32(0.28999999))


def test_extract_feature_component_keeps_contour_when_peak_equals_float32_depth(monkeypatch):
    """A peak equal to the reported depth, which float32 stores just below 29, must still get a contour."""
    preparer = _build_preparer()
    full_array = np.array([[29.0, 1.0], [7.0, 3.0]])
    peak_mask = np.array([[True, False], [False, False]])
    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 2, 2))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "get_component_mask_from_peak", lambda *_args: peak_mask)

    result, _ = preparer._extract_feature_component({"anomaly_relative_depth": _FLOAT32_DEPTH_29}, full_array, 0)

    assert result is not None
    assert np.array_equal(result, peak_mask)


def test_apply_feature_and_nothing_masks_fallback_keeps_pixels_equal_to_float32_depth():
    """Fallback boxes keep pixels at the reported depth even when float32 stores it just below."""
    base = np.array([[29.0, 30.0]])

    fallback = ExtractDataPreparer._apply_feature_and_nothing_masks(
        base,
        np.zeros_like(base, dtype=bool),
        None,
        _FLOAT32_DEPTH_29,
        np.ones_like(base, dtype=bool),
    )

    assert np.array_equal(fallback, np.array([[29.0, 0.0]]))


def test_find_contour_component_by_peak_depth_matches_rounded_float32_depth():
    """A float32 depth just below 29 must match the 29 component, not truncate to 28."""
    contour_mask = np.array([[1, 0, 1]], dtype=bool)
    source_array = np.array([[28.0, 0.0, 29.0]])

    result = ExtractDataPreparer.find_contour_component_by_peak_depth_in_bounds(
        contour_mask, source_array, (0, 0, 0, 2), _FLOAT32_DEPTH_29
    )

    assert np.array_equal(result, np.array([[0, 0, 1]], dtype=bool))


def test_apply_feature_and_nothing_masks_handles_feature_and_nothing_branches():
    """The helper should copy feature values, zero out nothings, and preserve below-threshold fallback values."""
    base = np.array([[1.0, 9.0], [10.0, 3.0]])
    feature_mask = np.array([[True, False], [False, True]], dtype=bool)
    nothing_mask = np.array([[False, True], [False, False]], dtype=bool)

    masked = ExtractDataPreparer._apply_feature_and_nothing_masks(
        base,
        feature_mask,
        nothing_mask,
        0.05,
        np.ones_like(base, dtype=bool),
    )
    assert np.array_equal(masked, np.array([[1.0, 0.0], [0.0, 3.0]], dtype=float))

    fallback = ExtractDataPreparer._apply_feature_and_nothing_masks(
        base,
        np.zeros_like(base, dtype=bool),
        np.array([[False, True], [False, False]], dtype=bool),
        0.05,
        np.ones_like(base, dtype=bool),
    )
    assert np.array_equal(fallback, np.array([[1.0, 0.0], [0.0, 3.0]], dtype=float))


def test_apply_feature_and_nothing_masks_fallback_keeps_only_pixels_inside_feature_boxes():
    """Without contours, pixels outside every feature box must be zero."""
    base = np.array([[1.0, 2.0], [3.0, 4.0]])
    boxes = np.array([[True, False], [False, False]], dtype=bool)

    fallback = ExtractDataPreparer._apply_feature_and_nothing_masks(
        base,
        np.zeros_like(base, dtype=bool),
        None,
        5.0,
        boxes,
    )

    assert np.array_equal(fallback, np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_find_contour_component_by_peak_depth_in_bounds_prefers_expected_peak():
    """The helper should return the contour component that contains the expected peak depth."""
    contour_mask = np.array(
        [
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=bool,
    )
    source_array = np.array(
        [
            [0.0, 1.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    result = ExtractDataPreparer.find_contour_component_by_peak_depth_in_bounds(
        contour_mask,
        source_array,
        (0, 0, 2, 2),
        3.0,
    )

    assert result is not None
    assert np.array_equal(
        result,
        np.array(
            [
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 0],
            ],
            dtype=bool,
        ),
    )


def test_remove_duplicates_drops_nothing_rows_with_matching_significant_points():
    """NOTH rows sharing the same significant point as a feature should be removed."""
    features = [{"significant_point_distance": 10.0, "significant_point_ccw_angle": 45.0}]
    nothings = [
        {"significant_point_distance": 10.0, "significant_point_ccw_angle": 45.0},
        {"significant_point_distance": 20.0, "significant_point_ccw_angle": 90.0},
    ]

    result = ExtractDataPreparer.remove_duplicates(features, nothings)

    assert [row["significant_point_distance"] for row in result] == [20.0]
    assert [row["significant_point_ccw_angle"] for row in result] == [90.0]


def test_crop_circumferential_leaves_full_circle_arrays_untouched():
    """Only partial-circumference arrays should be cropped when angle span is under 360 degrees."""
    full_array = np.arange(12, dtype=float).reshape(3, 4)
    partial = ExtractDataPreparer._crop_circumferential(full_array, (0, 1, 2, 3), 180.0)

    assert partial.shape == (3, 2)
    assert np.array_equal(partial, full_array[:, 1:3])
    assert np.array_equal(
        ExtractDataPreparer._crop_circumferential(full_array, (0, 0, 2, 3), 360.0),
        full_array,
    )


def test_crop_circumferential_treats_end_as_exclusive_and_handles_wrap():
    """Wrapped bounds exclude the end column."""
    full_array = np.arange(12, dtype=float).reshape(3, 4)

    wrapped = ExtractDataPreparer._crop_circumferential(full_array, (0, 3, 2, 1), 180.0)
    assert np.array_equal(wrapped, full_array[:, [3, 0]])

    ending_at_zero = ExtractDataPreparer._crop_circumferential(full_array, (0, 2, 2, 0), 180.0)
    assert np.array_equal(ending_at_zero, full_array[:, 2:4])


def test_crop_circumferential_keeps_all_columns_when_width_wraps_full_circle():
    """A span just under 360 degrees rounds up to every column, so start and exclusive end coincide."""
    array = np.arange(80).reshape(10, 8)
    cropped = ExtractDataPreparer._crop_circumferential(array, (0, 3, 10, 3), 359.0)
    assert cropped.shape == (10, 8)


def test_geometry_helpers_cover_indexing_and_wrapped_subarray_access():
    """Wrapped-index and subarray helpers should handle both continuous and wrapped coordinate ranges."""
    preparer = _build_preparer()

    assert preparer._find_logdistance_index(0.6) == 0
    assert preparer._find_logdistance_index(1.0) == 1
    assert preparer._find_logdistance_index(1.0 - 1e-12) == 1
    assert preparer._find_logdistance_index(-5.0) == 0
    assert preparer._find_logdistance_index(5.0) == 1
    assert preparer._find_angle_index(90.0) == 0
    assert preparer._find_angle_index(270.0) == 1

    assert ExtractDataPreparer.bounds_overlap((0, 4, 1, 1), (0, 0, 1, 2), 5) is True
    assert ExtractDataPreparer.bounds_overlap((0, 0, 1, 1), (0, 2, 1, 3), 5) is False

    array = np.arange(12, dtype=float).reshape(3, 4)
    subarray = ExtractDataPreparer.get_subarray(array, (1, 1, 2, 2))
    assert np.array_equal(subarray, np.array([[5.0, 6.0], [9.0, 10.0]]))

    target = np.zeros_like(array)
    ExtractDataPreparer.set_subarray(target, subarray, (1, 1, 2, 2), merge=False)
    assert np.array_equal(target[1:3, 1:3], subarray)

    wrapped_array = np.arange(9, dtype=int).reshape(3, 3)
    wrapped_view = ExtractDataPreparer.get_subarray(wrapped_array, (2, 2, 0, 0))
    assert np.array_equal(wrapped_view, np.array([[8, 6], [2, 0]], dtype=int))

    target2 = np.zeros((3, 3), dtype=int)
    ExtractDataPreparer.set_subarray(target2, np.array([[9, 8], [7, 6]], dtype=int), (2, 2, 0, 0), merge=False)
    assert np.array_equal(target2, np.array([[6, 0, 7], [0, 0, 0], [8, 0, 9]], dtype=int))

    merged = np.array([[1, 2], [3, 4]], dtype=int)
    ExtractDataPreparer.set_subarray(merged, np.array([[5, 6], [7, 8]], dtype=int), (0, 0, 1, 1), merge=True)
    assert np.array_equal(merged, np.array([[5, 6], [7, 12]], dtype=int))

    assert ExtractDataPreparer._index_in_wrapped_interval(0, 2, 0, 5) == 3
    assert ExtractDataPreparer._index_in_wrapped_interval(3, 2, 0, 5) == 1
    assert ExtractDataPreparer._index_in_wrapped_interval(1, 2, 0, 5) is None


def test_get_wrapped_indices_works_for_wrapped_and_direct_bounds():
    """Shared wrapped index selection should be identical for reads and writes."""
    row_indices, col_indices = ExtractDataPreparer._get_wrapped_indices((3, 4), (2, 2, 0, 0))

    assert np.array_equal(row_indices, np.array([2, 0]))
    assert np.array_equal(col_indices, np.array([2, 3, 0]))

    row_indices, col_indices = ExtractDataPreparer._get_wrapped_indices((3, 4), (1, 1, 2, 2))
    assert np.array_equal(row_indices, np.array([1, 2]))
    assert np.array_equal(col_indices, np.array([1, 2]))


def test_feature_and_mask_helpers_cover_depth_fallback_and_mask_application(monkeypatch):
    """Feature extraction and mask application should handle fallback branches and thresholding."""
    preparer = _build_preparer()

    feature = {
        "anomaly_log_distance": 0.0,
        "anomaly_length": 2000.0,
        "anomaly_ccw_angle": 90.0,
        "anomaly_span_angle": 180.0,
        "significant_point_distance": 0.0,
        "tool_signal_angle": 90.0,
        "anomaly_relative_depth": 0.05,
    }
    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 1, 1))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))

    contour_mask = np.array([[False, True], [True, True]], dtype=bool)
    source_array = np.array([[1.0, 4.0], [3.0, 5.0]])

    monkeypatch.setattr(
        ExtractDataPreparer,
        "get_component_mask_from_peak",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        ExtractDataPreparer,
        "find_contour_component_by_peak_depth_in_bounds",
        lambda *_args, **_kwargs: contour_mask,
    )

    extracted, bounds = preparer._extract_feature_component(feature, source_array, 0)
    assert extracted is not None
    assert bounds == (0, 0, 0, 0)

    feature_depth_rejected = {**feature, "anomaly_relative_depth": -0.01}
    rejected, rejected_bounds = preparer._extract_feature_component(feature_depth_rejected, source_array, 0)
    assert rejected is None
    assert rejected_bounds == (0, 0, 0, 0)

    masked = ExtractDataPreparer._apply_feature_and_nothing_masks(
        np.array([[2.0, 5.0], [7.0, 1.0]]),
        np.zeros((2, 2), dtype=bool),
        np.array([[False, True], [False, False]]),
        0.05,
        np.ones((2, 2), dtype=bool),
    )
    assert np.array_equal(masked, np.array([[2.0, 0.0], [0.0, 1.0]]))


def test_prepare_request_and_prune_data_partition_anomalies_and_masks(monkeypatch):
    """Prepare helpers should split features and NOTH rows and apply masking through the request pipeline."""
    preparer = _build_preparer()

    feature = {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": 0.0,
        "anomaly_length": 2000.0,
        "anomaly_ccw_angle": 90.0,
        "anomaly_span_angle": 180.0,
        "significant_point_distance": 0.0,
        "significant_point_ccw_angle": 0.0,
        "tool_signal_angle": 90.0,
        "anomaly_relative_depth": 0.05,
    }
    nothing = {
        "Anomaly_Type": "Noth",
        "anomaly_log_distance": 0.0,
        "anomaly_length": 1000.0,
        "anomaly_ccw_angle": 90.0,
        "anomaly_span_angle": 180.0,
        "significant_point_distance": 0.0,
        "significant_point_ccw_angle": 0.0,
        "tool_signal_angle": 90.0,
        "anomaly_relative_depth": 0.1,
    }

    assert ExtractDataPreparer._split_anomalies_by_type([feature, nothing]) == ([feature], [nothing])

    features_df = [feature]
    nothings_df = [nothing]

    monkeypatch.setattr(preparer, "remove_duplicates", lambda _f, n, cluster_no=None: n)
    monkeypatch.setattr(preparer, "get_feature_bounds", lambda _item: (0, 0, 1, 1))
    monkeypatch.setattr(preparer, "get_significant_point", lambda _item: (0, 0))
    monkeypatch.setattr(preparer, "bounds_overlap", lambda *_args: True)
    monkeypatch.setattr(
        preparer,
        "_extract_feature_component",
        lambda *_args: (np.array([[True]], dtype=bool), (0, 0, 0, 0)),
    )
    monkeypatch.setattr(preparer, "get_component_mask_from_peak", lambda *_args: np.array([[True]], dtype=bool))
    monkeypatch.setattr(preparer, "_apply_feature_and_nothing_masks", lambda *_args: np.array([[12.0, 4.0], [3.0, 1.0]]))
    monkeypatch.setattr(preparer, "_crop_circumferential", lambda array, _bounds, _span: array)

    cluster = {
        "cluster_no": 7,
        "anomaly_log_distance": 0.0,
        "anomaly_length": 2000.0,
        "anomaly_ccw_angle": 0.0,
        "anomaly_span_angle": 360.0,
        "significant_point_distance": 0.0,
        "significant_point_ccw_angle": 0.0,
        "tool_signal_angle": 0.0,
        "anomaly_relative_depth": 0.05,
    }

    prepared = preparer.prepare_request(cluster, features_df, nothings_df)
    assert prepared.ndim == 2
    assert prepared[0, 0] == 12.0

    prune_output = preparer.prune_data([feature, nothing])
    assert prune_output.ndim == 2
    assert prune_output.shape[0] >= 1


def test_prune_data_with_multi_surface_dataset():
    """prune_data routes features to their corresponding affected_surface arrays and merges outputs."""
    ext_array = np.zeros((4, 4))
    ext_array[0:2, 0:2] = 30.0

    int_array = np.zeros((4, 4))
    int_array[2:4, 2:4] = 50.0

    dataset = xr.Dataset(
        {
            "wall_external": (("log_distance", "angles"), ext_array),
            "wall_internal": (("log_distance", "angles"), int_array),
            "tool_top": ("log_distance", np.zeros(4)),
        },
        coords={
            "log_distance": np.array([0.0, 1.0, 2.0, 3.0]),
            "angles": np.array([0.0, 90.0, 180.0, 270.0]),
        },
    )
    preparer = ExtractDataPreparer(dataset, contour_threshold=10.0, contour_block_size=(1, 1))

    ext_feature = {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": 0.0,
        "anomaly_length": 1000.0,
        "anomaly_ccw_angle": 0.0,
        "anomaly_span_angle": 90.0,
        "significant_point_distance": 0.0,
        "significant_point_ccw_angle": 0.0,
        "tool_signal_angle": 0.0,
        "anomaly_relative_depth": 0.35,
        "affected_surface": "wall_external",
    }
    int_feature = {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": 2.0,
        "anomaly_length": 1000.0,
        "anomaly_ccw_angle": 180.0,
        "anomaly_span_angle": 90.0,
        "significant_point_distance": 2.0,
        "significant_point_ccw_angle": 180.0,
        "tool_signal_angle": 180.0,
        "anomaly_relative_depth": 0.55,
        "affected_surface": "wall_internal",
    }

    result = preparer.prune_data([ext_feature, int_feature])

    assert result.shape == (4, 4)
    assert result[0, 0] == 30.0
    assert result[2, 2] == 50.0
    assert result[0, 2] == 0.0
    assert result[2, 0] == 0.0


def test_initialization_validates_dataset_dimensions_and_lengths():
    """Constructor guard clauses should reject invalid array dimensions and mismatched metadata lengths."""
    base_profile = np.array([[1.0, 2.0], [3.0, 4.0]])

    class DummyDataset(dict):
        def __getattr__(self, item):
            try:
                return self[item]
            except KeyError as exc:
                raise AttributeError(item) from exc

    invalid_data = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.ones((2, 2, 1))),
            "log_distance": SimpleNamespace(data=np.array([0.0, 1.0])),
            "angles": SimpleNamespace(data=np.array([0.0, 180.0])),
            "tool_top": SimpleNamespace(data=np.array([0.0, 0.0])),
        }
    )
    with pytest.raises(ValueError, match="data must be a 2D array"):
        ExtractDataPreparer(invalid_data)

    invalid_dist = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.array([[1.0, 2.0], [3.0, 4.0]])),
            "log_distance": SimpleNamespace(data=np.ones((2, 1))),
            "angles": SimpleNamespace(data=np.array([0.0, 180.0])),
            "tool_top": SimpleNamespace(data=np.array([0.0, 0.0])),
        }
    )
    with pytest.raises(ValueError, match="logdistance must be a 1D array"):
        ExtractDataPreparer(invalid_dist)

    invalid_angles = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.array([[1.0, 2.0], [3.0, 4.0]])),
            "log_distance": SimpleNamespace(data=np.array([0.0, 1.0])),
            "angles": SimpleNamespace(data=np.ones((2, 1))),
            "tool_top": SimpleNamespace(data=np.array([0.0, 0.0])),
        }
    )
    with pytest.raises(ValueError, match="angles must be a 1D array"):
        ExtractDataPreparer(invalid_angles)

    mismatched_rows = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.ones((3, 2))),
            "log_distance": SimpleNamespace(data=np.array([0.0, 1.0])),
            "angles": SimpleNamespace(data=np.array([0.0, 180.0])),
            "tool_top": SimpleNamespace(data=np.array([0.0, 0.0])),
        }
    )
    with pytest.raises(ValueError, match="row count must match logdistance length"):
        ExtractDataPreparer(mismatched_rows)

    mismatched_cols = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.ones((2, 3))),
            "log_distance": SimpleNamespace(data=np.array([0.0, 1.0])),
            "angles": SimpleNamespace(data=np.array([0.0, 180.0])),
            "tool_top": SimpleNamespace(data=np.array([0.0, 0.0])),
        }
    )
    with pytest.raises(ValueError, match="column count must match angles length"):
        ExtractDataPreparer(mismatched_cols)

    invalid_top = DummyDataset(
        {
            "profile": SimpleNamespace(data=np.array([[1.0, 2.0], [3.0, 4.0]])),
            "log_distance": SimpleNamespace(data=np.array([0.0, 1.0])),
            "angles": SimpleNamespace(data=np.array([0.0, 180.0])),
            "tool_top": SimpleNamespace(data=np.array([0.0])),
        }
    )
    with pytest.raises(ValueError, match="top length must match logdistance length"):
        ExtractDataPreparer(invalid_top)


def test_split_anomalies_by_type_handles_case_variants_and_missing_types():
    """Anomaly classification should accept multiple type-field names and treat missing labels as features."""
    anomalies = [
        {"type": "Noth"},
        {"Type": "Feat"},
        {"type_name": "noth"},
        {"Anomaly_Type": "feature"},
        {"not_a_type": "x"},
    ]

    features, nothings = ExtractDataPreparer._split_anomalies_by_type(anomalies)

    assert len(features) == 3
    assert len(nothings) == 2
    assert {item["type"] for item in nothings if "type" in item} == {"Noth"}
    assert {item["Type"] for item in features if "Type" in item} == {"Feat"}


def test_remove_duplicates_logs_cluster_no_when_duplicates_are_found(caplog):
    """Duplicate removal should log the cluster number when a matching NOTHING row gets pruned."""
    features = [{"significant_point_distance": 10.0, "significant_point_ccw_angle": 45.0}]
    nothings = [
        {"significant_point_distance": 10.0, "significant_point_ccw_angle": 45.0},
        {"significant_point_distance": 20.0, "significant_point_ccw_angle": 90.0},
    ]

    with caplog.at_level(logging.DEBUG):
        result = ExtractDataPreparer.remove_duplicates(features, nothings, cluster_no=7)

    assert [row["significant_point_distance"] for row in result] == [20.0]
    assert "Removed 1 nothings rows identical to features for cluster 7" in caplog.text


def test_record_conversion_and_empty_write_back_case():
    """Record conversion should handle empty rows, missing keys, and the zero-feature write-back branch."""
    preparer = _build_preparer()

    assert ExtractDataPreparer._to_records([], ["value"]) == []

    rows = [{"value": 3}, {"other": 9}]
    converted = ExtractDataPreparer._to_records(rows, ["value"])
    assert converted[0]["value"] == 3
    assert np.isnan(converted[1]["value"])

    output = preparer.prepare_requests_and_write_back([])
    assert output.shape == preparer.data.shape
    assert np.count_nonzero(output) == 0


# --- End-to-end cluster extraction scenario -------------------------------------------------------
# Grid: 30 axial rows (1 m apart) x 36 circumferential columns (10 degrees apart), tool_top = 0.
_GRID_ROWS = 30
_GRID_COLS = 36
_ANGLE_STEP = 10.0
_THRESHOLD = 10.0
_EXT_BACKGROUND = 5.0
_INT_BACKGROUND = 4.0
_CROSS_SURFACE_IN_INT = 99.0
_CROSS_SURFACE_IN_EXT = 88.0
_EXT_DECOY_IN_CLUSTER = 80.0
_INT_DECOY_IN_CLUSTER = 75.0
_DECOY_OUTSIDE_CLUSTER = 90.0

# Each feature: surface, half-open box (row_start, row_end, col_start, col_end), single 4-connected blob.
_SCENARIO_FEATURES = {
    "ext_a": {
        "surface": "wall_external",
        "box": (6, 10, 6, 10),
        "blob": {(7, 7): 20.0, (7, 8): 30.0, (8, 7): 25.0, (8, 8): 45.0, (9, 8): 15.0},
    },
    "ext_b": {
        "surface": "wall_external",
        "box": (15, 20, 15, 20),
        "blob": {(16, 17): 22.0, (17, 16): 18.0, (17, 17): 50.0, (17, 18): 33.0, (18, 17): 27.0},
    },
    "int_c": {
        "surface": "wall_internal",
        "box": (6, 10, 15, 20),
        "blob": {(7, 16): 35.0, (7, 17): 70.0, (7, 18): 40.0, (8, 17): 28.0},
    },
    "int_d": {
        "surface": "wall_internal",
        "box": (15, 20, 6, 10),
        "blob": {(16, 7): 12.0, (17, 7): 55.0, (18, 7): 31.0, (18, 8): 19.0},
    },
}
_CLUSTER_BOX = (5, 25, 5, 25)


def _box_anomaly(box: tuple[int, int, int, int], peak: tuple[int, int], depth: float, surface: str | None) -> dict:
    row_start, row_end, col_start, col_end = box
    return {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": float(row_start),
        "anomaly_length": (row_end - row_start) * 1000.0,
        "anomaly_ccw_angle": col_start * _ANGLE_STEP,
        "anomaly_span_angle": (col_end - col_start) * _ANGLE_STEP,
        "significant_point_distance": float(peak[0]),
        "significant_point_ccw_angle": peak[1] * _ANGLE_STEP,
        "tool_signal_angle": peak[1] * _ANGLE_STEP,
        "anomaly_relative_depth": depth,
        "affected_surface": surface,
    }


def _scenario_feature_anomaly(name: str) -> dict:
    spec = _SCENARIO_FEATURES[name]
    peak, depth = max(spec["blob"].items(), key=lambda item: item[1])
    return _box_anomaly(spec["box"], peak, depth / 100, spec["surface"])


def _build_scenario_arrays() -> dict[str, np.ndarray]:
    ext = np.full((_GRID_ROWS, _GRID_COLS), _EXT_BACKGROUND)
    internal = np.full((_GRID_ROWS, _GRID_COLS), _INT_BACKGROUND)
    arrays = {"wall_external": ext, "wall_internal": internal}

    for spec in _SCENARIO_FEATURES.values():
        own = arrays[spec["surface"]]
        other_is_int = spec["surface"] == "wall_external"
        other = internal if other_is_int else ext
        for pixel, value in spec["blob"].items():
            own[pixel] = value
            # Same pixels on the other surface hold a distinctive value to catch wrong-array reads.
            other[pixel] = _CROSS_SURFACE_IN_INT if other_is_int else _CROSS_SURFACE_IN_EXT

    # Above-threshold blobs inside the cluster but outside every feature box.
    ext[11:14, 11:14] = _EXT_DECOY_IN_CLUSTER
    internal[11:14, 21:24] = _INT_DECOY_IN_CLUSTER
    # Above-threshold blobs outside the cluster entirely.
    ext[1:3, 1:3] = _DECOY_OUTSIDE_CLUSTER
    internal[26:29, 30:33] = _DECOY_OUTSIDE_CLUSTER
    return arrays


def _build_scenario_preparer(arrays: dict[str, np.ndarray]) -> ExtractDataPreparer:
    dims = ("log_distance", "angles")
    dataset = xr.Dataset(
        {
            "wall_external": (dims, arrays["wall_external"]),
            "wall_internal": (dims, arrays["wall_internal"]),
            "tool_top": ("log_distance", np.zeros(_GRID_ROWS)),
        },
        coords={
            "log_distance": np.arange(_GRID_ROWS, dtype=float),
            "angles": np.arange(_GRID_COLS, dtype=float) * _ANGLE_STEP,
        },
    )
    return ExtractDataPreparer(dataset, contour_threshold=_THRESHOLD, contour_block_size=(1, 1))


def _expected_extract(arrays: dict[str, np.ndarray], feature_names: list[str]) -> np.ndarray:
    expected = np.zeros((_GRID_ROWS, _GRID_COLS))
    for name in feature_names:
        spec = _SCENARIO_FEATURES[name]
        for pixel in spec["blob"]:
            expected[pixel] = arrays[spec["surface"]][pixel]
    return expected


def _feature_box_mask(feature_names: list[str]) -> np.ndarray:
    mask = np.zeros((_GRID_ROWS, _GRID_COLS), dtype=bool)
    for name in feature_names:
        row_start, row_end, col_start, col_end = _SCENARIO_FEATURES[name]["box"]
        mask[row_start:row_end, col_start:col_end] = True
    return mask


@pytest.mark.parametrize(
    ("surface", "feature_names"),
    [
        ("wall_external", ["ext_a", "ext_b"]),
        ("wall_internal", ["int_c", "int_d"]),
    ],
)
def test_prepare_request_cluster_extracts_only_feature_contours_from_matching_surface(surface, feature_names):
    """A cluster extract holds exactly the feature contours, read from the requested surface only."""
    arrays = _build_scenario_arrays()
    preparer = _build_scenario_preparer(arrays)

    cluster = _box_anomaly(_CLUSTER_BOX, peak=(15, 15), depth=0.7, surface=None)
    cluster["cluster_no"] = 1
    features_df = [_scenario_feature_anomaly(name) for name in feature_names]
    nothings_df = []

    result = preparer.prepare_request(cluster, features_df, nothings_df, surface=surface)

    row_start, col_start, row_end, col_end = preparer.get_feature_bounds(cluster)
    window = (slice(row_start, row_end), slice(col_start, col_end))
    expected = _expected_extract(arrays, feature_names)[window]
    box_mask = _feature_box_mask(feature_names)[window]

    assert result.shape == expected.shape
    # Nothing outside the feature boxes, including cluster-only area.
    assert not np.any(result[~box_mask])
    # Below-threshold box pixels and other-surface/decoy values must not leak in.
    assert set(np.unique(result[result != 0])) == {
        value for name in feature_names for value in _SCENARIO_FEATURES[name]["blob"].values()
    }
    np.testing.assert_array_equal(result, expected)


def test_prune_data_mixed_surface_cluster_routes_each_feature_to_its_own_array():
    """Mixed internal/external features each take only their own contour from their own surface array."""
    arrays = _build_scenario_arrays()
    preparer = _build_scenario_preparer(arrays)
    feature_names = list(_SCENARIO_FEATURES)

    result = preparer.prune_data([_scenario_feature_anomaly(name) for name in feature_names])

    expected = _expected_extract(arrays, feature_names)
    assert result.shape == (_GRID_ROWS, _GRID_COLS)
    assert not np.any(result[~_feature_box_mask(feature_names)])
    for leaked in (_CROSS_SURFACE_IN_INT, _CROSS_SURFACE_IN_EXT, _EXT_DECOY_IN_CLUSTER, _INT_DECOY_IN_CLUSTER):
        assert leaked not in result
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name", list(_SCENARIO_FEATURES))
def test_prepare_request_individual_returns_exactly_the_feature_box(name):
    """An individual request is sized to the feature box and holds only its contour from its own surface."""
    arrays = _build_scenario_arrays()
    preparer = _build_scenario_preparer(arrays)
    row_start, row_end, col_start, col_end = _SCENARIO_FEATURES[name]["box"]

    result = preparer.prepare_request_individual(_scenario_feature_anomaly(name))

    expected = _expected_extract(arrays, [name])[row_start:row_end, col_start:col_end]
    np.testing.assert_array_equal(result, expected)


def test_prepare_requests_and_write_back_mixed_surfaces_writes_only_feature_contours():
    """Write-back places each feature contour at its own box position with no spill into neighbouring pixels."""
    arrays = _build_scenario_arrays()
    preparer = _build_scenario_preparer(arrays)
    feature_names = list(_SCENARIO_FEATURES)

    result = preparer.prepare_requests_and_write_back([_scenario_feature_anomaly(name) for name in feature_names])

    np.testing.assert_array_equal(result, _expected_extract(arrays, feature_names))


def test_prepare_requests_and_write_back_handles_wrapped_feature():
    """A feature crossing 0 degrees is written back to both sides of the seam and nowhere else."""
    arrays = _build_scenario_arrays()
    ext = arrays["wall_external"]
    blob = {(22, 35): 26.0, (22, 0): 60.0, (23, 0): 21.0}
    for pixel, value in blob.items():
        ext[pixel] = value
    preparer = _build_scenario_preparer(arrays)

    # Columns 34, 35, 0, 1 (340 degrees spanning 40).
    feature = _box_anomaly((21, 25, 34, 38), peak=(22, 0), depth=0.6, surface="wall_external")

    result = preparer.prepare_requests_and_write_back([feature])

    expected = np.zeros_like(result)
    for pixel, value in blob.items():
        expected[pixel] = value
    np.testing.assert_array_equal(result, expected)


# 1 mm x 1 mm pixels: 1 mm axial sample spacing, 360 sensors around a 360 mm circumference.
_MM_GRID_ROWS = 200
_MM_CIRCUMFERENCE = 360


@pytest.mark.parametrize(
    ("start_mm", "length_mm", "start_angle", "width_mm"),
    [
        (50, 12, 30.0, 7),
        (100, 1, 200.0, 1),
        (100, 75, 90.0, 120),
        (10, 40, 350.0, 25),  # crosses 0 degrees
    ],
)
def test_extracted_array_size_matches_feature_length_and_width_in_mm(start_mm, length_mm, start_angle, width_mm):
    """With 1 mm pixels, the extract is length_mm rows by width_mm columns for single and cluster requests."""
    degrees_per_mm = 360.0 / _MM_CIRCUMFERENCE
    data = np.zeros((_MM_GRID_ROWS, _MM_CIRCUMFERENCE))
    peak_col = round(start_angle / degrees_per_mm)
    data[start_mm, peak_col] = 30.0
    dataset = xr.Dataset(
        {
            "wall_external": (("log_distance", "angles"), data),
            "tool_top": ("log_distance", np.zeros(_MM_GRID_ROWS)),
        },
        coords={
            "log_distance": np.arange(_MM_GRID_ROWS) / 1000.0,
            "angles": np.arange(_MM_CIRCUMFERENCE) * degrees_per_mm,
        },
    )
    preparer = ExtractDataPreparer(dataset, contour_threshold=_THRESHOLD, contour_block_size=(1, 1))

    feature = {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": start_mm / 1000.0,
        "anomaly_length": float(length_mm),
        "anomaly_ccw_angle": start_angle,
        "anomaly_span_angle": width_mm * degrees_per_mm,
        "significant_point_distance": start_mm / 1000.0,
        "significant_point_ccw_angle": start_angle,
        "tool_signal_angle": start_angle,
        "anomaly_relative_depth": 0.3,
        "affected_surface": "wall_external",
    }
    features_df = [feature]
    nothings_df = []

    individual = preparer.prepare_request_individual(feature)
    cluster = preparer.prepare_request(feature, features_df, nothings_df, surface="wall_external")

    assert individual.shape == (length_mm, width_mm)
    assert cluster.shape == (length_mm, width_mm)
    assert individual[0, 0] == 30.0


@pytest.mark.parametrize(
    ("start_angle", "width_mm", "expected_columns"),
    [
        (30.0, 7.005, 7),  # within tolerance of a whole pixel
        (30.0, 7.2, 8),
        (30.0, 7.5, 8),
        (30.6, 7.8, 8),
        (350.0, 12.3, 13),  # crosses 0 degrees
    ],
)
def test_extracted_array_rounds_fractional_width_up_like_the_reader(start_angle, width_mm, expected_columns):
    """A fractional width in mm covers ceil(width) columns from the nearest start column."""
    degrees_per_mm = 360.0 / _MM_CIRCUMFERENCE
    start_mm = 50
    start_col = round(start_angle / degrees_per_mm)
    data = np.zeros((_MM_GRID_ROWS, _MM_CIRCUMFERENCE))
    data[start_mm, start_col] = 30.0
    dataset = xr.Dataset(
        {
            "wall_external": (("log_distance", "angles"), data),
            "tool_top": ("log_distance", np.zeros(_MM_GRID_ROWS)),
        },
        coords={
            "log_distance": np.arange(_MM_GRID_ROWS) / 1000.0,
            "angles": np.arange(_MM_CIRCUMFERENCE) * degrees_per_mm,
        },
    )
    preparer = ExtractDataPreparer(dataset, contour_threshold=_THRESHOLD, contour_block_size=(1, 1))
    feature = {
        "Anomaly_Type": "Feat",
        "anomaly_log_distance": start_mm / 1000.0,
        "anomaly_length": 10.0,
        "anomaly_ccw_angle": start_angle,
        "anomaly_span_angle": width_mm * degrees_per_mm,
        "significant_point_distance": start_mm / 1000.0,
        "significant_point_ccw_angle": start_angle,
        "tool_signal_angle": start_angle,
        "anomaly_relative_depth": 0.3,
        "affected_surface": "wall_external",
    }

    individual = preparer.prepare_request_individual(feature)
    cluster = preparer.prepare_request(feature, [feature], [], surface="wall_external")

    assert individual.shape == (10, expected_columns)
    assert cluster.shape == (10, expected_columns)
    assert preparer.get_feature_bounds(feature)[1] == start_col


@pytest.mark.parametrize(
    ("start_m", "length_mm", "expected_rows"),
    [
        (0.050, 33.6, 33),
        (0.0507, 33.6, 33),  # off-grid start would otherwise span 34 samples
        (0.050, 33.999, 34),  # within tolerance of a whole pixel
        (0.050, 33.98, 33),
    ],
)
def test_extracted_array_rounds_fractional_length_down_like_the_reader(start_m, length_mm, expected_rows):
    """A fractional length in mm covers floor(length) rows, never more than the feature length."""
    dataset = xr.Dataset(
        {
            "wall_external": (("log_distance", "angles"), np.zeros((_MM_GRID_ROWS, _MM_CIRCUMFERENCE))),
            "tool_top": ("log_distance", np.zeros(_MM_GRID_ROWS)),
        },
        coords={
            "log_distance": np.arange(_MM_GRID_ROWS) / 1000.0,
            "angles": np.arange(_MM_CIRCUMFERENCE) * (360.0 / _MM_CIRCUMFERENCE),
        },
    )
    preparer = ExtractDataPreparer(dataset, contour_threshold=_THRESHOLD, contour_block_size=(1, 1))
    feature = {
        "anomaly_log_distance": start_m,
        "anomaly_length": length_mm,
        "anomaly_ccw_angle": 30.0,
        "anomaly_span_angle": 10.0,
        "significant_point_distance": start_m,
    }

    row_start, _, row_end, _ = preparer.get_feature_bounds(feature)

    assert row_end - row_start == expected_rows
