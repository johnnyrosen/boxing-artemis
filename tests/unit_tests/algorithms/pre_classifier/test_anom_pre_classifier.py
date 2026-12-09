"""Unit tests for the pre-classifier pipeline."""

import uuid

import ropc

from boxing_artemis.algorithms.pre_classifier import (
    PreClassification,
    run_pre_classifier_by_clustering,
    run_pre_classifier_by_overlap,
)
from boxing_artemis.algorithms.pre_classifier.anom_pre_classifier import _bucket_boxes_by_segment, _clean_cluster_type
from boxing_artemis.utils.coordinates import PipeCoordinates


def _make_anomaly(
    distance: float,
    angle: float,
    length: float,
    width: float,
    type_name: str = "MELO-CORR",
    comment: str = "",
    affected_surface: int | None = None,
    anomaly_id: str | None = None,
) -> ropc.rpc.MflAnomaly:
    """Create a minimal MflAnomaly for testing, with a unique anomaly_id by default."""
    anomaly = ropc.rpc.MflAnomaly()
    anomaly.sp_anomaly.anomaly_id = anomaly_id if anomaly_id is not None else str(uuid.uuid4())
    anomaly.sp_anomaly.sp_distance = distance
    anomaly.sp_anomaly.sp_angle = angle
    anomaly.sp_anomaly.sp_depth = 10.0
    anomaly.sp_anomaly.type_name = type_name
    anomaly.sp_anomaly.comment = comment
    anomaly.sp_anomaly.tool_sig_pos = 0.0
    anomaly.sp_anomaly.affected_surface = affected_surface
    anomaly.sp_anomaly.rectangle.distances.lower = distance - length / 2
    anomaly.sp_anomaly.rectangle.distances.upper = distance + length / 2
    anomaly.sp_anomaly.rectangle.angles.lower = angle - width / 2
    anomaly.sp_anomaly.rectangle.angles.upper = angle + width / 2
    return anomaly


# ---------------------------------------------------------------------------
# run_pre_classifier_by_overlap
# ---------------------------------------------------------------------------


def test_overlapping_mfl_anomaly_propagates_type_to_classification():
    """A fusion box whose bounding box overlaps an MFL box must appear in the result with that MFL box's type."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-CORR")]
    fusion = _make_anomaly(10.0, 90.0, 0.15, 4.0)

    result = run_pre_classifier_by_overlap(mfl_anomalies, [fusion], weld_segments=[])

    assert result[fusion.sp_anomaly.anomaly_id] == PreClassification(pc_type="MELO-CORR", pc_aff_sur=None)


def test_fusion_anomaly_with_no_overlap_is_absent_from_result():
    """A fusion box with no overlapping MFL box must not appear in the result dict."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-CORR")]
    fusion = _make_anomaly(500.0, 180.0, 0.15, 4.0, comment="original")

    result = run_pre_classifier_by_overlap(mfl_anomalies, [fusion], weld_segments=[])

    assert fusion.sp_anomaly.anomaly_id not in result
    # The original anomaly object itself must be untouched.
    assert fusion.sp_anomaly.comment == "original"


def test_multiple_overlapping_mfl_anomalies_combine_types_and_affected_surfaces():
    """When multiple MFL boxes overlap one fusion box, all their types and AFF_SUR values must be combined."""
    mfl_anomalies = [
        _make_anomaly(9.9, 90.0, 1.0, 10.0, type_name="MELO-CORR", affected_surface=1),
        _make_anomaly(10.1, 90.0, 1.0, 10.0, type_name="MELO-MIFE", affected_surface=2),
    ]
    fusion = _make_anomaly(10.0, 90.0, 0.5, 8.0)

    result = run_pre_classifier_by_overlap(mfl_anomalies, [fusion], weld_segments=[])

    assert result[fusion.sp_anomaly.anomaly_id] == PreClassification(pc_type="MELO-CORR;MELO-MIFE", pc_aff_sur="1;2")


def test_overlap_matching_does_not_filter_by_type():
    """run_pre_classifier_by_overlap must not filter NOTH/MELO-NOTC internally -- filtering is the caller's job."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="NOTH")]
    fusion = _make_anomaly(10.0, 90.0, 0.15, 4.0)

    result = run_pre_classifier_by_overlap(mfl_anomalies, [fusion], weld_segments=[])

    assert result[fusion.sp_anomaly.anomaly_id].pc_type == "NOTH"


def test_run_pre_classifier_by_overlap_returns_empty_dict_for_no_input():
    """run_pre_classifier_by_overlap must return an empty dict for empty input lists."""
    result = run_pre_classifier_by_overlap([], [], weld_segments=[])

    assert result == {}


def test_overlapping_boxes_in_different_segments_do_not_match():
    """
    An MFL box and a fusion box that geometrically overlap must NOT be matched if their
    sp_distance points fall in different weld segments.
    """
    weld_segments = [(0.0, 100.0), (100.0, 200.0)]
    mfl_anomalies = [_make_anomaly(95.0, 90.0, 12.0, 10.0, type_name="MELO-CORR")]
    fusion = _make_anomaly(105.0, 90.0, 20.0, 6.0)

    result = run_pre_classifier_by_overlap(mfl_anomalies, [fusion], weld_segments=weld_segments)

    assert fusion.sp_anomaly.anomaly_id not in result


# ---------------------------------------------------------------------------
# run_pre_classifier_by_clustering
# ---------------------------------------------------------------------------


def test_clustering_fusion_box_receives_cluster_type():
    """A fusion box spatially inside a cluster's bounding box must appear in the result with that type."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-CORR")]
    fusion = _make_anomaly(10.0, 90.0, 0.15, 4.0)

    result = run_pre_classifier_by_clustering(mfl_anomalies, [fusion], outer_diameter_m=0.4064, weld_segments=[])

    assert result.fusion_classifications[fusion.sp_anomaly.anomaly_id].pc_type == "MELO-CORR"


def test_clustering_returns_cluster_boxes():
    """run_pre_classifier_by_clustering must return the cluster boxes alongside the classifications."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-CORR")]

    result = run_pre_classifier_by_clustering(mfl_anomalies, [], outer_diameter_m=0.4064, weld_segments=[])

    assert len(result.cluster_boxes) == 1
    assert result.cluster_boxes[0].type_name == "MELO-CORR"


def test_clustering_empty_typed_clusters_are_dropped():
    """A cluster whose type reduces to an empty string after MELO-NOTC stripping must be discarded entirely."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-NOTC")]
    fusion = _make_anomaly(10.0, 90.0, 0.15, 4.0)

    result = run_pre_classifier_by_clustering(mfl_anomalies, [fusion], outer_diameter_m=0.4064, weld_segments=[])

    assert result.cluster_boxes == []
    assert fusion.sp_anomaly.anomaly_id not in result.fusion_classifications


def test_clustering_fusion_box_with_no_matching_cluster_is_absent():
    """A fusion box far from all clusters must not appear in the classifications dict."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="MELO-CORR")]
    fusion = _make_anomaly(500.0, 180.0, 0.15, 4.0, comment="original")

    result = run_pre_classifier_by_clustering(mfl_anomalies, [fusion], outer_diameter_m=0.4064, weld_segments=[])

    assert fusion.sp_anomaly.anomaly_id not in result.fusion_classifications
    assert fusion.sp_anomaly.comment == "original"


def test_clustering_does_not_filter_by_type():
    """run_pre_classifier_by_clustering must not filter NOTH internally -- filtering is the caller's job."""
    mfl_anomalies = [_make_anomaly(10.0, 90.0, 0.2, 5.0, type_name="NOTH")]
    fusion = _make_anomaly(10.0, 90.0, 0.15, 4.0)

    result = run_pre_classifier_by_clustering(mfl_anomalies, [fusion], outer_diameter_m=0.4064, weld_segments=[])

    assert result.fusion_classifications[fusion.sp_anomaly.anomaly_id].pc_type == "NOTH"


def test_clean_cluster_type_strips_melo_notc():
    """_clean_cluster_type must strip MELO-NOTC and surrounding punctuation."""
    assert _clean_cluster_type("MELO-NOTC;MELO-CORR") == "MELO-CORR"
    assert _clean_cluster_type("MELO-NOTC") == ""
    assert _clean_cluster_type("MELO-CORR") == "MELO-CORR"


# ---------------------------------------------------------------------------
# _bucket_boxes_by_segment tests
# ---------------------------------------------------------------------------


def _make_box(sp_distance: float) -> PipeCoordinates:
    """Create a minimal PipeCoordinates box for bucket tests."""
    box = PipeCoordinates(
        x_min=sp_distance - 0.1,
        angle_min=85.0,
        x_max=sp_distance + 0.1,
        angle_max=95.0,
    )
    box.sp_distance = sp_distance
    box.sp_angle = 90.0
    box.sp_depth = 10.0
    box.type_name = "MELO-CORR"
    return box


def test_bucket_boxes_box_in_interior_segment_goes_to_correct_bucket():
    """A box whose sp_distance falls within a weld segment lands in that segment's bucket."""
    segments = [(100.0, 150.0), (150.0, 200.0)]
    boxes = [_make_box(125.0)]

    buckets = _bucket_boxes_by_segment(boxes, segments)

    # bucket[0]=pre-edge, bucket[1]=segment 0, bucket[2]=segment 1, bucket[3]=post-edge
    assert len(buckets) == 4
    assert boxes[0] in buckets[1]
    assert len(buckets[0]) == 0
    assert len(buckets[2]) == 0
    assert len(buckets[3]) == 0


def test_bucket_boxes_box_before_first_weld_goes_to_pre_edge_bucket():
    """A box before the first weld distance goes into the pre-first-weld edge bucket (index 0)."""
    segments = [(100.0, 150.0), (150.0, 200.0)]
    boxes = [_make_box(50.0)]

    buckets = _bucket_boxes_by_segment(boxes, segments)

    assert boxes[0] in buckets[0]


def test_bucket_boxes_box_after_last_weld_goes_to_post_edge_bucket():
    """A box after the last weld distance goes into the post-last-weld edge bucket (last index)."""
    segments = [(100.0, 150.0), (150.0, 200.0)]
    boxes = [_make_box(250.0)]

    buckets = _bucket_boxes_by_segment(boxes, segments)

    assert boxes[0] in buckets[-1]


def test_bucket_boxes_empty_weld_segments_returns_single_bucket_with_all_boxes():
    """When weld_segments is empty, all boxes are placed in one bucket."""
    boxes = [_make_box(10.0), _make_box(200.0)]

    buckets = _bucket_boxes_by_segment(boxes, [])

    assert len(buckets) == 1
    assert len(buckets[0]) == 2


def test_bucket_boxes_empty_segment_produces_empty_bucket():
    """A segment that contains no boxes produces an empty bucket without error."""
    segments = [(100.0, 150.0), (150.0, 200.0)]
    boxes = [_make_box(125.0)]  # only in first segment

    buckets = _bucket_boxes_by_segment(boxes, segments)

    assert len(buckets[2]) == 0  # second segment is empty


def test_bucket_boxes_multiple_boxes_distributed_across_segments():
    """Boxes are correctly distributed when they span multiple weld segments."""
    segments = [(0.0, 100.0), (100.0, 200.0), (200.0, 300.0)]
    boxes = [_make_box(50.0), _make_box(150.0), _make_box(250.0)]

    buckets = _bucket_boxes_by_segment(boxes, segments)

    # bucket[0]=pre-edge, [1]=seg0, [2]=seg1, [3]=seg2, [4]=post-edge
    assert len(buckets) == 5
    assert len(buckets[1]) == 1  # 50.0 in segment 0
    assert len(buckets[2]) == 1  # 150.0 in segment 1
    assert len(buckets[3]) == 1  # 250.0 in segment 2


def test_bucket_boxes_by_segment_uses_custom_key():
    """A custom key callable lets non-box items (e.g. tuples) be bucketed by an arbitrary sp_distance."""
    segments = [(100.0, 150.0), (150.0, 200.0)]
    items = [("a", _make_box(125.0)), ("b", _make_box(175.0))]

    buckets = _bucket_boxes_by_segment(items, segments, key=lambda pair: pair[1].sp_distance)

    assert len(buckets) == 4
    assert items[0] in buckets[1]
    assert items[1] in buckets[2]


# ---------------------------------------------------------------------------
# Cross-segment isolation test
# ---------------------------------------------------------------------------

