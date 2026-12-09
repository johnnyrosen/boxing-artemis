"""Tests for replacing wall-internal external anomaly anomalies with overlapping boxes."""

import logging
import uuid

import pytest
import ropc

from boxing_artemis.algorithms import internal_box_swap


def _make_anomaly(
    x_min: float,
    angle_min: float,
    x_max: float,
    angle_max: float,
    surface: ropc.rpc.AffectedSurface = ropc.rpc.AffectedSurface.wall_internal,
) -> ropc.rpc.MflAnomaly:
    """Create an MFL anomaly with the box and affected surface needed by the algorithm."""
    distances = ropc.rpc.Interval(x_min, x_max)
    angles = ropc.rpc.Interval(angle_min, angle_max)
    sp_anomaly = ropc.rpc.SignificantPointAnomaly(
        anomaly_id=str(uuid.uuid4()),
        rectangle=ropc.rpc.TubeRectangle(distances, angles),
        type_name="MELO-CORR",
        sp_distance=(x_min + x_max) / 2,
        sp_angle=(angle_min + angle_max) / 2,
        sp_depth=0.1,
        tool_sig_pos=0.0,
        affected_surface=surface,
    )
    return ropc.rpc.MflAnomaly(
        sp_anomaly=sp_anomaly,
        calculated_rectangle=ropc.rpc.TubeRectangle(distances, angles),
    )


def _guids(*anomalies: ropc.rpc.MflAnomaly) -> list[str]:
    return [anomaly.sp_anomaly.anomaly_id for anomaly in anomalies]


def _swap_and_apply(
    external_anomalies: list[ropc.rpc.MflAnomaly], internals: list[ropc.rpc.MflAnomaly]
) -> list[ropc.rpc.MflAnomaly]:
    swaps = internal_box_swap.swap_internal_boxes(external_anomalies, internals)
    return internal_box_swap.apply_internal_box_swap(external_anomalies, internals, swaps)


def test_swap_internal_boxes_replaces_single_wall_internal_anomaly_with_single_internal_box():
    """A matching internal box replaces its single wall-internal external anomaly anomaly."""
    external = _make_anomaly(10.0, 100.0, 20.0, 120.0)
    internal = _make_anomaly(11.0, 105.0, 12.0, 110.0)

    result = internal_box_swap.swap_internal_boxes([external], [internal])

    assert result == {external.sp_anomaly.anomaly_id: _guids(internal)}
    assert _swap_and_apply([external], [internal]) == [internal]


def test_swap_internal_boxes_returns_all_overlapping_internal_boxes():
    """All internal boxes overlapping one wall-internal external anomaly anomaly are returned."""
    external = _make_anomaly(10.0, 100.0, 20.0, 120.0)
    internal_boxes = [
        _make_anomaly(11.0, 105.0, 12.0, 110.0),
        _make_anomaly(9.0, 90.0, 21.0, 130.0),
    ]

    result = internal_box_swap.swap_internal_boxes([external], internal_boxes)

    assert result == {external.sp_anomaly.anomaly_id: _guids(*internal_boxes)}
    assert _swap_and_apply([external], internal_boxes) == internal_boxes


def test_swap_internal_boxes_replaces_all_overlapping_wall_internal_anomalys():
    """Shared internal boxes are listed under every external but applied only once."""
    external_anomalies = [
        _make_anomaly(0.0, 0.0, 10.0, 10.0),
        _make_anomaly(5.0, 5.0, 15.0, 15.0),
    ]
    internal_boxes = [
        _make_anomaly(4.0, 4.0, 6.0, 6.0),
        _make_anomaly(8.0, 8.0, 12.0, 12.0),
    ]

    result = internal_box_swap.swap_internal_boxes(external_anomalies, internal_boxes)

    assert result == {guid: _guids(*internal_boxes) for guid in _guids(*external_anomalies)}
    assert _swap_and_apply(external_anomalies, internal_boxes) == internal_boxes


def test_swap_internal_boxes_preserves_wall_external_anomaly_with_shared_internal_replacements():
    """An wall-external anomaly is preserved while an wall-internal external anomaly is replaced once."""
    wall_external_anomaly = _make_anomaly(0.0, 0.0, 20.0, 20.0, ropc.rpc.AffectedSurface.wall_external)
    wall_internal_anomaly = _make_anomaly(5.0, 5.0, 15.0, 15.0)
    internal_boxes = [
        _make_anomaly(4.0, 4.0, 6.0, 6.0),
        _make_anomaly(8.0, 8.0, 12.0, 12.0),
    ]

    external_anomalies = [wall_external_anomaly, wall_internal_anomaly]

    result = internal_box_swap.swap_internal_boxes(external_anomalies, internal_boxes)

    assert result == {
        wall_external_anomaly.sp_anomaly.anomaly_id: _guids(*internal_boxes),
        wall_internal_anomaly.sp_anomaly.anomaly_id: _guids(*internal_boxes),
    }
    assert _swap_and_apply(external_anomalies, internal_boxes) == [wall_external_anomaly, *internal_boxes]


def test_swap_internal_boxes_preserves_unmatched_wall_internal_anomaly():
    """An wall-internal external anomaly remains when no internal DBF box overlaps it."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0)
    internal = _make_anomaly(10.0, 100.0, 20.0, 120.0)

    result = internal_box_swap.swap_internal_boxes([external], [internal])

    assert result == {external.sp_anomaly.anomaly_id: []}
    assert _swap_and_apply([external], [internal]) == [external]


def test_swap_internal_boxes_preserves_wall_external_anomalys_when_internal_dbf_is_empty():
    """Wall-external anomalies pass through unchanged when there are no internal DBF boxes."""
    external_boxes = [
        _make_anomaly(0.0, 0.0, 1.0, 10.0, ropc.rpc.AffectedSurface.wall_external),
        _make_anomaly(10.0, 100.0, 20.0, 120.0, ropc.rpc.AffectedSurface.wall_external),
    ]

    result = internal_box_swap.swap_internal_boxes(external_boxes, [])

    assert result == {guid: [] for guid in _guids(*external_boxes)}
    assert _swap_and_apply(external_boxes, []) == external_boxes


def test_swap_internal_boxes_preserves_wall_internal_anomaly_when_internal_dbf_is_empty():
    """An wall-internal external anomaly is preserved when the internal DBF input is empty."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0)

    result = internal_box_swap.swap_internal_boxes([external], [])

    assert result == {external.sp_anomaly.anomaly_id: []}
    assert _swap_and_apply([external], []) == [external]


def test_swap_internal_boxes_does_not_match_boxes_touching_only_at_an_edge():
    """Boxes touching only at an edge are not considered overlapping."""
    external = _make_anomaly(0.0, 0.0, 10.0, 10.0)
    internal = _make_anomaly(10.0, 0.0, 20.0, 10.0)

    result = internal_box_swap.swap_internal_boxes([external], [internal])

    assert result == {external.sp_anomaly.anomaly_id: []}


def test_swap_internal_boxes_matches_boxes_across_zero_degree_angle():
    """Boxes crossing the 0-degree boundary are matched when their arcs overlap."""
    external = _make_anomaly(0.0, 350.0, 10.0, 370.0)
    internal = _make_anomaly(2.0, 355.0, 8.0, 5.0)

    result = internal_box_swap.swap_internal_boxes([external], [internal])

    assert result == {external.sp_anomaly.anomaly_id: _guids(internal)}


def test_swap_internal_boxes_preserves_order_and_deduplicates_shared_replacements():
    """External order is preserved and shared internal replacements are emitted once."""
    first_external = _make_anomaly(0.0, 0.0, 1.0, 10.0, ropc.rpc.AffectedSurface.wall_external)
    first_internal = _make_anomaly(10.0, 100.0, 20.0, 120.0)
    second_external = _make_anomaly(30.0, 200.0, 40.0, 220.0, ropc.rpc.AffectedSurface.wall_external)
    internal_boxes = [
        _make_anomaly(11.0, 105.0, 12.0, 110.0),
        _make_anomaly(9.0, 90.0, 21.0, 130.0),
    ]

    external_anomalies = [first_external, first_internal, second_external, first_internal]

    result = internal_box_swap.swap_internal_boxes(external_anomalies, internal_boxes)

    assert result == {
        first_external.sp_anomaly.anomaly_id: [],
        first_internal.sp_anomaly.anomaly_id: _guids(*internal_boxes),
        second_external.sp_anomaly.anomaly_id: [],
    }
    assert _swap_and_apply(external_anomalies, internal_boxes) == [first_external, *internal_boxes, second_external]


def test_swap_internal_boxes_replaces_matches_and_preserves_other_external_anomalies():
    """Only matched wall-internal external anomaly boxes are replaced, including one-to-many matches."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0, ropc.rpc.AffectedSurface.wall_external)
    matched_internal = _make_anomaly(10.0, 100.0, 20.0, 120.0)
    unmatched_internal = _make_anomaly(30.0, 200.0, 40.0, 220.0)
    contained_replacement = _make_anomaly(11.0, 105.0, 12.0, 110.0)
    containing_replacement = _make_anomaly(9.0, 90.0, 21.0, 130.0)
    unrelated_replacement = _make_anomaly(50.0, 250.0, 60.0, 270.0)

    external_anomalies = [external, matched_internal, unmatched_internal]
    internals = [contained_replacement, containing_replacement, unrelated_replacement]

    result = internal_box_swap.swap_internal_boxes(external_anomalies, internals)

    assert result == {
        external.sp_anomaly.anomaly_id: [],
        matched_internal.sp_anomaly.anomaly_id: _guids(contained_replacement, containing_replacement),
        unmatched_internal.sp_anomaly.anomaly_id: [],
    }
    assert _swap_and_apply(external_anomalies, internals) == [
        external,
        contained_replacement,
        containing_replacement,
        unmatched_internal,
    ]


def test_swap_internal_boxes_covers_all_control_flow_paths():
    """Exercise passthrough, replacement, fallback, and duplicate-suppression paths."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0, ropc.rpc.AffectedSurface.wall_external)
    matched = _make_anomaly(10.0, 100.0, 20.0, 120.0)
    unmatched = _make_anomaly(30.0, 200.0, 40.0, 220.0)
    internal_boxes = [
        _make_anomaly(11.0, 105.0, 12.0, 110.0),
        _make_anomaly(9.0, 90.0, 21.0, 130.0),
    ]

    result = _swap_and_apply([external, matched, unmatched, matched], internal_boxes)

    assert len(result) == 4


@pytest.mark.parametrize("missing_id", [None, ""])
def test_swap_internal_boxes_skips_and_logs_external_without_guid(missing_id, caplog):
    """A external anomaly without a GUID is skipped and a warning is logged."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0)
    external.sp_anomaly.anomaly_id = missing_id
    internal = _make_anomaly(0.0, 0.0, 1.0, 10.0)

    with caplog.at_level(logging.WARNING, logger=internal_box_swap.logger.name):
        result = internal_box_swap.swap_internal_boxes([external], [internal])

    assert result == {}
    assert "external MFL anomaly missing" in caplog.text


@pytest.mark.parametrize("missing_id", [None, ""])
def test_swap_internal_boxes_skips_and_logs_internal_without_guid(missing_id, caplog):
    """An internal anomaly without a GUID is skipped and a warning is logged."""
    external = _make_anomaly(0.0, 0.0, 1.0, 10.0)
    internal = _make_anomaly(0.0, 0.0, 1.0, 10.0)
    internal.sp_anomaly.anomaly_id = missing_id

    with caplog.at_level(logging.WARNING, logger=internal_box_swap.logger.name):
        result = _swap_and_apply([external], [internal])

    assert result == [external]
    assert "internal MFL anomaly missing" in caplog.text


def test_apply_internal_box_swap_logs_external_dropped_when_replacement_already_emitted(caplog):
    """A second wall-internal external anomaly sharing an already-emitted replacement is dropped with a warning."""
    first_external = _make_anomaly(0.0, 0.0, 10.0, 10.0)
    second_external = _make_anomaly(5.0, 5.0, 15.0, 15.0)
    internal = _make_anomaly(6.0, 6.0, 9.0, 9.0)

    with caplog.at_level(logging.WARNING, logger=internal_box_swap.logger.name):
        result = _swap_and_apply([first_external, second_external], [internal])

    assert result == [internal]
    assert len(caplog.records) == 1
    assert "dropped" in caplog.text
    assert second_external.sp_anomaly.anomaly_id in caplog.text
    assert first_external.sp_anomaly.anomaly_id not in caplog.text
