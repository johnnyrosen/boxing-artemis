"""Unit tests for anomaly conversion utilities."""

from pathlib import Path
import pickle

import pytest
import ropc
from boxing_artemis.utils.anomalies import (
    _affected_surface_name,
    convert_mfl_anomaly_to_feature,
    get_boxes_in_pipe_coordinates_from_mfl_anomalies,
    get_mfl_anomalies_from_boxes_in_tool_coordinates,
)


@pytest.fixture()
def anomaly_list() -> list[ropc.rpc.MflAnomaly]:
    """Fixture to provide anomalies for testing."""
    pickle_path = Path(__file__).parents[2] / "test_data" / "utils" / "anomalies.pkl"
    with open(pickle_path, "rb") as f:
        loaded_anomalies = pickle.load(f)

    return loaded_anomalies


def test_mfl_anomaly_conversion(anomaly_list):
    """Test conversion from PipeCoordinates to MFLAnomaly."""
    pipe_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(anomaly_list)
    mfl_boxes = get_mfl_anomalies_from_boxes_in_tool_coordinates([box.to_tool_coordinates() for box in pipe_boxes])
    reconvert_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(mfl_boxes)

    # Assert that the conversion produces the same boxes
    for pipe, reconvert in zip(pipe_boxes, reconvert_boxes, strict=True):
        assert pipe == reconvert, "PipeCoordinates and reconverted PipeCoordinates do not match."

    # Optionally, add more specific assertions about the properties of the converted boxes
    for pipe, mfl in zip(pipe_boxes, mfl_boxes, strict=True):
        assert mfl is not None, "MFLAnomaly conversion result should not be None."
        assert pipe is not None, "PipeCoordinates conversion result should not be None."


def test_convert_mfl_anomaly_to_extract_feature():
    """Convert an MFL anomaly into the dict shape required by ExtractDataPreparer."""
    distances = ropc.rpc.Interval(5202.807000000012, 5251.80699999999)
    angles = ropc.rpc.Interval(148.01258850097656, 154.1525115966797)
    sp_anomaly = ropc.rpc.SignificantPointAnomaly(
        anomaly_id="85fe5024-b152-44e8-8a84-2cd5dee2b640",
        rectangle=ropc.rpc.TubeRectangle(distances, angles),
        type_name="MELO-NOTC",
        sp_distance=5227.3330000000005,
        sp_angle=153.33804321289062,
        sp_depth=19.0,
        tool_sig_pos=262.262451171875,
        affected_surface=ropc.rpc.AffectedSurface.wall_internal,
        comment="",
    )
    anomaly = ropc.rpc.MflAnomaly(
        sp_anomaly=sp_anomaly,
        calculated_rectangle=ropc.rpc.TubeRectangle(distances, angles),
    )

    feature = convert_mfl_anomaly_to_feature(anomaly)

    assert feature["Anomaly_Type"] == "Noth"
    assert feature["anomaly_log_distance"] == pytest.approx(5202.807000000012)
    assert feature["anomaly_length"] == pytest.approx(48999.99999997817)
    assert feature["anomaly_ccw_angle"] == pytest.approx(148.01258850097656)
    assert feature["anomaly_span_angle"] == pytest.approx(6.139923095703125)
    assert feature["significant_point_distance"] == pytest.approx(5227.3330000000005)
    assert feature["significant_point_ccw_angle"] == pytest.approx(153.33804321289062)
    assert feature["tool_signal_angle"] == pytest.approx(262.262451171875)
    assert feature["anomaly_relative_depth"] == pytest.approx(19.0)
    assert feature["affected_surface"] == "wall_internal"


@pytest.mark.parametrize("name", ["not_applicable", "wall_internal", "wall_mid", "wall_external"])
def test_affected_surface_name_round_trips(name):
    """Every documented AffectedSurface value maps back to its member name."""
    assert _affected_surface_name(getattr(ropc.rpc.AffectedSurface, name)) == name


def test_affected_surface_name_unknown_value():
    """Unknown integer values yield None."""
    assert _affected_surface_name(999) is None


def test_get_boxes_in_pipe_coordinates_copies_affected_surface():
    """get_boxes_in_pipe_coordinates_from_mfl_anomalies must copy affected_surface from each MFL anomaly."""
    distances = ropc.rpc.Interval(10.0, 10.2)
    angles = ropc.rpc.Interval(85.0, 95.0)
    sp_anomaly = ropc.rpc.SignificantPointAnomaly(
        anomaly_id="a1",
        rectangle=ropc.rpc.TubeRectangle(distances, angles),
        type_name="MELO-CORR",
        sp_distance=10.1,
        sp_angle=90.0,
        sp_depth=10.0,
        tool_sig_pos=0.0,
        affected_surface=1,
        comment="",
    )
    anomaly = ropc.rpc.MflAnomaly(sp_anomaly=sp_anomaly, calculated_rectangle=ropc.rpc.TubeRectangle(distances, angles))

    boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies([anomaly])

    assert boxes[0].affected_surface == 1
