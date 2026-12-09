"""Unit tests for the pixel boxing algorithm."""

import json
import logging

import numpy as np
import pytest
import xarray as xr

from boxing_artemis.utils.coordinates import ToolCoordinates
from boxing_artemis.algorithms.pixel_boxing import PixelBoxing
from boxing_artemis.utils.debug.split_debugging import write_split_debug_manifest


@pytest.fixture()
def synthetic_data() -> np.ndarray:
    """Fixture to provide synthetic test data."""
    synthetic_data = np.zeros((10, 360))
    synthetic_data[4, 6] = 100  # Set a peak value at (4, 6)

    return synthetic_data


@pytest.fixture()
def diameter() -> float:
    """Fixture to provide the diameter for pixel boxing."""
    return 2.0


@pytest.fixture()
def tool_top() -> np.ndarray:
    """Fixture to provide the tool top data."""
    return np.zeros((10, 1))


@pytest.fixture()
def synthetic_dataset(synthetic_data: np.ndarray, tool_top: np.ndarray, log_distance: np.ndarray, angles: np.ndarray) -> xr.Dataset:
    """Fixture to create a synthetic xarray Dataset."""
    return xr.Dataset(
        {
            "profile": (("log_distance", "angles"), synthetic_data),
            "tool_top": (("log_distance"), tool_top.flatten()),
        },
        coords={
            "log_distance": log_distance,
            "angles": angles,
        },
    )


@pytest.fixture()
def pixel_boxing(synthetic_dataset: xr.Dataset, diameter: float) -> PixelBoxing:
    """Fixture to create a PixelBoxing instance."""
    return PixelBoxing(
        profile_dataset=synthetic_dataset,
        diameter=diameter
    )


def circular_angle_distance(angle1, angle2):
    """Calculate the circular distance between two angles."""
    diff = (angle2 - angle1) % 360
    return diff if diff <= 180 else 360 - diff


def test_get_offset_tool_coords_wraparound_start(pixel_boxing):
    """Test get_offset_tool_coords when offset causes wraparound at the start (negative values)."""
    box = (0, 340, 359, 359)  # Box near the end of the width
    offset = (10, 10)  # Offset that wraps around
    max_width = 360

    tool_box = pixel_boxing._get_offset_tool_coords(box, offset, max_width)

    # The coordinates should wrap around to the beginning
    assert 0 <= tool_box.angle_min < max_width
    
    assert circular_angle_distance(tool_box.angle_max, tool_box.angle_min) == pytest.approx(abs(box[3] - box[1]), abs=10**-5), \
        "Angle range should remain the same after wraparound."

def test_get_offset_tool_coords_wraparound_end(pixel_boxing):
    """Test get_offset_tool_coords when offset causes wraparound at the end (values exceed max_width)."""
    box = (350, 350, 370, 370)  # Box that already exceeds max_width
    offset = (20, 20)  # Offset that further increases the wrap
    max_width = 360

    tool_box = pixel_boxing._get_offset_tool_coords(box, offset, max_width)

    # The coordinates should be wrapped within [0, max_width)
    assert 0 <= tool_box.angle_min < max_width
    assert 0 <= tool_box.angle_max < max_width
    assert tool_box.angle_max - tool_box.angle_min == pytest.approx(abs(box[3] - box[1]), abs=10**-5), \
            "Angle range should remain the same after wraparound."

def test_get_offset_tool_coords_wraparound_proper(pixel_boxing):
    """Test get_offset_tool_coords where there is already a wrap around and the offset makes it worse."""
    max_width = 360
    box_width = 20
    box_start = 350
    box_end = (box_start + box_width) % max_width
    offset = (20, 20)  # Offset that further increases the wrap
    box = (350, box_start, 370, box_end)  # Box that already exceeds max_width

    tool_box = pixel_boxing._get_offset_tool_coords(box, offset, max_width)

    # The coordinates should be wrapped within [0, max_width)
    assert 0 <= tool_box.angle_min < max_width
    assert 0 <= tool_box.angle_max < max_width
    # self.assertAlmostEqual(
    #     circular_angle_distance(tool_box.angle_min, tool_box.angle_max),
    #     box_width,
    #     places=5,
    #     msg="Angle range should remain the same after wraparound.",
    # )
    assert tool_box.angle_max - tool_box.angle_min == pytest.approx(box_width, abs=10**-5), \
            "Angle range should remain the same after wraparound."

def test_get_offset_tool_coords_exact_wrap(pixel_boxing):
    """Test get_offset_tool_coords when offset causes exact wrap to zero."""
    box = (355, 355, 359, 359)
    offset = (5, 1)
    max_width = 360

    tool_box = pixel_boxing._get_offset_tool_coords(box, offset, max_width)
    

    # Should wrap exactly to 0
    assert tool_box.angle_max == 0, "Angle max should wrap to 0."
    
    assert circular_angle_distance(tool_box.angle_max, tool_box.angle_min) == pytest.approx(abs(box[3] - box[1]), abs=10**-5), \
        "Angle range should remain the same after wraparound."


def test_get_subarray_peak(pixel_boxing: PixelBoxing, angles: np.ndarray, log_distance: np.ndarray) -> None:
    """Test the get_subarray_peak function with a synthetic dataset."""
    # Define a ToolCoordinates box that includes the peak
    test_box = ToolCoordinates(
        x_min=log_distance[2], angle_min=angles[4], x_max=log_distance[6], angle_max=angles[8], tool_top=0
    )

    # Call the function to test
    peak_distance, peak_angle, peak_depth = pixel_boxing._get_subarray_peak(test_box)

    # Assert that the peak matches the expected values
    assert peak_distance == log_distance[4], "Peak distance does not match."
    assert peak_angle == angles[6], "Peak angle does not match."
    assert peak_depth == 100, "Peak depth does not match."


def test_split_pixelized_bad_input(pixel_boxing):
    """Test that split_pixelized returns no boxes and does not raise an error with bad input data."""
    pixel_boxing.data = np.random.rand(100)  # Not a 2D array
    boxes = pixel_boxing.split_pixelized(25, 10)
    assert boxes == [], "Expected no boxes to be returned for invalid input data."

    pixel_boxing.data = np.random.rand(0, 100)  # Zero rows
    boxes = pixel_boxing.split_pixelized(25, 10)
    assert boxes == [], "Expected no boxes to be returned for zero-row input data."

    pixel_boxing.data = np.random.rand(100, 0)  # Zero columns
    boxes = pixel_boxing.split_pixelized(25, 10)
    assert boxes == [], "Expected no boxes to be returned for zero-column input data."


def test_split_pixelized_small_array(pixel_boxing):
    """Test that split_pixelized handles small arrays correctly."""
    # Smaller than minimum size for boxing and below threshold so no features are labeled.
    pixel_boxing.data = np.zeros((1, 2), dtype=float)
    boxes = pixel_boxing.split_pixelized(5, 10)
    assert len(boxes) == 0, "Expected no boxes to be returned for too-small input data."


def test_split_pixelized_no_zero_length_boxes_with_buffered_bounds():
    """Ensure buffered feature bounds do not produce zero-length axial boxes."""
    data = np.zeros((40, 360), dtype=float)
    # Place a feature near the start of the axial dimension so row buffering is exercised.
    data[0:8, 20:80] = 100.0
    tool_top = np.zeros((40, 1))
    log_distance = np.linspace(0.0, 39.0, 40)
    angles = np.linspace(0.0, 360.0, 360, endpoint=False)
    dataset = xr.Dataset(
        {
            "profile": (("log_distance", "angles"), data),
            "tool_top": (("log_distance"), tool_top.flatten()),
        },
        coords={
            "log_distance": log_distance,
            "angles": angles,
        },
    )

    boxes = PixelBoxing(dataset, diameter=2.0).split_pixelized(scale=5, threshold=10)

    assert len(boxes) > 0, "Expected at least one box for the synthetic boundary feature."
    assert all(box.x_max > box.x_min for box in boxes), "Found a zero-length axial box in split output."


def _boxes_for_chunk(data: np.ndarray, chunk_start: int, chunk_len: int, start_index: int) -> list[tuple]:
    log_distance = np.arange(data.shape[0]) * 0.001
    chunk = slice(chunk_start, chunk_start + chunk_len)
    dataset = xr.Dataset(
        {
            "profile": (("log_distance", "angles"), data[chunk]),
            "tool_top": (("log_distance"), np.zeros(chunk_len)),
        },
        coords={"log_distance": log_distance[chunk], "angles": np.linspace(0.0, 360.0, 360, endpoint=False)},
    )
    boxes = PixelBoxing(dataset, diameter=2.0, start_index=start_index).split_pixelized(scale=5, threshold=10)
    return sorted((round(b.x_min, 6), round(b.x_max, 6), b.angle_min, b.angle_max) for b in boxes)


def test_split_pixelized_contours_do_not_depend_on_chunk_start():
    """The same feature boxed from differently aligned chunks gives identical boxes when start_index is set."""
    data = np.zeros((200, 360), dtype=float)
    data[52:59, 100:131] = 50.0

    aligned = _boxes_for_chunk(data, chunk_start=0, chunk_len=150, start_index=0)
    shifted = _boxes_for_chunk(data, chunk_start=33, chunk_len=150, start_index=33)
    shifted_without_index = _boxes_for_chunk(data, chunk_start=33, chunk_len=150, start_index=0)

    assert aligned
    assert shifted == aligned
    # Guards the test: without start_index the block grid moves and the box changes.
    assert shifted_without_index != aligned


def test_split_pixelized_debug_mode_preserves_results(pixel_boxing, monkeypatch, tmp_path):
    """Debug mode should not alter the resulting boxes."""
    pytest.importorskip("matplotlib")

    calls = []
    manifest_calls = []

    def fake_save_split_debug_image(*args, **kwargs):
        calls.append((args, kwargs))
        return None

    def fake_write_split_debug_manifest(*args, **kwargs):
        manifest_calls.append((args, kwargs))
        return str(tmp_path / "manifest.json")

    monkeypatch.setattr(
        "boxing_artemis.algorithms.pixel_boxing.save_split_debug_image",
        fake_save_split_debug_image,
    )
    monkeypatch.setattr(
        "boxing_artemis.algorithms.pixel_boxing.write_split_debug_manifest",
        fake_write_split_debug_manifest,
    )

    baseline = pixel_boxing.split_pixelized(25, 10)
    pixel_boxing.debug = True
    pixel_boxing.debug_output_dir = str(tmp_path)
    debug_boxes = pixel_boxing.split_pixelized(25, 10)

    assert debug_boxes == baseline
    assert len(calls) > 0
    first_call_kwargs = calls[0][1]
    assert "logdistance" in first_call_kwargs
    assert "angles" in first_call_kwargs
    assert "global_row_offset" in first_call_kwargs
    assert "global_col_offset" in first_call_kwargs
    assert len(manifest_calls) == 1
    output_dir = manifest_calls[0][1]["output_dir"]
    assert output_dir.startswith(str(tmp_path))
    assert output_dir.endswith("_density_separation")


def test_split_box_debug_logging(pixel_boxing, caplog):
    """Debug split emits detailed logging for child acceptance decisions."""
    feature_array = np.ones((12, 12), dtype=int)
    current_box = (0, 0, 11, 11)
    pixel_boxing.debug = True

    with caplog.at_level(logging.DEBUG):
        result = list(pixel_boxing._split_box(True, current_box, feature_array, 6, 6))

    assert len(result) == 2
    assert any("Split axis=" in record.message for record in caplog.records)


def test_split_box_conserves_area(pixel_boxing):
    """Accepted child boxes should partition the parent box area exactly."""
    feature_array = np.ones((12, 12), dtype=int)
    current_box = (0, 0, 11, 11)
    pixel_boxing.debug = False

    result_row = list(pixel_boxing._split_box(True, current_box, feature_array, 6, 6))
    assert len(result_row) == 2

    parent_area = (current_box[2] - current_box[0] + 1) * (current_box[3] - current_box[1] + 1)
    children_area = sum((box[2] - box[0] + 1) * (box[3] - box[1] + 1) for box in result_row)
    assert children_area == parent_area

    result_col = list(pixel_boxing._split_box(False, current_box, feature_array, 6, 6))
    assert len(result_col) == 2
    children_area_col = sum((box[2] - box[0] + 1) * (box[3] - box[1] + 1) for box in result_col)
    assert children_area_col == parent_area


def test_write_split_debug_manifest_per_feature_summary(tmp_path):
    """Manifest should include compact event counters grouped by feature."""
    events = [
        {"feature": 0, "event": "feature_start"},
        {"feature": 0, "event": "split_candidate"},
        {"feature": 0, "event": "split_result"},
        {"feature": 0, "event": "finalize"},
        {"feature": 1, "event": "feature_start"},
        {"feature": 1, "event": "feature_preserved"},
        {"feature": 1, "event": "custom_event"},
    ]

    manifest_path = write_split_debug_manifest(
        events,
        output_dir=str(tmp_path),
        run_metadata={"scale": 25, "threshold": 10},
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    assert manifest_path.endswith("manifest.json")
    assert manifest["event_count"] == 7
    assert manifest["per_feature_summary"]["0"]["total_events"] == 4
    assert manifest["per_feature_summary"]["0"]["feature_start"] == 1
    assert manifest["per_feature_summary"]["0"]["split_candidate"] == 1
    assert manifest["per_feature_summary"]["0"]["split_result"] == 1
    assert manifest["per_feature_summary"]["0"]["finalize"] == 1
    assert manifest["per_feature_summary"]["0"]["other"] == 0
    assert manifest["per_feature_summary"]["1"]["total_events"] == 3
    assert manifest["per_feature_summary"]["1"]["feature_start"] == 1
    assert manifest["per_feature_summary"]["1"]["feature_preserved"] == 1
    assert manifest["per_feature_summary"]["1"]["other"] == 1


if __name__ == "__main__":
    pytest.main(__file__)
