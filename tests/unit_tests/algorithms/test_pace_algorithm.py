"""Unit tests for PACE algorithm threshold behavior."""

import numpy as np
import xarray as xr

from boxing_artemis.algorithms.pace import generate_clusters_from_profile
from boxing_artemis.utils.coordinates import ToolCoordinates


def _make_dataset(start_distance: float, length: int = 30, angles_count: int = 16) -> xr.Dataset:
    """Build a minimal profile dataset for PACE tests."""
    profile = np.zeros((length, angles_count), dtype=float)
    tool_top = np.zeros(length, dtype=float)
    log_distance = start_distance + np.arange(length, dtype=float) * 0.001
    angles = np.linspace(0.0, 360.0, angles_count, endpoint=False)

    return xr.Dataset(
        {
            "profile": (("log_distance", "angles"), profile),
            "tool_top": (("log_distance"), tool_top),
        },
        coords={
            "log_distance": log_distance,
            "angles": angles,
        },
    )


def test_weld_threshold_is_five_points_above_pixel_threshold(monkeypatch):
    """With an override, weld depth threshold should be pixel threshold + 5.0."""

    class FakePixelBoxing:
        instances = []

        def __init__(self, profile_dataset, diameter, start_index=0):
            del profile_dataset, diameter, start_index
            self.depth_threshold = 10.0
            self.scale = 25
            FakePixelBoxing.instances.append(self)

        def find_anomalies(self, use_density_separation=False):
            del use_density_separation
            return []

    monkeypatch.setattr("boxing_artemis.algorithms.pace.PixelBoxing", FakePixelBoxing)

    generate_clusters_from_profile(
        diameter=1.0,
        full_joint_data=_make_dataset(0.0),
        previous_joint_data=None,
        overlap=5,
        pixel_depth_threshold=20.0,
    )

    assert len(FakePixelBoxing.instances) == 2
    weld_boxing = FakePixelBoxing.instances[0]
    joint_boxing = FakePixelBoxing.instances[1]

    assert joint_boxing.depth_threshold == 20.0
    assert weld_boxing.depth_threshold == 25.0



def test_cross_boundary_feature_pixels_are_fully_preserved_and_merged(monkeypatch):
    """A feature spanning the weld boundary should be split across two PixelBoxing calls and merged back fully."""

    full_joint_data = _make_dataset(0.0, length=12, angles_count=8)
    previous_joint_data = _make_dataset(-0.006, length=6, angles_count=8)
    overlap = 3
    depth = 20.0

    # Build one continuous feature crossing from previous data into current data.
    prev_profile = previous_joint_data["profile"].data
    full_profile = full_joint_data["profile"].data
    prev_profile[4:6, 2:5] = 30.0
    full_profile[0:3, 2:5] = 30.0

    class FakePixelBoxing:
        instances = []

        def __init__(self, profile_dataset, diameter, start_index=0):
            del diameter
            self.dataset = profile_dataset
            self.start_index = start_index
            self.depth_threshold = 10.0
            self.scale = 25
            FakePixelBoxing.instances.append(self)

        def find_anomalies(self, use_density_separation=False):
            del use_density_separation
            data = self.dataset["profile"].data
            rows, cols = np.where(data > self.depth_threshold)
            if len(rows) == 0:
                return []

            log_distance = self.dataset.log_distance.data
            angles = self.dataset.angles.data
            box = ToolCoordinates(
                float(log_distance[int(rows.min())]),
                float(angles[int(cols.min())]),
                float(log_distance[int(rows.max())]),
                float(angles[int(cols.max())]),
                0.0,
            )
            box.sp_distance = float(log_distance[int(rows[len(rows) // 2])])
            box.sp_angle = float(angles[int(cols[len(cols) // 2])])
            box.sp_depth = 0.3
            return [box]

    monkeypatch.setattr("boxing_artemis.algorithms.pace.PixelBoxing", FakePixelBoxing)

    boxes = generate_clusters_from_profile(
        diameter=1.0,
        full_joint_data=full_joint_data,
        previous_joint_data=previous_joint_data,
        overlap=overlap,
        pixel_depth_threshold=depth,
        start_index=100,
    )

    assert len(FakePixelBoxing.instances) == 2
    weld_boxing = FakePixelBoxing.instances[0]
    joint_boxing = FakePixelBoxing.instances[1]

    assert weld_boxing.start_index == 100 - len(previous_joint_data.log_distance)
    assert joint_boxing.start_index == 100 + overlap

    expected_weld = np.concatenate(
        [previous_joint_data["profile"].data, full_joint_data["profile"].data[:overlap]], axis=0
    )
    expected_joint = full_joint_data["profile"].data[overlap:-overlap]

    np.testing.assert_array_equal(weld_boxing.dataset["profile"].data, expected_weld)
    np.testing.assert_array_equal(joint_boxing.dataset["profile"].data, expected_joint)

    # Verify the final merged feature keeps both sides of the cross-boundary anomaly.
    assert len(boxes) == 1
    assert boxes[0].x_min == -0.002
    assert boxes[0].x_max == 0.002
    assert boxes[0].angle_min == 90.0
    assert boxes[0].angle_max == 180.0
