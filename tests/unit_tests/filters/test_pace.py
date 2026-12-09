"""Test the pace filter."""

import pickle
from pathlib import Path

import pytest
import numpy as np
import ropc

from boxing_artemis.filters.pace import ProfileAnomalyClusteringExtension


@pytest.fixture()
def anomalies() -> list[ropc.rpc.MflAnomaly]:
    """Fixture to provide anomalies for testing."""
    pickle_path = Path(__file__).parents[2] / "test_data" / "utils" / "anomalies.pkl"
    with open(pickle_path, "rb") as f:
        anomalies = pickle.load(f)

    return anomalies


class Container:
    """Fixture to provide a container for the ProfileAnomalyClusteringExtension."""

    def __init__(self, anomalies):
        self.anomalies = anomalies
        np.random.seed(42)  # For reproducibility in tests
        self.data = np.random.randint(0, 101, size=(4001, 100)) # Mock data for sensor readings
        mask = np.random.rand(4001, 100) < 0.5
        self.data[mask] = 0
        self.tool_top = np.linspace(0, 30, 4001)
        self.log_distance = np.linspace(7780,7820, 4001)
        self.angles = np.linspace(0, 360, 100)
        self.buffer_split = 100

    def get_log_axis(self, buffer: int, channel: str) -> np.ndarray:
        """Mock method to return log axis data."""
        del channel  # Unused parameter, but kept for interface compatibility
        if buffer == 0:
            return self.log_distance[0:self.buffer_split]
        elif buffer == 1:
            return self.log_distance[self.buffer_split:]
    
    def get_data(self, buffer: int, channel: str) -> np.ndarray:
        """Mock method to return data for a given buffer and channel."""
        if channel == "sensor":
            return self._get_sensor_data(buffer)
        elif channel == "tool_top":
            return self._get_tool_top(buffer)

    def _get_sensor_data(self, buffer):
        """Mock method to return sensor data for a given buffer."""
        if buffer == 0:
            return self.data[0:self.buffer_split]
        elif buffer == 1:
            return self.data[self.buffer_split:]

    
    def _get_tool_top(self, buffer) -> np.ndarray:
        """Mock method to return tool top data for a given buffer."""
        if buffer == 0:
            return self.tool_top[0:self.buffer_split]
        elif buffer == 1:
            return self.tool_top[self.buffer_split:]
        
    def get_circ_axis(self, *args) -> np.ndarray:
        """Mock method to return circular axis data."""
        return self.angles

    def get_list(self, *args) -> list[ropc.rpc.MflAnomaly]:
        """Mock method to return a list of values."""
        return self.anomalies

    def set_list(self, *args) -> None:
        """Mock method to set a list of values."""
        pass


class SmallSectionContainer:
    """Container that forces the short-section overlap path in the filter."""

    def __init__(self, primary_len: int = 30, step_m: float = 0.005, with_behind: bool = False):
        self.primary_len = primary_len
        self.step_m = step_m
        self.with_behind = with_behind
        self.angles = np.linspace(0, 360, 16)

        self.primary_log_distance = np.arange(primary_len, dtype=float) * step_m
        self.primary_data = np.ones((primary_len, len(self.angles)))
        self.primary_top = np.zeros(primary_len)

        if with_behind:
            self.behind_log_distance = -np.arange(25, 0, -1, dtype=float) * step_m
            self.behind_data = np.ones((25, len(self.angles)))
            self.behind_top = np.zeros(25)
        else:
            self.behind_log_distance = np.array([])
            self.behind_data = None
            self.behind_top = None

        self.output_anomalies = None

    def get_log_axis(self, buffer: int, channel: str) -> np.ndarray:
        del channel
        return self.behind_log_distance if buffer == 0 else self.primary_log_distance

    def get_data(self, buffer: int, channel: str):
        if buffer == 0:
            return self.behind_data if channel == "sensor" else self.behind_top
        return self.primary_data if channel == "sensor" else self.primary_top

    def get_circ_axis(self, *_args) -> np.ndarray:
        return self.angles
    
    def get_list(self, *args) -> list[ropc.rpc.MflAnomaly]:
        return self.output_anomalies if self.output_anomalies is not None else []

    def set_list(self, *args) -> None:
        self.output_anomalies = args[-1]


class MockConfigurator:
    """Mock AbstractFilterConfigurator for testing configure()."""

    def __init__(self, require_raises_key_error: bool = False):
        self.required = None
        self.provided = None
        self._require_raises = require_raises_key_error
        self._call_count = 0

    def require(self, channels) -> None:
        self._call_count += 1
        if self._require_raises and self._call_count == 1:
            raise KeyError("mfl_anomaly not available")
        self.required = list(channels)

    def provide(self, channels) -> None:
        self.provided = list(channels)


def test_configure_registers_all_three_channels_when_mfl_anomaly_available():
    """configure() should require input, top, and mfl_anomaly when all three are available."""
    test_filter = ProfileAnomalyClusteringExtension("sensor", "tool_top", diameter=1.0)
    configurator = MockConfigurator(require_raises_key_error=False)

    test_filter.configure(configurator)

    assert configurator.required == ["sensor", "tool_top", ropc.rpc.ItemType.mfl_anomaly]
    assert configurator.provided == [ropc.rpc.ItemType.mfl_anomaly]


def test_configure_falls_back_to_two_channels_when_mfl_anomaly_unavailable():
    """configure() should fall back to requiring only input and top channels on KeyError."""
    test_filter = ProfileAnomalyClusteringExtension("sensor", "tool_top", diameter=1.0)
    configurator = MockConfigurator(require_raises_key_error=True)

    test_filter.configure(configurator)

    assert configurator.required == ["sensor", "tool_top"]
    assert configurator.provided == [ropc.rpc.ItemType.mfl_anomaly]
class LongSectionContainer:
    """Container that exercises the normal overlap branch with behind data."""

    def __init__(self, primary_len: int = 80, behind_len: int = 40, step_m: float = 0.005):
        self.primary_len = primary_len
        self.behind_len = behind_len
        self.step_m = step_m
        self.angles = np.linspace(0, 360, 16)

        self.primary_log_distance = np.arange(primary_len, dtype=float) * step_m
        self.primary_data = np.ones((primary_len, len(self.angles)))
        self.primary_top = np.zeros(primary_len)

        self.behind_log_distance = -np.arange(behind_len, 0, -1, dtype=float) * step_m
        self.behind_data = np.ones((behind_len, len(self.angles)))
        self.behind_top = np.zeros(behind_len)

        self.output_anomalies = None

    def get_log_axis(self, buffer: int, channel: str) -> np.ndarray:
        del channel
        return self.behind_log_distance if buffer == 0 else self.primary_log_distance

    def get_data(self, buffer: int, channel: str):
        if buffer == 0:
            return self.behind_data if channel == "sensor" else self.behind_top
        return self.primary_data if channel == "sensor" else self.primary_top

    def get_circ_axis(self, *_args) -> np.ndarray:
        return self.angles

    def get_list(self, *args) -> list[ropc.rpc.MflAnomaly]:
        return self.output_anomalies if self.output_anomalies is not None else []

    def set_list(self, *_args) -> None:
        return None


def test_profile_anomaly_clustering_extension(anomalies):
    """Test the ProfileAnomalyClusteringExtension."""
    input_channel = "sensor"
    top_channel = "tool_top"
    diameter = 1.0

    container = Container(anomalies)
    test_filter = ProfileAnomalyClusteringExtension(input_channel, top_channel, diameter)

    test_filter.run(container)


def test_profile_anomaly_clustering_extension_with_affected_surface(anomalies):
    """Test the ProfileAnomalyClusteringExtension with an affected surface."""
    input_channel = "sensor"
    top_channel = "tool_top"
    diameter = 1.0
    affected_surface = ropc.rpc.AffectedSurface.wall_external

    container = Container(anomalies)
    test_filter = ProfileAnomalyClusteringExtension(
        input_channel, top_channel, diameter, affected_surface=affected_surface
    )

    test_filter.run(container)


def test_short_section_without_behind_does_not_trim_trailing_overlap(monkeypatch):
    """When overlap is disabled for short sections, the full primary section should be boxed."""
    captured = {}

    def fake_generate_clusters_from_profile(
        diameter,
        full_joint_data,
        previous_joint_data=None,
        overlap=0,
        debug=False,
        debug_output_dir=None,
        use_density_separation=False,
        pixel_depth_threshold=None,
        start_index=0,
    ):
        del diameter, previous_joint_data, debug, debug_output_dir, use_density_separation, pixel_depth_threshold
        captured["joint_len"] = len(full_joint_data.log_distance.data)
        captured["overlap"] = overlap
        return []

    monkeypatch.setattr("boxing_artemis.filters.pace.generate_clusters_from_profile", fake_generate_clusters_from_profile)

    container = SmallSectionContainer(with_behind=False)
    test_filter = ProfileAnomalyClusteringExtension("sensor", "tool_top", diameter=1.0)
    test_filter.run(container)

    assert captured["overlap"] == 0
    assert captured["joint_len"] == container.primary_len


def test_short_section_with_behind_does_not_trim_primary_tail(monkeypatch):
    """When combining behind data for short sections, keep all primary samples."""
    captured = {}

    def fake_generate_clusters_from_profile(
        diameter,
        full_joint_data,
        previous_joint_data=None,
        overlap=0,
        debug=False,
        debug_output_dir=None,
        use_density_separation=False,
        pixel_depth_threshold=None,
        start_index=0,
    ):
        del diameter, previous_joint_data, debug, debug_output_dir, use_density_separation, pixel_depth_threshold
        captured["joint_len"] = len(full_joint_data.log_distance.data)
        captured["overlap"] = overlap
        return []

    monkeypatch.setattr("boxing_artemis.filters.pace.generate_clusters_from_profile", fake_generate_clusters_from_profile)

    container = SmallSectionContainer(with_behind=True)
    test_filter = ProfileAnomalyClusteringExtension("sensor", "tool_top", diameter=1.0)
    test_filter.run(container)

    scale = np.diff(container.primary_log_distance)
    overlap = np.round(100 / (np.mean(scale) * 1000)).astype(int)

    assert captured["overlap"] == 0
    assert captured["joint_len"] == overlap + container.primary_len


def test_normal_section_with_behind_passes_overlap_window_as_previous_chunk(monkeypatch):
    """Normal overlap path should pass only the trailing behind window as previous context."""
    captured = {}

    def fake_generate_clusters_from_profile(
        diameter,
        full_joint_data,
        previous_joint_data=None,
        overlap=0,
        debug=False,
        debug_output_dir=None,
        use_density_separation=False,
        pixel_depth_threshold=None,
        start_index=0,
    ):
        del diameter, debug, debug_output_dir, use_density_separation, pixel_depth_threshold
        captured["joint_len"] = len(full_joint_data.log_distance.data)
        captured["prev_len"] = 0 if previous_joint_data is None else len(previous_joint_data.log_distance.data)
        captured["overlap"] = overlap
        captured["start_index"] = start_index
        return []

    monkeypatch.setattr("boxing_artemis.filters.pace.generate_clusters_from_profile", fake_generate_clusters_from_profile)

    container = LongSectionContainer()
    test_filter = ProfileAnomalyClusteringExtension("sensor", "tool_top", diameter=1.0)
    test_filter.run(container)

    scale = np.diff(container.primary_log_distance)
    overlap = np.round(100 / (np.mean(scale) * 1000)).astype(int)

    assert captured["overlap"] > 0
    assert captured["joint_len"] == container.primary_len
    assert captured["prev_len"] == overlap
    assert captured["start_index"] == round(container.primary_log_distance[0] / np.median(scale))
    