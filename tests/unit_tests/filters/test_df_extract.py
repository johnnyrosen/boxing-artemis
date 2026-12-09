"""Tests for df_extract filter list access behavior."""

from unittest.mock import Mock, call

import numpy as np
import ropc

import boxing_artemis.filters.df_extract as df_extract
from boxing_artemis.filters.df_extract import CreateFusionExtractChannel


def test_run_reads_mfl_anomaly_lists_from_container(monkeypatch):
    """Filter reads current and next mfl_anomaly lists from the container."""
    extract_filter = CreateFusionExtractChannel(input_channels="DF_PROFILE", output_channel="DF_PROFILE_EXTRACT")
    monkeypatch.setattr(df_extract, "convert_mfl_anomaly_to_feature", lambda _anomaly: {"type": "feature"})

    preparer = Mock()
    preparer.prune_data.return_value = np.array([[9.0, 8.0], [7.0, 6.0]])
    monkeypatch.setattr(
        df_extract,
        "ExtractDataPreparer",
        lambda *args, **kwargs: preparer,
    )

    container = Mock()
    output_buffer = np.zeros((2, 2))
    container.get_log_axis.side_effect = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    container.get_data.side_effect = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        output_buffer,
        # np.array([[5.0, 6.0], [7.0, 8.0]]),
        np.array([5.0, 6.0]),
    ]
    container.get_list.side_effect = [[object()], [object()]]
    container.get_circ_axis.return_value = np.array([0.0, 180.0])

    extract_filter.run(container)

    assert container.get_list.call_args_list == [
        call(0, ropc.rpc.ItemType.mfl_anomaly),
    ]
    assert np.array_equal(output_buffer, preparer.prune_data.return_value)


def test_run_clears_output_buffer_before_partial_write(monkeypatch):
    """Output buffer is reset so stale values do not survive partial writes."""
    extract_filter = CreateFusionExtractChannel(input_channels="DF_PROFILE", output_channel="DF_PROFILE_EXTRACT")
    monkeypatch.setattr(df_extract, "convert_mfl_anomaly_to_feature", lambda _anomaly: {"type": "feature"})

    preparer = Mock()
    preparer.prune_data.return_value = np.array([[9.0, 8.0, 0.0], [7.0, 6.0, 0.0]])
    monkeypatch.setattr(
        df_extract,
        "ExtractDataPreparer",
        lambda *args, **kwargs: preparer,
    )

    container = Mock()
    output_buffer = np.full((2, 3), 5.0)
    container.get_log_axis.side_effect = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
    container.get_data.side_effect = [
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        output_buffer,
        np.array([[5.0, 5.0, 5.0]]),
        np.array([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]),
    ]
    container.get_list.side_effect = [[object()], [object()]]
    container.get_circ_axis.return_value = np.array([0.0, 120.0, 240.0])

    extract_filter.run(container)

    expected = np.array(
        [
            [9.0, 8.0, 0.0],
            [7.0, 6.0, 0.0],
        ]
    )
    assert np.array_equal(output_buffer, expected)


def test_configure_registers_required_and_provided_channels():
    """configure() should register the expected input, tool-top, and anomaly channels."""
    extract_filter = CreateFusionExtractChannel("DF_PROFILE", "DF_PROFILE_EXTRACT", write_input_channels=True)
    configurator = Mock()

    extract_filter.configure(configurator)

    configurator.require.assert_called_once_with(
        ["DF_PROFILE", "MFL_FIXED_1_MM_TOP", ropc.rpc.ItemType.mfl_anomaly]
    )
    configurator.provide.assert_called_once_with(["DF_PROFILE", "DF_PROFILE_EXTRACT"])


def test_configure_registers_multiple_input_channels():
    """configure() should register all surface input channels when passed as a dict."""
    extract_filter = CreateFusionExtractChannel(
        input_channels={"wall_external": "DF_PROFILE_EXT", "wall_internal": "DF_PROFILE_INT"},
        output_channel="DF_PROFILE_EXTRACT",
    )
    configurator = Mock()

    extract_filter.configure(configurator)

    configurator.require.assert_called_once_with(
        ["DF_PROFILE_EXT", "DF_PROFILE_INT", "MFL_FIXED_1_MM_TOP", ropc.rpc.ItemType.mfl_anomaly]
    )
    configurator.provide.assert_called_once_with(["DF_PROFILE_EXTRACT"])


def test_run_with_multiple_input_channels_builds_multi_surface_dataset(monkeypatch):
    """run() creates an xarray dataset containing all configured surface data arrays."""
    extract_filter = CreateFusionExtractChannel(
        input_channels={"wall_external": "DF_PROFILE_EXT", "wall_internal": "DF_PROFILE_INT"},
        output_channel="DF_PROFILE_EXTRACT",
    )
    monkeypatch.setattr(df_extract, "convert_mfl_anomaly_to_feature", lambda anomaly: anomaly)

    captured_dataset = []

    class DummyPreparer:
        def __init__(self, dataset, **kwargs):
            captured_dataset.append(dataset)
            self.contour_block_size = (1, 1)
            self.contour_threshold = 0.5

        def prune_data(self, features):
            return np.array([[5.0, 6.0], [7.0, 8.0]])

    monkeypatch.setattr(df_extract, "ExtractDataPreparer", DummyPreparer)

    container = Mock()
    ext_data = np.array([[1.0, 2.0], [3.0, 4.0]])
    int_data = np.array([[5.0, 6.0], [7.0, 8.0]])
    output_buffer = np.zeros((2, 2))
    tool_top = np.array([0.0, 0.0])

    container.get_log_axis.return_value = np.array([1.0, 2.0])
    container.get_data.side_effect = [ext_data, int_data, output_buffer, tool_top]
    container.get_list.return_value = [{"type": "feature", "affected_surface": "wall_internal"}]
    container.get_circ_axis.return_value = np.array([0.0, 180.0])

    extract_filter.run(container)

    assert len(captured_dataset) == 1
    ds = captured_dataset[0]
    assert "wall_external" in ds
    assert "wall_internal" in ds
    assert "tool_top" in ds
    np.testing.assert_array_equal(ds["wall_external"].data, ext_data)
    np.testing.assert_array_equal(ds["wall_internal"].data, int_data)
    np.testing.assert_array_equal(output_buffer, np.array([[5.0, 6.0], [7.0, 8.0]]))


def test_run_selects_correct_channels_for_internal_and_external_features():
    """CreateFusionExtractChannel should route internal features to the internal channel and external features to the external channel."""
    extract_filter = CreateFusionExtractChannel(
        input_channels={"wall_external": "DF_PROFILE_EXT", "wall_internal": "DF_PROFILE_INT"},
        output_channel="DF_PROFILE_EXTRACT",
    )

    ext_anomaly = ropc.rpc.MflAnomaly(
        sp_anomaly=ropc.rpc.SignificantPointAnomaly(
            anomaly_id="ext-1",
            rectangle=ropc.rpc.TubeRectangle(
                distances=ropc.rpc.Interval(0.0, 1.0),
                angles=ropc.rpc.Interval(0.0, 90.0),
            ),
            type_name="CORR",
            sp_distance=0.0,
            sp_angle=0.0,
            sp_depth=40.0,
            tool_sig_pos=0.0,
            affected_surface=ropc.rpc.AffectedSurface.wall_external,
            comment="",
        ),
        calculated_rectangle=ropc.rpc.TubeRectangle(
            distances=ropc.rpc.Interval(0.0, 1.0),
            angles=ropc.rpc.Interval(0.0, 90.0),
        ),
    )

    int_anomaly = ropc.rpc.MflAnomaly(
        sp_anomaly=ropc.rpc.SignificantPointAnomaly(
            anomaly_id="int-1",
            rectangle=ropc.rpc.TubeRectangle(
                distances=ropc.rpc.Interval(2.0, 3.0),
                angles=ropc.rpc.Interval(180.0, 270.0),
            ),
            type_name="CORR",
            sp_distance=2.0,
            sp_angle=180.0,
            sp_depth=60.0,
            tool_sig_pos=180.0,
            affected_surface=ropc.rpc.AffectedSurface.wall_internal,
            comment="",
        ),
        calculated_rectangle=ropc.rpc.TubeRectangle(
            distances=ropc.rpc.Interval(2.0, 3.0),
            angles=ropc.rpc.Interval(180.0, 270.0),
        ),
    )

    # External array has defect signal only at (0, 0); internal array has defect signal only at (2, 2)
    ext_data = np.zeros((4, 4))
    ext_data[0, 0] = 40.0

    int_data = np.zeros((4, 4))
    int_data[2, 2] = 60.0

    output_buffer = np.zeros((4, 4))
    tool_top = np.zeros(4)

    container = Mock()
    container.get_log_axis.return_value = np.array([0.0, 1.0, 2.0, 3.0])
    container.get_circ_axis.return_value = np.array([0.0, 90.0, 180.0, 270.0])
    container.get_list.return_value = [ext_anomaly, int_anomaly]

    def _get_data_dispatch(_buffer_index, channel_name):
        if channel_name == "DF_PROFILE_EXT":
            return ext_data
        if channel_name == "DF_PROFILE_INT":
            return int_data
        if channel_name == "DF_PROFILE_EXTRACT":
            return output_buffer
        if channel_name == "MFL_FIXED_1_MM_TOP":
            return tool_top
        raise ValueError(f"Unexpected channel: {channel_name}")

    container.get_data.side_effect = _get_data_dispatch

    extract_filter.run(container)

    # Verify both surface channels were queried
    assert call(0, "DF_PROFILE_EXT") in container.get_data.call_args_list
    assert call(0, "DF_PROFILE_INT") in container.get_data.call_args_list

    # Verify that external defect is extracted from DF_PROFILE_EXT and internal defect from DF_PROFILE_INT
    assert output_buffer[0, 0] == 40.0
    assert output_buffer[2, 2] == 60.0
    assert output_buffer[0, 2] == 0.0
    assert output_buffer[2, 0] == 0.0


def test_run_writes_pruned_data_and_debug_plots(monkeypatch, tmp_path):
    """Feature extraction should prune data and save debug plots when a logging directory is configured."""
    extract_filter = CreateFusionExtractChannel(
        "DF_PROFILE",
        "DF_PROFILE_EXTRACT",
        logging_directory=tmp_path,
    )

    noth_anomaly = Mock()
    noth_anomaly.sp_anomaly.type_name = "NOTH"

    feature_anomaly = Mock()
    feature_anomaly.sp_anomaly.type_name = "CRACK"

    monkeypatch.setattr(df_extract, "convert_mfl_anomaly_to_feature", lambda anomaly: {"id": anomaly})

    preparer = Mock()
    preparer.prune_data.return_value = np.array([[7.0, 8.0], [9.0, 10.0]])
    monkeypatch.setattr(df_extract, "ExtractDataPreparer", lambda *args, **kwargs: preparer)

    save_debug = Mock()
    monkeypatch.setattr(df_extract, "save_extract_debug_plots", save_debug)

    container = Mock()
    current_data = np.array([[1.0, 2.0], [3.0, 4.0]])
    output_buffer = np.zeros((4, 4))
    tool_top = np.array([0.5, 0.7])
    container.get_log_axis.return_value = np.array([1.0, 2.0])
    container.get_data.side_effect = [current_data, output_buffer, tool_top]
    container.get_list.return_value = [noth_anomaly, feature_anomaly]
    container.get_circ_axis.return_value = np.array([0.0, 180.0])

    extract_filter.run(container)

    np.testing.assert_array_equal(output_buffer[:2, :2], preparer.prune_data.return_value)
    save_debug.assert_called_once()

    debug_inputs = save_debug.call_args.args[0]
    assert debug_inputs.feature_anomalies == [feature_anomaly]
    assert debug_inputs.extract_data.shape == (2, 2)
