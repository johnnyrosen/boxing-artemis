"""Tests for the FusionExtractChannel type-set extension."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ropc = pytest.importorskip("ropc")

from boxing_artemis.type_set_extension.fusion_extract_channel import FusionExtractChannel


def test_fusion_extract_channel_init_sets_defaults(monkeypatch):
    """Default behaviour should match the configured copy channel settings."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel()

    assert extension.input_channels == ("DF_PROFILE_EXT", "DF_PROFILE_INT")
    assert extension.output_channel == "DF_PROFILE_EXTRACT"
    assert extension.write_to_srh5 is True


def test_fusion_extract_channel_enter_returns_self(monkeypatch):
    """The context manager should return the extension instance."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__enter__", lambda self: self)
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel()

    assert extension.__enter__() is extension


def test_fusion_extract_channel_extend_inserts_copied_channel(monkeypatch):
    """extend() should duplicate the requested source channel metadata to the output channel."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel(
        input_channels="DF_PROFILE_EXT",
        output_channel="DF_PROFILE_EXTRACT",
        write_to_srh5=False,
    )
    extension.find_by_name = Mock(return_value=SimpleNamespace(
        classification="classification-value",
        storage_type="storage-value",
        has_defect_data=True,
        sample_dimensions=[1, 2, 3],
        sensor_data_infos=["sensor-info"],
    ))
    extension.insert = Mock()

    extension.extend()

    extension.insert.assert_called_once_with(
        "DF_PROFILE_EXTRACT",
        "classification-value",
        "storage-value",
        True,
        [1, 2, 3],
        ["sensor-info"],
        serialize=False,
    )


def test_fusion_extract_channel_extend_raises_for_missing_channel(monkeypatch):
    """Missing input channels should fail with a clear ValueError."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel(input_channels="MISSING_CHANNEL", output_channel="DF_PROFILE_EXTRACT")
    extension.find_by_name = Mock(return_value=None)

    with pytest.raises(ValueError, match="Input channel 'MISSING_CHANNEL' not found"):
        extension.extend()


def test_fusion_extract_channel_default_falls_back_to_legacy_channel(monkeypatch):
    """Default channels should fall back to DF_PROFILE when the new channels are absent."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel()
    legacy = SimpleNamespace(
        classification="c", storage_type="s", has_defect_data=True, sample_dimensions=[1], sensor_data_infos=["i"]
    )
    extension.find_by_name = Mock(side_effect=lambda name: legacy if name == "DF_PROFILE" else None)
    extension.insert = Mock()

    extension.extend()

    assert extension.input_channels == ("DF_PROFILE",)
    extension.insert.assert_called_once()


def test_fusion_extract_channel_explicit_channels_do_not_fall_back(monkeypatch):
    """Explicitly requested channels must not be silently replaced."""
    monkeypatch.setattr(ropc.SensorDataTypeSetExtension, "__init__", lambda self: None)

    extension = FusionExtractChannel(input_channels=("DF_PROFILE_EXT", "DF_PROFILE_INT"))
    extension.find_by_name = Mock(return_value=None)

    with pytest.raises(ValueError, match="DF_PROFILE_EXT"):
        extension.extend()
