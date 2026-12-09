"""type set extension for ropc."""

import ropc

_DEFAULT_CHANNELS = ("DF_PROFILE_EXT", "DF_PROFILE_INT")
_LEGACY_CHANNEL = "DF_PROFILE"


class FusionExtractChannel(ropc.SensorDataTypeSetExtension):
    """Extension for the SensorDataTypeSet to add a fusion profile extract channel."""

    __version__ = "0.1"

    def __enter__(self):
        """Enter the context manager."""
        ropc.SensorDataTypeSetExtension.__enter__(self)
        return self

    def __init__(
        self,
        input_channels: tuple | list | str | None = None,
        output_channel: str = "DF_PROFILE_EXTRACT",
        write_to_srh5: bool = True,
    ):
        """Initialize the TypeSetExtension.

        Parameters
        ----------
        input_channels : tuple, list, str, or None
            Channel names, one channel per wall surface. Defaults to ``DF_PROFILE_EXT`` and
            ``DF_PROFILE_INT``; if those are absent from the type set, falls back to legacy ``DF_PROFILE``.
        output_channel : str
            New channel name to insert.
        write_to_srh5
            If true the data will be written to srh5 at the end of the chain
            when a srh5_writer is used. Otherwise the data will only be
            available during chain execution
        """
        ropc.SensorDataTypeSetExtension.__init__(self)
        self._use_default_channels = input_channels is None
        if input_channels is None:
            input_channels = _DEFAULT_CHANNELS
        elif isinstance(input_channels, str):
            input_channels = (input_channels,)
        self.input_channels = tuple(input_channels)
        self.output_channel = output_channel
        self.write_to_srh5 = write_to_srh5

    def extend(self) -> None:
        """Extend the channel set with a single copied output channel."""
        if (
            self._use_default_channels
            and any(self.find_by_name(c) is None for c in self.input_channels)
            and self.find_by_name(_LEGACY_CHANNEL) is not None
        ):
            self.input_channels = (_LEGACY_CHANNEL,)

        for input_channel in self.input_channels:
            source_channel = self.find_by_name(input_channel)
            if source_channel is None:
                msg = f"Input channel '{input_channel}' not found in SensorDataTypeSet."
                raise ValueError(msg)

        self.insert(
            self.output_channel,
            source_channel.classification,
            source_channel.storage_type,
            source_channel.has_defect_data,
            source_channel.sample_dimensions,
            source_channel.sensor_data_infos,
            serialize=self.write_to_srh5,
        )
