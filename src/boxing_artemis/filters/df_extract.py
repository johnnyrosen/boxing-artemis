"""Create the data fusion extract channel."""

import logging
from pathlib import Path

import numpy as np
import ropc
import xarray as xr

from boxing_artemis.algorithms.extract.extract_array import ExtractDataPreparer
from boxing_artemis.utils.anomalies import convert_mfl_anomaly_to_feature
from boxing_artemis.utils.debug.extract_debugging import ExtractDebugInputs, save_extract_debug_plots


class CreateFusionExtractChannel(ropc.AbstractFilter):
    """Create the data fusion extract channel.

    This filter takes the data fusion features and creates an extract channel which can be used to calculate
    burst pressures.

    Changelog
    ---------
    v0.1
        Add first version of algorithm
    """

    __version__ = "0.1"

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        input_channels: dict | str | None = None,
        output_channel: str = "DF_PROFILE_EXTRACT",
        diameter: float | None = None,
        logging_directory: Path | str | None = None,
        write_input_channels: bool = False,
        apply_tool_top: bool = False,
    ):
        """Initialize the chain.

        If ``write_input_channels`` is True, the input channels are also written to the output SRH5.
        """
        super().__init__(num_additional_buffers=0, num_forward_looking_buffers=0)
        self._use_default_channels = not input_channels
        if not input_channels:
            input_channels = {"wall_external": "DF_PROFILE_EXT", "wall_internal": "DF_PROFILE_INT"}
        elif isinstance(input_channels, str):
            input_channels = {"profile": input_channels}
        self.input_channels = input_channels
        # Channels used by run(); re-resolved from input_channels on every configure()
        self._active_channels = dict(input_channels)
        self.output_channel = output_channel
        self.write_input_channels = write_input_channels
        self.apply_tool_top = apply_tool_top
        self.diameter = diameter
        self.logging_directory = Path(logging_directory) if logging_directory is not None else None
        if self.logging_directory is not None:
            self.logging_directory.mkdir(parents=True, exist_ok=True)

    def configure(self, configuration: ropc.AbstractFilterConfigurator):
        """Set required and provided channels.

        Parameters
        ----------
        configuration
            Ropc internal functionality
        """
        active_channels = dict(self.input_channels)
        if self._use_default_channels:
            # Requiring a missing channel raises; fall back to the legacy single profile channel
            try:
                configuration.require(list(active_channels.values()))
            except Exception:
                logging.debug("DF_PROFILE_EXT/DF_PROFILE_INT not available, falling back to DF_PROFILE")
                active_channels = {"profile": "DF_PROFILE"}
        self._active_channels = active_channels

        required_channels = [*active_channels.values(), "MFL_FIXED_1_MM_TOP", ropc.rpc.ItemType.mfl_anomaly]
        provided_channels = [self.output_channel]
        if self.write_input_channels:
            provided_channels = [*active_channels.values(), *provided_channels]

        configuration.require(required_channels)
        configuration.provide(provided_channels)

    def run(self, container: ropc.DevContainer):
        """Execute the chain.

        Parameters
        ----------
        container
            Ropc internal functionality
        """
        primary_channel = next(iter(self._active_channels.values()))
        log_distance = container.get_log_axis(0, primary_channel)

        if len(log_distance) == 0:
            return

        channel_data = {}
        for surface_key, channel_name in self._active_channels.items():
            data = container.get_data(0, channel_name)
            channel_data[surface_key] = data

        anomalies = container.get_list(0, ropc.rpc.ItemType.mfl_anomaly)
        angles = container.get_circ_axis(primary_channel, "degree")

        if any(data is None for data in channel_data.values()):
            logging.debug("Current chunk is unavailable, nothing to do")
            logging.debug(
                "Finished extract chunk: input_log_distance=[%.6f, %.6f], current_data=None",
                float(log_distance[0]),
                float(log_distance[-1]),
            )
            return

        target_data = container.get_data(0, self.output_channel)
        if len(anomalies) == 0:
            logging.debug(
                "No anomalies in chunk %.6f to %.6f, nothing to do",
                float(log_distance[0]),
                float(log_distance[-1]),
            )
            target_data[:] = np.zeros_like(target_data)
            return

        tool_top = np.asarray(container.get_data(0, "MFL_FIXED_1_MM_TOP")).reshape(-1)

        current_anomaly_count = len(anomalies)
        logging.debug(
            "Loaded %d mfl_anomaly entries from container",
            current_anomaly_count,
        )

        dataset_vars = {surface_key: (("log_distance", "angles"), data) for surface_key, data in channel_data.items()}
        dataset_vars["tool_top"] = ("log_distance", tool_top)

        profile_dataset = xr.Dataset(
            dataset_vars,
            coords={
                "log_distance": log_distance,
                "angles": angles,
            },
        )
        extract_preparer = ExtractDataPreparer(
            profile_dataset,
            logging_directory=self.logging_directory,
            diameter=self.diameter,
        )
        features = [convert_mfl_anomaly_to_feature(anomaly) for anomaly in anomalies]

        def _is_feature_anomaly(anomaly: object) -> bool:
            sp_anomaly = getattr(anomaly, "sp_anomaly", None)
            type_name = getattr(sp_anomaly, "type_name", None)
            if type_name is None:
                return True
            return str(type_name).strip().upper() not in {"MELO-NOTC", "NOTH"}

        extract_data = extract_preparer.prune_data(features)

        if self.logging_directory is not None:
            feature_anomalies = [anomaly for anomaly in anomalies if _is_feature_anomaly(anomaly)]
            primary_data = next(iter(channel_data.values()))
            save_extract_debug_plots(
                ExtractDebugInputs(
                    current_data=primary_data,
                    extract_data=extract_data,
                    log_distance=log_distance,
                    angles=angles,
                    feature_anomalies=feature_anomalies,
                    output_dir=self.logging_directory,
                    contour_block_size=extract_preparer.contour_block_size,
                    contour_threshold=extract_preparer.contour_threshold,
                )
            )

        extract_data = extract_data if self.apply_tool_top else self._unwarp_tool_top(extract_data, tool_top)
        target_data[: extract_data.shape[0], : extract_data.shape[1]] = extract_data

    @staticmethod
    def _unwarp_tool_top(data: np.ndarray, tool_top: np.ndarray) -> np.ndarray:
        """Roll each row so column j holds the value at angle ``angle_j + tool_top`` (tool -> pipe coordinates).

        Shifts are rounded to whole columns (no interpolation). Debug plots are saved before this step, in tool coordinates.
        """
        num_rows, num_cols = data.shape
        angle_step = 360.0 / num_cols
        shifts = np.round(tool_top[:num_rows] / angle_step).astype(int)
        column_indices = (np.arange(num_cols)[np.newaxis, :] + shifts[:, np.newaxis]) % num_cols
        return np.take_along_axis(data, column_indices, axis=1)
