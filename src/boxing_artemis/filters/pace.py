"""Filter to box features in profile data."""

import logging

import numpy as np
import ropc
import xarray as xr

from boxing_artemis.algorithms.pace import generate_clusters_from_profile
from boxing_artemis.utils.anomalies import (
    get_mfl_anomalies_from_boxes_in_tool_coordinates,
)
from boxing_artemis.utils.image_manipulation import global_row_origin


class ProfileAnomalyClusteringExtension(ropc.AbstractFilter):
    """Boxing filter to box features in profile data.

    Changelog
    ---------
    v0.1
        Add first version of algorithm
    v0.2
        Add support for concurrent filters with different channels and affected surfaces
    """

    __version__ = "0.2"

    def __init__(  # noqa PLR0913, PLR0917
        self,
        input_channel: str,
        top_channel: str,
        diameter: float,
        debug: bool = False,
        debug_output_dir: str | None = None,
        use_density_separation: bool = True,
        pixel_depth_threshold: float | None = None,
        affected_surface: ropc.rpc.AffectedSurface | None = None,
    ):
        """Initialize the chain."""
        super().__init__(num_additional_buffers=1, num_forward_looking_buffers=0)
        self.input_channel = input_channel
        self.top_channel = top_channel
        self.diameter = diameter
        self.debug = debug
        self.debug_output_dir = debug_output_dir
        self.use_density_separation = use_density_separation
        self.pixel_depth_threshold = pixel_depth_threshold
        self.affected_surface = affected_surface

    def configure(self, configuration: ropc.AbstractFilterConfigurator):
        """Set required and provided channels.

        Parameters
        ----------
        configuration
            Ropc internal functionality
        """
        required_channels = [self.input_channel, self.top_channel, ropc.rpc.ItemType.mfl_anomaly]
        provided_channels = [ropc.rpc.ItemType.mfl_anomaly]

        try:
            configuration.require(required_channels)
        except KeyError:
            configuration.require(required_channels[0:2])
        configuration.provide(provided_channels)

    def run(self, container: ropc.DevContainer):
        """Execute the chain.

        Parameters
        ----------
        container
            Ropc internal functionality
        """
        container_anoms: list[ropc.rpc.MflAnomaly] = container.get_list(1, ropc.rpc.ItemType.mfl_anomaly)
        behind_log_distance = container.get_log_axis(0, self.input_channel)
        log_distance = container.get_log_axis(1, self.input_channel)

        if len(log_distance) == 0:
            logging.debug("Empty buffer, nothing to do")
            return

        scale = np.diff(log_distance)
        overlap_distance = 100  # mm, this is the distance over which we want
        overlap = np.round(overlap_distance / (np.mean(scale) * 1000)).astype(int)  # Convert to number of pixels

        behind_data = container.get_data(0, self.input_channel)
        behind_tool_top = container.get_data(0, self.top_channel)
        primary_data = container.get_data(1, self.input_channel)
        primary_tool_top = container.get_data(1, self.top_channel)
        angles = container.get_circ_axis(self.input_channel, "degree")
        if len(log_distance) <= 2 * overlap and behind_data is None:
            joint_data = self._create_dataset(primary_data, primary_tool_top, log_distance, angles)
            previous_joint_data = None
            overlap = 0
            logging.debug("Not enough data for overlap, using only joint body")
        elif len(log_distance) <= 2 * overlap:
            joint_data = self._create_dataset(
                np.concatenate([behind_data[-overlap:], primary_data]),
                np.concatenate([behind_tool_top[-overlap:], primary_tool_top]),
                np.concatenate([behind_log_distance[-overlap:], log_distance]),
                angles,
            )
            previous_joint_data = None
            overlap = 0
            logging.debug("Not enough data for overlap, combining weld and joint body")
        else:
            joint_data = self._create_dataset(primary_data, primary_tool_top, log_distance, angles)
            previous_joint_data = (
                self._create_dataset(
                    behind_data[-overlap:],
                    behind_tool_top[-overlap:],
                    behind_log_distance[-overlap:],
                    angles,
                )
                if behind_data is not None
                else None
            )

        boxes = generate_clusters_from_profile(
            self.diameter,
            joint_data,
            previous_joint_data,
            overlap,
            debug=self.debug,
            debug_output_dir=self.debug_output_dir,
            use_density_separation=self.use_density_separation,
            pixel_depth_threshold=self.pixel_depth_threshold,
            start_index=global_row_origin(joint_data.log_distance.data),
        )

        anoms = get_mfl_anomalies_from_boxes_in_tool_coordinates(boxes)
        logging.debug(
            "Found %d anomalies in section %.3f m to %.3f m",
            len(anoms),
            log_distance[0],
            log_distance[-1],
        )

        if self.affected_surface is not None:
            anoms = self._assign_affected_surface(anoms, self.affected_surface)

        container_anoms += anoms

        container.set_list(1, ropc.rpc.ItemType.mfl_anomaly, container_anoms)

    def _assign_affected_surface(
        self, anomalies: list[ropc.rpc.MflAnomaly], affected_surface: ropc.rpc.AffectedSurface
    ) -> list:
        """Assign the affected surface to the anomalies."""
        for anom in anomalies:
            anom.sp_anomaly.affected_surface = affected_surface
        return anomalies

    @staticmethod
    def _create_dataset(
        data: np.ndarray, tool_top: np.ndarray, log_distance: np.ndarray, angles: np.ndarray
    ) -> xr.Dataset:
        """Create an xarray dataset from the data."""
        return xr.Dataset(
            {
                "profile": (("log_distance", "angles"), data),
                "tool_top": (("log_distance"), tool_top.flatten()),
            },
            coords={
                "log_distance": log_distance,
                "angles": angles,
            },
        )

    @staticmethod
    def _filter_anomalies(anomalies: list, log_distance: np.ndarray, overlap: int):
        """Filter anomalies based on the log distance."""
        joint_log_distance = log_distance if overlap == 0 else log_distance[overlap:-overlap]

        return [
            anom
            for anom in anomalies
            if anom.sp_anomaly.sp_distance > joint_log_distance[0]
            and anom.sp_anomaly.sp_distance < joint_log_distance[-1]
        ]
