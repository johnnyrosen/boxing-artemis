"""Replace internal-surface anomalies from the external list with overlapping internal boxes."""

import logging

import ropc

from boxing_artemis.utils.anomalies import get_boxes_in_pipe_coordinates_from_mfl_anomalies
from boxing_artemis.utils.box_operations import overlap

logger = logging.getLogger(__name__)


def _anomaly_guid(anomaly: ropc.rpc.MflAnomaly) -> str:
    return anomaly.sp_anomaly.anomaly_id


def _with_anomaly_id(anomalies: list[ropc.rpc.MflAnomaly], role: str) -> list[ropc.rpc.MflAnomaly]:
    """Return anomalies that have an anomaly_id, logging a warning for each one skipped."""
    valid = []
    for anomaly in anomalies:
        if _anomaly_guid(anomaly):
            valid.append(anomaly)
        else:
            logger.warning("Skipping %s MFL anomaly missing sp_anomaly.anomaly_id", role)
    return valid


def swap_internal_boxes(
    external_anomalies: list[ropc.rpc.MflAnomaly],
    internal_anomalies: list[ropc.rpc.MflAnomaly],
) -> dict[str, list[str]]:
    """Map each external anomaly GUID to the GUIDs of the internal anomalies overlapping it (empty if none)."""
    external_anomalies = _with_anomaly_id(external_anomalies, "external")
    internal_anomalies = _with_anomaly_id(internal_anomalies, "internal")
    internal_guids = [_anomaly_guid(anomaly) for anomaly in internal_anomalies]
    internal_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(internal_anomalies)
    external_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(external_anomalies)
    swaps = {}

    for external_anomaly, external_box in zip(external_anomalies, external_boxes, strict=True):
        external_guid = _anomaly_guid(external_anomaly)
        replacement_guids = [
            guid
            for guid, internal_box in zip(internal_guids, internal_boxes, strict=True)
            if overlap(external_box, internal_box)
        ]
        swaps[external_guid] = replacement_guids

    return swaps


def apply_internal_box_swap(
    external_anomalies: list[ropc.rpc.MflAnomaly],
    internal_anomalies: list[ropc.rpc.MflAnomaly],
    swaps: dict[str, list[str]],
) -> list[ropc.rpc.MflAnomaly]:
    """Replace swapped external anomalies with their internal anomalies, emitting each internal anomaly once."""
    internal_by_guid = {_anomaly_guid(anomaly): anomaly for anomaly in _with_anomaly_id(internal_anomalies, "internal")}
    fused_anomalies = []
    emitted_guids = set()

    for external_anomaly in external_anomalies:
        # External anomalies without an ID can't be swapped, so they pass through unchanged.
        replacement_guids = swaps.get(_anomaly_guid(external_anomaly))
        is_internal = external_anomaly.sp_anomaly.affected_surface == ropc.rpc.AffectedSurface.wall_internal
        if not is_internal or not replacement_guids:
            fused_anomalies.append(external_anomaly)
            continue
        new_guids = [guid for guid in replacement_guids if guid not in emitted_guids]
        if not new_guids:
            logger.warning(
                "External MFL anomaly %s dropped: all overlapping internal anomalies %s were already emitted",
                _anomaly_guid(external_anomaly),
                replacement_guids,
            )
        for guid in new_guids:
            fused_anomalies.append(internal_by_guid[guid])
            emitted_guids.add(guid)

    return fused_anomalies
