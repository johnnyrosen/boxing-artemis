"""Pre-classifier pipeline for propagating MFL-A anomaly type labels onto Data Fusion anomaly boxes."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import ropc

from boxing_artemis.algorithms.dbscan_clustering import DBSCANClustering
from boxing_artemis.utils.anomalies import get_boxes_in_pipe_coordinates_from_mfl_anomalies
from boxing_artemis.utils.box_operations import combine_unique_types, overlap
from boxing_artemis.utils.coordinates import PipeCoordinates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreClassification:
    """A single fusion anomaly's classification result: combined MFL type(s) and affected surface(s)."""

    pc_type: str
    pc_aff_sur: str | None = None


@dataclass
class ClusteringResult:
    """Result of the clustering-based pre-classifier."""

    fusion_classifications: dict[str, PreClassification] = field(default_factory=dict)
    cluster_boxes: list[PipeCoordinates] = field(default_factory=list)


def _clean_cluster_type(type_str: str) -> str:
    """Strip MELO-NOTC prefix and trim punctuation/whitespace."""
    cleaned = type_str.replace("MELO-NOTC", "").strip("-_ ")
    if cleaned.startswith(";"):
        cleaned = cleaned[1:].strip()
    return cleaned


def _build_cluster_classifications(
    fusion_anomalies: list[ropc.rpc.MflAnomaly],
    clusters: list[PipeCoordinates],
) -> dict[str, PreClassification]:
    """Build a classification dict for each fusion anomaly whose significant point falls inside a cluster.

    Fusion anomalies and clusters are both swept in distance order, so only clusters whose distance
    range currently spans the fusion anomaly's sp_distance are checked for arc containment. This avoids
    the full len(fusion_anomalies) * len(clusters) comparison of a naive nested loop.

    Note: when two clusters overlap in distance range, the tie-break for which one "wins" is by
    ascending x_min (earliest-starting cluster first) rather than input list order.
    """
    if not fusion_anomalies or not clusters:
        return {}

    sorted_fusion = sorted(fusion_anomalies, key=lambda a: a.sp_anomaly.sp_distance)
    clusters_by_start = sorted(clusters, key=lambda c: c.x_min)

    classifications: dict[str, PreClassification] = {}
    active: list[PipeCoordinates] = []
    next_cluster_idx = 0

    for fusion_anomaly in sorted_fusion:
        dist = fusion_anomaly.sp_anomaly.sp_distance

        while next_cluster_idx < len(clusters_by_start) and clusters_by_start[next_cluster_idx].x_min <= dist:
            active.append(clusters_by_start[next_cluster_idx])
            next_cluster_idx += 1

        active = [cluster for cluster in active if cluster.x_max >= dist]

        for cluster in active:
            if cluster.in_arc(angle=fusion_anomaly.sp_anomaly.sp_angle, closed=True):
                pc_aff_sur = str(cluster.affected_surface) if cluster.affected_surface is not None else None
                classifications[fusion_anomaly.sp_anomaly.anomaly_id] = PreClassification(
                    pc_type=cluster.type_name,
                    pc_aff_sur=pc_aff_sur,
                )
                break

    return classifications


def _find_bucket_index(dist: float, weld_segments: list[tuple[float, float]], n: int) -> int:
    """Return the bucket index for a box at the given sp_distance.

    Index 0 is the pre-first-weld edge, indices 1..n map to weld_segments[0..n-1],
    and index n+1 is the post-last-weld edge (also used for gaps between segments).
    """
    if dist < weld_segments[0][0]:
        return 0
    if dist > weld_segments[-1][1]:
        return n + 1
    for i, (start, end) in enumerate(weld_segments):
        if start <= dist <= end:
            return i + 1
    # dist falls in a gap between non-contiguous segments; treat as post-last
    return n + 1


def _bucket_boxes_by_segment(
    boxes: list,
    weld_segments: list[tuple[float, float]],
    key: Callable = lambda box: box.sp_distance,
) -> list[list]:
    """
    Assign items to weld-segment buckets by sp_distance (read via `key`).

    Bucket layout (when weld_segments is non-empty):
    - bucket[0]       : items with sp_distance < weld_segments[0][0]  (pre-first-weld edge)
    - bucket[1..n]    : items within weld_segments[0..n-1]
    - bucket[n+1]     : items with sp_distance > weld_segments[-1][1] (post-last-weld edge)

    When weld_segments is empty, returns a single bucket containing all items.

    Parameters
    ----------
    boxes
        Items to bucket. By default expected to expose an `sp_distance` attribute;
        pass `key` to bucket arbitrary items (e.g. tuples) instead.
    weld_segments
        Sorted list of (start, end) weld-to-weld intervals.
    key
        Callable extracting the sp_distance value from each item. Defaults to `item.sp_distance`.
    """
    if not weld_segments:
        return [list(boxes)]

    n = len(weld_segments)
    buckets: list[list] = [[] for _ in range(n + 2)]

    for box in boxes:
        idx = _find_bucket_index(key(box), weld_segments, n)
        buckets[idx].append(box)

    return buckets


def run_pre_classifier_by_overlap(
    mfl_anomalies: list[ropc.rpc.MflAnomaly],
    fusion_anomalies: list[ropc.rpc.MflAnomaly],
    weld_segments: list[tuple[float, float]],
) -> dict[str, PreClassification]:
    """
    Match MFL-A boxes to Data Fusion boxes by spatial overlap.

    Does not filter or mutate its inputs -- callers are responsible for any MFL anomaly filtering
    (e.g. by ALOC_CLASS) before calling this function.

    Parameters
    ----------
    mfl_anomalies
        MFL-A anomaly list, already filtered by the caller.
    fusion_anomalies
        Data Fusion anomaly list.
    weld_segments
        Sorted list of (start_dist, end_dist) weld-to-weld intervals. Pass an empty list to
        match all boxes together regardless of weld segment.

    Returns
    -------
    dict[str, PreClassification]
        Keyed by fusion anomaly ID. Fusion anomalies with no overlapping MFL box are absent.
    """
    mfl_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(mfl_anomalies)
    fusion_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(fusion_anomalies)
    fusion_pairs = list(zip(fusion_anomalies, fusion_boxes, strict=True))

    mfl_buckets = _bucket_boxes_by_segment(mfl_boxes, weld_segments)
    fusion_buckets = _bucket_boxes_by_segment(fusion_pairs, weld_segments, key=lambda pair: pair[1].sp_distance)

    classifications: dict[str, PreClassification] = {}
    for mfl_bucket, fusion_bucket in zip(mfl_buckets, fusion_buckets, strict=True):
        for fusion_anomaly, fusion_box in fusion_bucket:
            matches = [
                mfl_box for mfl_box in mfl_bucket if overlap(fusion_box, mfl_box) or overlap(mfl_box, fusion_box)
            ]
            if matches:
                pc_type = combine_unique_types([box.type_name for box in matches])
                pc_aff_sur = (
                    combine_unique_types([box.affected_surface for box in matches if box.affected_surface is not None])
                    or None
                )
                classifications[fusion_anomaly.sp_anomaly.anomaly_id] = PreClassification(pc_type, pc_aff_sur)

    logger.info("Fusion anomalies classified via overlap: %d / %d", len(classifications), len(fusion_anomalies))
    return classifications


def run_pre_classifier_by_clustering(
    mfl_anomalies: list[ropc.rpc.MflAnomaly],
    fusion_anomalies: list[ropc.rpc.MflAnomaly],
    outer_diameter_m: float,
    weld_segments: list[tuple[float, float]],
) -> ClusteringResult:
    """
    Cluster MFL-A boxes per weld segment using DBSCAN and classify fusion anomalies by cluster membership.

    Does not filter or mutate its inputs -- callers are responsible for any MFL anomaly filtering
    (e.g. by ALOC_CLASS) before calling this function.

    Parameters
    ----------
    mfl_anomalies
        MFL-A anomaly list, already filtered by the caller.
    fusion_anomalies
        Data Fusion anomaly list.
    outer_diameter_m
        Outer diameter of the pipe in metres, used for angle-to-meters conversion during clustering.
    weld_segments
        Sorted list of (start_dist, end_dist) weld-to-weld intervals. Pass an empty list to
        cluster all boxes together regardless of weld segment.

    Returns
    -------
    ClusteringResult
        `fusion_classifications` keyed by fusion anomaly ID (absent if no cluster contains it),
        plus the `cluster_boxes` themselves.
    """
    mfl_boxes = get_boxes_in_pipe_coordinates_from_mfl_anomalies(mfl_anomalies)
    mfl_boxes_sorted = sorted(mfl_boxes, key=lambda box: box.x_min)

    buckets = _bucket_boxes_by_segment(mfl_boxes_sorted, weld_segments)

    all_clusters: list[PipeCoordinates] = []
    for bucket in buckets:
        if not bucket:
            continue
        bucket_clusters = DBSCANClustering.cluster_boxes(bucket, diameter=outer_diameter_m)
        all_clusters.extend(bucket_clusters)

    cleaned_clusters = []
    for cluster in all_clusters:
        if isinstance(cluster.type_name, str):
            cluster.type_name = _clean_cluster_type(cluster.type_name)
        if cluster.type_name:
            cleaned_clusters.append(cluster)

    logger.info("Clusters after cleaning: %d", len(cleaned_clusters))

    fusion_classifications = _build_cluster_classifications(fusion_anomalies, cleaned_clusters)
    logger.info(
        "Fusion anomalies classified via clustering: %d / %d", len(fusion_classifications), len(fusion_anomalies)
    )

    return ClusteringResult(fusion_classifications=fusion_classifications, cluster_boxes=cleaned_clusters)
