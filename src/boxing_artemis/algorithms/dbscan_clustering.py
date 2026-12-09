"""Function to cluster box peaks using DBSCAN algorithm."""

import logging

import numpy as np
from sklearn.cluster import DBSCAN

from boxing_artemis.utils.box_operations import combine_boxes
from boxing_artemis.utils.coordinates import PipeCoordinates, convert_angle_to_meters
from boxing_artemis.utils.statistics import estimate_eps


class DBSCANClustering:
    """Class to cluster box peaks using DBSCAN algorithm."""

    @classmethod
    def cluster_boxes(
        cls,
        boxes: list[PipeCoordinates],
        diameter: float,
        eps: float | None = None,
        min_samples: int = 2,
    ) -> list[PipeCoordinates]:
        """
        Cluster boxes using DBSCAN and generate a large box that contains all the clustered boxes.

        Parameters
        ----------
        boxes
            Coordinates of the boxes to be clustered.
        diameter
            The diameter of the pipe.
        eps
            The maximum distance between two samples for one to be considered as in the neighborhood of the other.
        min_samples
            Total number of samples (or total weight) in a neighborhood for a point to be considered as a core point.

        Returns
        -------
        clustered_boxes
            A list of coordinates of the clustered boxes.
        """
        if len(boxes) < 2 * min_samples:
            return boxes  # No need to cluster if there are not enough boxes

        # Convert boxes to an array of box centers
        box_centres = np.array(
            [
                (
                    box.sp_distance,
                    convert_angle_to_meters(box.sp_angle, diameter=diameter),
                )
                for box in boxes
            ]
        )

        eps = eps if eps is not None else estimate_eps(box_centres, min_samples)

        if eps is None or eps <= 0:
            logging.warning(
                "Clustering not possible for %i anomalies, no suitable eps found. Using initial anomalies.", len(boxes)
            )
            return boxes

        db = DBSCAN(eps=eps, min_samples=min_samples).fit(box_centres)

        labels = db.labels_

        # Generate clustered boxes
        clustered_boxes = []
        unique_labels = set(labels)
        for label in unique_labels:
            if label == -1:
                # Just add in the noise points
                cluster_indices = np.nonzero(labels == label)[0]
                clustered_boxes.extend([boxes[i] for i in cluster_indices])
                continue  # Don't group them
            cluster_indices = np.nonzero(labels == label)[0]
            cluster_boxes = [boxes[i] for i in cluster_indices]
            bounding_box = combine_boxes(cluster_boxes)
            clustered_boxes.append(bounding_box)

        return clustered_boxes
