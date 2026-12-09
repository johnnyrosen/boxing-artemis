---
name: preclassifier-4-remove-clustering
description: This prompt defines the specification for a pre-classifier system that removes the clustering step from the MFL to Data Fusion feature classification process.
---

# Problem Statement

The current pre-classifier pipeline relies on DBSCAN clustering to group MFL anomalies and propagate their classifications to Data Fusion anomalies. However, this clustering step is not working well, and can be removed to simplify the process.

# Solution

Remove the clustering part from the pre-classifier pipeline and directly match MFL anomalies to Data Fusion anomalies based on their spatial characteristics. Overlap (intersection) between the anomalies will be used as the criterion for matching.

## Implementation Details

1. Identify overlapping MFL and Data Fusion anomalies based on their spatial coordinates. Overlap is defined as any nonzero intersection of the 2D bounding boxes (x_min, angle_min, x_max, angle_max) of the anomalies.
2. Propagate the classification from the MFL anomaly to the corresponding Data Fusion anomaly if an overlap is detected.
3. If no overlap is detected, the Data Fusion anomaly remains unclassified.
4. If multiple MFL anomalies overlap with a single Data Fusion anomaly, add all the anomaly types to the Data Fusion anomaly's classification list.
5. Ensure that the rest of the pre-classifier logic remains intact, including any filtering or reference-based processing steps.

# Additinal task

- Run ruff to check for code style and linting issues.
- Update and add unit tests.
  - Verify that the pre-classifier correctly propagates classifications from MFL anomalies to overlapping Data Fusion anomalies.
  - Ensure that Data Fusion anomalies with no overlapping MFL anomalies remain unclassified.
  - Check that multiple overlapping MFL anomalies result in all relevant anomaly types being added to the Data Fusion anomaly's classification list.