----
name: preclassifier-3-group-by-references
description: This prompt defines the specification for a pre-classifier system that preserves and reuses feature
classifications from legacy MFL-A/C exchange data for use in Data Fusion outputs. The system identifies overlap between previously classified MFL-A/C features and Data Fusion feature boxes, groups related features, and transfers legacy classification types into the Fusion exchange file to reduce manual effort and ensure consistent classification for reporting and downstream analysis.
agent: agent 
----

# Problem Statement
Too many fusion boxes are being matches to MFL boxes.

# Solution
Applying a distance boundary using the references joint distance data to limit the number of matches. This will be implemented as a pre-classifier step before the clustering step. 

The features should be filtered between two welds.

# Implementation Details
1. In the TooltjesPortalAPI the preclassifier algorithm will request a new file, this file is a dbf file with the same format as the reference joint distance file.
2. The preclassifier algorithm will read the references file and will create a list of start-end distances. The start distance will be the distance of the weld and the end distance will be the distance of the next weld. For example, if the first weld is at 100m and the second weld is at 150m, then the start distance will be 100m and the end distance will be 150m. The preclassifier algorithm will create a list of tuples with this information [(100, 150), (150, 200), ...].
3. In the references file there is a column called 'F_WELD' which says if the reference is a weld or not. 
4. In the references file there is a column called 'DIST' which has the distance value. 
5. The preclassifier algorithm will then iterate through the distances in the list and filter the boxes in both files (MFL and Fusion).
6. The filtering of the boxes by distance shoudl be between the current filtering of the anomalies in the source files and the clustering (DBSCANClustering.cluster_boxes).
7. Continue with the v1 process.