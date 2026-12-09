---
name: preclassifier-1-initial-spec
description: This prompt defines the initial specification for a system that preserves and reuses feature classifications from legacy MFL-A/C exchange data for use in Data Fusion outputs. The system identifies overlap between previously classified MFL-A/C features and Data Fusion feature boxes, groups related features, and transfers legacy classification types into the Fusion exchange file to reduce manual effort and ensure consistent classification for reporting and downstream analysis.
agent: agent
---

# Problem Statement

Develop a system that preserves and reuses feature classifications from legacy MFL-A/C exchange data for use in Data Fusion outputs.
The application will identify overlap between previously classified MFL-A/C features and Data Fusion feature boxes, group related features, and transfer legacy classification types into the Fusion exchange file.
This reduces manual effort and ensures more consistent and traceable classification for reporting and downstream analysis.

# Description of the components

The script (#file:../../scripts/run_pre_classifier.py is a pre-classifier pipeline for MFL (Magnetic Flux Leakage) pipeline inspection anomalies. Here's what it does:

Imports reference data — Loads joint distances from a reference .dbf file to know where pipe joints are located.

Imports two sets of anomalies:

MFL anomalies — Standard metal-loss detections, with NOTH (no-threat) entries optionally filtered out.
Fusion anomalies — A separate, reprocessed anomaly dataset.
Converts anomalies to pipe-coordinate boxes — Both anomaly sets are turned into spatial bounding boxes with distance/angle coordinates on the pipe.

Clusters the combined boxes using DBSCAN — Groups spatially close boxes together. Each cluster gets a type label (derived from the MFL anomaly types).

Cleans cluster labels — Strips MELO-NOTC prefixes from cluster type strings, then removes any empty-typed clusters.

Assigns cluster types back to fusion boxes — For each fusion anomaly box, it checks which cluster it falls within (by distance and angle) and stamps the cluster's type as a comment on that anomaly.

Exports results to two new .dbf files:

fusion_boxes_with_type_comments.dbf — Fusion anomalies now annotated with cluster-derived type labels.
cluster_boxes.dbf — The clusters themselves as anomalies.
In short: it uses DBSCAN spatial clustering on MFL detections to automatically classify/label fusion anomalies — acting as a pre-classifier that propagates anomaly types from one inspection dataset onto another before further analysis.

# Core Capabilities
1. Data Ingestion
The application will import:
Completed MFL exchange data previously used for reporting.
Data Fusion exchange data requiring classification enrichment.
The system will validate that required columns, geometry, and classification fields are present before processing.
2. MFL Data Filtering
The application will remove MFL records where the feature type is NOTH, since these do not provide useful classification context for the Data Fusion output.
This ensures that only meaningful MFL classifications are considered during overlap detection and comment generation.
3. Spatial Grouping and Overlap Detection
The application will group MFL and Data Fusion boxes using clustering logic, currently represented by DBSCANClustering from boxing_artemis.algorithms.
This step identifies groups of spatially related features where classification information may be transferable from the MFL dataset to the Data Fusion dataset.
4. Cluster-Level Classification Aggregation
For each detected cluster, the system will inspect all features within the group and collect their TYPE values.
These values will be concatenated into a combined classification chain and stored as a cluster-level comment.
Example:
 
MELO-NOTC, MELO-CORR, MELO-MIFE

The application will remove unnecessary types, starting with MELO-NOTC, from the final comment.


# Proposed Solution

## Solution Overview

The system is composed by 5 components, check the document #file:../../../pre-classifier-poc-2/docs/mfl_artemis_data_fusion_architecture.md for a detailed description of each component.

Below is the changes we need to implement in each component to meet the requirements of the problem statement:

- TooltjesPortalAPI (ASP.NET Core)
  - Configure a new algorithm in the database in the Rosen.Janus.TooltjesPortal.Dal.SqlServer project to represent the pre-classifier logic.
  - This configuration should receive 2 files and a parameter: The files one with the MFL-A exchange data and another with the Data Fusion exchange data. The parameter is the outer diameter.
  - Use the current development configuration and EF commands to test the SQL changes.

- boxing-artemis (Python)
  - Read the run_pre_classifier.py file and extract the logic of the pre-classifier pipeline in a module in the boxing_artemis.algorithms.pre_classifier package. This module should be designed to be reusable. it will receive the anomalies array (MFL anomalies and Data Fusion anomalies), and the outer diameter as input parameters and will return the fusion anomalies with the type comments and the cluster boxes as output.

- data-fusion-writer (Python)
  - Implement a new endpoint in the grpc service to receive the anomalies and the outer diameter, call the pre-classifier module and return the results.

- data-fusion-workers (.Net)
  - Implement a new worker that will call the data-fusion-writer endpoint with the MFL-A exchange data and the Data Fusion exchange data, and the outer diameter as parameters.

Refer the documentation and validate the communication between components, some of them use rabbitMq, already implemented. Also follow the current patterns and practices in the codebase for consistency.

