---
name: preclassifier-5-keep-clustering-without-filter
description: This prompt defines the specification for a pre-classifier system that keeps the clustering step and narrows the filtering step (only removing anomalies with ALOC_CLASS '--J--') from the MFL to Data Fusion feature classification process.
---

# Problem Statement

We are defining a pre-classifier system that keeps the type of old-assesset anomalies. The two approaches are:
- Doing a direct spatial overlap match between MFL and Data Fusion anomalies
- Applying a clustering algorithm to group MFL anomalies before matching them to Data Fusion anomalies

Currently, we haven't decided what is the best approach between direct spatial overlap matching and clustering-based matching.

# Solution

While we decided what is the best approach we are going to keep the both approaches available in the pre-classifier system. 

However we are going to make some changes in the filtering part,and in the result columns.

## Details

1. Re-implement the clustering workflow, restoring the clustering logic as it existed before it was removed (i.e., prior to the commit/PR that deleted the clustering workflow) in the boxing-artemis, the data-fusion-writer, the pre-classifier-worker and the TooltjesPortalAPI.
2. Ensure the clustering workflow integrates correctly with the rest of the pre-classifier system and that the results are accurately reflected in the output files.
3. The initial filtering step will keep only the anomalies from mfl_anomalies where the column ALOC_CLASS has the value '--J--'.
4. The process should generate 3 files, the 2 files for the clustering results (fusion_boxes_with_type_by_clustering.dbf and cluster_boxes.dbf) and 1 file for the spatially matched anomalies (fusion_boxes_with_type_by_box_matched.dbf).
5. Instead of writing the result in the column 'COMMENT', write it in a new column with the name 'PC_TYPE'. Leave the existing COMMENT column unchanged (do not remove it); only the classification result moves to PC_TYPE.
6. For matching anomalies, create a new column 'PC_AFFSUR' and copy the value from the 'AFF_SUR' column of the corresponding MFL anomaly. If the corresponding MFL anomaly has no AFF_SUR value, set PC_AFFSUR to an empty/null value.

# Additional task

- Run ruff to check for code style and linting issues.
- Update and add unit tests.
  - Verify that the pre-classifier correctly propagates classifications from MFL anomalies to overlapping Data Fusion anomalies.
  - Ensure that Data Fusion anomalies with no overlapping MFL anomalies remain unclassified.
  - Check that multiple overlapping MFL anomalies result in all relevant anomaly types being added to the Data Fusion anomaly's classification list.