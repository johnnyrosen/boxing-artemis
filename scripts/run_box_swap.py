"""Replace internal-surface anomalies from the external list in DBF files."""

import argparse
from pathlib import Path

import dbf_artemis as dbf

from boxing_artemis.algorithms.internal_box_swap import apply_internal_box_swap, swap_internal_boxes


def swap_internal_boxes_in_dbfs(external_dbf: Path, internal_dbf: Path, output_dbf: Path) -> None:
    """Read source DBFs, replace internal boxes, and write the fused DBF."""
    external_anomalies = dbf.ExchangeMflAnomalyDbf.from_dbf(external_dbf).to_mfl_anomaly()
    internal_anomalies = dbf.ExchangeMflAnomalyDbf.from_dbf(internal_dbf).to_mfl_anomaly()
    swaps = swap_internal_boxes(external_anomalies, internal_anomalies)
    fused_anomalies = apply_internal_box_swap(external_anomalies, internal_anomalies, swaps)
    dbf.ExchangeMflAnomalyDbf.from_mfl_anomaly(fused_anomalies).to_dbf(output_dbf)


def main() -> None:
    """Run internal-box replacement from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external_dbf", type=Path, required=True, help="Path to the external anomaly DBF.")
    parser.add_argument("--internal_dbf", type=Path, required=True, help="Path to the internal-box DBF.")
    parser.add_argument("--output_dbf", type=Path, required=True, help="Path for the fused anomaly DBF.")
    args = parser.parse_args()

    swap_internal_boxes_in_dbfs(args.external_dbf, args.internal_dbf, args.output_dbf)


if __name__ == "__main__":
    main()
