"""Run the optional GAM box filter from the command line."""

import argparse
from pathlib import Path

from boxing_artemis.algorithms.gam_box_filter import run_filter

DEFAULT = Path(r"\\linfile1\Groups\Artemis_DF\TestCases_PilotStudies\P66\18849\18JACTEA")


def main():
    """Parse input paths and run the box filter."""
    parser = argparse.ArgumentParser(description="GAM box filter with Fusion peak >=25 protection")
    parser.add_argument("--mfla", type=Path, default=DEFAULT / "mfla" / "interpolate")
    parser.add_argument("--fusion", type=Path, default=DEFAULT / "fusion")
    parser.add_argument(
        "--exchange", type=Path, default=DEFAULT / "final_exchange" / "exchange_mfl_metalloss_anomaly.dbf"
    )
    parser.add_argument(
        "--mask",
        type=Path,
        default=DEFAULT / "segformer",
        help="Directory containing cf_mask and ro_mask subdirectories",
    )
    parser.add_argument("--output", type=Path, default=Path("output") / "box_filter_results.xlsx")
    parser.add_argument("--model", type=Path, help="Optional compatible model JSON")
    parser.add_argument("--samples", nargs="+", help="Optional exact Fusion sample names")
    args = parser.parse_args()
    run_filter(args.mfla, args.fusion, args.exchange, args.mask, args.output, args.model, args.samples)


if __name__ == "__main__":
    main()
