"""Script to run the boxing algorithm using ropc chain."""

import argparse
import logging
import os
from pathlib import Path

import dbf_artemis as dbf
import ropc

from boxing_artemis.filters.pace import ProfileAnomalyClusteringExtension


def _setup_logging(output_dbf: Path) -> None:
    """Configure logging to write to a file in the output directory."""
    log_file = output_dbf.parent / f"{output_dbf.stem}.log"
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        filename=str(log_file),
        filemode="w",
    )
    logging.info("Logging initialized to: %s", log_file)


def _convert_dbf_to_lst(input_dbf: Path, output_lst: Path):
    """Convert a DBF file to an LST file."""
    anomaly_dbf = dbf.ExchangeMflAnomalyDbf.from_dbf(input_dbf)
    anomalies = anomaly_dbf.to_mfl_anomaly()

    ropc.write_lst_file(str(output_lst), [anomalies])


def _initialize_ropc_chain(srh5_input_directories: list[Path], input_lst: Path, output_lst: Path):
    """Initialize the ropc chain with the given SRH5 input directories and output path."""
    model = ropc.create_chain_model(str(srh5_input_directories[0]))

    data_source_uris = [
        ropc.srh5_uri_from_common_file_path(next(directory.rglob("complete_ceva.srh5")), dev_sensors="*")
        for directory in srh5_input_directories
    ]
    model.chain.paths.data_source_uris = data_source_uris
    model.chain.paths.lst_input_file = str(input_lst)
    model.chain.paths.lst_output_file = str(output_lst)
    model.chain.expert.enable_timing = True

    return model


def _annotate_anomaly_dbf_for_rodat(anomaly_dbf: dbf.BaseExchangeAnomalyDbf) -> None:
    """Annotate the anomaly dbf for use in RODAT."""
    if len(anomaly_dbf.data) == 0:
        return

    anomaly_dbf.data["ANOM_NBR"] = [str(index) for index in list(anomaly_dbf.data.index)]
    anomaly_dbf.data["PHH_AMPL"] = 1
    anomaly_dbf.data["PHH_MED"] = 999
    anomaly_dbf.data["PHH_WT"] = 999

    anomaly_dbf.data["EVA_DEPTH"] = anomaly_dbf.data["SP_DEPTH"]


def _load_references(reference_dbf: Path | None, is_metric: bool = True) -> list:
    """Load references from DBF and convert them to ropc Reference objects."""
    if reference_dbf is None:
        return []

    references = dbf.ReferenceDbf.from_dbf(reference_dbf, is_metric=is_metric).to_reference()
    logging.info("Loaded %d references from %s", len(references), reference_dbf)
    return references


def _filter_references_by_distance(references: list, start: float | None, end: float | None) -> list:
    """Filter references to those fully inside the provided distance range."""
    if start is None and end is None:
        return references

    if start is None or end is None:
        raise ValueError("Both distance_start and distance_end must be provided together.")

    if end <= start:
        raise ValueError("distance_end must be greater than distance_start.")

    filtered = [ref for ref in references if ref.ref_start > start and ref.ref_end < end]
    logging.info("Filtered references to %d within [%.3f, %.3f] m", len(filtered), start, end)
    return filtered


def run_boxing_with_ropc(  # noqa: PLR0913, PLR0917
    srh5_input_directories: list[Path],
    output_dbf: Path,
    diameter: float,
    reference_dbf: Path | None = None,
    distance_start: float | None = None,
    distance_end: float | None = None,
    pixel_debug: bool = False,
    pixel_debug_output_dir: Path | None = None,
    pixel_use_density_separation: bool = True,
    pixel_depth_threshold: float | None = None,
):
    """Run the boxing algorithm in a ropc chain."""
    model = _initialize_ropc_chain(
        srh5_input_directories, output_dbf.parent / "boxing_input.lst", output_dbf.parent / "boxing_output.lst"
    )

    if output_dbf.exists():
        os.remove(output_dbf)

    input_channel = "DF_PROFILE"
    tool_top_channel = "MFL_FIXED_1_MM_TOP"

    execution_chain = [
        ropc.Filter.memory_lst_reader,
        ropc.Filter.data_provider,
        ropc.Filter.tool_top_resampling,
        ProfileAnomalyClusteringExtension(
            input_channel=input_channel,
            top_channel=tool_top_channel,
            diameter=diameter,
            debug=pixel_debug,
            debug_output_dir=str(pixel_debug_output_dir) if pixel_debug_output_dir is not None else None,
            use_density_separation=pixel_use_density_separation,
            pixel_depth_threshold=pixel_depth_threshold,
        ),
        ropc.Filter.lst_writer,
    ]

    references = _load_references(reference_dbf)
    references = _filter_references_by_distance(references, distance_start, distance_end)

    run_chain_kwargs = {
        "progress": ropc.ConsoleProgressBar(),
    }
    if references:
        model.chain.data.master_list_type = ropc.rpc.ItemType.reference
        run_chain_kwargs["list_of_lists"] = [references]

    if distance_start is not None and distance_end is not None:
        model.chain.data.distance_ranges = ropc.make_intervals([(distance_start, distance_end)])

    run_chain_output = ropc.run_chain(
        execution_chain,
        model,
        **run_chain_kwargs,
    )

    for timing in run_chain_output[ropc.rpc.ItemType.filter_timings][0].timings:
        logging.info("%s: %.2f s", timing.filter_id, timing.sum_time)

    lst_anomalies = ropc.read_lst_file(model.chain.paths.lst_output_file)[ropc.rpc.ItemType.mfl_anomaly]

    anomaly_dbf = dbf.ExchangeMflAnomalyDbf.from_mfl_anomaly(lst_anomalies)
    anomaly_dbf.to_dbf(output_dbf)

    anomaly_dbf = dbf.BaseExchangeAnomalyDbf.from_dbf(output_dbf)
    _annotate_anomaly_dbf_for_rodat(anomaly_dbf)
    anomaly_dbf.to_dbf(output_dbf)

    os.remove(model.chain.paths.lst_output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--srh5_input_directories",
        type=str,
        nargs="+",
        help="List of paths to SRH5 input directories. If empty, the script will not run.",
        required=True,
    )
    parser.add_argument(
        "--output_dbf",
        type=str,
        help="Path to the output anomaly DBF.",
        required=True,
    )
    parser.add_argument(
        "--reference_dbf",
        type=str,
        help="Optional path to a reference DBF used as the chain input list.",
        required=False,
    )
    parser.add_argument(
        "--distance_start",
        type=float,
        help="Optional start distance (m) to limit processing range.",
        required=False,
    )
    parser.add_argument(
        "--distance_end",
        type=float,
        help="Optional end distance (m) to limit processing range.",
        required=False,
    )
    parser.add_argument("--diameter", type=float, help="Diameter for the clustering algorithm in meters.")
    parser.add_argument(
        "--pixel_debug",
        action="store_true",
        help="Enable PixelBoxing split debug logging and plot output.",
    )
    parser.add_argument(
        "--pixel_debug_output_dir",
        type=str,
        help="Optional directory where PixelBoxing debug artifacts are stored.",
        required=False,
    )
    parser.add_argument(
        "--pixel_use_density_separation",
        action="store_true",
        help="Use density separation mode for PixelBoxing split evaluation.",
    )
    parser.add_argument(
        "--pixel_depth_threshold",
        type=float,
        help="Optional PixelBoxing depth threshold override used by PACE boxing.",
        required=False,
    )
    args = parser.parse_args()

    output_dbf_path = Path(args.output_dbf)
    _setup_logging(output_dbf_path)

    run_boxing_with_ropc(
        srh5_input_directories=[Path(srh5_input_directory) for srh5_input_directory in args.srh5_input_directories],
        output_dbf=output_dbf_path,
        diameter=args.diameter,
        reference_dbf=Path(args.reference_dbf) if args.reference_dbf else None,
        distance_start=args.distance_start,
        distance_end=args.distance_end,
        pixel_debug=args.pixel_debug,
        pixel_debug_output_dir=Path(args.pixel_debug_output_dir) if args.pixel_debug_output_dir else None,
        pixel_use_density_separation=args.pixel_use_density_separation,
        pixel_depth_threshold=args.pixel_depth_threshold,
    )
