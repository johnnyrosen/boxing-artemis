"""Script to create the df_extract channel using a ropc chain."""

import argparse
import logging
import os
import tomllib
import uuid
from copy import deepcopy
from pathlib import Path

import dbf_artemis as dbf
import pandas as pd
import ropc
from dbfread import DBF

from boxing_artemis.filters.df_extract import CreateFusionExtractChannel
from boxing_artemis.type_set_extension.fusion_extract_channel import FusionExtractChannel

_SRH5_FILENAME = "complete_ceva.srh5"


def _setup_logging(output_dir: Path) -> None:
    """Configure logging to write to a file in the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "run_extract_channel_creation.log"
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        filename=str(log_file),
        filemode="w",
    )
    logging.info("Logging initialized to: %s", log_file)


def _initialize_ropc_chain(srh5_input_directories: list[Path], input_lst: Path, output_lst: Path):
    """Initialize the ropc chain with the given SRH5 input directories and lst paths."""
    model = ropc.create_chain_model(str(srh5_input_directories[0]))

    data_source_uris = [
        ropc.srh5_uri_from_common_file_path(next(directory.rglob(_SRH5_FILENAME)), dev_sensors="*")
        for directory in srh5_input_directories
    ]

    model.chain.paths.data_source_uris = data_source_uris
    model.chain.paths.lst_input_file = str(input_lst)
    model.chain.paths.lst_output_file = str(output_lst)
    model.chain.expert.enable_timing = True
    model.chain.expert.number_of_threads = 1

    return model


def _configure_output_shard(model, output_shard_directory: Path) -> None:
    """Configure SRH5 writer output to a dedicated shard directory."""
    output_shard_directory.mkdir(parents=True, exist_ok=True)
    model.chain.paths.srh5_output_file = str(output_shard_directory / _SRH5_FILENAME)
    model.chain.expert.create_only_written_data = True
    model.chain.expert.write_all_existing = False
    model.chain.expert.write_dev_sensors = True


def _value_or_default(row: dict, key: str, default: float | str | int) -> float | str | int:
    """Return a DBF value or a default when the value is missing."""
    value = row.get(key)
    if pd.isna(value):
        return default
    return value


def _tube_rectangle(distance: float, length: float, angle: float, width: float) -> ropc.rpc.TubeRectangle:
    """Construct a rectangle from center-position and extents."""
    return ropc.rpc.TubeRectangle(
        distances=ropc.rpc.Interval(distance, distance + length),
        angles=ropc.rpc.Interval(angle, angle + width),
    )


def _create_mfl_anomaly_from_exchange_row(row: dict) -> ropc.rpc.MflAnomaly:
    """Create one MflAnomaly from one exchange.dbf row."""
    distance = float(_value_or_default(row, "DISTANCE", 0.0))
    length = float(_value_or_default(row, "LENGTH", 0.0)) / 1000.0  # Convert from mm to m
    angle = float(_value_or_default(row, "ANGLE", 0.0))
    width = float(_value_or_default(row, "WIDTH", 0.0))

    cr_distance = float(_value_or_default(row, "CR_DIST", distance))
    cr_length = float(_value_or_default(row, "CR_LENGTH", length)) / 1000.0  # Convert from mm to m
    cr_angle = float(_value_or_default(row, "CR_PIPEPOS", angle))
    cr_width = float(_value_or_default(row, "CR_WIDTH", width))

    rectangle = _tube_rectangle(distance=distance, length=length, angle=angle, width=width)
    calculated_rectangle = _tube_rectangle(
        distance=cr_distance,
        length=cr_length,
        angle=cr_angle,
        width=cr_width,
    )

    raw_id = _value_or_default(row, "ID", "")
    anomaly_id = str(raw_id).strip() if isinstance(raw_id, str) else ""
    if not anomaly_id:
        anomaly_id = str(uuid.uuid4())

    sp_anomaly = ropc.rpc.SignificantPointAnomaly(
        anomaly_id=anomaly_id,
        rectangle=rectangle,
        type_name=str(_value_or_default(row, "TYPE", "")),
        sp_distance=float(_value_or_default(row, "SP_DIST", distance)),
        sp_angle=float(_value_or_default(row, "SP_ANGLE", angle)) % 360.0,
        # ropc has no eva_depth field, so EVA_DEPTH is carried in sp_depth (falls back to SP_DEPTH when null). It needs to be coverted to a factor from a percentage.
        sp_depth=float(_value_or_default(row, "EVA_DEPTH", _value_or_default(row, "SP_DEPTH", 0.0))) / 100,
        tool_sig_pos=float(_value_or_default(row, "TOOLSIGPOS", 0.0)),
        affected_surface=int(_value_or_default(row, "AFF_SUR", 0)),
        velocity=float(_value_or_default(row, "VELOCITY", 0.0)),
        anomaly_number=str(_value_or_default(row, "ANOM_NBR", "")),
        comment=str(_value_or_default(row, "COMMENT", "")),
    )

    return ropc.rpc.MflAnomaly(
        sp_anomaly=sp_anomaly,
        calculated_rectangle=calculated_rectangle,
        effective_area=float(_value_or_default(row, "EFF_AREA", 0.0)),
        effective_length=float(_value_or_default(row, "EFF_LENGTH", 0.0)),
        geometry_factor=int(_value_or_default(row, "GEOFACTOR", 0)),
        length_width_correction=float(_value_or_default(row, "LW_CORR", 0.0)),
        threshold=float(_value_or_default(row, "THRESHOLD", 0.0)),
        magnetization_amplitude=float(_value_or_default(row, "PHH_AMPL", 0.0)),
        magnetization_median=float(_value_or_default(row, "PHH_MED", 0.0)),
        magnetization_wt=float(_value_or_default(row, "PHH_WT", 0.0)),
        max_secondary_channel=float(_value_or_default(row, "MAX_SEC_CH", 0.0)),
    )


def read_mfl_anomalies_from_exchange(
    input_path: Path,
) -> list[ropc.rpc.MflAnomaly]:
    """Read MFL anomalies from an exchange DBF with dbfread+pandas."""
    records = DBF(
        os.fspath(Path(input_path)),
        load=True,
        ignore_missing_memofile=True,
        char_decode_errors="ignore",
    )
    exchange_df = pd.DataFrame(iter(records))
    mfl_anomalies = [_create_mfl_anomaly_from_exchange_row(row) for row in exchange_df.to_dict("records")]

    logging.info(
        "Read %d MFL anomalies from %s",
        len(mfl_anomalies),
        os.fspath(Path(input_path)),
    )

    return sorted(mfl_anomalies, key=lambda anomaly: anomaly.sp_anomaly.sp_distance)


def _load_references(reference_dbf: Path, is_metric: bool = True) -> list:
    """Load references from DBF and convert them to ropc Reference objects."""
    references = dbf.ReferenceDbf.from_dbf(reference_dbf, is_metric=is_metric).to_reference()
    logging.info("Loaded %d references from %s", len(references), reference_dbf)
    return references


def _log_reference_ranges(references: list) -> None:
    """Log all currently selected reference ranges."""
    logging.info("Reference ranges after filtering/augmentation (count=%d)", len(references))
    for index, reference in enumerate(references):
        logging.info(
            "Reference[%d] range=[%.6f, %.6f]",
            index,
            float(reference.ref_start),
            float(reference.ref_end),
        )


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


def _add_boundary_references(references: list, start: float | None, end: float | None) -> list:
    """Add synthetic start/end boundary references when a distance range is provided."""
    if start is None and end is None:
        return references

    if start is None or end is None:
        raise ValueError("Both distance_start and distance_end must be provided together.")

    if len(references) == 0:
        return references

    sorted_references = sorted(references, key=lambda reference: float(reference.ref_start))
    augmented_references = list(sorted_references)

    first_reference = sorted_references[0]
    last_reference = sorted_references[-1]

    first_reference_start = float(first_reference.ref_start)
    last_reference_end = float(last_reference.ref_end)

    if start < first_reference_start:
        start_boundary_reference = deepcopy(first_reference)
        start_boundary_reference.ref_start = float(start)
        start_boundary_reference.ref_end = first_reference_start
        augmented_references.insert(0, start_boundary_reference)

    if end > last_reference_end:
        end_boundary_reference = deepcopy(last_reference)
        end_boundary_reference.ref_start = last_reference_end
        end_boundary_reference.ref_end = float(end)
        augmented_references.append(end_boundary_reference)

    return augmented_references


def run_extract_channel_creation_with_ropc(  # noqa: PLR0913, PLR0917
    srh5_input_directories: list[Path],
    input_anomaly_dbf: Path,
    reference_dbf: Path,
    output_directory: Path,
    diameter: float,
    output_shard_directory: Path | None = None,
    distance_start: float | None = None,
    distance_end: float | None = None,
    references_are_metric: bool = True,
    input_channels: dict | str | None = None,
    write_input_channels: bool = False,
    apply_tool_top: bool = False,
):
    """Run a ropc chain that creates the df_extract channel.

    ``input_channels`` may be:

    - ``{"wall_external": "DF_PROFILE_EXT", "wall_internal": "DF_PROFILE_INT"}``: one input channel per surface
    - ``"DF_PROFILE"``: one input channel for all surfaces
    - ``None``: guess the input channels
    """
    output_directory.mkdir(parents=True, exist_ok=True)
    input_lst = output_directory / "extract_input.lst"
    output_lst = output_directory / "extract_output.lst"

    mfl_anomalies = read_mfl_anomalies_from_exchange(input_anomaly_dbf)
    references = _load_references(reference_dbf, is_metric=references_are_metric)
    references = _filter_references_by_distance(references, distance_start, distance_end)
    references = _add_boundary_references(references, distance_start, distance_end)
    _log_reference_ranges(references)
    if not references:
        msg = "No references were loaded for the requested range. Joint-to-joint processing requires references."
        raise ValueError(msg)

    model = _initialize_ropc_chain(srh5_input_directories, input_lst, output_lst)
    model.chain.data.master_list_type = ropc.rpc.ItemType.reference
    if output_shard_directory is not None:
        _configure_output_shard(model, output_shard_directory)

    output_channel = "DF_PROFILE_EXTRACT"
    execution_chain = [
        ropc.Filter.memory_lst_reader,
        ropc.Filter.data_provider,
        ropc.Filter.tool_top_resampling,
        CreateFusionExtractChannel(
            input_channels=input_channels,
            output_channel=output_channel,
            diameter=diameter,
            write_input_channels=write_input_channels,
            apply_tool_top=apply_tool_top,
        ),
    ]
    if output_shard_directory is not None:
        execution_chain.append(ropc.Filter.srh5_writer)
        logging.info("Writing extract shard output to: %s", output_shard_directory / _SRH5_FILENAME)

    if distance_start is not None and distance_end is not None:
        model.chain.data.distance_ranges = ropc.make_intervals([(distance_start, distance_end)])

    with (
        FusionExtractChannel(
            input_channels=("DF_PROFILE_EXT", "DF_PROFILE_INT"),
            output_channel="DF_PROFILE_EXTRACT",
            write_to_srh5=True,
        ),
    ):
        run_chain_output = ropc.run_chain(
            chain_description=execution_chain,
            model=model,
            list_of_lists=[references, mfl_anomalies],
            progress=ropc.ConsoleProgressBar(),
        )
    for timing in run_chain_output[ropc.rpc.ItemType.filter_timings][0].timings:
        logging.info("%s: %.2f s", timing.filter_id, timing.sum_time)

    logging.info("Finished creating output channel '%s'.", output_channel)

    if input_lst.exists():
        os.remove(input_lst)
    if output_lst.exists():
        os.remove(output_lst)


_REQUIRED_ARGS = (
    "srh5_input_directories",
    "input_anomaly_dbf",
    "reference_dbf",
    "output_directory",
    "diameter",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        help="TOML file providing any of the arguments below by name; explicit command line arguments win.",
        required=False,
    )
    parser.add_argument(
        "--srh5_input_directories",
        type=str,
        nargs="+",
        help="List of paths to SRH5 input directories.",
        required=False,
    )
    parser.add_argument(
        "--input_anomaly_dbf",
        type=str,
        help="Path to an input anomaly DBF used to provide mfl_anomaly items.",
        required=False,
    )
    parser.add_argument(
        "--reference_dbf",
        type=str,
        help="Path to the reference DBF used for joint-to-joint chunking.",
        required=False,
    )
    parser.add_argument(
        "--output_directory",
        type=str,
        help="Directory used for temporary ropc lst artifacts and logs.",
        required=False,
    )
    parser.add_argument(
        "--diameter",
        type=float,
        help="Pipe diameter in meters.",
        required=False,
    )
    parser.add_argument(
        "--output_shard_directory",
        type=str,
        help="Optional output directory for writing an SRH5 data shard containing the generated extract channel.",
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
    parser.add_argument(
        "--input_channels",
        type=str,
        help=(
            "Input channel name, e.g. DF_PROFILE_EXT. A config file may instead give a table mapping surface to "
            "channel, e.g. {wall_external = 'DF_PROFILE_EXT', wall_internal = 'DF_PROFILE_INT'}. "
            "Default: DF_PROFILE_EXT and DF_PROFILE_INT, falling back to DF_PROFILE."
        ),
        required=False,
    )
    parser.add_argument(
        "--imperial_references",
        action="store_true",
        help="Treat the reference DBF distances as feet and convert them to meters (default: meters).",
    )
    parser.add_argument(
        "--write_input_channels",
        action="store_true",
        help="Also write the input channels to the output (default: off). Can be set in the config as true/false.",
    )
    parser.add_argument(
        "--apply_tool_top",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, leave the extract output in tool coordinates; otherwise unwarp it by tool top (default: off).",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments, taking defaults from the optional TOML ``--config`` file."""
    parser = _build_parser()
    config_path = parser.parse_known_args(argv)[0].config
    if config_path:
        with open(config_path, "rb") as config_file:
            config = tomllib.load(config_file)
        known = set(vars(parser.parse_args([]))) - {"config"}
        unknown = sorted(set(config) - known)
        if unknown:
            parser.error(f"Unknown keys in {config_path}: {', '.join(unknown)}")
        parser.set_defaults(**config)

    args = parser.parse_args(argv)
    missing = [name for name in _REQUIRED_ARGS if getattr(args, name) is None]
    if missing:
        parser.error(f"Missing required arguments (command line or config): {', '.join(missing)}")
    return args


def main() -> None:
    """Parse arguments and run the extract channel creation."""
    args = parse_args()

    output_directory_path = Path(args.output_directory)
    _setup_logging(output_directory_path)

    run_extract_channel_creation_with_ropc(
        srh5_input_directories=[Path(srh5_input_directory) for srh5_input_directory in args.srh5_input_directories],
        input_anomaly_dbf=Path(args.input_anomaly_dbf),
        reference_dbf=Path(args.reference_dbf),
        output_directory=output_directory_path,
        diameter=args.diameter,
        output_shard_directory=Path(args.output_shard_directory) if args.output_shard_directory else None,
        distance_start=args.distance_start,
        distance_end=args.distance_end,
        references_are_metric=not args.imperial_references,
        input_channels=args.input_channels,
        write_input_channels=args.write_input_channels,
        apply_tool_top=args.apply_tool_top,
    )


if __name__ == "__main__":
    main()
