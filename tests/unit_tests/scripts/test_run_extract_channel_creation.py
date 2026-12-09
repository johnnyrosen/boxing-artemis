"""Tests for extract-channel runner shard output configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_extract_channel_creation import (
    _add_boundary_references,
    _configure_output_shard,
    _filter_references_by_distance,
)


def test_configure_output_shard_sets_path_and_dev_sensor_write(tmp_path: Path):
    """Shard config points writer to complete_ceva.srh5 and enables dev writes."""
    model = SimpleNamespace(
        chain=SimpleNamespace(
            paths=SimpleNamespace(srh5_output_file=None),
            expert=SimpleNamespace(
                write_dev_sensors=False,
                create_only_written_data=False,
                write_all_existing=True,
            ),
        )
    )

    output_dir = tmp_path / "shard_out"
    _configure_output_shard(model, output_dir)

    assert output_dir.exists()
    assert model.chain.paths.srh5_output_file == str(output_dir / "complete_ceva.srh5")
    assert model.chain.expert.create_only_written_data is True
    assert model.chain.expert.write_all_existing is False
    assert model.chain.expert.write_dev_sensors is True


def test_filter_references_by_distance_keeps_only_fully_inside_range():
    """Distance filter keeps references with both endpoints inside the interval."""
    references = [
        SimpleNamespace(ref_start=10.0, ref_end=20.0),
        SimpleNamespace(ref_start=20.0, ref_end=30.0),
        SimpleNamespace(ref_start=30.0, ref_end=40.0),
    ]

    filtered = _filter_references_by_distance(references, start=15.0, end=35.0)

    assert len(filtered) == 1
    assert filtered[0].ref_start == 20.0
    assert filtered[0].ref_end == 30.0


def test_filter_references_by_distance_requires_both_bounds():
    """Providing only one bound raises a clear error."""
    with pytest.raises(ValueError, match="Both distance_start and distance_end must be provided together"):
        _filter_references_by_distance([], start=10.0, end=None)


def test_filter_references_by_distance_requires_end_greater_than_start():
    """Invalid intervals are rejected."""
    with pytest.raises(ValueError, match="distance_end must be greater than distance_start"):
        _filter_references_by_distance([], start=20.0, end=20.0)


def test_add_boundary_references_adds_start_and_end_references():
    """Boundary references are added from distance bounds to nearest kept references."""
    references = [
        SimpleNamespace(ref_start=20.0, ref_end=30.0),
        SimpleNamespace(ref_start=30.0, ref_end=40.0),
    ]

    augmented = _add_boundary_references(references, start=10.0, end=50.0)

    assert len(augmented) == 4
    assert augmented[0].ref_start == 10.0
    assert augmented[0].ref_end == 20.0
    assert augmented[1].ref_start == 20.0
    assert augmented[1].ref_end == 30.0
    assert augmented[2].ref_start == 30.0
    assert augmented[2].ref_end == 40.0
    assert augmented[3].ref_start == 40.0
    assert augmented[3].ref_end == 50.0


def test_add_boundary_references_is_noop_without_distance_bounds():
    """No boundaries are added when no distance bounds are provided."""
    references = [SimpleNamespace(ref_start=20.0, ref_end=30.0)]

    augmented = _add_boundary_references(references, start=None, end=None)

    assert augmented == references


def test_run_extract_channel_creation_enters_extract_type_set(monkeypatch, tmp_path: Path):
    """run_extract_channel_creation_with_ropc should configure FusionExtractChannel."""
    import scripts.run_extract_channel_creation as runner

    entered_extensions = []

    class MockFusionExtractChannel:
        def __init__(self, input_channels: tuple, output_channel: str, write_to_srh5: bool = True):
            self.input_channels = input_channels
            self.output_channel = output_channel
            self.write_to_srh5 = write_to_srh5

        def __enter__(self):
            entered_extensions.append(("FusionExtractChannel", self.input_channels, self.output_channel, self.write_to_srh5))
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(runner, "FusionExtractChannel", MockFusionExtractChannel)
    monkeypatch.setattr(runner, "read_mfl_anomalies_from_exchange", lambda _path: [])
    monkeypatch.setattr(
        runner,
        "_load_references",
        lambda _path, is_metric=True: [SimpleNamespace(ref_start=10.0, ref_end=20.0)],
    )
    monkeypatch.setattr(
        runner,
        "_initialize_ropc_chain",
        lambda _dirs, _in, _out: SimpleNamespace(
            chain=SimpleNamespace(data=SimpleNamespace(master_list_type=None))
        ),
    )

    timing_entry = SimpleNamespace(filter_id="test_filter", sum_time=1.23)
    timings_container = SimpleNamespace(timings=[timing_entry])
    run_chain_mock = {runner.ropc.rpc.ItemType.filter_timings: [timings_container]}
    monkeypatch.setattr(runner.ropc, "run_chain", lambda **kwargs: run_chain_mock)

    output_dir = tmp_path / "out"
    runner.run_extract_channel_creation_with_ropc(
        srh5_input_directories=[tmp_path / "srh5"],
        input_anomaly_dbf=tmp_path / "anom.dbf",
        reference_dbf=tmp_path / "ref.dbf",
        output_directory=output_dir,
        diameter=0.5,
    )

    assert (
        "FusionExtractChannel",
        ("DF_PROFILE_EXT", "DF_PROFILE_INT"),
        "DF_PROFILE_EXTRACT",
        True,
    ) in entered_extensions



def test_parse_args_reads_toml_config_and_command_line_overrides(tmp_path: Path):
    """Config keys supply arguments and explicit command line values take precedence."""
    from scripts.run_extract_channel_creation import parse_args

    config = tmp_path / "config.toml"
    config.write_text(
        "srh5_input_directories = ['a', 'b']\n"
        "input_anomaly_dbf = 'anom.dbf'\n"
        "reference_dbf = 'ref.dbf'\n"
        "output_directory = 'out'\n"
        "diameter = 0.305\n"
        "imperial_references = true\n"
    )

    args = parse_args(["--config", str(config), "--diameter", "0.5"])

    assert args.srh5_input_directories == ["a", "b"]
    assert args.diameter == 0.5
    assert args.imperial_references is True


def test_parse_args_rejects_unknown_config_keys_and_missing_required(tmp_path: Path):
    """Typos in the config and missing required arguments fail with a clear error."""
    from scripts.run_extract_channel_creation import parse_args

    config = tmp_path / "config.toml"
    config.write_text("diamter = 0.305\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(config)])

    with pytest.raises(SystemExit):
        parse_args([])
