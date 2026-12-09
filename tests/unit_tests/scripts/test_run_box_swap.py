"""Tests for the internal box swap command-line runner."""

from pathlib import Path
from types import SimpleNamespace

from scripts import run_box_swap


def test_swap_internal_boxes_in_dbfs_reads_swaps_and_writes(monkeypatch, tmp_path: Path):
    """The DBF wrapper reads both inputs, swaps anomalies, and writes the result."""
    external_path = tmp_path / "external.dbf"
    internal_path = tmp_path / "internal.dbf"
    output_path = tmp_path / "output.dbf"
    external_anomalies = [object()]
    internal_anomalies = [object()]
    swaps = {"external-guid": ["internal-guid"]}
    fused_anomalies = [object()]
    inputs = {
        external_path: SimpleNamespace(to_mfl_anomaly=lambda: external_anomalies),
        internal_path: SimpleNamespace(to_mfl_anomaly=lambda: internal_anomalies),
    }
    written = {}

    monkeypatch.setattr(run_box_swap.dbf.ExchangeMflAnomalyDbf, "from_dbf", staticmethod(inputs.__getitem__))
    monkeypatch.setattr(
        run_box_swap,
        "swap_internal_boxes",
        lambda external, internal: swaps,
    )
    monkeypatch.setattr(
        run_box_swap,
        "apply_internal_box_swap",
        lambda external, internal, applied_swaps: fused_anomalies
        if (external, internal, applied_swaps) == (external_anomalies, internal_anomalies, swaps)
        else None,
    )
    monkeypatch.setattr(
        run_box_swap.dbf.ExchangeMflAnomalyDbf,
        "from_mfl_anomaly",
        staticmethod(lambda anomalies: SimpleNamespace(to_dbf=lambda path: written.update({path: anomalies}))),
    )

    run_box_swap.swap_internal_boxes_in_dbfs(external_path, internal_path, output_path)

    assert written == {output_path: fused_anomalies}


def test_main_parses_dbf_paths_and_runs_swap(monkeypatch, tmp_path: Path):
    """The CLI parses all required paths and passes them to the DBF runner."""
    external_path = tmp_path / "external.dbf"
    internal_path = tmp_path / "internal.dbf"
    output_path = tmp_path / "output.dbf"
    called = {}

    monkeypatch.setattr(
        run_box_swap,
        "swap_internal_boxes_in_dbfs",
        lambda external, internal, output: called.update(
            {"external": external, "internal": internal, "output": output}
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_box_swap.py",
            "--external_dbf",
            str(external_path),
            "--internal_dbf",
            str(internal_path),
            "--output_dbf",
            str(output_path),
        ],
    )

    run_box_swap.main()

    assert called == {"external": external_path, "internal": internal_path, "output": output_path}
