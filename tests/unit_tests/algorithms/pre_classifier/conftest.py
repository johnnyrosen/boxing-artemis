"""Pytest configuration for pre_classifier tests.

Patches ropc Thrift classes to auto-initialize nested objects so tests can
set attributes directly (e.g. ``anomaly.sp_anomaly.sp_distance = 10.0``).
"""

import pytest
import ropc


@pytest.fixture(autouse=True)
def auto_init_ropc_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto-initialize nested ropc Thrift objects to avoid AttributeError on None."""
    _orig_mfl = ropc.rpc.MflAnomaly.__init__
    _orig_sp = ropc.rpc.SignificantPointAnomaly.__init__
    _orig_tr = ropc.rpc.TubeRectangle.__init__

    def _tr_init(
        self: ropc.rpc.TubeRectangle,
        distances: ropc.rpc.Interval | None = None,
        angles: ropc.rpc.Interval | None = None,
    ) -> None:
        if distances is None:
            distances = ropc.rpc.Interval()
        if angles is None:
            angles = ropc.rpc.Interval()
        _orig_tr(self, distances=distances, angles=angles)

    def _sp_init(
        self: ropc.rpc.SignificantPointAnomaly, rectangle: ropc.rpc.TubeRectangle | None = None, **kw: object
    ) -> None:
        if rectangle is None:
            rectangle = ropc.rpc.TubeRectangle()
        _orig_sp(self, rectangle=rectangle, **kw)

    def _mfl_init(
        self: ropc.rpc.MflAnomaly, sp_anomaly: ropc.rpc.SignificantPointAnomaly | None = None, **kw: object
    ) -> None:
        if sp_anomaly is None:
            sp_anomaly = ropc.rpc.SignificantPointAnomaly()
        _orig_mfl(self, sp_anomaly=sp_anomaly, **kw)

    monkeypatch.setattr(ropc.rpc.TubeRectangle, "__init__", _tr_init)
    monkeypatch.setattr(ropc.rpc.SignificantPointAnomaly, "__init__", _sp_init)
    monkeypatch.setattr(ropc.rpc.MflAnomaly, "__init__", _mfl_init)
