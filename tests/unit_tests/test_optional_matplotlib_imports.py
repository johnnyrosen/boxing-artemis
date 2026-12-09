"""Regression tests for optional matplotlib dependencies."""

import builtins
import importlib
import sys


def test_debug_modules_import_without_matplotlib(monkeypatch):
    """Debug modules should import cleanly even when matplotlib is absent."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("matplotlib"):
            raise ModuleNotFoundError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    for module_name in [
        "boxing_artemis.utils.debug.debugging",
        "boxing_artemis.utils.debug.extract_debugging",
    ]:
        sys.modules.pop(module_name, None)
        module = importlib.import_module(module_name)
        assert module is not None
