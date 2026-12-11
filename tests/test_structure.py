"""Smoke tests verifying the M0.9 modular package structure."""

import importlib

EXPECTED_PACKAGES = [
    "roventra",
    "roventra.core",
    "roventra.simulation",
    "roventra.robotics",
    "roventra.memory",
    "roventra.cognition",
    "roventra.agents",
]


def test_roventra_version_is_defined() -> None:
    """Verify the top-level package exposes a version string."""
    import roventra

    assert isinstance(roventra.__version__, str)
    assert roventra.__version__ != ""


def test_all_layer_packages_import_cleanly() -> None:
    """Verify every architectural package exists and can be imported."""
    for package_name in EXPECTED_PACKAGES:
        module = importlib.import_module(package_name)
        assert module.__doc__, f"{package_name} should have a module docstring."
