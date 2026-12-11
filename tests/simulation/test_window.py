"""Unit tests for Pygame window initialization and lifecycle (M1.1)."""

import pytest

from roventra.simulation.window import SimulationWindow, WindowConfig


def test_window_config_defaults() -> None:
    """Verify default WindowConfig values are valid."""
    config = WindowConfig()
    assert config.width == 960
    assert config.height == 640
    assert "ROVENTRA" in config.title
    assert config.background_color == (24, 28, 36)


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 640), (960, 0), (-100, 500), (800, -1)],
)
def test_window_config_rejects_non_positive_dimensions(width: int, height: int) -> None:
    """WindowConfig should raise ValueError for zero or negative sizes."""
    with pytest.raises(ValueError, match="dimensions"):
        WindowConfig(width=width, height=height)


def test_window_config_rejects_empty_title() -> None:
    """WindowConfig should reject blank titles."""
    with pytest.raises(ValueError, match="title"):
        WindowConfig(title="   ")


@pytest.mark.parametrize(
    "color",
    [(0, 0), (256, 0, 0), (-1, 10, 10)],
)
def test_window_config_rejects_invalid_rgb_color(color: tuple[int, ...]) -> None:
    """WindowConfig should reject colors outside 3-channel 0..255 RGB."""
    with pytest.raises(ValueError, match="background_color"):
        WindowConfig(background_color=color)  # type: ignore[arg-type]


def test_surface_before_initialize_raises() -> None:
    """Accessing surface before initialize() should fail loudly."""
    window = SimulationWindow()
    assert window.is_initialized is False
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = window.surface


def test_simulation_window_lifecycle_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify initialize, clear, present, and close work cleanly using SDL dummy driver."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    config = WindowConfig(width=320, height=240, title="ROVENTRA Test")
    with SimulationWindow(config) as window:
        assert window.is_initialized is True
        assert window.surface.get_size() == (320, 240)
        window.clear()
        window.present()
        # Verify top-left pixel matches configured background color.
        assert window.surface.get_at((0, 0))[:3] == config.background_color

    assert window.is_initialized is False