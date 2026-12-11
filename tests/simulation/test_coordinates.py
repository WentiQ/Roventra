"""Unit tests for the 2D world coordinate system (M1.4)."""

import math

import pytest

from roventra.simulation.coordinates import CoordinateConfig, CoordinateSystem


def test_coordinate_config_defaults() -> None:
    """Default 12m x 8m world at 80 px/m should match 960x640 screen."""
    config = CoordinateConfig()
    assert config.world_width * config.pixels_per_meter == config.screen_width
    assert config.world_height * config.pixels_per_meter == config.screen_height


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"world_width": 0.0}, "World dimensions"),
        ({"world_height": -2.0}, "World dimensions"),
        ({"pixels_per_meter": 0.0}, "pixels_per_meter"),
        ({"screen_width": 0}, "Screen dimensions"),
        ({"screen_height": -100}, "Screen dimensions"),
    ],
)
def test_coordinate_config_validation(
    kwargs: dict[str, float | int], match: str
) -> None:
    """CoordinateConfig should reject non-positive dimensions or scale."""
    with pytest.raises(ValueError, match=match):
        CoordinateConfig(**kwargs)  # type: ignore[arg-type]


def test_world_to_screen_mappings() -> None:
    """Verify bottom-left origin, center, and top-right world coordinates."""
    coords = CoordinateSystem()

    assert coords.world_to_screen(0.0, 0.0) == (0, 640)
    assert coords.world_to_screen(6.0, 4.0) == (480, 320)
    assert coords.world_to_screen(12.0, 8.0) == (960, 0)


def test_screen_to_world_mappings() -> None:
    """Verify screen pixel coordinates convert back to metric world coordinates."""
    coords = CoordinateSystem()

    assert coords.screen_to_world(0, 640) == pytest.approx((0.0, 0.0))
    assert coords.screen_to_world(480, 320) == pytest.approx((6.0, 4.0))
    assert coords.screen_to_world(960, 0) == pytest.approx((12.0, 8.0))


def test_round_trip_with_offsets() -> None:
    """Round-trip conversion should hold even when screen offsets are applied."""
    config = CoordinateConfig(
        world_width=10.0,
        world_height=6.0,
        pixels_per_meter=50.0,
        screen_width=600,
        screen_height=400,
        offset_x=50.0,
        offset_y=50.0,
    )
    coords = CoordinateSystem(config)

    sx, sy = coords.world_to_screen(3.5, 2.0)
    assert (sx, sy) == (225, 250)
    assert coords.screen_to_world(sx, sy) == pytest.approx((3.5, 2.0))


def test_unit_conversions() -> None:
    """Verify meters <-> pixels helpers."""
    coords = CoordinateSystem(CoordinateConfig(pixels_per_meter=80.0))
    assert coords.meters_to_pixels(1.5) == 120
    assert coords.pixels_to_meters(120) == pytest.approx(1.5)


def test_world_direction_to_screen() -> None:
    """World angle 0 faces right (+X); +pi/2 faces up (-Y on screen)."""
    dx0, dy0 = CoordinateSystem.world_direction_to_screen(0.0)
    assert (dx0, dy0) == pytest.approx((1.0, 0.0))

    dx90, dy90 = CoordinateSystem.world_direction_to_screen(math.pi / 2)
    assert (dx90, dy90) == pytest.approx((0.0, -1.0))