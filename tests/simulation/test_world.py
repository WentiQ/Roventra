"""Unit tests for 2D world boundaries (M1.5)."""

import pytest

from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.world import World2D, WorldBounds
from roventra.simulation.world import WorldBounds


def test_world_bounds_defaults() -> None:
    """Verify default WorldBounds matches 12m x 8m."""
    bounds = WorldBounds()
    assert bounds.width == 12.0
    assert bounds.height == 8.0


@pytest.mark.parametrize(
    ("width", "height"),
    [(0.0, 8.0), (12.0, 0.0), (-5.0, 8.0), (12.0, -1.0)],
)
def test_world_bounds_rejects_non_positive_dimensions(
    width: float, height: float
) -> None:
    """WorldBounds should reject zero or negative dimensions."""
    with pytest.raises(ValueError, match="dimensions"):
        WorldBounds(width=width, height=height)


def test_contains_point() -> None:
    """Verify interior, edge, and out-of-bounds point checks."""
    bounds = WorldBounds(12.0, 8.0)

    assert bounds.contains_point(6.0, 4.0) is True
    assert bounds.contains_point(0.0, 0.0) is True
    assert bounds.contains_point(12.0, 8.0) is True

    assert bounds.contains_point(-0.01, 4.0) is False
    assert bounds.contains_point(12.01, 4.0) is False
    assert bounds.contains_point(6.0, -0.01) is False
    assert bounds.contains_point(6.0, 8.01) is False


def test_contains_circle() -> None:
    """Circle containment should account for the object's radius."""
    bounds = WorldBounds(12.0, 8.0)

    assert bounds.contains_circle(6.0, 4.0, radius=0.5) is True
    assert bounds.contains_circle(0.5, 0.5, radius=0.5) is True
    assert bounds.contains_circle(0.49, 4.0, radius=0.5) is False
    assert bounds.contains_circle(11.51, 4.0, radius=0.5) is False
    assert bounds.contains_circle(6.0, 7.51, radius=0.5) is False

    with pytest.raises(ValueError, match="radius"):
        bounds.contains_circle(6.0, 4.0, radius=-0.1)


def test_clamp_point() -> None:
    """Points outside bounds should clamp cleanly to [margin, size - margin]."""
    bounds = WorldBounds(12.0, 8.0)

    assert bounds.clamp_point(6.0, 4.0) == (6.0, 4.0)
    assert bounds.clamp_point(-2.0, 10.0) == (0.0, 8.0)
    assert bounds.clamp_point(-1.0, 9.0, margin=0.5) == (0.5, 7.5)
    assert bounds.clamp_point(15.0, -3.0, margin=0.5) == (11.5, 0.5)

    with pytest.raises(ValueError, match="margin"):
        bounds.clamp_point(1.0, 1.0, margin=-0.2)
    with pytest.raises(ValueError, match="too large"):
        bounds.clamp_point(1.0, 1.0, margin=4.5)


def test_wall_segments_form_closed_perimeter() -> None:
    """wall_segments() should return 4 connected outer walls."""
    bounds = WorldBounds(10.0, 6.0)
    segments = bounds.wall_segments()

    assert len(segments) == 4
    assert segments == (
        ((0.0, 0.0), (10.0, 0.0)),
        ((10.0, 0.0), (10.0, 6.0)),
        ((10.0, 6.0), (0.0, 6.0)),
        ((0.0, 6.0), (0.0, 0.0)),
    )

def test_world2d_defaults() -> None:
    """Default World2D should have 12m x 8m bounds and no obstacles."""
    world = World2D()
    assert world.bounds == WorldBounds(12.0, 8.0)
    assert world.obstacles == ()


def test_world2d_is_point_free() -> None:
    """is_point_free should return False outside bounds or inside obstacles."""
    world = World2D(
        bounds=WorldBounds(12.0, 8.0),
        obstacles=(RectObstacle(x=2.0, y=2.0, width=2.0, height=2.0),),
    )
    assert world.is_point_free(6.0, 4.0) is True
    assert world.is_point_free(3.0, 3.0) is False
    assert world.is_point_free(-1.0, 3.0) is False


def test_world2d_is_circle_free() -> None:
    """is_circle_free should check both walls and obstacles."""
    world = World2D(
        bounds=WorldBounds(12.0, 8.0),
        obstacles=(CircleObstacle(x=6.0, y=4.0, radius=1.0),),
    )
    assert world.is_circle_free(2.0, 2.0, radius=0.5) is True
    assert world.is_circle_free(0.3, 2.0, radius=0.5) is False
    assert world.is_circle_free(7.2, 4.0, radius=0.5) is False