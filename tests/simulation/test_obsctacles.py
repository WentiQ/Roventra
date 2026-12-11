"""Unit tests for 2D obstacle representations (M1.6)."""

import pytest

from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle


def test_rect_obstacle_properties() -> None:
    """Verify derived right, top, and center properties."""
    rect = RectObstacle(x=2.0, y=1.0, width=3.0, height=2.0, label="wall")
    assert rect.right == pytest.approx(5.0)
    assert rect.top == pytest.approx(3.0)
    assert rect.center == pytest.approx((3.5, 2.0))
    assert rect.label == "wall"


@pytest.mark.parametrize(
    ("width", "height"),
    [(0.0, 1.0), (1.0, 0.0), (-2.0, 1.0), (1.0, -0.5)],
)
def test_rect_obstacle_rejects_non_positive_size(
    width: float, height: float
) -> None:
    """RectObstacle should reject zero or negative dimensions."""
    with pytest.raises(ValueError, match="dimensions"):
        RectObstacle(x=0.0, y=0.0, width=width, height=height)


def test_rect_obstacle_contains_point() -> None:
    """Verify interior, edge, and exterior point checks for RectObstacle."""
    rect = RectObstacle(x=2.0, y=2.0, width=2.0, height=1.0)
    assert rect.contains_point(3.0, 2.5) is True
    assert rect.contains_point(2.0, 2.0) is True
    assert rect.contains_point(4.0, 3.0) is True
    assert rect.contains_point(1.99, 2.5) is False
    assert rect.contains_point(3.0, 3.01) is False


def test_rect_obstacle_intersects_circle() -> None:
    """Verify circle overlap against rectangle sides, corners, and outside."""
    rect = RectObstacle(x=2.0, y=2.0, width=2.0, height=2.0)

    # Center inside rectangle
    assert rect.intersects_circle(3.0, 3.0, radius=0.2) is True
    # Touching left side
    assert rect.intersects_circle(1.6, 3.0, radius=0.5) is True
    # Touching top-right corner diagonally (distance = sqrt(0.3^2 + 0.3^2) ~= 0.424 <= 0.5)
    assert rect.intersects_circle(4.3, 4.3, radius=0.5) is True
    # Outside corner diagonally (distance ~= 0.566 > 0.5)
    assert rect.intersects_circle(4.4, 4.4, radius=0.5) is False
    # Clearly separated
    assert rect.intersects_circle(0.5, 0.5, radius=0.5) is False


def test_rect_obstacle_rejects_negative_query_radius() -> None:
    """Negative circle radius should raise ValueError."""
    rect = RectObstacle(x=1.0, y=1.0, width=1.0, height=1.0)
    with pytest.raises(ValueError, match="radius"):
        rect.intersects_circle(0.0, 0.0, radius=-0.1)


def test_rect_obstacle_edge_segments() -> None:
    """edge_segments() should return 4 connected edges around the rectangle."""
    rect = RectObstacle(x=1.0, y=2.0, width=3.0, height=4.0)
    assert rect.edge_segments() == (
        ((1.0, 2.0), (4.0, 2.0)),
        ((4.0, 2.0), (4.0, 6.0)),
        ((4.0, 6.0), (1.0, 6.0)),
        ((1.0, 6.0), (1.0, 2.0)),
    )


@pytest.mark.parametrize("radius", [0.0, -1.0])
def test_circle_obstacle_rejects_non_positive_radius(radius: float) -> None:
    """CircleObstacle should reject zero or negative radius."""
    with pytest.raises(ValueError, match="radius"):
        CircleObstacle(x=5.0, y=5.0, radius=radius)


def test_circle_obstacle_contains_point() -> None:
    """Verify interior, boundary, and exterior point checks for CircleObstacle."""
    circle = CircleObstacle(x=5.0, y=4.0, radius=1.0)
    assert circle.contains_point(5.0, 4.0) is True
    assert circle.contains_point(6.0, 4.0) is True
    assert circle.contains_point(6.01, 4.0) is False


def test_circle_obstacle_intersects_circle() -> None:
    """Verify circle-to-circle overlap and separation."""
    circle = CircleObstacle(x=5.0, y=4.0, radius=1.0)
    assert circle.intersects_circle(6.2, 4.0, radius=0.5) is True
    assert circle.intersects_circle(6.5, 4.0, radius=0.5) is True  # tangent
    assert circle.intersects_circle(6.6, 4.0, radius=0.5) is False


def test_circle_obstacle_rejects_negative_query_radius() -> None:
    """Negative circle radius should raise ValueError."""
    circle = CircleObstacle(x=5.0, y=4.0, radius=1.0)
    with pytest.raises(ValueError, match="radius"):
        circle.intersects_circle(0.0, 0.0, radius=-0.2)


def test_obstacles_share_common_interface() -> None:
    """Both RectObstacle and CircleObstacle should implement Obstacle."""
    obstacles: list[Obstacle] = [
        RectObstacle(x=1.0, y=1.0, width=1.0, height=1.0),
        CircleObstacle(x=5.0, y=5.0, radius=0.5),
    ]
    assert all(isinstance(obs, Obstacle) for obs in obstacles)
    assert [obs.contains_point(1.5, 1.5) for obs in obstacles] == [True, False]