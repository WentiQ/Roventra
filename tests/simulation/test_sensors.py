"""Unit tests for simulated range sensors and ray casting (M2.2-M2.5)."""

import math

import pytest

from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import (
    RangeSensorConfig,
    SimulatedRangeSensor,
    cast_ray,
    compute_beam_angles,
    ray_circle_intersection,
    ray_segment_intersection,
)
from roventra.simulation.world import World2D, WorldBounds


def test_range_sensor_config_defaults() -> None:
    """Verify default RangeSensorConfig values."""
    config = RangeSensorConfig()
    assert config.max_range == pytest.approx(4.0)
    assert config.num_beams == 16
    assert config.fov_rad == pytest.approx(2.0 * math.pi)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_range": 0.0}, "max_range"),
        ({"num_beams": 0}, "num_beams"),
        ({"fov_rad": 0.0}, "fov_rad"),
    ],
)
def test_range_sensor_config_validation(
    kwargs: dict[str, float | int], match: str
) -> None:
    """RangeSensorConfig should reject invalid range, beam count, or FOV."""
    with pytest.raises(ValueError, match=match):
        RangeSensorConfig(**kwargs)  # type: ignore[arg-type]


def test_ray_segment_intersection_hit_and_miss() -> None:
    """Verify exact ray-segment hit distance and parallel miss."""
    dist = ray_segment_intersection(0.0, 2.0, 1.0, 0.0, (3.0, 0.0), (3.0, 4.0))
    assert dist == pytest.approx(3.0)

    miss = ray_segment_intersection(0.0, 2.0, 0.0, 1.0, (3.0, 0.0), (3.0, 4.0))
    assert miss is None


def test_ray_circle_intersection_hit_tangent_and_miss() -> None:
    """Verify ray-circle hit distance, tangent hit, and miss."""
    hit = ray_circle_intersection(0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 1.0)
    assert hit == pytest.approx(4.0)

    tangent = ray_circle_intersection(0.0, 1.0, 1.0, 0.0, 5.0, 0.0, 1.0)
    assert tangent == pytest.approx(5.0)

    miss = ray_circle_intersection(0.0, 2.0, 1.0, 0.0, 5.0, 0.0, 1.0)
    assert miss is None


def test_cast_ray_hits_boundary_and_obstacles() -> None:
    """cast_ray should return the closest hit among walls and obstacles."""
    rect = RectObstacle(x=4.0, y=3.0, width=1.0, height=2.0)
    circle = CircleObstacle(x=2.0, y=6.0, radius=0.5)
    world = World2D(bounds=WorldBounds(10.0, 10.0), obstacles=(rect, circle))

    # Hits rect at x=4.0 from origin x=2.0 -> distance 2.0
    dist_rect, hit_rect = cast_ray(world, 2.0, 4.0, angle_rad=0.0, max_range=6.0)
    assert hit_rect is True
    assert dist_rect == pytest.approx(2.0)

    # Hits circle at (2.0, 5.5) from origin (2.0, 4.0) -> distance 1.5
    dist_circle, hit_circle = cast_ray(
        world, 2.0, 4.0, angle_rad=math.pi / 2.0, max_range=6.0
    )
    assert hit_circle is True
    assert dist_circle == pytest.approx(1.5)


def test_cast_ray_returns_max_range_when_no_hit() -> None:
    """cast_ray should return (max_range, False) when nothing is within range."""
    world = World2D(bounds=WorldBounds(20.0, 20.0))
    dist, hit = cast_ray(world, 10.0, 10.0, angle_rad=0.0, max_range=3.5)
    assert hit is False
    assert dist == pytest.approx(3.5)


def test_simulated_range_sensor_detects_front_wall_and_open_sides() -> None:
    """SimulatedRangeSensor should report obstacle ahead and open space elsewhere."""
    wall = RectObstacle(x=4.0, y=3.0, width=0.5, height=2.0)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(wall,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.5, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=3.0, num_beams=4)
    )

    scan = sensor.sense(timestamp=1.0)
    assert scan.num_beams == 4
    assert scan.timestamp == pytest.approx(1.0)
    # Beam 0 faces straight ahead (+X) -> hits wall at x=4.0 (distance 1.5)
    assert scan.beams[0].angle_offset == pytest.approx(0.0)
    assert scan.beams[0].hit is True
    assert scan.beams[0].distance == pytest.approx(1.5)
    # Beam 1 faces left (+Y) -> wall is at y=8.0 (4.0m away > max_range 3.0m)
    assert scan.beams[1].hit is False
    assert scan.beams[1].distance == pytest.approx(3.0)


def test_simulated_range_sensor_rotates_with_robot_heading() -> None:
    """Rotating the robot should rotate its front beam into the new heading."""
    wall = RectObstacle(x=2.0, y=5.5, width=2.0, height=0.5)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(wall,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=3.0, y=4.0, theta=math.pi / 2.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=3.0, num_beams=4)
    )

    scan = sensor.sense()
    # Beam 0 (angle_offset=0.0) now points +Y and hits wall at y=5.5 -> 1.5m
    assert scan.beams[0].hit is True
    assert scan.beams[0].distance == pytest.approx(1.5)


def test_simulated_range_sensor_beam_angles_full_circle_and_partial_fov() -> None:
    """Verify 360-deg non-overlapping angles and symmetric partial-FOV angles."""
    full_angles = compute_beam_angles(num_beams=4, fov_rad=2.0 * math.pi)
    assert full_angles == pytest.approx((0.0, math.pi / 2.0, -math.pi, -math.pi / 2.0))

    fan_angles = compute_beam_angles(num_beams=3, fov_rad=math.pi)
    assert fan_angles == pytest.approx((-math.pi / 2.0, 0.0, math.pi / 2.0))