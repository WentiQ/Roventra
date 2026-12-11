"""Unit and integration tests for robot movement and collision behaviour (M1.14-M1.16)."""

import math

import pytest

from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.physics import (
    detect_robot_collision,
    step_robot_with_collision,
)
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.world import World2D, WorldBounds


def test_detect_robot_collision_free_space() -> None:
    """Robot in open space should report no collision."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    result = detect_robot_collision(world, Pose2D(x=5.0, y=5.0, theta=0.0), radius=0.25)
    assert result.collided is False
    assert result.hit_boundary is False
    assert result.hit_obstacle is None


def test_detect_robot_collision_boundary() -> None:
    """Robot overlapping any outer wall should report hit_boundary=True."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    result = detect_robot_collision(world, Pose2D(x=0.1, y=5.0, theta=0.0), radius=0.25)
    assert result.collided is True
    assert result.hit_boundary is True
    assert result.hit_obstacle is None


def test_detect_robot_collision_rect_and_circle_obstacles() -> None:
    """detect_robot_collision should identify both RectObstacle and CircleObstacle hits."""
    rect = RectObstacle(x=3.0, y=3.0, width=1.0, height=1.0, label="box")
    circle = CircleObstacle(x=7.0, y=5.0, radius=0.5, label="pillar")
    world = World2D(bounds=WorldBounds(10.0, 10.0), obstacles=(rect, circle))

    rect_hit = detect_robot_collision(world, Pose2D(x=2.8, y=3.5, theta=0.0), radius=0.25)
    assert rect_hit.collided is True
    assert rect_hit.hit_boundary is False
    assert rect_hit.hit_obstacle == rect

    circle_hit = detect_robot_collision(world, Pose2D(x=6.3, y=5.0, theta=0.0), radius=0.25)
    assert circle_hit.collided is True
    assert circle_hit.hit_obstacle == circle


def test_step_robot_moves_normally_in_free_space() -> None:
    """Unobstructed robot should advance cleanly and report no collision."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.0, y=2.0, theta=0.0))
    robot.set_velocity(linear_speed=1.0, angular_speed=0.0)

    result = step_robot_with_collision(robot, world, dt=0.5)
    assert result.collided is False
    assert robot.x == pytest.approx(2.5)
    assert robot.y == pytest.approx(2.0)


def test_step_robot_stops_before_boundary() -> None:
    """Driving continuously toward a wall must never cross the boundary."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=9.4, y=5.0, theta=0.0))
    robot.set_velocity(linear_speed=1.5, angular_speed=0.0)

    collisions = [step_robot_with_collision(robot, world, dt=0.05) for _ in range(30)]

    assert any(c.hit_boundary for c in collisions)
    assert robot.x <= world.bounds.width - robot.radius
    assert world.is_circle_free(robot.x, robot.y, robot.radius) is True


def test_step_robot_prevents_crossing_obstacle() -> None:
    """Driving continuously into an obstacle must never penetrate it."""
    wall = RectObstacle(x=4.0, y=2.0, width=1.0, height=4.0)
    world = World2D(bounds=WorldBounds(10.0, 10.0), obstacles=(wall,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=3.3, y=4.0, theta=0.0))
    robot.set_velocity(linear_speed=1.5, angular_speed=0.0)

    collisions = [step_robot_with_collision(robot, world, dt=0.05) for _ in range(40)]

    assert any(c.hit_obstacle == wall for c in collisions)
    assert world.is_circle_free(robot.x, robot.y, robot.radius) is True
    assert robot.x <= wall.x - robot.radius


def test_step_robot_allows_rotation_while_blocked_at_wall() -> None:
    """A robot blocked forward by a wall should still be able to rotate in place."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=9.75, y=5.0, theta=0.0))
    robot.set_velocity(linear_speed=1.0, angular_speed=1.0)

    result = step_robot_with_collision(robot, world, dt=0.2)
    assert result.collided is True
    assert robot.x == pytest.approx(9.75)
    assert robot.theta == pytest.approx(0.2)


def test_step_robot_slides_along_wall_when_angled() -> None:
    """Approaching a vertical wall at 45 degrees should slide along Y without crossing X."""
    world = World2D(bounds=WorldBounds(10.0, 10.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=9.74, y=5.0, theta=math.pi / 4.0))
    robot.set_velocity(linear_speed=1.0, angular_speed=0.0)

    result = step_robot_with_collision(robot, world, dt=0.2)
    assert result.collided is True
    assert robot.x == pytest.approx(9.74)
    assert robot.y > 5.0
    assert world.is_circle_free(robot.x, robot.y, robot.radius) is True