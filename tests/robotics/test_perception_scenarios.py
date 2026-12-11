"""Integration tests verifying egocentric perception in diverse surroundings (M2.14)."""

import math

import pytest

from roventra.core.perception import CellState
from roventra.robotics.odometry import LocalOdometry, OdometryConfig
from roventra.robotics.perception import EgocentricPerception, PerceptionConfig
from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


def test_perception_in_open_room() -> None:
    """In an open room, center should have wide front clearance and mostly FREE/UNKNOWN."""
    world = World2D(bounds=WorldBounds(12.0, 8.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=6.0, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=3.5, num_beams=36)
    )
    perception = EgocentricPerception(PerceptionConfig(grid_radius_m=3.5))

    obs = perception.process_scan(sensor.sense())
    assert obs.front_clearance == pytest.approx(3.5)
    assert obs.count_cells(CellState.OCCUPIED) == 0
    assert obs.count_cells(CellState.FREE) > 0


def test_perception_in_narrow_corridor() -> None:
    """In a corridor, side walls are OCCUPIED while front_clearance stays open."""
    top_wall = RectObstacle(x=1.0, y=4.6, width=8.0, height=0.5)
    bottom_wall = RectObstacle(x=1.0, y=2.9, width=8.0, height=0.5)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(top_wall, bottom_wall))
    robot = SimulatedRobot(initial_pose=Pose2D(x=3.0, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    perception = EgocentricPerception()

    obs = perception.process_scan(sensor.sense())
    assert obs.min_obstacle_distance == pytest.approx(0.6)
    assert obs.front_clearance == pytest.approx(1.2)
    assert obs.front_clearance > obs.min_obstacle_distance
    assert obs.count_cells(CellState.OCCUPIED) > 0


def test_perception_in_dead_end() -> None:
    """In a dead end, front and sides are blocked and behind walls stays UNKNOWN."""
    walls = (
        RectObstacle(x=4.5, y=2.5, width=0.5, height=3.0),  # front wall
        RectObstacle(x=2.0, y=4.6, width=3.0, height=0.5),  # left wall
        RectObstacle(x=2.0, y=2.9, width=3.0, height=0.5),  # right wall
    )
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=walls)
    robot = SimulatedRobot(initial_pose=Pose2D(x=3.5, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    perception = EgocentricPerception()

    obs = perception.process_scan(sensor.sense())
    assert obs.front_clearance == pytest.approx(1.0)
    behind_front = obs.local_to_cell(2.5, 0.0)
    assert behind_front is not None
    assert obs.cell_at(*behind_front) == CellState.UNKNOWN


def test_perception_and_odometry_while_approaching_obstacle() -> None:
    """Moving toward a pillar should decrease front_clearance and grow odometry uncertainty."""
    pillar = CircleObstacle(x=5.0, y=4.0, radius=0.5)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(pillar,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.0, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    perception = EgocentricPerception()
    odom = LocalOdometry(OdometryConfig(linear_noise_std=0.0, angular_noise_std=0.0))

    obs_start = perception.process_scan(sensor.sense(timestamp=0.0))
    est_start = odom.estimate

    robot.set_velocity(linear_speed=1.0, angular_speed=0.0)
    for step in range(1, 11):
        collision = step_robot_with_collision(robot, world, dt=0.1)
        odom.update(1.0, 0.0, dt=0.1, blocked=collision.collided, timestamp=step * 0.1)

    obs_end = perception.process_scan(sensor.sense(timestamp=1.0))
    delta = odom.estimate_delta(est_start)

    assert obs_end.front_clearance < obs_start.front_clearance
    assert obs_end.front_clearance == pytest.approx(1.5)
    assert delta.distance == pytest.approx(1.0)
    assert odom.estimate.position_uncertainty > 0.0