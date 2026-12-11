"""Unit tests for the physical 2D robot model (M1.8)."""

import pytest

from roventra.simulation.robot import RobotConfig, SimulatedRobot

import math

import pytest

from roventra.simulation.robot import (
    Pose2D,
    RobotConfig,
    SimulatedRobot,
    normalize_angle,
)


def test_robot_config_defaults() -> None:
    """Verify default physical dimensions and speed limits."""
    config = RobotConfig()
    assert config.radius == pytest.approx(0.25)
    assert config.max_linear_speed == pytest.approx(1.5)
    assert config.max_angular_speed == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"radius": 0.0}, "radius"),
        ({"radius": -0.2}, "radius"),
        ({"max_linear_speed": 0.0}, "max_linear_speed"),
        ({"max_linear_speed": -1.0}, "max_linear_speed"),
        ({"max_angular_speed": 0.0}, "max_angular_speed"),
        ({"max_angular_speed": -0.5}, "max_angular_speed"),
    ],
)
def test_robot_config_rejects_non_positive_values(
    kwargs: dict[str, float], match: str
) -> None:
    """RobotConfig should reject zero or negative physical parameters."""
    with pytest.raises(ValueError, match=match):
        RobotConfig(**kwargs)


def test_simulated_robot_defaults_and_properties() -> None:
    """Verify SimulatedRobot exposes config, name, radius, and diameter."""
    robot = SimulatedRobot()
    assert robot.name == "ROVENTRA-1"
    assert robot.radius == pytest.approx(0.25)
    assert robot.diameter == pytest.approx(0.50)
    assert "ROVENTRA-1" in repr(robot)


def test_simulated_robot_rejects_blank_name() -> None:
    """SimulatedRobot should reject empty or whitespace-only names."""
    with pytest.raises(ValueError, match="name"):
        SimulatedRobot(name="   ")

@pytest.mark.parametrize(
    ("raw_angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi, -math.pi),
        (-math.pi, -math.pi),
        (2.0 * math.pi, 0.0),
        (1.5 * math.pi, -0.5 * math.pi),
        (-1.5 * math.pi, 0.5 * math.pi),
    ],
)
def test_normalize_angle_wraps_into_minus_pi_to_pi(
    raw_angle: float, expected: float
) -> None:
    """normalize_angle should wrap angles into [-pi, pi)."""
    assert normalize_angle(raw_angle) == pytest.approx(expected)


def test_pose2d_normalizes_theta_and_exposes_properties() -> None:
    """Pose2D should normalize theta and compute position and heading vector."""
    pose = Pose2D(x=3.0, y=4.0, theta=2.5 * math.pi)  # wraps to +pi/2
    assert pose.position == pytest.approx((3.0, 4.0))
    assert pose.theta == pytest.approx(math.pi / 2.0)
    assert pose.theta_degrees == pytest.approx(90.0)
    assert pose.heading_vector == pytest.approx((0.0, 1.0))


def test_simulated_robot_initial_pose_set_pose_and_reset() -> None:
    """SimulatedRobot should track pose updates and reset cleanly."""
    start = Pose2D(x=2.0, y=3.0, theta=0.5)
    robot = SimulatedRobot(initial_pose=start)

    assert robot.pose == start
    assert robot.x == pytest.approx(2.0)
    assert robot.y == pytest.approx(3.0)
    assert robot.theta == pytest.approx(0.5)

    updated = Pose2D(x=5.0, y=6.0, theta=1.0)
    robot.set_pose(updated)
    assert robot.pose == updated

    robot.reset()
    assert robot.pose == start


def test_robot_move_forward_and_backward() -> None:
    """move() should translate along the robot's heading (+ forward, - backward)."""
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.0, y=3.0, theta=math.pi / 2.0))

    robot.move(1.5)
    assert robot.x == pytest.approx(2.0)
    assert robot.y == pytest.approx(4.5)

    robot.move(-0.5)
    assert robot.x == pytest.approx(2.0)
    assert robot.y == pytest.approx(4.0)


def test_robot_rotate_left_and_right_wraps_angle() -> None:
    """rotate() should turn left (+), turn right (-), and wrap into [-pi, pi)."""
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.0, y=1.0, theta=0.0))

    robot.rotate(math.pi / 2.0)
    assert robot.theta == pytest.approx(math.pi / 2.0)

    robot.rotate(-math.pi)
    assert robot.theta == pytest.approx(-math.pi / 2.0)


def test_robot_set_velocity_clamps_to_max_speeds() -> None:
    """set_velocity() should clamp linear and angular speeds to RobotConfig limits."""
    config = RobotConfig(max_linear_speed=1.5, max_angular_speed=2.5)
    robot = SimulatedRobot(config=config)

    cmd = robot.set_velocity(linear_speed=10.0, angular_speed=-10.0)
    assert cmd.linear_speed == pytest.approx(1.5)
    assert cmd.angular_speed == pytest.approx(-2.5)
    assert robot.linear_speed == pytest.approx(1.5)
    assert robot.angular_speed == pytest.approx(-2.5)


def test_robot_update_integrates_linear_and_angular_motion() -> None:
    """update(dt) should advance pose by velocity * dt."""
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.0, y=1.0, theta=0.0))
    robot.set_velocity(linear_speed=1.0, angular_speed=0.5)

    robot.update(dt=0.5)
    assert robot.x == pytest.approx(1.5)
    assert robot.y == pytest.approx(1.0)
    assert robot.theta == pytest.approx(0.25)


def test_robot_update_rejects_negative_dt() -> None:
    """Negative dt should raise ValueError."""
    robot = SimulatedRobot()
    with pytest.raises(ValueError, match="dt"):
        robot.update(dt=-0.01)


def test_robot_reset_clears_velocities_and_restores_pose() -> None:
    """reset() should restore initial pose and zero linear/angular speeds."""
    start = Pose2D(x=2.0, y=2.0, theta=0.5)
    robot = SimulatedRobot(initial_pose=start)
    robot.set_velocity(1.0, 1.0)
    robot.update(1.0)

    robot.reset()
    assert robot.pose == start
    assert robot.linear_speed == 0.0
    assert robot.angular_speed == 0.0