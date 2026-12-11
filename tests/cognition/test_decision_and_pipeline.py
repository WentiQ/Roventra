"""Tests for Decision Engine, MotionController, and Qraezev pipeline (M4.12-M4.16)."""

import pytest

from roventra.cognition.decision import DecisionEngine
from roventra.cognition.interface import CognitiveBridge
from roventra.cognition.qraezev import QraezevBrain
from roventra.core.cognition import CuriositySignal, ImaginedOutcome
from roventra.core.memory import ActionRecord
from roventra.robotics.controller import MotionController
from roventra.simulation.obstacles import RectObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


def test_decision_engine_rejects_empty_candidates() -> None:
    """select_action should raise ValueError when no candidates exist."""
    engine = DecisionEngine()
    with pytest.raises(ValueError, match="empty"):
        engine.select_action((), CuriositySignal(0.5, 0.5, True))


def test_decision_engine_avoids_predicted_collision() -> None:
    """DecisionEngine should pick a safe turn over a colliding forward move."""
    engine = DecisionEngine()
    curiosity = CuriositySignal(0.7, 0.6, True)
    bad_forward = ImaginedOutcome(
        ActionRecord("move_forward", linear_speed=1.0, duration=0.4),
        expected_collided=True,
        expected_progress=-0.5,
        expected_clearance_after=0.0,
        confidence=0.8,
    )
    safe_turn = ImaginedOutcome(
        ActionRecord("turn_left", angular_speed=1.5, duration=0.4),
        expected_collided=False,
        expected_progress=0.25,
        expected_clearance_after=2.5,
        confidence=0.6,
    )
    chosen = engine.select_action((bad_forward, safe_turn), curiosity)
    assert chosen.action.action_name == "turn_left"


def test_decision_engine_respects_action_preferences() -> None:
    """Learned action preferences should bias selection between equal candidates."""
    engine = DecisionEngine()
    curiosity = CuriositySignal(0.4, 0.4, False)
    left = ImaginedOutcome(
        ActionRecord("turn_left", angular_speed=1.5, duration=0.4),
        False,
        0.2,
        2.0,
        0.6,
    )
    right = ImaginedOutcome(
        ActionRecord("turn_right", angular_speed=-1.5, duration=0.4),
        False,
        0.2,
        2.0,
        0.6,
    )
    chosen = engine.select_action(
        (left, right), curiosity, action_preferences={"turn_right": 0.5}
    )
    assert chosen.action.action_name == "turn_right"


def test_motion_controller_clamps_action_velocities() -> None:
    """MotionController should clamp ActionRecord speeds to robot limits."""
    controller = MotionController()
    v, w = controller.to_velocity(
        ActionRecord("fast", linear_speed=5.0, angular_speed=-6.0, duration=0.4)
    )
    assert v == pytest.approx(controller.config.max_linear_speed)
    assert w == pytest.approx(-controller.config.max_angular_speed)


def test_full_cognitive_pipeline_moves_forward_in_open_space() -> None:
    """End-to-end pipeline should choose forward motion in open space."""
    world = World2D(bounds=WorldBounds(12.0, 8.0))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.0, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    bridge = CognitiveBridge()
    brain = QraezevBrain()
    controller = MotionController()

    cog_input = bridge.process_sensor_scan(sensor.sense(timestamp=0.0))
    decision = brain.step(cog_input)
    linear, angular = controller.to_velocity(decision.selected_action)

    assert decision.selected_action.linear_speed > 0.0
    assert decision.expected_outcome.expected_collided is False

    robot.set_velocity(linear, angular)
    collision = step_robot_with_collision(robot, world, dt=0.4)
    assert collision.collided is False
    assert robot.x > 2.0


def test_full_cognitive_pipeline_avoids_wall_ahead() -> None:
    """End-to-end pipeline should avoid move_forward when close to a wall ahead."""
    wall = RectObstacle(x=2.6, y=2.0, width=0.5, height=4.0)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(wall,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.3, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    bridge = CognitiveBridge()
    brain = QraezevBrain()

    cog_input = bridge.process_sensor_scan(sensor.sense(timestamp=0.0))
    decision = brain.step(cog_input)

    assert decision.selected_action.action_name != "move_forward"
    assert decision.expected_outcome.expected_collided is False
    assert any(q.focus_area == "obstacle_ahead" for q in decision.questions)
