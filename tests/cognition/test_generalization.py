"""Unit and integration tests for human intervention teaching and generalization."""

import math

from roventra.agents.qraezev_agent import QraezevAgent
from roventra.cognition.generalization import (
    ExperienceGeneralizer,
    extract_situation_pattern,
    pattern_similarity,
)
from roventra.core.memory import OutcomeRecord
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.robotics.perception import EgocentricPerception
from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


def test_situation_pattern_abstracts_different_obstacles_into_same_relation() -> None:
    """Different obstacle geometries with the same spatial relation share a pattern."""
    perception = EgocentricPerception()
    wall_obs = perception.process_scan(
        RangeScan(
            beams=(
                RangeBeam(0.0, 0.5, True),
                RangeBeam(math.pi / 2.0, 2.5, False),
                RangeBeam(-math.pi / 2.0, 0.4, True),
            ),
            max_range=4.0,
        )
    )
    boulder_obs = perception.process_scan(
        RangeScan(
            beams=(
                RangeBeam(0.0, 0.6, True),
                RangeBeam(math.pi / 2.0, 3.0, False),
                RangeBeam(-math.pi / 2.0, 0.5, True),
            ),
            max_range=4.0,
        )
    )

    p1 = extract_situation_pattern(wall_obs)
    p2 = extract_situation_pattern(boulder_obs)
    assert p1 == p2
    assert p1.front_state == "blocked"
    assert p1.clearance_relation == "left_clearer"


def test_generalizer_transfers_human_demo_to_new_similar_situation() -> None:
    """Human demonstration in one situation should generalize to related unseen situations."""
    perception = EgocentricPerception()
    gen = ExperienceGeneralizer(teacher_weight=2.0)

    train_obs = perception.process_scan(
        RangeScan(
            beams=(
                RangeBeam(0.0, 0.5, True),
                RangeBeam(math.pi / 2.0, 2.5, False),
                RangeBeam(-math.pi / 2.0, 0.4, True),
            ),
            max_range=4.0,
        )
    )
    gen.record_experience(
        train_obs,
        action_name="turn_left",
        outcome=OutcomeRecord(collided=False, front_clearance_after=2.5, progress_score=0.4),
        is_human_demo=True,
    )

    # New unseen situation: front is 'narrow' (1.0m) instead of 'blocked' (0.5m), still left_clearer!
    unseen_similar_obs = perception.process_scan(
        RangeScan(
            beams=(
                RangeBeam(0.0, 1.0, True),
                RangeBeam(math.pi / 2.0, 2.8, False),
                RangeBeam(-math.pi / 2.0, 0.5, True),
            ),
            max_range=4.0,
        )
    )
    assert pattern_similarity(
        extract_situation_pattern(train_obs),
        extract_situation_pattern(unseen_similar_obs),
    ) >= 0.60

    biases = gen.generalized_biases(unseen_similar_obs)
    assert biases["turn_left"] > 0.0


def test_qraezev_agent_learns_from_human_teach_step_and_applies_later() -> None:
    """Human teach_step should store episodes and generalized patterns for future decisions."""
    wall = RectObstacle(x=3.0, y=2.0, width=0.5, height=4.0)
    world = World2D(bounds=WorldBounds(12.0, 8.0), obstacles=(wall,))
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.4, y=4.0, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor)

    def exec_m(v: float, w: float, dt: float) -> tuple[bool, float]:
        px, py = robot.x, robot.y
        robot.set_velocity(v, w)
        col = step_robot_with_collision(robot, world, dt)
        return (col.collided, math.hypot(robot.x - px, robot.y - py))

    report = agent.teach_step(
        dt=0.4, timestamp=0.0, linear_speed=0.0, angular_speed=1.5, execute_motion=exec_m
    )
    assert report.action.action_name == "turn_left"
    assert len(agent.bridge.memory.episodic) == 1
    assert agent.brain.generalizer.pattern_count == 1


def test_qraezev_brain_ignores_routine_steps_and_saves_only_key_experiences() -> None:
    """Brain should save only failures, human-taught solutions, and self-solved steps."""
    from roventra.cognition.qraezev import QraezevBrain
    from roventra.core.cognition import CognitiveInput
    from roventra.core.odometry import OdometryEstimate

    brain = QraezevBrain()
    obs = EgocentricPerception().process_scan(
        RangeScan(beams=(RangeBeam(0.0, 2.5, False),), max_range=4.0)
    )
    cog_in = CognitiveInput(
        observation=obs,
        odometry=OdometryEstimate(),
        current_place_id="p0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.5,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    decision = brain.step(cog_in)

    # 1. Routine cruise step -> NOT saved
    assert brain.learn(cog_in, decision, OutcomeRecord(collided=False, progress_score=0.4)) is None
    assert len(brain.experience.history) == 0

    # 2. Failure -> SAVED
    assert brain.learn(cog_in, decision, OutcomeRecord(collided=True, progress_score=-0.6)) is not None
    assert len(brain.experience.history) == 1

    # 3. Self-solved recovery after failure -> SAVED
    assert brain.learn(cog_in, decision, OutcomeRecord(collided=False, progress_score=0.4)) is not None
    assert len(brain.experience.history) == 2

    # 4. Next routine step -> NOT saved
    assert brain.learn(cog_in, decision, OutcomeRecord(collided=False, progress_score=0.4)) is None
    assert len(brain.experience.history) == 2

    # 5. Human-taught step -> SAVED
    assert (
        brain.learn(
            cog_in,
            decision,
            OutcomeRecord(collided=False, progress_score=0.3),
            is_human_demo=True,
        )
        is not None
    )
    assert len(brain.experience.history) == 3

    # 6. Maze goal solved on its own -> SAVED
    assert (
        brain.learn(
            cog_in,
            decision,
            OutcomeRecord(collided=False, progress_score=0.4),
            solved_goal=True,
        )
        is not None
    )
    assert len(brain.experience.history) == 4

