"""Unit tests for 3D DAG Failure-Solution memory, ML generalizer, and THINKING state."""

import math

import pytest

from roventra.agents.qraezev_agent import QraezevAgent
from roventra.cognition.failure_memory import (
    FailureBrainMemory,
    FailureSignature,
)
from roventra.cognition.qraezev import QraezevBrain
from roventra.core.cognition import CognitiveInput
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.robotics.perception import EgocentricPerception
from roventra.simulation.obstacles import RectObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


def test_top_5_plus_connected_ml_generalization_and_pairwise_dag_edges() -> None:
    """ML generalizer should use top-5 + connected nodes and form all pairwise DAG edges."""
    mem = FailureBrainMemory()
    n1 = mem.record_solved_failure(
        FailureSignature(0.4, 2.5, 0.5, 0.4, "move_forward"),
        ActionRecord("turn_left", linear_speed=0.0, angular_speed=1.5),
        OutcomeRecord(collided=False, front_clearance_after=2.4, progress_score=0.3),
        source="human",
    )
    n2 = mem.record_solved_failure(
        FailureSignature(0.5, 2.2, 0.6, 0.5, "move_forward"),
        ActionRecord("turn_left_arc", linear_speed=0.4, angular_speed=1.5),
        OutcomeRecord(collided=False, front_clearance_after=2.2, progress_score=0.4),
        source="brain",
        helper_node_ids=(n1.node_id,),
    )
    # n1 -> n2 DAG edge created with strength in (0, 1]
    assert (n1.node_id, n2.node_id) in mem.edges
    assert 0.0 < mem.edges[(n1.node_id, n2.node_id)].strength <= 1.0

    # New similar failure -> ML generalizes from pool -> brain solves -> all pairwise DAG edges formed!
    new_fail = FailureSignature(0.45, 2.3, 0.55, 0.45, "move_forward")
    gen = mem.generalize_solution_ml(new_fail, top_k=5)
    assert gen is not None
    gen_action, helpers = gen
    assert gen_action.angular_speed > 0.5
    assert set(helpers) == {n1.node_id, n2.node_id}

    n3 = mem.record_solved_failure(
        new_fail,
        gen_action,
        OutcomeRecord(collided=False, front_clearance_after=2.3, progress_score=0.35),
        source="brain",
        helper_node_ids=helpers,
    )
    # Pairwise strictly acyclic DAG edges (older -> newer): n1->n2, n1->n3, n2->n3
    assert (n1.node_id, n3.node_id) in mem.edges
    assert (n2.node_id, n3.node_id) in mem.edges
    # Verify strict acyclicity (every edge goes from lower order_index to higher order_index)
    for edge in mem.all_edges():
        src = mem.get_node(edge.source_id)
        dst = mem.get_node(edge.target_id)
        assert src is not None and dst is not None
        assert src.order_index < dst.order_index


def test_human_solution_saves_node_without_brain_helper_edges() -> None:
    """When human solves a failure, node is saved without brain-helper DAG edges."""
    mem = FailureBrainMemory()
    n1 = mem.record_solved_failure(
        FailureSignature(0.4, 2.5, 0.5, 0.4, "move_forward"),
        ActionRecord("turn_left", linear_speed=0.0, angular_speed=1.5),
        OutcomeRecord(collided=False, front_clearance_after=2.5, progress_score=0.3),
        source="human",
    )
    n2 = mem.record_solved_failure(
        FailureSignature(0.42, 2.4, 0.5, 0.42, "move_forward"),
        ActionRecord("turn_right", linear_speed=0.0, angular_speed=-1.5),
        OutcomeRecord(collided=False, front_clearance_after=2.0, progress_score=0.3),
        source="human",
        helper_node_ids=(n1.node_id,),
    )
    assert len(mem.nodes) == 2
    assert len(mem.edges) == 0


def test_agent_enters_motionless_thinking_state_when_genuinely_stuck() -> None:
    """When genuinely stuck, robot enters THINKING and stays completely motionless."""
    box = (
        RectObstacle(x=2.6, y=1.5, width=0.4, height=2.0),
        RectObstacle(x=1.5, y=2.9, width=1.5, height=0.4),
        RectObstacle(x=1.5, y=1.7, width=1.5, height=0.4),
    )
    world = World2D(bounds=WorldBounds(10.0, 6.0), obstacles=box)
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.25, y=2.5, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor, thinking_ticks=3)

    motions_during_thinking: list[tuple[float, float]] = []

    def exec_m(v: float, w: float, dt: float) -> tuple[bool, float]:
        if agent.state == "THINKING":
            motions_during_thinking.append((v, w))
        px, py = robot.x, robot.y
        robot.set_velocity(v, w)
        col = step_robot_with_collision(robot, world, dt)
        return (col.collided, math.hypot(robot.x - px, robot.y - py))

    saw_thinking = False
    for i in range(12):
        rep = agent.step_cycle(0.3, i * 0.3, exec_m)
        if rep.agent_state == "THINKING":
            saw_thinking = True
            assert rep.action.linear_speed == 0.0
            assert rep.action.angular_speed == 0.0

    assert saw_thinking is True
    assert all(v == 0.0 and w == 0.0 for v, w in motions_during_thinking)


def test_continuous_unchanged_position_counts_as_single_failure() -> None:
    """Staying stuck continuously at the same position (or holding teach keys) saves <= 1 node."""
    # Sealed 4-wall box where robot can rotate in place, so clearance changes,
    # but position CANNOT move away from the stuck spot.
    sealed_box = (
        RectObstacle(x=2.6, y=1.5, width=0.4, height=2.0),
        RectObstacle(x=1.5, y=2.9, width=1.5, height=0.4),
        RectObstacle(x=1.5, y=1.7, width=1.5, height=0.4),
        RectObstacle(x=1.6, y=1.5, width=0.35, height=2.0),
    )
    world = World2D(bounds=WorldBounds(10.0, 6.0), obstacles=sealed_box)
    robot = SimulatedRobot(initial_pose=Pose2D(x=2.25, y=2.5, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor, thinking_ticks=2)

    def exec_m(v: float, w: float, dt: float) -> tuple[bool, float]:
        px, py = robot.x, robot.y
        robot.set_velocity(v, w)
        col = step_robot_with_collision(robot, world, dt)
        return (col.collided, math.hypot(robot.x - px, robot.y - py))

    # 30 continuous steps stuck in the same spot -> 0 nodes saved until actually escaped!
    for i in range(30):
        agent.step_cycle(0.3, i * 0.3, exec_m)
    assert len(agent.brain.failure_memory.nodes) == 0

    # Even if user holds turn_left for 15 frames in place -> still 0 nodes until moved away.
    for j in range(15):
        agent.teach_step(0.2, 10.0 + j * 0.2, 0.0, 1.5, exec_m)
    assert len(agent.brain.failure_memory.nodes) == 0

    # Now test open U-box: holding keys to escape saves EXACTLY 1 node, not 15!
    u_box = (
        RectObstacle(x=2.6, y=1.5, width=0.4, height=2.0),
        RectObstacle(x=1.5, y=2.9, width=1.5, height=0.4),
        RectObstacle(x=1.5, y=1.7, width=1.5, height=0.4),
    )
    world2 = World2D(bounds=WorldBounds(10.0, 6.0), obstacles=u_box)
    robot2 = SimulatedRobot(initial_pose=Pose2D(x=2.25, y=2.5, theta=0.0))
    sensor2 = SimulatedRangeSensor(
        world2, robot2, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent2 = QraezevAgent(sensor=sensor2, thinking_ticks=2)

    def exec_m2(v: float, w: float, dt: float) -> tuple[bool, float]:
        px, py = robot2.x, robot2.y
        robot2.set_velocity(v, w)
        col = step_robot_with_collision(robot2, world2, dt)
        return (col.collided, math.hypot(robot2.x - px, robot2.y - py))

    # Let it get stuck and enter THINKING
    for i in range(8):
        agent2.step_cycle(0.3, i * 0.3, exec_m2)

    # Human drives out the open side of the U-box (-x direction) for 10 held frames
    speed = 1.0 if math.cos(robot2.theta) < 0 else -0.6
    for j in range(10):
        agent2.teach_step(0.2, 5.0 + j * 0.2, speed, 0.0, exec_m2)

    assert len(agent2.brain.failure_memory.nodes) == 1


def test_brain_consolidation_merges_clusters_rewires_dag_and_archives(tmp_path) -> None:
    """consolidate() should compress clusters into meta-neurons, rewire DAG acyclically, and archive old data."""
    from roventra.cognition.persistence import archive_brain_snapshot
    from roventra.cognition.qraezev import QraezevBrain

    brain = QraezevBrain()
    mem = brain.failure_memory
    act = ActionRecord("turn_left_arc", 0.5, 1.2, 0.4)
    out = OutcomeRecord(False, 0.6, 2.0, 0.8)

    created_ids: list[str] = []
    for i in range(12):
        sig = FailureSignature(0.35 + 0.02 * i, 1.8, 0.5, 0.3, "move_forward")
        node = mem.record_solved_failure(
            sig,
            act,
            out,
            source="brain" if i > 0 else "human",
            helper_node_ids=tuple(created_ids[-5:]),
            timestamp=float(i),
        )
        created_ids.append(node.node_id)

    nodes_before = len(mem.nodes)
    edges_before = len(mem.edges)
    assert nodes_before == 12
    assert edges_before >= 25

    archive_file = tmp_path / "archive.jsonl"
    archive_brain_snapshot(brain, archive_file)
    assert archive_file.exists() and archive_file.stat().st_size > 100

    event = mem.consolidate(edge_limit=10, max_cluster_size=4)
    assert event is not None
    assert event.nodes_after < nodes_before
    assert event.edges_after <= 10
    assert any(n.is_consolidated and n.merged_count >= 2 for n in mem.nodes)
    assert len(event.vanished_node_ids) > 0
    assert len(event.new_meta_node_ids) > 0

    # Strict DAG acyclicity preserved after rewiring
    order_map = {n.node_id: n.order_index for n in mem.nodes}
    for e in mem.all_edges():
        assert order_map[e.source_id] < order_map[e.target_id]
