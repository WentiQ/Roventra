"""Tests for Phase 6 autonomous exploration, maze layouts, and dynamic obstacles (M6.1-M6.13)."""

import math

import pytest

from roventra.agents.qraezev_agent import QraezevAgent
from roventra.core.cognition import CognitiveInput
from roventra.core.odometry import OdometryEstimate
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.robotics.planner import ExplorationObjective, LocalExplorationPlanner
from roventra.simulation.environments import (
    DynamicObstacle,
    DynamicWorld2D,
    create_corridor_maze,
    create_pillar_field,
    create_random_acre_world,
    create_random_solvable_maze,
)
from roventra.simulation.obstacles import CircleObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


def _run_sim_agent(
    world: World2D,
    start_pose: Pose2D,
    objective: ExplorationObjective,
    dt: float = 0.4,
) -> tuple[QraezevAgent, SimulatedRobot, list]:
    robot = SimulatedRobot(initial_pose=start_pose)
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor)

    def execute_motion(linear: float, angular: float, step_dt: float) -> tuple[bool, float]:
        prev_x, prev_y = robot.x, robot.y
        robot.set_velocity(linear, angular)
        collision = step_robot_with_collision(robot, world, step_dt)
        moved = math.hypot(robot.x - prev_x, robot.y - prev_y)
        return (collision.collided, moved)

    reports = agent.run_mission(dt=dt, execute_motion=execute_motion, objective=objective)
    return agent, robot, reports


def test_planner_detects_dead_end_and_recovers_from_blocked_path() -> None:
    """Planner should detect enclosed dead ends and issue recovery turns when blocked."""
    planner = LocalExplorationPlanner()
    dead_end_scan = RangeScan(
        beams=(
            RangeBeam(0.0, 0.4, True),
            RangeBeam(math.pi / 2.0, 0.5, True),
            RangeBeam(-math.pi / 2.0, 0.4, True),
        ),
        max_range=4.0,
    )
    from roventra.robotics.perception import EgocentricPerception

    obs = EgocentricPerception().process_scan(dead_end_scan)
    assert planner.detect_dead_end(obs) is True

    recovery = planner.select_recovery_action(obs)
    assert recovery.action_name in {"turn_left", "turn_right", "move_backward"}


def test_qraezev_agent_explores_corridor_maze_and_visits_multiple_places() -> None:
    """Agent should explore a corridor maze autonomously and discover multiple places."""
    maze = create_corridor_maze()
    agent, robot, reports = _run_sim_agent(
        world=maze,
        start_pose=Pose2D(x=1.2, y=1.3, theta=0.0),
        objective=ExplorationObjective(target_places=3, max_steps=60),
    )

    assert len(reports) > 0
    assert agent.bridge.memory.topological.node_count >= 2
    assert maze.is_circle_free(robot.x, robot.y, robot.radius) is True


def test_qraezev_agent_explores_pillar_field_with_low_collisions() -> None:
    """Agent should navigate a pillar field while discovering places."""
    field = create_pillar_field()
    agent, robot, reports = _run_sim_agent(
        world=field,
        start_pose=Pose2D(x=1.2, y=4.0, theta=0.0),
        objective=ExplorationObjective(target_places=4, max_steps=60),
    )

    collisions = sum(1 for r in reports if r.collided)
    assert agent.bridge.memory.topological.node_count >= 3
    assert collisions < len(reports) * 0.4
    assert field.is_circle_free(robot.x, robot.y, robot.radius) is True


def test_dynamic_world_moves_obstacle_and_agent_adapts() -> None:
    """DynamicWorld2D should move obstacles and agent should adapt without crashing."""
    dyn_obs = DynamicObstacle(start_x=4.0, start_y=2.0, end_x=4.0, end_y=6.0, radius=0.5, speed=1.0)
    dyn_world = DynamicWorld2D(
        base_world=World2D(bounds=WorldBounds(12.0, 8.0)),
        dynamic_obstacles=(dyn_obs,),
    )
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.5, y=4.0, theta=0.0))

    class DynamicSensorWrapper(SimulatedRangeSensor):
        def sense(self, timestamp: float = 0.0) -> RangeScan:
            self._world = dyn_world.to_world2d()
            return super().sense(timestamp=timestamp)

    sensor = DynamicSensorWrapper(
        dyn_world.to_world2d(), robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor)

    def execute_motion(linear: float, angular: float, step_dt: float) -> tuple[bool, float]:
        prev_x, prev_y = robot.x, robot.y
        snapshot = dyn_world.step(step_dt)
        robot.set_velocity(linear, angular)
        collision = step_robot_with_collision(robot, snapshot, step_dt)
        moved = math.hypot(robot.x - prev_x, robot.y - prev_y)
        return (collision.collided, moved)

    reports = agent.run_mission(
        dt=0.4,
        execute_motion=execute_motion,
        objective=ExplorationObjective(target_places=3, max_steps=25),
    )

    assert len(reports) > 0
    assert dyn_world.to_world2d().obstacles[0].y != 2.0


def test_random_100_acre_world_generation_and_scanning() -> None:
    """create_random_acre_world should build ~100 acres with safe start and fast scanning."""
    world, start_pose = create_random_acre_world(acres=100.0, num_obstacles=250, seed=7)
    area_m2 = world.bounds.width * world.bounds.height
    assert area_m2 == pytest.approx(100.0 * 4046.8564224, rel=1e-4)
    assert len(world.obstacles) == 250
    assert world.is_circle_free(start_pose.x, start_pose.y, 0.25) is True

    robot = SimulatedRobot(initial_pose=start_pose)
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=8.0, num_beams=36)
    )
    scan = sensor.sense()
    assert scan.num_beams == 36


def test_agent_escapes_large_circle_without_spinning_in_place() -> None:
    """Agent near a large circular obstacle should drive away instead of spinning."""
    big_circle = CircleObstacle(x=3.5, y=4.0, radius=2.5, label="big_boulder")
    world = World2D(bounds=WorldBounds(30.0, 20.0), obstacles=(big_circle,))
    agent, robot, reports = _run_sim_agent(
        world=world,
        start_pose=Pose2D(x=8.2, y=4.0, theta=math.pi),  # facing straight at circle (2.2m away)
        objective=ExplorationObjective(target_places=8, max_steps=30),
    )

    total_dist = sum(r.distance_moved for r in reports)
    assert total_dist > 3.0
    assert agent.bridge.memory.topological.node_count >= 3


def test_agent_escapes_tight_corner_in_pillar_field() -> None:
    """Agent placed in the tight top-right corner of pillar_field should escape."""
    field = create_pillar_field()
    agent, robot, reports = _run_sim_agent(
        world=field,
        start_pose=Pose2D(x=10.8, y=7.1, theta=0.4),
        objective=ExplorationObjective(target_places=8, max_steps=35),
    )

    total_dist = sum(r.distance_moved for r in reports)
    assert total_dist > 2.5
    assert math.hypot(robot.x - 10.8, robot.y - 7.1) > 1.2


def test_random_solvable_maze_is_unique_has_min_gap_and_solution() -> None:
    """Random maze generator should enforce >=0.5m gap and produce unique solvable layouts."""
    with pytest.raises(ValueError, match="0.50m"):
        create_random_solvable_maze(cell_size_m=0.6, wall_thickness_m=0.2)

    w1, start1, goal1 = create_random_solvable_maze(cols=6, rows=4, cell_size_m=1.5, wall_thickness_m=0.16, seed=101)
    w2, _, _ = create_random_solvable_maze(cols=6, rows=4, cell_size_m=1.5, wall_thickness_m=0.16, seed=202)

    assert w1.obstacles != w2.obstacles
    assert w1.is_circle_free(start1.x, start1.y, 0.25) is True
    assert w1.is_circle_free(goal1[0], goal1[1], 0.25) is True


def test_qraezev_agent_explores_random_solvable_maze_autonomously() -> None:
    """QraezevAgent should navigate corridors in a random maze without getting stuck."""
    maze, start_pose, _goal = create_random_solvable_maze(
        cols=5, rows=4, cell_size_m=1.5, wall_thickness_m=0.16, seed=42
    )
    agent, robot, reports = _run_sim_agent(
        world=maze,
        start_pose=start_pose,
        objective=ExplorationObjective(target_places=6, max_steps=60),
    )

    total_dist = sum(r.distance_moved for r in reports)
    assert total_dist > 2.0
    assert agent.bridge.memory.topological.node_count >= 4
    assert maze.is_circle_free(robot.x, robot.y, robot.radius) is True


def test_planner_trail_memory_penalizes_backtracking_over_recent_path() -> None:
    """trail_novelty_bias should discourage turning back toward recent 2-4m breadcrumbs."""
    from roventra.robotics.perception import EgocentricPerception

    planner = LocalExplorationPlanner()
    obs = EgocentricPerception().process_scan(
        RangeScan(beams=(RangeBeam(0.0, 3.0, False),), max_range=4.0)
    )
    for x in (0.0, 0.6, 1.2, 1.8, 2.4):
        cog_in = CognitiveInput(
            observation=obs,
            odometry=OdometryEstimate(x=x, y=0.0, theta=0.0),
            current_place_id="p0",
            is_new_place=False,
            active_objective="explore",
            similar_episodes=(),
            spatial_unknown_ratio=0.5,
            observation_freshness=1.0,
            place_neighbors=(),
        )
        planner.record_step(cog_in, collided=False)

    current_odom = OdometryEstimate(x=2.4, y=0.0, theta=0.0)
    forward_bias = planner.trail_novelty_bias(current_odom, 0.0)
    backtrack_bias = planner.trail_novelty_bias(current_odom, math.pi)
    assert forward_bias > 0.0
    assert backtrack_bias < 0.0
    assert planner.ray_trail_intensity(current_odom, math.pi) > 1.0
    assert planner.ray_trail_intensity(current_odom, math.pi / 2.0) == 0.0


def test_dead_end_prefers_least_overlapping_intensity_direction() -> None:
    """In a dead end, planner should prefer the direction with least summed trail intensity."""
    from roventra.robotics.perception import EgocentricPerception

    planner = LocalExplorationPlanner()
    dead_obs = EgocentricPerception().process_scan(
        RangeScan(
            beams=(
                RangeBeam(0.0, 0.4, True),
                RangeBeam(math.pi / 2.0, 0.5, True),
                RangeBeam(-math.pi / 2.0, 0.5, True),
            ),
            max_range=4.0,
        )
    )
    # Heavy overlapping trail on the left (+Y), light single crumb on the right (-Y)
    trail_points = [(0.0, 1.0), (0.0, 1.5), (0.0, 2.0), (0.0, -3.2), (0.0, 0.0), (0.0, 0.0)]
    for idx, (x, y) in enumerate(trail_points):
        planner._recent_trail.append(OdometryEstimate(x=x, y=y, theta=0.0, timestamp=float(idx)))

    cog_in = CognitiveInput(
        observation=dead_obs,
        odometry=OdometryEstimate(x=0.0, y=0.0, theta=0.0),
        current_place_id="p0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.5,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    biases = planner.exploration_biases(cog_in)
    assert biases["turn_right"] > biases.get("turn_left", 0.0)


def test_planner_relaxes_rays_one_by_one_when_stationary_and_resets_on_move() -> None:
    """When stationary for 3+ steps, planner drops 1 hit ray per step until moving."""
    from roventra.robotics.perception import EgocentricPerception

    planner = LocalExplorationPlanner()
    scan = RangeScan(
        beams=(
            RangeBeam(0.0, 2.0, True),
            RangeBeam(0.4, 0.8, True),
            RangeBeam(-0.4, 0.8, True),
            RangeBeam(1.2, 0.5, True),
            RangeBeam(-1.2, 0.5, True),
        ),
        max_range=4.0,
    )
    obs = EgocentricPerception().process_scan(scan)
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

    planner.record_step(cog_in, collided=False, distance_moved=0.0)
    assert planner.ignored_rays == 0

    planner.record_step(cog_in, collided=False, distance_moved=0.0)
    assert planner.ignored_rays == 1
    assert planner.filter_scan_for_stuck_recovery(scan).num_beams == 4

    planner.record_step(cog_in, collided=False, distance_moved=0.0)
    assert planner.ignored_rays == 2
    assert planner.filter_scan_for_stuck_recovery(scan).num_beams == 3

    planner.record_step(cog_in, collided=False, distance_moved=0.0)
    assert planner.ignored_rays == 3
    assert planner.filter_scan_for_stuck_recovery(scan).num_beams == 2

    # Moving again immediately restores full ray sensing.
    planner.record_step(cog_in, collided=False, distance_moved=0.3)
    assert planner.ignored_rays == 0
    assert planner.filter_scan_for_stuck_recovery(scan).num_beams == 5








