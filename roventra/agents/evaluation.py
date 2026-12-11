"""Comparative evaluation, unseen environments, and reporting (M7.1-M7.16)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from roventra.agents.baselines import MemoryEnabledAgent, ReactiveAgent
from roventra.agents.qraezev_agent import QraezevAgent
from roventra.cognition.interface import CognitiveBridge
from roventra.robotics.odometry import LocalOdometry, OdometryConfig
from roventra.robotics.planner import ExplorationObjective
from roventra.simulation.environments import create_corridor_maze, create_pillar_field
from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import World2D, WorldBounds


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for repeatable comparative agent experiments (M7.1)."""

    dt: float = 0.4
    max_steps: int = 80
    target_places: int = 4
    odometry_seed: int = 42

    def __post_init__(self) -> None:
        """Validate positive timing and step parameters."""
        if self.dt <= 0.0 or self.max_steps <= 0 or self.target_places <= 0:
            raise ValueError("dt, max_steps, and target_places must be positive.")


@dataclass(frozen=True)
class AgentMetrics:
    """Quantitative evaluation metrics for one agent in one environment (M7.6-M7.11)."""

    agent_name: str
    environment_name: str
    mission_completed: bool
    steps_taken: int
    collisions: int
    collision_frequency: float
    total_distance_m: float
    completion_time_s: float
    unique_places_visited: int
    repeated_exploration_ratio: float
    prediction_accuracy: float | None
    memory_items_count: int


def create_unseen_zigzag_world() -> World2D:
    """Previously unseen zigzag corridor layout for generalization testing (M7.13)."""
    obstacles: tuple[Obstacle, ...] = (
        RectObstacle(x=3.0, y=0.0, width=0.6, height=5.2, label="zig_1"),
        RectObstacle(x=6.2, y=2.8, width=0.6, height=5.2, label="zig_2"),
        RectObstacle(x=9.2, y=0.0, width=0.6, height=4.8, label="zig_3"),
    )
    return World2D(bounds=WorldBounds(12.0, 8.0), obstacles=obstacles)


def create_unseen_chambers_world() -> World2D:
    """Previously unseen multi-chamber layout with pillars (M7.13)."""
    obstacles: tuple[Obstacle, ...] = (
        RectObstacle(x=4.5, y=0.0, width=0.5, height=3.2, label="south_sep"),
        RectObstacle(x=4.5, y=4.8, width=0.5, height=3.2, label="north_sep"),
        CircleObstacle(x=2.2, y=4.0, radius=0.6, label="west_pillar"),
        CircleObstacle(x=8.2, y=2.5, radius=0.65, label="east_pillar_1"),
        CircleObstacle(x=8.8, y=5.6, radius=0.55, label="east_pillar_2"),
    )
    return World2D(bounds=WorldBounds(12.0, 8.0), obstacles=obstacles)


def build_test_environments() -> dict[str, tuple[World2D, Pose2D]]:
    """Return repeatable benchmark and unseen environments with start poses (M7.2, M7.13)."""
    return {
        "corridor_maze": (create_corridor_maze(), Pose2D(x=1.2, y=1.3, theta=0.0)),
        "pillar_field": (create_pillar_field(), Pose2D(x=1.2, y=4.0, theta=0.0)),
        "unseen_zigzag": (create_unseen_zigzag_world(), Pose2D(x=1.2, y=1.5, theta=0.0)),
        "unseen_chambers": (create_unseen_chambers_world(), Pose2D(x=1.0, y=1.5, theta=0.0)),
    }


def evaluate_agent(
    agent_type: str,
    environment_name: str,
    world: World2D,
    start_pose: Pose2D,
    config: ExperimentConfig = ExperimentConfig(),
) -> AgentMetrics:
    """Run one agent type in one environment and collect all Phase 7 metrics."""
    robot = SimulatedRobot(initial_pose=start_pose)
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    objective = ExplorationObjective(
        target_places=config.target_places, max_steps=config.max_steps
    )
    bridge = CognitiveBridge(
        odometry=LocalOdometry(OdometryConfig(seed=config.odometry_seed))
    )

    if agent_type == "Reactive":
        agent = ReactiveAgent(sensor=sensor)
    elif agent_type == "Memory-Enabled":
        agent = MemoryEnabledAgent(sensor=sensor, bridge=bridge)
    elif agent_type == "Qraezev":
        agent = QraezevAgent(sensor=sensor, bridge=bridge)
    else:
        raise ValueError(f"Unknown agent_type: {agent_type!r}")

    def execute_motion(linear: float, angular: float, step_dt: float) -> tuple[bool, float]:
        prev_x, prev_y = robot.x, robot.y
        robot.set_velocity(linear, angular)
        collision = step_robot_with_collision(robot, world, step_dt)
        moved = math.hypot(robot.x - prev_x, robot.y - prev_y)
        return (collision.collided, moved)

    reports = agent.run_mission(
        dt=config.dt, execute_motion=execute_motion, objective=objective
    )

    steps = len(reports)
    collisions = sum(1 for r in reports if r.collided)
    total_dist = sum(r.distance_moved for r in reports)
    completion_time = steps * config.dt

    if isinstance(agent, ReactiveAgent):
        unique_places = 0
        repeated_ratio = 0.0
        prediction_acc = None
        mem_items = 0
        completed = total_dist > 1.0 and collisions < steps * 0.5
    else:
        topo = agent.bridge.memory.topological
        unique_places = topo.node_count
        revisits = max(0, steps - unique_places)
        repeated_ratio = revisits / max(1, steps)
        mem_items = (
            len(agent.bridge.memory.episodic)
            + topo.node_count
            + topo.edge_count
        )
        completed = unique_places >= config.target_places
        prediction_acc = (
            agent.brain.experience.analyze().prediction_accuracy
            if isinstance(agent, QraezevAgent)
            else None
        )

    return AgentMetrics(
        agent_name=agent_type,
        environment_name=environment_name,
        mission_completed=completed,
        steps_taken=steps,
        collisions=collisions,
        collision_frequency=collisions / max(1, steps),
        total_distance_m=total_dist,
        completion_time_s=completion_time,
        unique_places_visited=unique_places,
        repeated_exploration_ratio=repeated_ratio,
        prediction_accuracy=prediction_acc,
        memory_items_count=mem_items,
    )


def compare_all_agents(
    config: ExperimentConfig = ExperimentConfig(),
) -> list[AgentMetrics]:
    """Evaluate Reactive, Memory-Enabled, and Qraezev across all environments (M7.12)."""
    envs = build_test_environments()
    results: list[AgentMetrics] = []
    for env_name, (world, start_pose) in envs.items():
        for agent_type in ("Reactive", "Memory-Enabled", "Qraezev"):
            results.append(
                evaluate_agent(agent_type, env_name, world, start_pose, config=config)
            )
    return results


def plot_comparison_charts(
    metrics: list[AgentMetrics],
    output_path: Path,
) -> Path:
    """Save a 2x2 Matplotlib comparison chart across all three agents."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    agent_names = ["Reactive", "Memory-Enabled", "Qraezev"]

    def avg(agent: str, attr: str) -> float:
        vals = [float(getattr(m, attr)) for m in metrics if m.agent_name == agent]
        return sum(vals) / max(1, len(vals))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle("ROVENTRA — Agent Performance Comparison", fontsize=14)

    chart_specs = [
        (axes[0, 0], "collision_frequency", "Avg Collision Frequency (lower is better)"),
        (axes[0, 1], "total_distance_m", "Avg Travel Distance (m)"),
        (axes[1, 0], "unique_places_visited", "Avg Unique Places Discovered"),
        (axes[1, 1], "repeated_exploration_ratio", "Avg Repeated Exploration Ratio"),
    ]
    colors = ["#94a3b8", "#38bdf8", "#34d399"]

    for ax, attr, title in chart_specs:
        values = [avg(name, attr) for name in agent_names]
        ax.bar(agent_names, values, color=colors)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def generate_markdown_report(
    metrics: list[AgentMetrics],
    report_path: Path,
    json_path: Path | None = None,
) -> Path:
    """Write the Phase 7 experimental comparison report to Markdown (and optional JSON)."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ROVENTRA — Experimental Evaluation Report",
        "",
        "| Environment | Agent | Completed | Steps | Collisions | Collision Freq | Distance (m) | Places | Pred Acc | Memory Items |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in metrics:
        pred_str = f"{m.prediction_accuracy:.1%}" if m.prediction_accuracy is not None else "N/A"
        lines.append(
            f"| {m.environment_name} | {m.agent_name} | "
            f"{'Yes' if m.mission_completed else 'No'} | {m.steps_taken} | "
            f"{m.collisions} | {m.collision_frequency:.2%} | "
            f"{m.total_distance_m:.2f} | {m.unique_places_visited} | "
            f"{pred_str} | {m.memory_items_count} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps([asdict(m) for m in metrics], indent=2),
            encoding="utf-8",
        )
    return report_path


if __name__ == "__main__":
    results = compare_all_agents()
    plot_comparison_charts(results, Path("logs/agent_comparison.png"))
    generate_markdown_report(
        results,
        Path("docs/experimental_report.md"),
        json_path=Path("logs/experiment_results.json"),
    )
    print(f"Evaluated {len(results)} runs. Saved report to docs/experimental_report.md")
