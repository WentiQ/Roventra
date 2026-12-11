"""Tests for persistent Qraezev brain across maps and Colab-style 3D Matplotlib plot."""

import math
from pathlib import Path

from roventra.agents.qraezev_agent import QraezevAgent
from roventra.brain_plot import STANDARD_VIEWS, _normalize_points_3d, plot_brain_3d
from roventra.cognition.persistence import load_brain_state, save_brain_state
from roventra.cognition.qraezev import QraezevBrain
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import create_demo_world


def test_brain_persistence_carries_experiences_to_new_map(tmp_path: Path) -> None:
    """Saved QraezevBrain should retain generalized patterns and preferences on a new map."""
    world = create_demo_world()
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.2, y=1.2, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    brain = QraezevBrain()
    agent = QraezevAgent(sensor=sensor, brain=brain)

    def exec_m(v: float, w: float, dt: float) -> tuple[bool, float]:
        px, py = robot.x, robot.y
        robot.set_velocity(v, w)
        col = step_robot_with_collision(robot, world, dt)
        return (col.collided, math.hypot(robot.x - px, robot.y - py))

    for i in range(4):
        agent.step_cycle(0.3, i * 0.3, exec_m)
    # Include a human demonstration so generalized patterns are recorded selectively.
    agent.teach_step(0.3, 1.5, 1.0, 0.0, exec_m)

    brain_file = tmp_path / "brain.json"
    save_brain_state(brain, brain_file)

    reloaded_brain = QraezevBrain()
    assert load_brain_state(reloaded_brain, brain_file) is True
    assert reloaded_brain.generalizer.pattern_count == brain.generalizer.pattern_count
    assert reloaded_brain.evolution.action_preferences == brain.evolution.action_preferences

    plot_out = plot_brain_3d(
        brain_path=brain_file,
        save_path=tmp_path / "brain_plot.png",
        show=False,
    )
    assert plot_out is not None and plot_out.exists() and plot_out.stat().st_size > 0
    assert {"Iso", "Front", "Back", "Left", "Right", "Top", "Bottom"} == set(STANDARD_VIEWS)

    normed = _normalize_points_3d([(1.0, 10.0, -5.0), (3.0, 20.0, 5.0)], bound=0.95)
    assert normed[0] == (-0.95, -0.95, -0.95)
    assert normed[1] == (0.95, 0.95, 0.95)


def test_wrap_fig_savefig_graph_only_hides_and_restores_buttons(tmp_path: Path) -> None:
    """fig.savefig wrapper should hide UI buttons and use tight bbox during save."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    from roventra.brain_plot import _wrap_fig_savefig_graph_only

    fig = plt.figure()
    fig.add_subplot(111, projection="3d")
    btn = Button(fig.add_axes([0.1, 0.03, 0.1, 0.05]), "Iso")
    visibility_during_save: list[bool] = []
    orig_savefig = fig.savefig

    def spy_savefig(*args, **kwargs):
        visibility_during_save.append(btn.ax.get_visible())
        assert kwargs.get("bbox_inches") == "tight"
        return orig_savefig(*args, **kwargs)

    fig.savefig = spy_savefig  # type: ignore[method-assign]
    _wrap_fig_savefig_graph_only(fig, [btn])
    out_file = tmp_path / "tight_graph.png"
    fig.savefig(out_file)

    assert visibility_during_save == [False]
    assert btn.ax.get_visible() is True
    assert out_file.exists() and out_file.stat().st_size > 0
    plt.close(fig)


def test_project_nd_to_3d_projects_and_normalizes_to_cube() -> None:
    """project_nd_to_3d should project 10D parameter vectors to 3D and normalize into [-0.95, 0.95]^3."""
    from roventra.brain_plot import project_nd_to_3d

    vectors = [
        [0.4, 2.0, 0.5, 1.5, 0.3, 0.7, 0.0, 1.5, 1.2, 0.5],
        [0.5, 0.4, 2.2, 1.0, 0.4, 0.6, 0.0, -1.5, 1.4, 0.6],
        [0.3, 0.3, 0.4, 2.5, 0.2, 0.9, -0.6, 0.0, 0.9, 0.3],
        [0.8, 1.8, 1.9, 1.2, 0.6, 0.4, 1.0, 0.2, 2.0, 0.9],
    ]
    pts = project_nd_to_3d(vectors, bound=0.95)
    assert len(pts) == 4
    for x, y, z in pts:
        assert -1.0 <= x <= 1.0
        assert -1.0 <= y <= 1.0
        assert -1.0 <= z <= 1.0
    # Normalized across all 3 projected axes
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    assert max(xs) - min(xs) > 1.8
    assert max(ys) - min(ys) > 1.8
    assert max(zs) - min(zs) > 1.8


def test_even_random_cube_layout_spreads_nodes_across_cube() -> None:
    """compute_even_random_cube_layout should spread nodes randomly & evenly in [-0.95, 0.95]^3."""
    from roventra.brain_plot import compute_even_random_cube_layout

    nodes = [{"node_id": f"fail-{i:04d}"} for i in range(1, 21)]
    state: dict = {}
    coords = compute_even_random_cube_layout(nodes, layout_state=state, bound=0.95)
    assert len(coords) == 20
    for x, y, z in coords.values():
        assert -0.95 <= x <= 0.95
        assert -0.95 <= y <= 0.95
        assert -0.95 <= z <= 0.95

    # Adding a new node keeps all existing node coordinates stable
    nodes_plus = nodes + [{"node_id": "fail-0021"}]
    coords_plus = compute_even_random_cube_layout(nodes_plus, layout_state=state, bound=0.95)
    assert len(coords_plus) == 21
    for nid, pos in coords.items():
        assert coords_plus[nid] == pos

