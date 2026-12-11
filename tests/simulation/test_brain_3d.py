"""Unit and rendering tests for the 3D neural experience visualizer."""

import math

import pytest

from roventra.agents.qraezev_agent import QraezevAgent
from roventra.simulation.brain_3d import Camera3D, build_brain_graph, draw_brain_3d
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.window import SimulationWindow, WindowConfig
from roventra.simulation.world import create_demo_world


def test_camera_3d_rotate_pan_zoom_and_project() -> None:
    """Camera3D should project 3D coordinates and respond to zoom and pan."""
    cam = Camera3D()
    p_center = cam.project(0.0, 0.0, 0.0, 960, 640)
    assert p_center[:2] == (480, 320)

    cam.pan(40.0, -20.0)
    assert cam.project(0.0, 0.0, 0.0, 960, 640)[:2] == (520, 300)

    cam.adjust_zoom(2.0)
    assert cam.zoom == pytest.approx(2.0)
    cam.rotate(0.5, 0.2)
    cam.reset()
    assert cam.zoom == pytest.approx(1.0)
    assert cam.pan_x == 0.0


def test_build_brain_graph_and_render_headless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_brain_graph should create place, episode, and pattern neurons + edges."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    world = create_demo_world()
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.2, y=1.2, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=36)
    )
    agent = QraezevAgent(sensor=sensor)

    def exec_m(v: float, w: float, dt: float) -> tuple[bool, float]:
        px, py = robot.x, robot.y
        robot.set_velocity(v, w)
        col = step_robot_with_collision(robot, world, dt)
        return (col.collided, math.hypot(robot.x - px, robot.y - py))

    for i in range(5):
        agent.step_cycle(0.3, i * 0.3, exec_m)
    agent.teach_step(0.3, 1.5, 1.0, 0.0, exec_m)

    nodes, edges = build_brain_graph(agent)
    kinds = {n.kind for n in nodes}
    assert "place" in kinds
    assert "episode" in kinds
    assert "pattern" in kinds
    assert len(edges) > 0

    cam = Camera3D()
    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        draw_brain_3d(window.surface, cam, nodes, edges)
        assert window.surface.get_size() == (960, 640)
