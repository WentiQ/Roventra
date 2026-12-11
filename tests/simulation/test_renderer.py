"""Unit tests for 2D environment and obstacle rendering (M1.7)."""

import pytest

from roventra.simulation.coordinates import CoordinateConfig, CoordinateSystem
from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle
from roventra.simulation.renderer import RenderStyle, draw_obstacle, draw_world
from roventra.simulation.window import SimulationWindow, WindowConfig
from roventra.simulation.world import World2D, WorldBounds, create_demo_world
from roventra.simulation.renderer import (
    RenderStyle,
    draw_obstacle,
    draw_robot,
    draw_simulation,
    draw_world,
)
from roventra.simulation.robot import Pose2D, SimulatedRobot
import math

from roventra.core.sensors import RangeBeam, RangeScan
from roventra.simulation.renderer import (
    RenderStyle,
    draw_memory_trail,
    draw_obstacle,
    draw_robot,
    draw_sensor_scan,
    draw_simulation,
    draw_world,
)
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor


def test_draw_rect_obstacle_paints_expected_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RectObstacle should fill its converted screen rectangle."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    coords = CoordinateSystem(CoordinateConfig())
    rect = RectObstacle(x=2.0, y=1.0, width=2.0, height=2.0)
    style = RenderStyle(obstacle_fill_color=(100, 120, 140))

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_obstacle(window.surface, coords, rect, style=style)

        center_px = coords.world_to_screen(3.0, 2.0)
        outside_px = coords.world_to_screen(0.5, 0.5)
        assert window.surface.get_at(center_px)[:3] == (100, 120, 140)
        assert window.surface.get_at(outside_px)[:3] == window.config.background_color


def test_draw_circle_obstacle_paints_expected_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CircleObstacle should fill its converted screen circle."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    coords = CoordinateSystem(CoordinateConfig())
    circle = CircleObstacle(x=6.0, y=4.0, radius=1.0)
    style = RenderStyle(obstacle_fill_color=(110, 130, 150))

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_obstacle(window.surface, coords, circle, style=style)

        center_px = coords.world_to_screen(6.0, 4.0)
        outside_px = coords.world_to_screen(1.0, 1.0)
        assert window.surface.get_at(center_px)[:3] == (110, 130, 150)
        assert window.surface.get_at(outside_px)[:3] == window.config.background_color


def test_draw_obstacle_rejects_unknown_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_obstacle should raise TypeError for unsupported obstacle classes."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    class CustomObstacle(Obstacle):
        label = "custom"

        def contains_point(self, px: float, py: float) -> bool:
            return False

        def intersects_circle(self, cx: float, cy: float, radius: float) -> bool:
            return False

    coords = CoordinateSystem()
    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        with pytest.raises(TypeError, match="Unsupported obstacle type"):
            draw_obstacle(window.surface, coords, CustomObstacle())


def test_draw_world_renders_without_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_world should render grid, obstacles, and boundaries cleanly."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    world: World2D = create_demo_world()
    coords = CoordinateSystem(
        CoordinateConfig(world_width=world.bounds.width, world_height=world.bounds.height)
    )
    style = RenderStyle()

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_world(window.surface, coords, world, show_grid=True, style=style)
        # Center of pillar_west (2.5, 2.0) should have obstacle fill color
        pillar_px = coords.world_to_screen(2.5, 2.0)
        assert window.surface.get_at(pillar_px)[:3] == style.obstacle_fill_color

def test_draw_robot_paints_body_and_heading_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_robot should render body fill and heading indicator at the expected pixels."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    coords = CoordinateSystem(CoordinateConfig())
    robot = SimulatedRobot(initial_pose=Pose2D(x=4.0, y=4.0, theta=0.0))
    style = RenderStyle()

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_robot(window.surface, coords, robot, style=style)

        body_px = coords.world_to_screen(4.0, 4.15)
        heading_px = coords.world_to_screen(4.15, 4.0)
        outside_px = coords.world_to_screen(4.5, 4.0)

        assert window.surface.get_at(body_px)[:3] == style.robot_fill_color
        assert window.surface.get_at(heading_px)[:3] == style.robot_heading_color
        assert window.surface.get_at(outside_px)[:3] == window.config.background_color


def test_draw_simulation_renders_world_and_robot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_simulation should render both world obstacles and the robot."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    world: World2D = create_demo_world()
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.2, y=1.2, theta=0.0))
    coords = CoordinateSystem(
        CoordinateConfig(world_width=world.bounds.width, world_height=world.bounds.height)
    )
    style = RenderStyle()

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_simulation(window.surface, coords, world, robot, style=style)

        pillar_px = coords.world_to_screen(2.5, 2.0)
        robot_body_px = coords.world_to_screen(1.2, 1.35)
        assert window.surface.get_at(pillar_px)[:3] == style.obstacle_fill_color
        assert window.surface.get_at(robot_body_px)[:3] == style.robot_fill_color

def test_draw_sensor_scan_paints_hit_endpoint_and_clear_ray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_sensor_scan should paint hit points and clear rays at expected pixels."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    coords = CoordinateSystem(CoordinateConfig())
    robot = SimulatedRobot(initial_pose=Pose2D(x=4.0, y=4.0, theta=0.0))
    scan = RangeScan(
        beams=(
            RangeBeam(angle_offset=0.0, distance=2.0, hit=True),
            RangeBeam(angle_offset=math.pi / 2.0, distance=3.0, hit=False),
        ),
        max_range=4.0,
    )
    style = RenderStyle()

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_sensor_scan(
            window.surface, coords, robot, scan, style=style, show_measurements=False
        )

        hit_end_px = coords.world_to_screen(6.0, 4.0)
        clear_mid_px = coords.world_to_screen(4.0, 5.5)
        assert window.surface.get_at(hit_end_px)[:3] == style.ray_hit_point_color
        assert window.surface.get_at(clear_mid_px)[:3] == style.ray_clear_color


def test_draw_simulation_with_scan_renders_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_simulation should render world, sensor rays, and robot on top."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    world: World2D = create_demo_world()
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.2, y=1.2, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=8)
    )
    scan = sensor.sense()
    coords = CoordinateSystem(
        CoordinateConfig(world_width=world.bounds.width, world_height=world.bounds.height)
    )
    style = RenderStyle()

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_simulation(window.surface, coords, world, robot, style=style, scan=scan)

        robot_body_px = coords.world_to_screen(1.2, 1.35)
        assert window.surface.get_at(robot_body_px)[:3] == style.robot_fill_color


def test_draw_memory_trail_blends_with_distance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """draw_memory_trail should paint fading trail within 4m and skip beyond 4m."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    coords = CoordinateSystem(CoordinateConfig())
    robot = SimulatedRobot(initial_pose=Pose2D(x=6.0, y=4.0, theta=0.0))
    trail = ((1.0, 4.0), (5.0, 4.0), (5.5, 4.0))

    with SimulationWindow(WindowConfig(width=960, height=640)) as window:
        window.clear()
        draw_memory_trail(window.surface, coords, robot, trail, max_range_m=4.0)

        near_px = coords.world_to_screen(5.5, 4.0)
        far_px = coords.world_to_screen(1.0, 4.0)
        # Near point (0.5m) is tinted; far point (5.0m > 4.0m) stays background color.
        assert window.surface.get_at(near_px)[:3] != window.config.background_color
        assert window.surface.get_at(far_px)[:3] == window.config.background_color
