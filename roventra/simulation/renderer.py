"""2D environment, obstacle, robot, and sensor rendering in Pygame (M1.7, M1.10, M2.6)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math

import pygame

from roventra.core.sensors import RangeScan
from roventra.simulation.coordinates import (
    CoordinateConfig,
    CoordinateSystem,
    draw_coordinate_grid,
)
from roventra.simulation.loop import SimulationLoop
from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle
from roventra.simulation.physics import CollisionResult, step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.window import SimulationWindow, WindowConfig
from roventra.simulation.world import World2D, create_demo_world, draw_world_boundaries


@dataclass(frozen=True)
class RenderStyle:
    """Color and stroke settings for rendering the 2D world, robot, and sensors."""

    obstacle_fill_color: tuple[int, int, int] = (86, 102, 128)
    obstacle_border_color: tuple[int, int, int] = (150, 170, 200)
    obstacle_border_px: int = 2
    boundary_color: tuple[int, int, int] = (180, 195, 220)
    boundary_thickness_px: int = 4
    robot_fill_color: tuple[int, int, int] = (56, 189, 248)
    robot_collision_color: tuple[int, int, int] = (248, 113, 113)
    robot_border_color: tuple[int, int, int] = (224, 242, 254)
    robot_border_px: int = 2
    robot_heading_color: tuple[int, int, int] = (251, 191, 36)
    robot_heading_thickness_px: int = 3
    ray_hit_color: tuple[int, int, int] = (251, 146, 60)
    ray_clear_color: tuple[int, int, int] = (45, 212, 191)
    ray_hit_point_color: tuple[int, int, int] = (253, 224, 71)
    hud_text_color: tuple[int, int, int] = (226, 232, 240)
    memory_trail_color: tuple[int, int, int] = (129, 140, 248)


def draw_obstacle(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    obstacle: Obstacle,
    style: RenderStyle = RenderStyle(),
) -> None:
    """Draw a single rectangular or circular obstacle onto the Pygame surface."""
    if isinstance(obstacle, RectObstacle):
        top_left = coords.world_to_screen(obstacle.x, obstacle.top)
        width_px = max(1, coords.meters_to_pixels(obstacle.width))
        height_px = max(1, coords.meters_to_pixels(obstacle.height))
        rect = pygame.Rect(top_left[0], top_left[1], width_px, height_px)
        pygame.draw.rect(surface, style.obstacle_fill_color, rect)
        pygame.draw.rect(
            surface, style.obstacle_border_color, rect, width=style.obstacle_border_px
        )
        return

    if isinstance(obstacle, CircleObstacle):
        center_px = coords.world_to_screen(obstacle.x, obstacle.y)
        radius_px = max(1, coords.meters_to_pixels(obstacle.radius))
        pygame.draw.circle(surface, style.obstacle_fill_color, center_px, radius_px)
        pygame.draw.circle(
            surface,
            style.obstacle_border_color,
            center_px,
            radius_px,
            width=style.obstacle_border_px,
        )
        return

    raise TypeError(f"Unsupported obstacle type: {type(obstacle).__name__}")


def draw_world(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    world: World2D,
    show_grid: bool = True,
    style: RenderStyle = RenderStyle(),
) -> None:
    """Render the grid, all obstacles, and the outer world boundaries."""
    if show_grid:
        draw_coordinate_grid(surface, coords)

    for obstacle in world.obstacles:
        draw_obstacle(surface, coords, obstacle, style=style)

    draw_world_boundaries(
        surface,
        coords,
        world.bounds,
        color=style.boundary_color,
        thickness_px=style.boundary_thickness_px,
    )


def draw_sensor_scan(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    robot: SimulatedRobot,
    scan: RangeScan,
    style: RenderStyle = RenderStyle(),
    show_measurements: bool = True,
) -> None:
    """Render simulated range-sensor rays, hit markers, and summary measurements."""
    origin_px = coords.world_to_screen(robot.x, robot.y)

    for beam in scan.beams:
        world_angle = robot.theta + beam.angle_offset
        end_x = robot.x + math.cos(world_angle) * beam.distance
        end_y = robot.y + math.sin(world_angle) * beam.distance
        end_px = coords.world_to_screen(end_x, end_y)

        ray_color = style.ray_hit_color if beam.hit else style.ray_clear_color
        pygame.draw.line(surface, ray_color, origin_px, end_px, width=1)
        if beam.hit:
            pygame.draw.circle(surface, style.ray_hit_point_color, end_px, 4)

    if show_measurements and pygame.font.get_init():
        font = pygame.font.Font(None, 22)
        min_text = (
            f"{scan.min_distance:.2f} m" if scan.min_distance is not None else "--"
        )
        summary = f"Min Range: {min_text} | Hits: {len(scan.hit_beams)}/{scan.num_beams}"
        text_surface = font.render(summary, True, style.hud_text_color)
        surface.blit(text_surface, (12, 12))


def draw_robot(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    robot: SimulatedRobot,
    style: RenderStyle = RenderStyle(),
    is_colliding: bool = False,
) -> None:
    """Draw the robot's circular body and directional heading line."""
    center_px = coords.world_to_screen(robot.x, robot.y)
    radius_px = max(2, coords.meters_to_pixels(robot.radius))
    body_color = style.robot_collision_color if is_colliding else style.robot_fill_color

    pygame.draw.circle(surface, body_color, center_px, radius_px)
    pygame.draw.circle(
        surface,
        style.robot_border_color,
        center_px,
        radius_px,
        width=style.robot_border_px,
    )

    hx, hy = robot.heading_vector
    tip_px = coords.world_to_screen(
        robot.x + hx * robot.radius,
        robot.y + hy * robot.radius,
    )
    pygame.draw.line(
        surface,
        style.robot_heading_color,
        center_px,
        tip_px,
        width=style.robot_heading_thickness_px,
    )
    pygame.draw.circle(
        surface,
        style.robot_heading_color,
        center_px,
        max(2, radius_px // 5),
    )


def draw_memory_trail(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    robot: SimulatedRobot,
    trail_points: tuple[tuple[float, float], ...],
    max_range_m: float = 4.0,
    style: RenderStyle = RenderStyle(),
) -> None:
    """Draw the robot's recent 4m memory area fading smoothly along the walked path."""
    if not trail_points:
        return

    overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    r, g, b = style.memory_trail_color
    footprint_px = max(4, coords.meters_to_pixels(robot.radius * 1.6))

    # Walk backward from the robot along the previous path, accumulating arc length.
    path_dist = 0.0
    prev_x, prev_y = robot.x, robot.y
    prev_px: tuple[int, int] | None = None

    for tx, ty in reversed(trail_points):
        path_dist += math.hypot(prev_x - tx, prev_y - ty)
        prev_x, prev_y = tx, ty
        if path_dist > max_range_m:
            break

        fade = max(0.0, 1.0 - (path_dist / max_range_m))
        pt_px = coords.world_to_screen(tx, ty)

        pygame.draw.circle(overlay, (r, g, b, int(95 * fade)), pt_px, footprint_px)
        if prev_px is not None:
            pygame.draw.line(
                overlay, (r, g, b, int(140 * fade)), prev_px, pt_px, width=3
            )
        prev_px = pt_px

    surface.blit(overlay, (0, 0))


def draw_simulation(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    world: World2D,
    robot: SimulatedRobot,
    show_grid: bool = True,
    style: RenderStyle = RenderStyle(),
    is_colliding: bool = False,
    scan: RangeScan | None = None,
    memory_trail: tuple[tuple[float, float], ...] = (),
) -> None:
    """Render the full 2D world, optional memory trail, sensor rays, and robot."""
    draw_world(surface, coords, world, show_grid=show_grid, style=style)
    if memory_trail:
        draw_memory_trail(surface, coords, robot, memory_trail, style=style)
    if scan is not None:
        draw_sensor_scan(surface, coords, robot, scan, style=style)
    draw_robot(surface, coords, robot, style=style, is_colliding=is_colliding)


def _run_demo() -> None:
    """Visual check: drive the robot with live sensor ray visualization."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    world = create_demo_world()
    robot = SimulatedRobot(initial_pose=Pose2D(x=1.2, y=1.2, theta=0.0))
    sensor = SimulatedRangeSensor(
        world, robot, RangeSensorConfig(max_range=4.0, num_beams=360)
    )
    coords = CoordinateSystem(
        CoordinateConfig(
            world_width=world.bounds.width,
            world_height=world.bounds.height,
        )
    )
    window = SimulationWindow(
        WindowConfig(
            width=coords.config.screen_width,
            height=coords.config.screen_height,
            title="ROVENTRA — M2.6 Sensor Ray Visualization (WASD / Arrows)",
        )
    )
    last_collision = CollisionResult(collided=False)
    latest_scan = sensor.sense(timestamp=0.0)

    def on_update(dt: float) -> None:
        nonlocal last_collision, latest_scan
        keys = pygame.key.get_pressed()
        linear = 0.0
        angular = 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            linear += robot.config.max_linear_speed
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            linear -= robot.config.max_linear_speed
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            angular += robot.config.max_angular_speed
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            angular -= robot.config.max_angular_speed

        robot.set_velocity(linear, angular)
        last_collision = step_robot_with_collision(robot, world, dt)
        latest_scan = sensor.sense()

    SimulationLoop(
        window=window,
        on_update=on_update,
        on_render=lambda surface: draw_simulation(
            surface,
            coords,
            world,
            robot,
            is_colliding=last_collision.collided,
            scan=latest_scan,
        ),
    ).run()


if __name__ == "__main__":
    _run_demo()