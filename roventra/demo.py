"""Interactive autonomous ROVENTRA Pygame demonstration (M7.17 + 100-acre + Random Maze)."""

from __future__ import annotations

from collections import deque
import logging
import math
from pathlib import Path
import random

import pygame

from roventra.agents.evaluation import build_test_environments
from roventra.agents.qraezev_agent import AgentStepReport, QraezevAgent
from roventra.cognition.interface import CognitiveBridge
from roventra.cognition.persistence import load_brain_state, save_brain_state
from roventra.cognition.qraezev import QraezevBrain
from roventra.robotics.odometry import LocalOdometry, OdometryConfig
from roventra.robotics.planner import ExplorationObjective
from roventra.simulation.brain_3d import Camera3D, build_brain_graph, draw_brain_3d
from roventra.simulation.clock import ClockConfig, SimulationClock
from roventra.simulation.coordinates import CoordinateConfig, CoordinateSystem
from roventra.simulation.environments import (
    create_random_acre_world,
    create_random_solvable_maze,
)
from roventra.simulation.loop import SimulationLoop
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.renderer import draw_simulation
from roventra.simulation.robot import SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.window import SimulationWindow, WindowConfig


def run_interactive_demo() -> None:
    """Launch the interactive autonomous Qraezev simulation in Pygame."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    envs = build_test_environments()
    env_keys = [
        "corridor_maze",
        "pillar_field",
        "unseen_zigzag",
        "unseen_chambers",
        "random_100_acres",
        "random_maze",
    ]
    current_idx = 0
    screen_w, screen_h = 960, 640
    brain_path = Path("logs/qraezev_brain.json")
    persistent_brain = QraezevBrain()
    if load_brain_state(persistent_brain, brain_path):
        logging.info("Loaded persistent Qraezev brain from %s", brain_path)

    def load_env(idx: int):
        name = env_keys[idx]
        goal_point: tuple[float, float] | None = None
        if name == "random_100_acres":
            seed = random.randint(1, 999999)
            world, start_pose = create_random_acre_world(
                acres=100.0, num_obstacles=250, seed=seed
            )
            sensor_range = 8.0
            follow_camera = True
            display_name = f"100-acre (seed={seed})"
        elif name == "random_maze":
            seed = random.randint(1, 999999)
            world, start_pose, goal_point = create_random_solvable_maze(
                cols=8, rows=5, cell_size_m=1.5, wall_thickness_m=0.16, seed=seed
            )
            sensor_range = 1
            follow_camera = False
            display_name = f"random_maze (seed={seed})"
        else:
            world, start_pose = envs[name]
            sensor_range = 4.0
            follow_camera = False
            display_name = name

        robot = SimulatedRobot(initial_pose=start_pose)
        sensor = SimulatedRangeSensor(
            world, robot, RangeSensorConfig(max_range=sensor_range, num_beams=360)
        )
        bridge = CognitiveBridge(odometry=LocalOdometry(OdometryConfig(seed=42)))
        agent = QraezevAgent(
            sensor=sensor,
            bridge=bridge,
            brain=persistent_brain,
            thinking_ticks=6,
        )
        agent.planner.objective = ExplorationObjective(target_places=50, max_steps=5000)
        return display_name, world, robot, sensor, agent, follow_camera, goal_point

    (
        env_name,
        world,
        robot,
        sensor,
        agent,
        follow_camera,
        goal_point,
    ) = load_env(current_idx)
    window = SimulationWindow(
        WindowConfig(
            width=screen_w,
            height=screen_h,
            title="ROVENTRA — Autonomous Qraezev (SPACE=Pause, R=Reset, 1-6=World, B=3D Brain)",
        )
    )
    clock = SimulationClock(ClockConfig(target_fps=15))
    camera_3d = Camera3D()
    brain_view = False
    dragging_orbit = False
    dragging_pan = False
    paused = False
    solved = False
    teaching_active = False
    sim_time = 0.0
    last_report: AgentStepReport | None = None
    last_scan = sensor.sense(0.0)
    visual_trail: deque[tuple[float, float]] = deque(maxlen=40)
    visual_trail.append((robot.x, robot.y))

    def current_coords() -> CoordinateSystem:
        if follow_camera:
            ppm = 24.0
            return CoordinateSystem(
                CoordinateConfig(
                    world_width=world.bounds.width,
                    world_height=world.bounds.height,
                    pixels_per_meter=ppm,
                    screen_width=screen_w,
                    screen_height=screen_h,
                    offset_x=(screen_w / 2.0) - robot.x * ppm,
                    offset_y=(screen_h / 2.0) - robot.y * ppm,
                )
            )
        ppm = min(screen_w / world.bounds.width, screen_h / world.bounds.height)
        return CoordinateSystem(
            CoordinateConfig(
                world_width=world.bounds.width,
                world_height=world.bounds.height,
                pixels_per_meter=ppm,
                screen_width=screen_w,
                screen_height=screen_h,
            )
        )

    def on_event(event: pygame.event.Event) -> None:
        nonlocal current_idx, env_name, world, robot, sensor, agent, follow_camera, goal_point, paused, solved, sim_time, last_report, last_scan, brain_view, dragging_orbit, dragging_pan
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                dragging_orbit = True
            elif event.button == 3:
                dragging_pan = True
            elif brain_view and event.button == 4:
                camera_3d.adjust_zoom(1.12)
            elif brain_view and event.button == 5:
                camera_3d.adjust_zoom(0.89)
            return
        if event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                dragging_orbit = False
            elif event.button == 3:
                dragging_pan = False
            return
        if event.type == pygame.MOUSEMOTION and brain_view:
            dx, dy = event.rel
            if dragging_orbit:
                camera_3d.rotate(dx * 0.01, dy * 0.01)
            elif dragging_pan:
                camera_3d.pan(dx, dy)
            return
        if event.type == pygame.MOUSEWHEEL and brain_view:
            camera_3d.adjust_zoom(1.12 if event.y > 0 else 0.89)
            return
        if event.type != pygame.KEYDOWN:
            return
        if event.key == pygame.K_b:
            brain_view = not brain_view
            return
        if event.key == pygame.K_SPACE:
            paused = not paused
        elif event.key == pygame.K_r:
            if brain_view:
                camera_3d.reset()
                return
            (
                env_name,
                world,
                robot,
                sensor,
                agent,
                follow_camera,
                goal_point,
            ) = load_env(current_idx)
            solved = False
            sim_time = 0.0
            last_report = None
            last_scan = sensor.sense(0.0)
            visual_trail.clear()
            visual_trail.append((robot.x, robot.y))
        elif event.key in (
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
        ):
            current_idx = event.key - pygame.K_1
            (
                env_name,
                world,
                robot,
                sensor,
                agent,
                follow_camera,
                goal_point,
            ) = load_env(current_idx)
            solved = False
            sim_time = 0.0
            last_report = None
            last_scan = sensor.sense(0.0)
            visual_trail.clear()
            visual_trail.append((robot.x, robot.y))

    def on_update(dt: float) -> None:
        nonlocal sim_time, last_report, last_scan, solved, teaching_active
        if paused or solved:
            teaching_active = False
            return
        step_dt = max(dt, 0.15)

        keys = pygame.key.get_pressed()
        human_linear = 0.0
        human_angular = 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            human_linear += 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            human_linear -= 0.6
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            human_angular += 1.5
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            human_angular -= 1.5
        teaching_active = (human_linear != 0.0) or (human_angular != 0.0)

        def execute_motion(linear: float, angular: float, m_dt: float) -> tuple[bool, float]:
            prev_x, prev_y = robot.x, robot.y
            robot.set_velocity(linear, angular)
            col = step_robot_with_collision(robot, world, m_dt)
            dist = ((robot.x - prev_x) ** 2 + (robot.y - prev_y) ** 2) ** 0.5
            return (col.collided, dist)

        if teaching_active:
            last_report = agent.teach_step(
                dt=step_dt,
                timestamp=sim_time,
                linear_speed=human_linear,
                angular_speed=human_angular,
                execute_motion=execute_motion,
            )
        else:
            last_report = agent.step_cycle(
                dt=step_dt, timestamp=sim_time, execute_motion=execute_motion
            )
        sim_time += step_dt
        last_scan = agent.planner.filter_scan_for_stuck_recovery(sensor.sense(sim_time))
        if last_report.step_index % 3 == 0:
            save_brain_state(persistent_brain, brain_path)
        if not visual_trail or math.hypot(
            robot.x - visual_trail[-1][0], robot.y - visual_trail[-1][1]
        ) >= 0.25:
            visual_trail.append((robot.x, robot.y))

        if goal_point is not None:
            if math.hypot(robot.x - goal_point[0], robot.y - goal_point[1]) <= 0.6:
                solved = True
                save_brain_state(persistent_brain, brain_path)
                logging.info("Maze solved in %d steps!", last_report.step_index)

    def on_render(surface: pygame.Surface) -> None:
        if brain_view:
            nodes, edges = build_brain_graph(agent)
            draw_brain_3d(surface, camera_3d, nodes, edges)
            return
        coords = current_coords()
        colliding = last_report.collided if last_report is not None else False
        draw_simulation(
            surface,
            coords,
            world,
            robot,
            show_grid=not follow_camera,
            is_colliding=colliding,
            scan=last_scan,
            memory_trail=tuple(visual_trail),
        )
        if goal_point is not None:
            goal_px = coords.world_to_screen(goal_point[0], goal_point[1])
            goal_r_px = max(8, coords.meters_to_pixels(0.45))
            pygame.draw.circle(surface, (34, 197, 94), goal_px, goal_r_px)
            pygame.draw.circle(surface, (220, 252, 231), goal_px, goal_r_px, width=2)

        # Draw visible THINKING halo when robot pauses to consult its 3D DAG brain
        if last_report is not None and last_report.agent_state == "THINKING":
            r_px = coords.world_to_screen(robot.x, robot.y)
            halo_r = max(14, coords.meters_to_pixels(robot.radius * 2.2))
            pygame.draw.circle(surface, (192, 132, 252), r_px, halo_r, width=3)
            if pygame.font.get_init():
                t_font = pygame.font.Font(None, 22)
                surface.blit(
                    t_font.render("THINKING...", True, (233, 213, 255)),
                    (r_px[0] - 42, r_px[1] - halo_r - 18),
                )

        if pygame.font.get_init() and last_report is not None:
            font = pygame.font.Font(None, 22)
            status = (
                "SOLVED!"
                if solved
                else (
                    "TEACHING"
                    if teaching_active
                    else ("PAUSED" if paused else last_report.agent_state)
                )
            )
            hud = (
                f"Env: {env_name} | Step: {last_report.step_index} | "
                f"State: {status} | Action: {last_report.action.action_name} | "
                f"Brain Nodes: {len(persistent_brain.failure_memory.nodes)} | "
                f"DAG Edges: {len(persistent_brain.failure_memory.edges)}"
            )
            surface.blit(font.render(hud, True, (248, 250, 252)), (12, 34))

    SimulationLoop(
        window=window,
        clock=clock,
        on_event=on_event,
        on_update=on_update,
        on_render=on_render,
    ).run()
    save_brain_state(persistent_brain, brain_path)


if __name__ == "__main__":
    run_interactive_demo()
