"""Collision detection and obstacle-prevention physics (M1.14-M1.15)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.simulation.obstacles import Obstacle
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.world import World2D


@dataclass(frozen=True)
class CollisionResult:
    """Outcome of checking a robot pose against world bounds and obstacles."""

    collided: bool
    hit_boundary: bool = False
    hit_obstacle: Obstacle | None = None


def detect_robot_collision(
    world: World2D,
    pose: Pose2D,
    radius: float,
) -> CollisionResult:
    """Check whether a circular robot at `pose` hits boundaries or any obstacle."""
    hit_boundary = not world.bounds.contains_circle(pose.x, pose.y, radius)
    hit_obstacle: Obstacle | None = None
    for obstacle in world.obstacles:
        if obstacle.intersects_circle(pose.x, pose.y, radius):
            hit_obstacle = obstacle
            break

    return CollisionResult(
        collided=hit_boundary or (hit_obstacle is not None),
        hit_boundary=hit_boundary,
        hit_obstacle=hit_obstacle,
    )


def step_robot_with_collision(
    robot: SimulatedRobot,
    world: World2D,
    dt: float,
) -> CollisionResult:
    """Advance the robot by dt seconds while preventing boundary/obstacle crossing."""
    candidate = robot.predict_pose_after_velocity(dt)
    collision = detect_robot_collision(world, candidate, robot.radius)

    if not collision.collided:
        robot.set_pose(candidate)
        return collision

    # Try axis-aligned sliding or rotation-only so the robot never gets stuck.
    fallback_poses = (
        Pose2D(x=candidate.x, y=robot.y, theta=candidate.theta),
        Pose2D(x=robot.x, y=candidate.y, theta=candidate.theta),
        Pose2D(x=robot.x, y=robot.y, theta=candidate.theta),
    )
    for fallback in fallback_poses:
        if not detect_robot_collision(world, fallback, robot.radius).collided:
            robot.set_pose(fallback)
            break

    return collision