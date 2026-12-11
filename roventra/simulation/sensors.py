"""Simulated 2D range sensors and ray-casting geometry (M2.2-M2.5)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from roventra.core.sensors import RangeBeam, RangeScan, RangeSensor
from roventra.simulation.coordinates import WorldPoint
from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.robot import SimulatedRobot, normalize_angle
from roventra.simulation.world import World2D


@dataclass(frozen=True)
class RangeSensorConfig:
    """Configuration for a multi-beam 2D range sensor."""

    max_range: float = 4.0
    num_beams: int = 16
    fov_rad: float = 2.0 * math.pi

    def __post_init__(self) -> None:
        """Validate sensor range, beam count, and field of view."""
        if self.max_range <= 0.0:
            raise ValueError(
                f"max_range must be positive, got {self.max_range}."
            )
        if self.num_beams <= 0:
            raise ValueError(
                f"num_beams must be positive, got {self.num_beams}."
            )
        if not (0.0 < self.fov_rad <= 2.0 * math.pi + 1e-9):
            raise ValueError(
                f"fov_rad must be in (0, 2*pi], got {self.fov_rad}."
            )


def compute_beam_angles(num_beams: int, fov_rad: float) -> tuple[float, ...]:
    """Generate relative beam angles in radians (0 = straight ahead)."""
    if num_beams == 1:
        return (0.0,)
    if math.isclose(fov_rad, 2.0 * math.pi, rel_tol=1e-9, abs_tol=1e-9):
        step = (2.0 * math.pi) / num_beams
        return tuple(normalize_angle(i * step) for i in range(num_beams))
    angles = np.linspace(-fov_rad / 2.0, fov_rad / 2.0, num_beams)
    return tuple(float(angle) for angle in angles)


def ray_segment_intersection(
    origin_x: float,
    origin_y: float,
    dir_x: float,
    dir_y: float,
    seg_start: WorldPoint,
    seg_end: WorldPoint,
) -> float | None:
    """Return distance t >= 0 where ray O + t*D hits segment A->B, or None."""
    ax, ay = seg_start
    bx, by = seg_end
    sx = bx - ax
    sy = by - ay

    denom = dir_x * sy - dir_y * sx
    if abs(denom) < 1e-12:
        return None  # Ray and segment are parallel.

    qx = ax - origin_x
    qy = ay - origin_y
    t = (qx * sy - qy * sx) / denom
    u = (qx * dir_y - qy * dir_x) / denom

    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return None


def ray_circle_intersection(
    origin_x: float,
    origin_y: float,
    dir_x: float,
    dir_y: float,
    circle_x: float,
    circle_y: float,
    radius: float,
) -> float | None:
    """Return distance t >= 0 where unit ray O + t*D hits circle, or None."""
    fx = origin_x - circle_x
    fy = origin_y - circle_y

    b = fx * dir_x + fy * dir_y
    c = (fx * fx + fy * fy) - (radius * radius)
    discriminant = b * b - c

    if discriminant < 0.0:
        return None

    sqrt_disc = math.sqrt(discriminant)
    t1 = -b - sqrt_disc
    if t1 >= 0.0:
        return t1

    t2 = -b + sqrt_disc
    if t2 >= 0.0:
        return t2

    return None


def cast_ray(
    world: World2D,
    origin_x: float,
    origin_y: float,
    angle_rad: float,
    max_range: float,
) -> tuple[float, bool]:
    """Cast one ray in world coordinates; return (distance, hit)."""
    dir_x = math.cos(angle_rad)
    dir_y = math.sin(angle_rad)
    closest = max_range
    hit = False

    # 1. Check outer world boundary walls
    for seg_start, seg_end in world.bounds.wall_segments():
        dist = ray_segment_intersection(
            origin_x, origin_y, dir_x, dir_y, seg_start, seg_end
        )
        if dist is not None and dist <= closest:
            closest = dist
            hit = True

    # 2. Check nearby obstacles (bounding-circle pre-filter for large maps)
    for obstacle in world.obstacles:
        if isinstance(obstacle, RectObstacle):
            cx, cy = obstacle.center
            half_diag = 0.5 * math.hypot(obstacle.width, obstacle.height)
            if math.hypot(cx - origin_x, cy - origin_y) - half_diag > closest:
                continue
            for seg_start, seg_end in obstacle.edge_segments():
                dist = ray_segment_intersection(
                    origin_x, origin_y, dir_x, dir_y, seg_start, seg_end
                )
                if dist is not None and dist <= closest:
                    closest = dist
                    hit = True
        elif isinstance(obstacle, CircleObstacle):
            if (
                math.hypot(obstacle.x - origin_x, obstacle.y - origin_y)
                - obstacle.radius
                > closest
            ):
                continue
            dist = ray_circle_intersection(
                origin_x,
                origin_y,
                dir_x,
                dir_y,
                obstacle.x,
                obstacle.y,
                obstacle.radius,
            )
            if dist is not None and dist <= closest:
                closest = dist
                hit = True

    return (closest, hit)


class SimulatedRangeSensor(RangeSensor):
    """Layer 1 simulated range sensor that casts rays in World2D."""

    def __init__(
        self,
        world: World2D,
        robot: SimulatedRobot,
        config: RangeSensorConfig | None = None,
    ) -> None:
        self._world: World2D = world
        self._robot: SimulatedRobot = robot
        self._config: RangeSensorConfig = config or RangeSensorConfig()
        self._beam_angles: tuple[float, ...] = compute_beam_angles(
            self._config.num_beams,
            self._config.fov_rad,
        )

    @property
    def max_range(self) -> float:
        """Maximum sensing distance in meters."""
        return self._config.max_range

    @property
    def beam_angles(self) -> tuple[float, ...]:
        """Relative beam angles in radians (0 = straight ahead)."""
        return self._beam_angles

    def sense(self, timestamp: float = 0.0) -> RangeScan:
        """Cast all configured beams from the robot's pose and return a RangeScan."""
        beams = []
        for angle_offset in self._beam_angles:
            world_angle = self._robot.theta + angle_offset
            distance, hit = cast_ray(
                world=self._world,
                origin_x=self._robot.x,
                origin_y=self._robot.y,
                angle_rad=world_angle,
                max_range=self._config.max_range,
            )
            beams.append(
                RangeBeam(
                    angle_offset=angle_offset,
                    distance=distance,
                    hit=hit,
                )
            )

        return RangeScan(
            beams=tuple(beams),
            max_range=self._config.max_range,
            timestamp=timestamp,
        )