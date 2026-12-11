"""Preset maze layouts and dynamic obstacle environments (M6.11-M6.12)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle
from roventra.simulation.robot import Pose2D
from roventra.simulation.world import World2D, WorldBounds


def create_corridor_maze() -> World2D:
    """Create a 12m x 8m maze with a dead-end branch and an open corridor (M6.11)."""
    bounds = WorldBounds(12.0, 8.0)
    obstacles: tuple[Obstacle, ...] = (
        # Lower corridor wall creating a dead end at x=6.0
        RectObstacle(x=0.0, y=2.6, width=6.0, height=0.5, label="south_corridor"),
        RectObstacle(x=5.5, y=0.0, width=0.5, height=2.6, label="dead_end_cap"),
        # Central divider with passage above
        RectObstacle(x=3.5, y=4.2, width=0.6, height=2.5, label="central_wall"),
        RectObstacle(x=7.5, y=2.0, width=0.6, height=4.0, label="east_divider"),
        CircleObstacle(x=9.8, y=5.5, radius=0.55, label="east_pillar"),
    )
    return World2D(bounds=bounds, obstacles=obstacles)


def create_pillar_field() -> World2D:
    """Create a 12m x 8m arena with scattered circular and rectangular obstacles."""
    bounds = WorldBounds(12.0, 8.0)
    obstacles: tuple[Obstacle, ...] = (
        CircleObstacle(x=3.0, y=2.5, radius=0.55, label="p1"),
        CircleObstacle(x=3.5, y=5.5, radius=0.60, label="p2"),
        CircleObstacle(x=6.0, y=4.0, radius=0.65, label="p3"),
        CircleObstacle(x=8.5, y=2.2, radius=0.55, label="p4"),
        RectObstacle(x=8.5, y=5.2, width=1.6, height=1.2, label="block"),
    )
    return World2D(bounds=bounds, obstacles=obstacles)


def create_random_acre_world(
    acres: float = 100.0,
    num_obstacles: int = 250,
    seed: int | None = None,
    aspect_ratio: float = 1.25,
) -> tuple[World2D, Pose2D]:
    """Generate a random large-scale map (default ~100 acres = 404,686 m^2).

    Returns (World2D, safe_start_pose).
    """
    if acres <= 0.0:
        raise ValueError(f"acres must be positive, got {acres}.")
    if num_obstacles < 0:
        raise ValueError(f"num_obstacles must be non-negative, got {num_obstacles}.")

    area_m2 = acres * 4046.8564224
    width = math.sqrt(area_m2 * aspect_ratio)
    height = area_m2 / width
    bounds = WorldBounds(width=width, height=height)

    start_pose = Pose2D(x=width * 0.5, y=height * 0.5, theta=0.0)
    safe_clearance = 4.0

    rng = random.Random(seed)
    obstacles: list[Obstacle] = []
    attempts = 0
    max_attempts = max(100, num_obstacles * 10)

    while len(obstacles) < num_obstacles and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.5:
            w = rng.uniform(3.0, 18.0)
            h = rng.uniform(3.0, 18.0)
            x = rng.uniform(2.0, max(2.1, width - w - 2.0))
            y = rng.uniform(2.0, max(2.1, height - h - 2.0))
            obs: Obstacle = RectObstacle(
                x=x, y=y, width=w, height=h, label=f"rand_rect_{len(obstacles)}"
            )
        else:
            r = rng.uniform(1.5, 8.0)
            x = rng.uniform(r + 2.0, max(r + 2.1, width - r - 2.0))
            y = rng.uniform(r + 2.0, max(r + 2.1, height - r - 2.0))
            obs = CircleObstacle(
                x=x, y=y, radius=r, label=f"rand_circle_{len(obstacles)}"
            )

        if obs.intersects_circle(start_pose.x, start_pose.y, safe_clearance):
            continue
        obstacles.append(obs)

    return World2D(bounds=bounds, obstacles=tuple(obstacles)), start_pose


def create_random_solvable_maze(
    cols: int = 8,
    rows: int = 5,
    cell_size_m: float = 1.5,
    wall_thickness_m: float = 0.16,
    seed: int | None = None,
) -> tuple[World2D, Pose2D, tuple[float, float]]:
    """Generate a unique, guaranteed-solvable 2D maze using recursive backtracking.

    Minimum clear corridor gap is (cell_size_m - wall_thickness_m), enforced >= 0.5m.
    Returns (World2D, start_pose, goal_point).
    """
    if cols < 2 or rows < 2:
        raise ValueError("Maze must have at least 2x2 cells.")
    clear_gap = cell_size_m - wall_thickness_m
    if clear_gap < 0.5:
        raise ValueError(
            f"Clear corridor gap ({clear_gap:.2f}m) must be at least 0.50m."
        )

    rng = random.Random(seed)
    # Track which internal walls are open: horizontal[r][c] (top of cell), vertical[r][c] (right of cell)
    open_north = [[False for _ in range(cols)] for _ in range(rows)]
    open_east = [[False for _ in range(cols)] for _ in range(rows)]
    visited = [[False for _ in range(cols)] for _ in range(rows)]

    stack: list[tuple[int, int]] = [(0, 0)]
    visited[0][0] = True

    while stack:
        r, c = stack[-1]
        neighbors: list[tuple[int, int, str]] = []
        if r + 1 < rows and not visited[r + 1][c]:
            neighbors.append((r + 1, c, "N"))
        if r - 1 >= 0 and not visited[r - 1][c]:
            neighbors.append((r - 1, c, "S"))
        if c + 1 < cols and not visited[r][c + 1]:
            neighbors.append((r, c + 1, "E"))
        if c - 1 >= 0 and not visited[r][c - 1]:
            neighbors.append((r, c - 1, "W"))

        if not neighbors:
            stack.pop()
            continue

        nr, nc, direction = rng.choice(neighbors)
        if direction == "N":
            open_north[r][c] = True
        elif direction == "S":
            open_north[nr][nc] = True
        elif direction == "E":
            open_east[r][c] = True
        elif direction == "W":
            open_east[nr][nc] = True

        visited[nr][nc] = True
        stack.append((nr, nc))

    obstacles: list[Obstacle] = []
    half_t = wall_thickness_m / 2.0

    # Build horizontal walls between row r and r+1
    for r in range(rows - 1):
        for c in range(cols):
            if not open_north[r][c]:
                wx = c * cell_size_m
                wy = (r + 1) * cell_size_m - half_t
                obstacles.append(
                    RectObstacle(
                        x=wx,
                        y=wy,
                        width=cell_size_m,
                        height=wall_thickness_m,
                        label=f"hwall_{r}_{c}",
                    )
                )

    # Build vertical walls between col c and c+1
    for r in range(rows):
        for c in range(cols - 1):
            if not open_east[r][c]:
                wx = (c + 1) * cell_size_m - half_t
                wy = r * cell_size_m
                obstacles.append(
                    RectObstacle(
                        x=wx,
                        y=wy,
                        width=wall_thickness_m,
                        height=cell_size_m,
                        label=f"vwall_{r}_{c}",
                    )
                )

    width = cols * cell_size_m
    height = rows * cell_size_m
    bounds = WorldBounds(width=width, height=height)
    start_pose = Pose2D(x=0.5 * cell_size_m, y=0.5 * cell_size_m, theta=0.0)
    goal_point = ((cols - 0.5) * cell_size_m, (rows - 0.5) * cell_size_m)
    return World2D(bounds=bounds, obstacles=tuple(obstacles)), start_pose, goal_point


@dataclass
class DynamicObstacle:
    """A circular obstacle that patrols back and forth between two points (M6.12)."""

    start_x: float
    start_y: float
    end_x: float
    end_y: float
    radius: float
    speed: float = 0.8
    label: str = "dynamic_obstacle"
    _phase: float = 0.0

    def step(self, dt: float) -> None:
        """Advance obstacle patrol position by dt seconds."""
        dist = math.hypot(self.end_x - self.start_x, self.end_y - self.start_y)
        if dist <= 1e-9 or dt <= 0.0:
            return
        self._phase += (self.speed * dt) / dist

    def to_obstacle(self) -> CircleObstacle:
        """Return a static CircleObstacle snapshot at the current position."""
        # Triangle wave in [0, 1] for smooth back-and-forth patrol.
        cycle = self._phase % 2.0
        alpha = cycle if cycle <= 1.0 else 2.0 - cycle
        x = self.start_x + alpha * (self.end_x - self.start_x)
        y = self.start_y + alpha * (self.end_y - self.start_y)
        return CircleObstacle(x=x, y=y, radius=self.radius, label=self.label)


class DynamicWorld2D:
    """Wraps a static World2D with moving DynamicObstacles (M6.12)."""

    def __init__(
        self,
        base_world: World2D,
        dynamic_obstacles: tuple[DynamicObstacle, ...] = (),
    ) -> None:
        self.base_world: World2D = base_world
        self.dynamic_obstacles: tuple[DynamicObstacle, ...] = dynamic_obstacles

    def step(self, dt: float) -> World2D:
        """Advance all dynamic obstacles and return the updated World2D snapshot."""
        for dyn in self.dynamic_obstacles:
            dyn.step(dt)
        return self.to_world2d()

    def to_world2d(self) -> World2D:
        """Build a World2D snapshot combining static and dynamic obstacles."""
        all_obstacles = self.base_world.obstacles + tuple(
            dyn.to_obstacle() for dyn in self.dynamic_obstacles
        )
        return World2D(bounds=self.base_world.bounds, obstacles=all_obstacles)
