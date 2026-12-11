"""2D simulation world boundaries, world container, and perimeter rendering (M1.5, M1.7)."""

from __future__ import annotations

from dataclasses import dataclass
import logging

import pygame

from roventra.simulation.coordinates import (
    CoordinateConfig,
    CoordinateSystem,
    WorldPoint,
    draw_coordinate_grid,
)
from roventra.simulation.loop import SimulationLoop
from roventra.simulation.obstacles import CircleObstacle, Obstacle, RectObstacle
from roventra.simulation.window import SimulationWindow, WindowConfig


@dataclass(frozen=True)
class WorldBounds:
    """Axis-aligned outer boundaries of the 2D world in meters: [0, width] x [0, height]."""

    width: float = 12.0
    height: float = 8.0

    def __post_init__(self) -> None:
        """Validate that world dimensions are strictly positive."""
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError(
                f"WorldBounds dimensions must be positive, got ({self.width}, {self.height})."
            )

    def contains_point(self, x: float, y: float) -> bool:
        """Return True if point (x, y) lies inside or on the world boundary."""
        return 0.0 <= x <= self.width and 0.0 <= y <= self.height

    def contains_circle(self, x: float, y: float, radius: float) -> bool:
        """Return True if a circle of given radius fits completely inside the world."""
        if radius < 0.0:
            raise ValueError(f"radius must be non-negative, got {radius}.")
        return (
            radius <= x <= self.width - radius
            and radius <= y <= self.height - radius
        )

    def clamp_point(self, x: float, y: float, margin: float = 0.0) -> WorldPoint:
        """Clamp (x, y) so it stays at least `margin` meters inside all boundaries."""
        if margin < 0.0:
            raise ValueError(f"margin must be non-negative, got {margin}.")
        if 2.0 * margin > min(self.width, self.height):
            raise ValueError(
                f"margin ({margin}) is too large for world ({self.width}x{self.height})."
            )
        clamped_x = max(margin, min(x, self.width - margin))
        clamped_y = max(margin, min(y, self.height - margin))
        return (clamped_x, clamped_y)

    def wall_segments(self) -> tuple[tuple[WorldPoint, WorldPoint], ...]:
        """Return the 4 outer boundary walls as (start, end) segments in meters."""
        bl: WorldPoint = (0.0, 0.0)
        br: WorldPoint = (self.width, 0.0)
        tr: WorldPoint = (self.width, self.height)
        tl: WorldPoint = (0.0, self.height)
        return (
            (bl, br),  # Bottom wall
            (br, tr),  # Right wall
            (tr, tl),  # Top wall
            (tl, bl),  # Left wall
        )


@dataclass(frozen=True)
class World2D:
    """Complete 2D environment containing outer boundaries and obstacles."""

    bounds: WorldBounds = WorldBounds()
    obstacles: tuple[Obstacle, ...] = ()

    def is_point_free(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside bounds and not inside any obstacle."""
        if not self.bounds.contains_point(x, y):
            return False
        return not any(obs.contains_point(x, y) for obs in self.obstacles)

    def is_circle_free(self, x: float, y: float, radius: float) -> bool:
        """Return True if a circle fits inside bounds without overlapping obstacles."""
        if not self.bounds.contains_circle(x, y, radius):
            return False
        return not any(obs.intersects_circle(x, y, radius) for obs in self.obstacles)


def create_demo_world() -> World2D:
    """Create a sample 12m x 8m environment with rectangular and circular obstacles."""
    bounds = WorldBounds(width=12.0, height=8.0)
    obstacles: tuple[Obstacle, ...] = (
        RectObstacle(x=2.0, y=4.5, width=3.0, height=0.6, label="north_wall"),
        RectObstacle(x=5.0, y=1.5, width=0.6, height=3.6, label="divider"),
        RectObstacle(x=8.0, y=4.8, width=2.2, height=1.2, label="block"),
        CircleObstacle(x=2.5, y=2.0, radius=0.55, label="pillar_west"),
        CircleObstacle(x=9.2, y=2.2, radius=0.65, label="pillar_east"),
    )
    return World2D(bounds=bounds, obstacles=obstacles)


def draw_world_boundaries(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    bounds: WorldBounds,
    color: tuple[int, int, int] = (180, 195, 220),
    thickness_px: int = 4,
) -> None:
    """Draw the outer world boundary rectangle onto the Pygame surface."""
    top_left = coords.world_to_screen(0.0, bounds.height)
    width_px = coords.meters_to_pixels(bounds.width)
    height_px = coords.meters_to_pixels(bounds.height)
    border_rect = pygame.Rect(top_left[0], top_left[1], width_px, height_px)
    pygame.draw.rect(surface, color, border_rect, width=thickness_px)


def _run_demo() -> None:
    """Visual check: render the 12m x 8m grid with visible outer world boundaries."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    bounds = WorldBounds(width=12.0, height=8.0)
    coords = CoordinateSystem(
        CoordinateConfig(world_width=bounds.width, world_height=bounds.height)
    )
    window = SimulationWindow(
        WindowConfig(
            width=coords.config.screen_width,
            height=coords.config.screen_height,
            title="ROVENTRA — M1.5 World Boundaries (12m x 8m)",
        )
    )

    def render(surface: pygame.Surface) -> None:
        draw_coordinate_grid(surface, coords)
        draw_world_boundaries(surface, coords, bounds)

    SimulationLoop(window=window, on_render=render).run()


if __name__ == "__main__":
    _run_demo()