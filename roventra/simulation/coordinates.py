"""2D world coordinate system and world-to-screen transforms (M1.4)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math

import pygame

from roventra.simulation.loop import SimulationLoop
from roventra.simulation.window import SimulationWindow, WindowConfig

WorldPoint = tuple[float, float]
ScreenPoint = tuple[int, int]


@dataclass(frozen=True)
class CoordinateConfig:
    """Defines metric world size and how it maps onto the Pygame screen."""

    world_width: float = 12.0
    world_height: float = 8.0
    pixels_per_meter: float = 80.0
    screen_width: int = 960
    screen_height: int = 640
    offset_x: float = 0.0
    offset_y: float = 0.0

    def __post_init__(self) -> None:
        """Validate world dimensions, scale, and screen dimensions."""
        if self.world_width <= 0.0 or self.world_height <= 0.0:
            raise ValueError(
                f"World dimensions must be positive, got ({self.world_width}, {self.world_height})."
            )
        if self.pixels_per_meter <= 0.0:
            raise ValueError(
                f"pixels_per_meter must be positive, got {self.pixels_per_meter}."
            )
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError(
                f"Screen dimensions must be positive, got ({self.screen_width}, {self.screen_height})."
            )


class CoordinateSystem:
    """Converts between metric 2D world coordinates (+Y up) and screen pixels (+Y down)."""

    def __init__(self, config: CoordinateConfig | None = None) -> None:
        self.config: CoordinateConfig = config or CoordinateConfig()

    def meters_to_pixels(self, meters: float) -> int:
        """Convert a world distance in meters to rounded screen pixels."""
        return round(meters * self.config.pixels_per_meter)

    def pixels_to_meters(self, pixels: float) -> float:
        """Convert a screen distance in pixels to world meters."""
        return pixels / self.config.pixels_per_meter

    def world_to_screen(self, wx: float, wy: float) -> ScreenPoint:
        """Convert world coordinates (meters, +Y up) to screen pixels (+Y down)."""
        sx = round(self.config.offset_x + wx * self.config.pixels_per_meter)
        sy = round(
            self.config.screen_height
            - self.config.offset_y
            - wy * self.config.pixels_per_meter
        )
        return (sx, sy)

    def screen_to_world(self, sx: float, sy: float) -> WorldPoint:
        """Convert screen pixel coordinates (+Y down) to world meters (+Y up)."""
        wx = (sx - self.config.offset_x) / self.config.pixels_per_meter
        wy = (
            self.config.screen_height - self.config.offset_y - sy
        ) / self.config.pixels_per_meter
        return (wx, wy)

    @staticmethod
    def world_direction_to_screen(theta_rad: float) -> tuple[float, float]:
        """Return a unit (dx, dy) vector in screen space for a world angle (radians)."""
        return (math.cos(theta_rad), -math.sin(theta_rad))


def draw_coordinate_grid(
    surface: pygame.Surface,
    coords: CoordinateSystem,
    grid_step_m: float = 1.0,
) -> None:
    """Draw a 1-meter reference grid and X/Y axes to visualize the world coordinates."""
    grid_color = (42, 48, 60)
    x_axis_color = (220, 90, 90)
    y_axis_color = (90, 200, 130)

    width_m = coords.config.world_width
    height_m = coords.config.world_height

    # Vertical lines (constant X)
    x = 0.0
    while x <= width_m + 1e-9:
        start = coords.world_to_screen(x, 0.0)
        end = coords.world_to_screen(x, height_m)
        pygame.draw.line(surface, grid_color, start, end, 1)
        x += grid_step_m

    # Horizontal lines (constant Y)
    y = 0.0
    while y <= height_m + 1e-9:
        start = coords.world_to_screen(0.0, y)
        end = coords.world_to_screen(width_m, y)
        pygame.draw.line(surface, grid_color, start, end, 1)
        y += grid_step_m

    # Highlight +X and +Y axes from origin (0, 0)
    origin = coords.world_to_screen(0.0, 0.0)
    x_tip = coords.world_to_screen(1.5, 0.0)
    y_tip = coords.world_to_screen(0.0, 1.5)
    pygame.draw.line(surface, x_axis_color, origin, x_tip, 3)
    pygame.draw.line(surface, y_axis_color, origin, y_tip, 3)


def _run_demo() -> None:
    """Visual check: display the 12m x 8m coordinate grid and axes."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    coords = CoordinateSystem()
    window = SimulationWindow(
        WindowConfig(
            width=coords.config.screen_width,
            height=coords.config.screen_height,
            title="ROVENTRA — M1.4 World Coordinate Grid (12m x 8m)",
        )
    )
    loop = SimulationLoop(
        window=window,
        on_render=lambda surface: draw_coordinate_grid(surface, coords),
    )
    loop.run()


if __name__ == "__main__":
    _run_demo()