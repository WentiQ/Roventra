"""Geometric obstacle representations for the 2D simulation world (M1.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from roventra.simulation.coordinates import WorldPoint


class Obstacle(ABC):
    """Abstract base class for all 2D obstacles in the simulation world."""

    label: str

    @abstractmethod
    def contains_point(self, px: float, py: float) -> bool:
        """Return True if world point (px, py) is inside or on this obstacle."""

    @abstractmethod
    def intersects_circle(self, cx: float, cy: float, radius: float) -> bool:
        """Return True if a circle centered at (cx, cy) with `radius` overlaps this obstacle."""


@dataclass(frozen=True)
class RectObstacle(Obstacle):
    """Axis-aligned rectangular obstacle defined by bottom-left (x, y) and size in meters."""

    x: float
    y: float
    width: float
    height: float
    label: str = ""

    def __post_init__(self) -> None:
        """Validate rectangle dimensions."""
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError(
                f"RectObstacle dimensions must be positive, got ({self.width}, {self.height})."
            )

    @property
    def right(self) -> float:
        """Return the X coordinate of the right edge."""
        return self.x + self.width

    @property
    def top(self) -> float:
        """Return the Y coordinate of the top edge."""
        return self.y + self.height

    @property
    def center(self) -> WorldPoint:
        """Return the (x, y) center of the rectangle in meters."""
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def contains_point(self, px: float, py: float) -> bool:
        """Return True if (px, py) lies inside or on the rectangle."""
        return self.x <= px <= self.right and self.y <= py <= self.top

    def intersects_circle(self, cx: float, cy: float, radius: float) -> bool:
        """Return True if a circle overlaps this rectangle."""
        if radius < 0.0:
            raise ValueError(f"radius must be non-negative, got {radius}.")
        closest_x = max(self.x, min(cx, self.right))
        closest_y = max(self.y, min(cy, self.top))
        dx = cx - closest_x
        dy = cy - closest_y
        return (dx * dx + dy * dy) <= (radius * radius)

    def edge_segments(self) -> tuple[tuple[WorldPoint, WorldPoint], ...]:
        """Return the 4 boundary segments of the rectangle in meters."""
        bl: WorldPoint = (self.x, self.y)
        br: WorldPoint = (self.right, self.y)
        tr: WorldPoint = (self.right, self.top)
        tl: WorldPoint = (self.x, self.top)
        return (
            (bl, br),
            (br, tr),
            (tr, tl),
            (tl, bl),
        )


@dataclass(frozen=True)
class CircleObstacle(Obstacle):
    """Circular obstacle defined by center (x, y) and radius in meters."""

    x: float
    y: float
    radius: float
    label: str = ""

    def __post_init__(self) -> None:
        """Validate circle radius."""
        if self.radius <= 0.0:
            raise ValueError(
                f"CircleObstacle radius must be positive, got {self.radius}."
            )

    def contains_point(self, px: float, py: float) -> bool:
        """Return True if (px, py) lies inside or on the circle."""
        dx = px - self.x
        dy = py - self.y
        return (dx * dx + dy * dy) <= (self.radius * self.radius)

    def intersects_circle(self, cx: float, cy: float, radius: float) -> bool:
        """Return True if another circle overlaps this circular obstacle."""
        if radius < 0.0:
            raise ValueError(f"radius must be non-negative, got {radius}.")
        dx = cx - self.x
        dy = cy - self.y
        total_radius = self.radius + radius
        return (dx * dx + dy * dy) <= (total_radius * total_radius)