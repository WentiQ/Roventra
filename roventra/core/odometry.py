"""Shared local odometry data structures (M2.11-M2.13)."""

from __future__ import annotations

from dataclasses import dataclass
import math


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle in radians into [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class OdometryEstimate:
    """Robot's estimated pose in its own local frame with uncertainty."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    position_uncertainty: float = 0.0
    heading_uncertainty: float = 0.0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        """Normalize heading and validate non-negative uncertainties."""
        object.__setattr__(self, "theta", normalize_angle(self.theta))
        if self.position_uncertainty < 0.0:
            raise ValueError("position_uncertainty must be non-negative.")
        if self.heading_uncertainty < 0.0:
            raise ValueError("heading_uncertainty must be non-negative.")


@dataclass(frozen=True)
class MotionDelta:
    """Estimated displacement and uncertainty growth between two observations."""

    dx: float
    dy: float
    dtheta: float
    distance: float
    uncertainty_growth: float