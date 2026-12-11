"""Egocentric sensor data structures and abstract sensor interface (M2.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class RangeBeam:
    """A single egocentric range measurement relative to the robot's heading."""

    angle_offset: float
    distance: float
    hit: bool

    def __post_init__(self) -> None:
        """Validate that measured distance is non-negative."""
        if self.distance < 0.0:
            raise ValueError(
                f"RangeBeam distance must be non-negative, got {self.distance}."
            )


@dataclass(frozen=True)
class RangeScan:
    """A complete multi-beam sensor scan at a single simulation timestamp."""

    beams: tuple[RangeBeam, ...]
    max_range: float
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        """Validate scan limits and verify all beams fall within max_range."""
        if self.max_range <= 0.0:
            raise ValueError(
                f"RangeScan max_range must be positive, got {self.max_range}."
            )
        if self.timestamp < 0.0:
            raise ValueError(
                f"RangeScan timestamp must be non-negative, got {self.timestamp}."
            )
        for beam in self.beams:
            if beam.distance > self.max_range + 1e-9:
                raise ValueError(
                    f"Beam distance ({beam.distance}) exceeds max_range ({self.max_range})."
                )

    @property
    def num_beams(self) -> int:
        """Return the number of beams in this scan."""
        return len(self.beams)

    @property
    def hit_beams(self) -> tuple[RangeBeam, ...]:
        """Return only the beams that detected an obstacle or wall."""
        return tuple(beam for beam in self.beams if beam.hit)

    @property
    def min_distance(self) -> float | None:
        """Return the closest beam distance in meters, or None if scan is empty."""
        if not self.beams:
            return None
        return min(beam.distance for beam in self.beams)


class RangeSensor(ABC):
    """Abstract interface for egocentric 2D range sensors."""

    @property
    @abstractmethod
    def max_range(self) -> float:
        """Maximum sensing distance in meters."""

    @property
    @abstractmethod
    def beam_angles(self) -> tuple[float, ...]:
        """Relative beam angles in radians (0 = straight ahead)."""

    @abstractmethod
    def sense(self, timestamp: float = 0.0) -> RangeScan:
        """Capture and return an egocentric RangeScan at the given timestamp."""