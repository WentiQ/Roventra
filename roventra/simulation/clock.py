"""Simulation time tracking and frame-rate control (M1.3)."""

from __future__ import annotations

from dataclasses import dataclass

import pygame


@dataclass(frozen=True)
class ClockConfig:
    """Timing configuration for the simulation loop."""

    target_fps: int = 60
    max_dt: float = 0.05
    fixed_dt: float | None = None

    def __post_init__(self) -> None:
        """Validate timing parameters."""
        if self.target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {self.target_fps}.")
        if self.max_dt <= 0.0:
            raise ValueError(f"max_dt must be positive, got {self.max_dt}.")
        if self.fixed_dt is not None and self.fixed_dt <= 0.0:
            raise ValueError(f"fixed_dt must be positive when set, got {self.fixed_dt}.")


class SimulationClock:
    """Tracks elapsed simulation time and computes per-frame delta time (dt)."""

    def __init__(self, config: ClockConfig | None = None) -> None:
        self.config: ClockConfig = config or ClockConfig()
        self._pg_clock: pygame.time.Clock | None = None
        self._elapsed_time: float = 0.0
        self._last_dt: float = 0.0
        self._step_count: int = 0

    @property
    def elapsed_time(self) -> float:
        """Return total simulated time in seconds."""
        return self._elapsed_time

    @property
    def last_dt(self) -> float:
        """Return the delta time (seconds) of the most recent tick."""
        return self._last_dt

    @property
    def step_count(self) -> int:
        """Return the total number of ticks recorded since last reset."""
        return self._step_count

    @property
    def fps(self) -> float:
        """Return measured frames per second (or implied rate in fixed_dt mode)."""
        if self.config.fixed_dt is not None:
            return 1.0 / self.config.fixed_dt if self._step_count > 0 else 0.0
        if self._pg_clock is None:
            return 0.0
        return float(self._pg_clock.get_fps())

    def reset(self) -> None:
        """Reset simulation time counters and create a fresh Pygame clock."""
        self._elapsed_time = 0.0
        self._last_dt = 0.0
        self._step_count = 0
        self._pg_clock = pygame.time.Clock()

    def tick(self) -> float:
        """Advance one frame and return delta time (dt) in seconds."""
        if self.config.fixed_dt is not None:
            dt = self.config.fixed_dt
        else:
            if self._pg_clock is None:
                self._pg_clock = pygame.time.Clock()
            raw_ms = self._pg_clock.tick(self.config.target_fps)
            dt = min(raw_ms / 1000.0, self.config.max_dt)

        self._last_dt = dt
        self._elapsed_time += dt
        self._step_count += 1
        return dt