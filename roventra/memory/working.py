"""Working memory for current observations and immediate context (M3.2-M3.3)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


@dataclass(frozen=True)
class WorkingMemoryConfig:
    """Configuration for bounded short-term working memory."""

    capacity: int = 5

    def __post_init__(self) -> None:
        """Validate positive buffer capacity."""
        if self.capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity}.")


class WorkingMemory:
    """Short-term memory holding recent observations, objective, and immediate context."""

    def __init__(self, config: WorkingMemoryConfig | None = None) -> None:
        self.config: WorkingMemoryConfig = config or WorkingMemoryConfig()
        self._observations: deque[LocalObservation] = deque(
            maxlen=self.config.capacity
        )
        self._current_odometry: OdometryEstimate | None = None
        self._current_place_id: str | None = None
        self._active_objective: str = "explore"
        self._last_action: ActionRecord | None = None
        self._last_outcome: OutcomeRecord | None = None

    @property
    def observation_count(self) -> int:
        """Return the number of observations currently held in working memory."""
        return len(self._observations)

    @property
    def current_observation(self) -> LocalObservation | None:
        """Return the most recent LocalObservation, or None if empty."""
        return self._observations[-1] if self._observations else None

    @property
    def previous_observation(self) -> LocalObservation | None:
        """Return the observation immediately before the current one, if available."""
        return self._observations[-2] if len(self._observations) >= 2 else None

    @property
    def recent_observations(self) -> tuple[LocalObservation, ...]:
        """Return stored observations ordered from oldest to newest."""
        return tuple(self._observations)

    @property
    def current_odometry(self) -> OdometryEstimate | None:
        """Return the latest odometry estimate."""
        return self._current_odometry

    @property
    def current_place_id(self) -> str | None:
        """Return the currently recognized topological place ID, if any."""
        return self._current_place_id

    @property
    def active_objective(self) -> str:
        """Return the robot's current active objective."""
        return self._active_objective

    @property
    def last_action(self) -> ActionRecord | None:
        """Return the most recently executed action."""
        return self._last_action

    @property
    def last_outcome(self) -> OutcomeRecord | None:
        """Return the outcome of the most recently executed action."""
        return self._last_outcome

    def update_observation(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate | None = None,
        place_id: str | None = None,
    ) -> None:
        """Store the latest observation and optional odometry/place context."""
        self._observations.append(observation)
        if odometry is not None:
            self._current_odometry = odometry
        if place_id is not None:
            self._current_place_id = place_id

    def set_objective(self, objective: str) -> None:
        """Update the active objective."""
        if not objective.strip():
            raise ValueError("objective must not be empty.")
        self._active_objective = objective

    def set_last_interaction(
        self, action: ActionRecord, outcome: OutcomeRecord
    ) -> None:
        """Record the most recent action and its observed outcome."""
        self._last_action = action
        self._last_outcome = outcome

    def clear(self) -> None:
        """Reset working memory back to an empty initial state."""
        self._observations.clear()
        self._current_odometry = None
        self._current_place_id = None
        self._active_objective = "explore"
        self._last_action = None
        self._last_outcome = None