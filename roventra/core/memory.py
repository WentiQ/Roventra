"""Common data structures for ROVENTRA's Hybrid Memory Architecture (M3.1)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def validate_confidence(value: float, field_name: str = "confidence") -> float:
    """Validate that a confidence score lies in [0.0, 1.0]."""
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{field_name} must be in [0.0, 1.0], got {value}.")
    return value


@dataclass(frozen=True)
class ActionRecord:
    """Represents a motion action executed by the robot."""

    action_name: str
    linear_speed: float = 0.0
    angular_speed: float = 0.0
    duration: float = 0.0

    def __post_init__(self) -> None:
        """Validate action name and non-negative duration."""
        if not self.action_name.strip():
            raise ValueError("action_name must not be empty.")
        if self.duration < 0.0:
            raise ValueError(f"duration must be non-negative, got {self.duration}.")


@dataclass(frozen=True)
class OutcomeRecord:
    """Represents the observed consequence after executing an action."""

    collided: bool = False
    distance_moved: float = 0.0
    front_clearance_after: float = 0.0
    progress_score: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate non-negative distance and clearance values."""
        if self.distance_moved < 0.0:
            raise ValueError(
                f"distance_moved must be non-negative, got {self.distance_moved}."
            )
        if self.front_clearance_after < 0.0:
            raise ValueError(
                "front_clearance_after must be non-negative, "
                f"got {self.front_clearance_after}."
            )


@dataclass(frozen=True)
class EpisodeRecord:
    """An episodic memory entry pairing observation, action, and outcome."""

    episode_id: str
    timestamp: float
    observation: LocalObservation
    odometry: OdometryEstimate
    action: ActionRecord
    outcome: OutcomeRecord
    place_id: str | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        """Validate episode identifiers, timestamp, and confidence."""
        if not self.episode_id.strip():
            raise ValueError("episode_id must not be empty.")
        if self.timestamp < 0.0:
            raise ValueError(f"timestamp must be non-negative, got {self.timestamp}.")
        validate_confidence(self.confidence)


@dataclass(frozen=True)
class PlaceNode:
    """A topological memory node representing a previously encountered place."""

    place_id: str
    representative_observation: LocalObservation
    estimated_pose: OdometryEstimate
    created_at: float
    last_visited_at: float
    visit_count: int = 1
    confidence: float = 1.0

    def __post_init__(self) -> None:
        """Validate node ID, timestamps, visit count, and confidence."""
        if not self.place_id.strip():
            raise ValueError("place_id must not be empty.")
        if self.created_at < 0.0 or self.last_visited_at < self.created_at:
            raise ValueError("PlaceNode timestamps must satisfy 0 <= created_at <= last_visited_at.")
        if self.visit_count <= 0:
            raise ValueError(f"visit_count must be positive, got {self.visit_count}.")
        validate_confidence(self.confidence)


@dataclass(frozen=True)
class PlaceEdge:
    """A directed or traversable connection between two topological places."""

    source_id: str
    target_id: str
    estimated_distance: float
    last_traversed_at: float
    traversal_count: int = 1
    confidence: float = 1.0

    def __post_init__(self) -> None:
        """Validate endpoints, distance, traversal count, and confidence."""
        if not self.source_id.strip() or not self.target_id.strip():
            raise ValueError("source_id and target_id must not be empty.")
        if self.estimated_distance < 0.0:
            raise ValueError(
                f"estimated_distance must be non-negative, got {self.estimated_distance}."
            )
        if self.last_traversed_at < 0.0:
            raise ValueError(
                f"last_traversed_at must be non-negative, got {self.last_traversed_at}."
            )
        if self.traversal_count <= 0:
            raise ValueError(
                f"traversal_count must be positive, got {self.traversal_count}."
            )
        validate_confidence(self.confidence)