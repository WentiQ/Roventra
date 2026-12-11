"""Qraezev cognitive architecture interfaces and data contracts (M4.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from roventra.core.memory import (
    ActionRecord,
    EpisodeRecord,
    OutcomeRecord,
    validate_confidence,
)
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


@dataclass(frozen=True)
class CognitiveInput:
    """Egocentric perception and memory snapshot passed into Qraezev cognition."""

    observation: LocalObservation
    odometry: OdometryEstimate
    current_place_id: str | None
    is_new_place: bool
    active_objective: str
    similar_episodes: tuple[EpisodeRecord, ...]
    spatial_unknown_ratio: float
    observation_freshness: float
    place_neighbors: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate normalized ratio fields."""
        validate_confidence(self.spatial_unknown_ratio, "spatial_unknown_ratio")
        validate_confidence(self.observation_freshness, "observation_freshness")


@dataclass(frozen=True)
class CuriositySignal:
    """Output of the Curiosity engine measuring novelty and exploration value."""

    curiosity_score: float
    unexplored_ratio: float
    is_unfamiliar: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate curiosity and unexplored ratios in [0.0, 1.0]."""
        validate_confidence(self.curiosity_score, "curiosity_score")
        validate_confidence(self.unexplored_ratio, "unexplored_ratio")


@dataclass(frozen=True)
class CognitiveQuestion:
    """A structured question generated about uncertainty in the current situation."""

    question_id: str
    prompt: str
    uncertainty: float
    focus_area: str

    def __post_init__(self) -> None:
        """Validate non-empty fields and uncertainty in [0.0, 1.0]."""
        if not self.question_id.strip():
            raise ValueError("question_id must not be empty.")
        if not self.prompt.strip():
            raise ValueError("prompt must not be empty.")
        if not self.focus_area.strip():
            raise ValueError("focus_area must not be empty.")
        validate_confidence(self.uncertainty, "uncertainty")


@dataclass(frozen=True)
class ImaginedOutcome:
    """Predicted consequence and confidence for a candidate action."""

    action: ActionRecord
    expected_collided: bool
    expected_progress: float
    expected_clearance_after: float
    confidence: float
    rationale: str = ""

    def __post_init__(self) -> None:
        """Validate non-negative clearance and normalized confidence."""
        if self.expected_clearance_after < 0.0:
            raise ValueError(
                "expected_clearance_after must be non-negative, "
                f"got {self.expected_clearance_after}."
            )
        validate_confidence(self.confidence, "confidence")


@dataclass(frozen=True)
class CognitiveDecision:
    """Final action chosen by Qraezev along with its reasoning trail."""

    selected_action: ActionRecord
    expected_outcome: ImaginedOutcome
    curiosity: CuriositySignal
    questions: tuple[CognitiveQuestion, ...]
    candidates_evaluated: tuple[ImaginedOutcome, ...]


class CognitiveArchitecture(ABC):
    """Abstract contract for Qraezev cognitive decision and learning cycles."""

    @abstractmethod
    def step(self, cognitive_input: CognitiveInput) -> CognitiveDecision:
        """Evaluate the current CognitiveInput and return a CognitiveDecision."""

    @abstractmethod
    def learn(
        self,
        cognitive_input: CognitiveInput,
        decision: CognitiveDecision,
        actual_outcome: OutcomeRecord,
    ) -> None:
        """Update internal experience and preferences from the actual outcome."""