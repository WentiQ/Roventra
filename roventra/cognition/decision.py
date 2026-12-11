"""Qraezev Decision Engine for evaluating and selecting actions (M4.12-M4.14)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.core.cognition import CuriositySignal, ImaginedOutcome


@dataclass(frozen=True)
class DecisionConfig:
    """Weights balancing progress, safety, curiosity, and confidence."""

    progress_weight: float = 1.0
    clearance_weight: float = 0.35
    collision_penalty: float = 2.5
    curiosity_bonus_weight: float = 0.25
    confidence_weight: float = 0.20

    def __post_init__(self) -> None:
        """Validate non-negative weights and penalty."""
        if (
            self.progress_weight < 0.0
            or self.clearance_weight < 0.0
            or self.collision_penalty < 0.0
            or self.curiosity_bonus_weight < 0.0
            or self.confidence_weight < 0.0
        ):
            raise ValueError("DecisionConfig weights and penalty must be non-negative.")


class DecisionEngine:
    """Evaluates imagined action outcomes and selects the best action."""

    def __init__(self, config: DecisionConfig | None = None) -> None:
        self.config: DecisionConfig = config or DecisionConfig()

    def score_candidate(
        self,
        candidate: ImaginedOutcome,
        curiosity: CuriositySignal,
        action_preferences: dict[str, float] | None = None,
    ) -> float:
        """Compute a scalar utility score for a single ImaginedOutcome."""
        safe_forward = (
            candidate.action.linear_speed > 0.0 and not candidate.expected_collided
        )
        curiosity_bonus = (
            self.config.curiosity_bonus_weight
            * curiosity.curiosity_score
            * (1.0 if safe_forward else 0.2)
        )
        penalty = self.config.collision_penalty if candidate.expected_collided else 0.0
        preference = (
            action_preferences.get(candidate.action.action_name, 0.0)
            if action_preferences
            else 0.0
        )

        return (
            self.config.progress_weight * candidate.expected_progress
            + self.config.clearance_weight * min(candidate.expected_clearance_after, 3.0)
            + self.config.confidence_weight * candidate.confidence
            + curiosity_bonus
            - penalty
            + preference
        )

    def select_action(
        self,
        candidates: tuple[ImaginedOutcome, ...],
        curiosity: CuriositySignal,
        action_preferences: dict[str, float] | None = None,
    ) -> ImaginedOutcome:
        """Select the highest-scoring ImaginedOutcome from candidates."""
        if not candidates:
            raise ValueError("Cannot select an action from an empty candidate tuple.")

        return max(
            candidates,
            key=lambda c: self.score_candidate(c, curiosity, action_preferences),
        )
