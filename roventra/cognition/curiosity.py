"""Qraezev Curiosity Engine for detecting novelty and uncertainty (M4.4-M4.5)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.core.cognition import CognitiveInput, CuriositySignal


@dataclass(frozen=True)
class CuriosityConfig:
    """Weights and thresholds for evaluating curiosity."""

    unknown_weight: float = 0.45
    unfamiliar_weight: float = 0.30
    uncertainty_weight: float = 0.25
    uncertainty_scale_m: float = 0.5

    def __post_init__(self) -> None:
        """Validate positive scale and non-negative weights."""
        if self.unknown_weight < 0.0 or self.unfamiliar_weight < 0.0 or self.uncertainty_weight < 0.0:
            raise ValueError("Curiosity weights must be non-negative.")
        if self.uncertainty_scale_m <= 0.0:
            raise ValueError("uncertainty_scale_m must be positive.")


class CuriosityEngine:
    """Identifies unexplored, unfamiliar, or uncertain situations."""

    def __init__(self, config: CuriosityConfig | None = None) -> None:
        self.config: CuriosityConfig = config or CuriosityConfig()

    def evaluate(self, cognitive_input: CognitiveInput) -> CuriositySignal:
        """Evaluate curiosity and unfamiliarity from the current CognitiveInput."""
        unexplored = cognitive_input.spatial_unknown_ratio
        no_history = len(cognitive_input.similar_episodes) == 0
        is_unfamiliar = cognitive_input.is_new_place or no_history

        novelty_factor = 1.0 if is_unfamiliar else 0.2
        uncertainty_factor = min(
            1.0,
            cognitive_input.odometry.position_uncertainty / self.config.uncertainty_scale_m,
        )

        total_weight = (
            self.config.unknown_weight
            + self.config.unfamiliar_weight
            + self.config.uncertainty_weight
        )
        raw_score = (
            self.config.unknown_weight * unexplored
            + self.config.unfamiliar_weight * novelty_factor
            + self.config.uncertainty_weight * uncertainty_factor
        )
        curiosity_score = max(0.0, min(1.0, raw_score / total_weight if total_weight > 0 else 0.0))

        reasons: list[str] = []
        if unexplored >= 0.5:
            reasons.append("high_unknown_space")
        if cognitive_input.is_new_place:
            reasons.append("new_place")
        if no_history:
            reasons.append("no_similar_episodes")
        if uncertainty_factor >= 0.5:
            reasons.append("high_position_uncertainty")

        return CuriositySignal(
            curiosity_score=curiosity_score,
            unexplored_ratio=unexplored,
            is_unfamiliar=is_unfamiliar,
            reasons=tuple(reasons),
        )