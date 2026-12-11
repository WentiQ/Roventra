"""Qraezev Evolution Engine for adapting preferences, predictions, and memory (M5.9-M5.12)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.cognition.experience import ExperienceEvaluation, ExperienceSummary
from roventra.memory.episodic import EpisodicMemory


@dataclass(frozen=True)
class EvolutionConfig:
    """Learning rates and bounds for experience-driven adaptation."""

    preference_learning_rate: float = 0.15
    preference_clamp: float = 1.0
    prediction_learning_rate: float = 0.25
    confidence_boost: float = 0.10
    confidence_penalty: float = 0.20

    def __post_init__(self) -> None:
        """Validate positive learning rates and bounds."""
        if not (0.0 < self.preference_learning_rate <= 1.0):
            raise ValueError("preference_learning_rate must be in (0.0, 1.0].")
        if self.preference_clamp <= 0.0:
            raise ValueError("preference_clamp must be positive.")
        if not (0.0 < self.prediction_learning_rate <= 1.0):
            raise ValueError("prediction_learning_rate must be in (0.0, 1.0].")


class EvolutionEngine:
    """Updates action preferences, prediction biases, and memory confidence."""

    def __init__(self, config: EvolutionConfig | None = None) -> None:
        self.config: EvolutionConfig = config or EvolutionConfig()
        self.action_preferences: dict[str, float] = {}
        self.progress_bias: dict[str, float] = {}
        self.clearance_bias: dict[str, float] = {}

    def evolve(
        self,
        evaluation: ExperienceEvaluation,
        summary: ExperienceSummary | None = None,
        episodic_memory: EpisodicMemory | None = None,
        related_episode_ids: tuple[str, ...] = (),
    ) -> None:
        """Adapt preferences, prediction biases, and memory confidence from feedback."""
        action_name = evaluation.action_name
        lr_pref = self.config.preference_learning_rate
        clamp = self.config.preference_clamp

        # M5.10: Update action preferences based on success/failure & unproductive loops.
        delta_pref = lr_pref if evaluation.was_successful else -lr_pref
        if evaluation.actual.collided:
            delta_pref -= lr_pref
        if summary is not None and action_name in summary.repeated_unproductive_actions:
            delta_pref -= lr_pref

        current_pref = self.action_preferences.get(action_name, 0.0)
        self.action_preferences[action_name] = max(
            -clamp, min(clamp, current_pref + delta_pref)
        )

        # M5.11: Calibrate prediction error biases via exponential moving average.
        lr_pred = self.config.prediction_learning_rate
        old_p_bias = self.progress_bias.get(action_name, 0.0)
        self.progress_bias[action_name] = (
            (1.0 - lr_pred) * old_p_bias + lr_pred * evaluation.progress_error
        )

        old_c_bias = self.clearance_bias.get(action_name, 0.0)
        self.clearance_bias[action_name] = (
            (1.0 - lr_pred) * old_c_bias + lr_pred * evaluation.clearance_error
        )

        # M5.12: Update confidence of related episodic memories.
        if episodic_memory is not None and related_episode_ids:
            ep_lookup = {ep.episode_id: ep for ep in episodic_memory.all_episodes}
            for ep_id in related_episode_ids:
                ep = ep_lookup.get(ep_id)
                if ep is None:
                    continue
                if evaluation.collision_prediction_correct and evaluation.was_successful:
                    new_conf = min(1.0, ep.confidence + self.config.confidence_boost)
                elif not evaluation.collision_prediction_correct:
                    new_conf = max(0.1, ep.confidence - self.config.confidence_penalty)
                else:
                    continue
                episodic_memory.update_confidence(ep_id, new_conf)

    def reset(self) -> None:
        """Clear learned preferences and prediction biases."""
        self.action_preferences.clear()
        self.progress_bias.clear()
        self.clearance_bias.clear()
