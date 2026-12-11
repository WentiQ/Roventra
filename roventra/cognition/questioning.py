"""Qraezev Questioning Engine for generating uncertainty questions (M4.6-M4.7)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.core.cognition import (
    CognitiveInput,
    CognitiveQuestion,
    CuriositySignal,
)


@dataclass(frozen=True)
class QuestioningConfig:
    """Thresholds controlling when Qraezev raises specific questions."""

    low_clearance_m: float = 1.0
    high_unknown_ratio: float = 0.4
    high_position_uncertainty_m: float = 0.25

    def __post_init__(self) -> None:
        """Validate positive thresholds."""
        if self.low_clearance_m <= 0.0:
            raise ValueError("low_clearance_m must be positive.")
        if not (0.0 <= self.high_unknown_ratio <= 1.0):
            raise ValueError("high_unknown_ratio must be in [0.0, 1.0].")
        if self.high_position_uncertainty_m <= 0.0:
            raise ValueError("high_position_uncertainty_m must be positive.")


class QuestioningEngine:
    """Generates prioritized CognitiveQuestions from observations and curiosity."""

    def __init__(self, config: QuestioningConfig | None = None) -> None:
        self.config: QuestioningConfig = config or QuestioningConfig()

    def generate_questions(
        self,
        cognitive_input: CognitiveInput,
        curiosity: CuriositySignal,
    ) -> tuple[CognitiveQuestion, ...]:
        """Generate and rank questions by urgency/uncertainty (highest first)."""
        questions: list[CognitiveQuestion] = []
        clearance = cognitive_input.observation.front_clearance
        pos_unc = cognitive_input.odometry.position_uncertainty

        if clearance < self.config.low_clearance_m:
            urgency = max(0.1, min(1.0, 1.0 - (clearance / self.config.low_clearance_m)))
            questions.append(
                CognitiveQuestion(
                    question_id="q-obstacle-ahead",
                    prompt=(
                        f"Front clearance is low ({clearance:.2f}m); "
                        "which direction offers safer passage?"
                    ),
                    uncertainty=urgency,
                    focus_area="obstacle_ahead",
                )
            )

        if curiosity.unexplored_ratio >= self.config.high_unknown_ratio:
            questions.append(
                CognitiveQuestion(
                    question_id="q-unexplored-space",
                    prompt=(
                        f"Local spatial memory is {curiosity.unexplored_ratio:.0%} unknown; "
                        "where can I move to reveal new space?"
                    ),
                    uncertainty=curiosity.unexplored_ratio,
                    focus_area="unexplored_space",
                )
            )

        if curiosity.is_unfamiliar:
            unc = 0.8 if len(cognitive_input.similar_episodes) == 0 else 0.55
            questions.append(
                CognitiveQuestion(
                    question_id="q-unfamiliar-situation",
                    prompt=(
                        "This situation has limited prior experience; "
                        "what action outcome is safest to expect?"
                    ),
                    uncertainty=unc,
                    focus_area="unfamiliar_situation",
                )
            )

        if pos_unc >= self.config.high_position_uncertainty_m:
            drift_unc = min(1.0, pos_unc / (2.0 * self.config.high_position_uncertainty_m))
            questions.append(
                CognitiveQuestion(
                    question_id="q-localization-drift",
                    prompt=(
                        f"Position uncertainty reached {pos_unc:.2f}m; "
                        "should I verify surroundings?"
                    ),
                    uncertainty=drift_unc,
                    focus_area="localization_drift",
                )
            )

        if not questions:
            questions.append(
                CognitiveQuestion(
                    question_id="q-general-progress",
                    prompt="Surroundings are clear and familiar; how can I keep making progress?",
                    uncertainty=0.2,
                    focus_area="general_exploration",
                )
            )

        questions.sort(key=lambda q: q.uncertainty, reverse=True)
        return tuple(questions)