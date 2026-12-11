"""Qraezev Experience Engine for outcome comparison and pattern analysis (M5.1-M5.8)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from roventra.core.cognition import ImaginedOutcome
from roventra.core.memory import OutcomeRecord


@dataclass(frozen=True)
class ExperienceEvaluation:
    """Comparison between a predicted (imagined) outcome and the actual outcome."""

    action_name: str
    place_id: str | None
    predicted: ImaginedOutcome
    actual: OutcomeRecord
    collision_prediction_correct: bool
    progress_error: float
    clearance_error: float
    was_successful: bool
    timestamp: float


@dataclass(frozen=True)
class ExperienceSummary:
    """High-level analysis of recent interactions and recurring patterns."""

    total_interactions: int
    success_rate: float
    prediction_accuracy: float
    recurring_places: dict[str, int]
    unproductive_loops_detected: bool
    repeated_unproductive_actions: tuple[str, ...]


class ExperienceEngine:
    """Records predicted vs. actual outcomes and detects recurring patterns."""

    def __init__(self) -> None:
        self._history: list[ExperienceEvaluation] = []

    @property
    def history(self) -> tuple[ExperienceEvaluation, ...]:
        """Return all recorded experience evaluations chronologically."""
        return tuple(self._history)

    def evaluate_interaction(
        self,
        predicted: ImaginedOutcome,
        actual: OutcomeRecord,
        place_id: str | None = None,
        timestamp: float = 0.0,
    ) -> ExperienceEvaluation:
        """Compare predicted vs. actual outcome and store the evaluation."""
        collision_correct = predicted.expected_collided == actual.collided
        progress_err = actual.progress_score - predicted.expected_progress
        clearance_err = (
            actual.front_clearance_after - predicted.expected_clearance_after
        )
        was_successful = (not actual.collided) and (
            actual.progress_score > 0.0
            or (
                predicted.action.linear_speed == 0.0
                and actual.front_clearance_after
                >= predicted.expected_clearance_after * 0.5
            )
        )

        evaluation = ExperienceEvaluation(
            action_name=predicted.action.action_name,
            place_id=place_id,
            predicted=predicted,
            actual=actual,
            collision_prediction_correct=collision_correct,
            progress_error=progress_err,
            clearance_error=clearance_err,
            was_successful=was_successful,
            timestamp=timestamp,
        )
        self._history.append(evaluation)
        return evaluation

    def analyze(
        self,
        recent_window: int = 12,
        recurring_threshold: int = 2,
        unproductive_streak: int = 3,
    ) -> ExperienceSummary:
        """Analyze recorded experiences for accuracy, recurring places, and loops."""
        if not self._history:
            return ExperienceSummary(
                total_interactions=0,
                success_rate=0.0,
                prediction_accuracy=0.0,
                recurring_places={},
                unproductive_loops_detected=False,
                repeated_unproductive_actions=(),
            )

        total = len(self._history)
        success_rate = sum(1 for e in self._history if e.was_successful) / total
        prediction_accuracy = (
            sum(1 for e in self._history if e.collision_prediction_correct) / total
        )

        place_counts = Counter(
            e.place_id for e in self._history if e.place_id is not None
        )
        recurring_places = {
            pid: count
            for pid, count in place_counts.items()
            if count >= recurring_threshold
        }

        recent = self._history[-recent_window:]
        unproductive_actions: list[str] = []
        streak = 0
        for ev in recent:
            if not ev.was_successful:
                streak += 1
                if streak >= unproductive_streak and ev.action_name not in unproductive_actions:
                    unproductive_actions.append(ev.action_name)
            else:
                streak = 0

        return ExperienceSummary(
            total_interactions=total,
            success_rate=success_rate,
            prediction_accuracy=prediction_accuracy,
            recurring_places=recurring_places,
            unproductive_loops_detected=len(unproductive_actions) > 0,
            repeated_unproductive_actions=tuple(unproductive_actions),
        )

    def clear(self) -> None:
        """Clear recorded evaluation history."""
        self._history.clear()
