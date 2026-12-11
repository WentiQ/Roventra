"""Unit tests for Qraezev cognitive interfaces and data contracts (M4.1)."""

import pytest

from roventra.core.cognition import (
    CognitiveArchitecture,
    CognitiveDecision,
    CognitiveInput,
    CognitiveQuestion,
    CuriositySignal,
    ImaginedOutcome,
)
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def _sample_obs() -> LocalObservation:
    return LocalObservation(
        timestamp=1.0,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((0.5, 0.0),),
        min_obstacle_distance=0.5,
        front_clearance=0.5,
    )


def test_cognitive_input_valid_and_validation() -> None:
    """CognitiveInput should validate normalized spatial/freshness ratios."""
    inp = CognitiveInput(
        observation=_sample_obs(),
        odometry=OdometryEstimate(),
        current_place_id="place-0",
        is_new_place=True,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.75,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    assert inp.current_place_id == "place-0"
    assert inp.is_new_place is True

    with pytest.raises(ValueError, match="spatial_unknown_ratio"):
        CognitiveInput(
            observation=_sample_obs(),
            odometry=OdometryEstimate(),
            current_place_id=None,
            is_new_place=True,
            active_objective="explore",
            similar_episodes=(),
            spatial_unknown_ratio=1.2,
            observation_freshness=1.0,
            place_neighbors=(),
        )


def test_curiosity_signal_valid_and_validation() -> None:
    """CuriositySignal should validate scores in [0.0, 1.0]."""
    sig = CuriositySignal(
        curiosity_score=0.8,
        unexplored_ratio=0.6,
        is_unfamiliar=True,
        reasons=("new_place",),
    )
    assert sig.curiosity_score == pytest.approx(0.8)

    with pytest.raises(ValueError, match="curiosity_score"):
        CuriositySignal(curiosity_score=-0.1, unexplored_ratio=0.5, is_unfamiliar=True)


def test_cognitive_question_valid_and_validation() -> None:
    """CognitiveQuestion should reject blank prompts or out-of-range uncertainty."""
    q = CognitiveQuestion(
        question_id="q-1",
        prompt="Is the space ahead blocked?",
        uncertainty=0.4,
        focus_area="obstacle_ahead",
    )
    assert q.question_id == "q-1"

    with pytest.raises(ValueError, match="prompt"):
        CognitiveQuestion(
            question_id="q-1", prompt="  ", uncertainty=0.4, focus_area="obstacle"
        )


def test_imagined_outcome_valid_and_validation() -> None:
    """ImaginedOutcome should reject negative clearance or invalid confidence."""
    action = ActionRecord("move_forward", linear_speed=1.0, duration=0.5)
    imagined = ImaginedOutcome(
        action=action,
        expected_collided=False,
        expected_progress=0.5,
        expected_clearance_after=1.5,
        confidence=0.85,
    )
    assert imagined.confidence == pytest.approx(0.85)

    with pytest.raises(ValueError, match="expected_clearance_after"):
        ImaginedOutcome(
            action=action,
            expected_collided=False,
            expected_progress=0.0,
            expected_clearance_after=-0.1,
            confidence=0.5,
        )


def test_cognitive_architecture_is_abstract() -> None:
    """CognitiveArchitecture cannot be instantiated directly."""
    with pytest.raises(TypeError):
        CognitiveArchitecture()  # type: ignore[abstract]


def test_cognitive_decision_holds_full_trail() -> None:
    """CognitiveDecision should bundle selected action, prediction, curiosity, and questions."""
    action = ActionRecord("turn_left", angular_speed=1.0, duration=0.5)
    imagined = ImaginedOutcome(action, False, 0.2, 2.0, 0.7)
    curiosity = CuriositySignal(0.6, 0.5, True)
    question = CognitiveQuestion("q-1", "Where is free space?", 0.5, "unexplored")
    decision = CognitiveDecision(
        selected_action=action,
        expected_outcome=imagined,
        curiosity=curiosity,
        questions=(question,),
        candidates_evaluated=(imagined,),
    )
    assert decision.selected_action == action
    assert len(decision.questions) == 1