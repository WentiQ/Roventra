"""Unit tests for Qraezev Questioning Engine (M4.6-M4.7)."""

from roventra.cognition.questioning import QuestioningEngine
from roventra.core.cognition import CognitiveInput, CuriositySignal
from roventra.core.memory import ActionRecord, EpisodeRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def _obs(front_clearance: float) -> LocalObservation:
    return LocalObservation(
        timestamp=1.0,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((front_clearance, 0.0),),
        min_obstacle_distance=front_clearance,
        front_clearance=front_clearance,
    )


def test_questioning_generates_obstacle_question_when_clearance_low() -> None:
    """Low front_clearance should raise an obstacle_ahead question."""
    engine = QuestioningEngine()
    inp = CognitiveInput(
        observation=_obs(front_clearance=0.2),
        odometry=OdometryEstimate(),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.2,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    questions = engine.generate_questions(
        inp, CuriositySignal(0.3, 0.2, is_unfamiliar=False)
    )
    assert any(q.focus_area == "obstacle_ahead" for q in questions)


def test_questioning_generates_unexplored_and_unfamiliar_questions() -> None:
    """High unknown ratio and unfamiliarity should produce both questions."""
    engine = QuestioningEngine()
    inp = CognitiveInput(
        observation=_obs(front_clearance=3.0),
        odometry=OdometryEstimate(),
        current_place_id="place-0",
        is_new_place=True,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.85,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    questions = engine.generate_questions(
        inp, CuriositySignal(0.8, 0.85, is_unfamiliar=True)
    )
    areas = {q.focus_area for q in questions}
    assert "unexplored_space" in areas
    assert "unfamiliar_situation" in areas


def test_questioning_generates_drift_question_and_sorts_by_uncertainty() -> None:
    """Questions should include localization_drift and be sorted highest uncertainty first."""
    engine = QuestioningEngine()
    inp = CognitiveInput(
        observation=_obs(front_clearance=0.1),
        odometry=OdometryEstimate(position_uncertainty=0.4),
        current_place_id="place-0",
        is_new_place=True,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.7,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    questions = engine.generate_questions(
        inp, CuriositySignal(0.8, 0.7, is_unfamiliar=True)
    )
    areas = [q.focus_area for q in questions]
    assert "localization_drift" in areas
    uncertainties = [q.uncertainty for q in questions]
    assert uncertainties == sorted(uncertainties, reverse=True)


def test_questioning_fallback_when_environment_is_clear_and_familiar() -> None:
    """Clear, familiar situations should return a low-uncertainty progress question."""
    engine = QuestioningEngine()
    ep = EpisodeRecord(
        "ep-1", 0.5, _obs(3.0), OdometryEstimate(), ActionRecord("move_forward"), OutcomeRecord()
    )
    inp = CognitiveInput(
        observation=_obs(front_clearance=3.0),
        odometry=OdometryEstimate(position_uncertainty=0.01),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(ep,),
        spatial_unknown_ratio=0.1,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    questions = engine.generate_questions(
        inp, CuriositySignal(0.15, 0.1, is_unfamiliar=False)
    )
    assert len(questions) == 1
    assert questions[0].focus_area == "general_exploration"