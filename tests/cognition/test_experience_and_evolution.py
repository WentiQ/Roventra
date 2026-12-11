"""Tests for Experience Engine, Evolution Engine, and repeated-interaction learning (M5.1-M5.13)."""

import pytest

from roventra.cognition.evolution import EvolutionConfig, EvolutionEngine
from roventra.cognition.experience import ExperienceEngine
from roventra.cognition.qraezev import QraezevBrain
from roventra.core.cognition import CognitiveInput, ImaginedOutcome
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation
from roventra.memory.episodic import EpisodicMemory


def _obs(front_clearance: float = 2.0, timestamp: float = 1.0) -> LocalObservation:
    return LocalObservation(
        timestamp=timestamp,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((front_clearance, 0.0),),
        min_obstacle_distance=front_clearance,
        front_clearance=front_clearance,
    )


def _cog_input(front_clearance: float = 2.0, timestamp: float = 1.0) -> CognitiveInput:
    return CognitiveInput(
        observation=_obs(front_clearance=front_clearance, timestamp=timestamp),
        odometry=OdometryEstimate(timestamp=timestamp),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.5,
        observation_freshness=1.0,
        place_neighbors=(),
    )


def test_experience_engine_compares_prediction_and_actual_outcome() -> None:
    """ExperienceEngine should compare predicted vs actual collision, progress, and clearance."""
    engine = ExperienceEngine()
    predicted = ImaginedOutcome(
        action=ActionRecord("move_forward", linear_speed=1.0, duration=0.4),
        expected_collided=False,
        expected_progress=0.4,
        expected_clearance_after=1.6,
        confidence=0.7,
    )
    actual = OutcomeRecord(
        collided=True,
        distance_moved=0.0,
        front_clearance_after=0.2,
        progress_score=-0.5,
    )

    ev = engine.evaluate_interaction(predicted, actual, place_id="place-0", timestamp=1.0)
    assert ev.collision_prediction_correct is False
    assert ev.was_successful is False
    assert ev.progress_error == pytest.approx(-0.9)
    assert ev.clearance_error == pytest.approx(-1.4)


def test_experience_analysis_detects_recurring_places_and_unproductive_loops() -> None:
    """analyze() should flag recurring places and repeated unsuccessful actions."""
    engine = ExperienceEngine()
    pred = ImaginedOutcome(
        ActionRecord("move_forward", linear_speed=1.0, duration=0.4),
        False,
        0.4,
        1.0,
        0.6,
    )
    fail = OutcomeRecord(collided=True, distance_moved=0.0, front_clearance_after=0.2, progress_score=-0.5)

    for t in range(3):
        engine.evaluate_interaction(pred, fail, place_id="place-0", timestamp=float(t))

    summary = engine.analyze(recurring_threshold=2, unproductive_streak=3)
    assert summary.total_interactions == 3
    assert summary.success_rate == 0.0
    assert summary.recurring_places == {"place-0": 3}
    assert summary.unproductive_loops_detected is True
    assert "move_forward" in summary.repeated_unproductive_actions


def test_evolution_updates_action_preferences_and_prediction_bias() -> None:
    """EvolutionEngine should reward successful actions and calibrate prediction biases."""
    exp = ExperienceEngine()
    evo = EvolutionEngine(EvolutionConfig(preference_learning_rate=0.2, prediction_learning_rate=0.5))
    pred = ImaginedOutcome(
        ActionRecord("move_forward", linear_speed=1.0, duration=0.4),
        False,
        0.4,
        1.6,
        0.7,
    )
    actual_good = OutcomeRecord(
        collided=False, distance_moved=0.5, front_clearance_after=1.8, progress_score=0.6
    )

    ev = exp.evaluate_interaction(pred, actual_good)
    evo.evolve(ev, exp.analyze())

    assert evo.action_preferences["move_forward"] == pytest.approx(0.2)
    assert evo.progress_bias["move_forward"] == pytest.approx(0.1)
    assert evo.clearance_bias["move_forward"] == pytest.approx(0.1)


def test_evolution_updates_memory_confidence_when_contradicted_or_confirmed() -> None:
    """EvolutionEngine should lower episode confidence when predictions are contradicted."""
    episodic = EpisodicMemory()
    ep = episodic.record(
        observation=_obs(2.0),
        odometry=OdometryEstimate(),
        action=ActionRecord("move_forward", linear_speed=1.0, duration=0.4),
        outcome=OutcomeRecord(collided=False, distance_moved=0.4, front_clearance_after=1.6, progress_score=0.4),
        confidence=0.8,
    )

    exp = ExperienceEngine()
    evo = EvolutionEngine(EvolutionConfig(confidence_penalty=0.25))
    pred = ImaginedOutcome(ep.action, False, 0.4, 1.6, 0.8)
    contradicting_actual = OutcomeRecord(collided=True, progress_score=-0.5, front_clearance_after=0.1)

    ev = exp.evaluate_interaction(pred, contradicting_actual)
    evo.evolve(ev, episodic_memory=episodic, related_episode_ids=(ep.episode_id,))

    assert episodic.all_episodes[0].confidence == pytest.approx(0.55)


def test_qraezev_improves_predictions_and_decisions_over_repeated_interactions() -> None:
    """Repeated negative outcomes should shift Qraezev away from a failing action."""
    brain = QraezevBrain()
    cog_in = _cog_input(front_clearance=2.5)

    first_decision = brain.step(cog_in)
    assert first_decision.selected_action.action_name == "move_forward"

    # Simulate repeated unexpected failures for whatever forward action is chosen.
    for step_idx in range(4):
        decision = brain.step(_cog_input(front_clearance=2.5, timestamp=float(step_idx)))
        if decision.selected_action.linear_speed > 0.0:
            bad_outcome = OutcomeRecord(
                collided=True,
                distance_moved=0.0,
                front_clearance_after=0.1,
                progress_score=-0.8,
            )
        else:
            bad_outcome = OutcomeRecord(
                collided=False,
                distance_moved=0.0,
                front_clearance_after=2.5,
                progress_score=0.25,
            )
        brain.learn(cog_in, decision, bad_outcome)

    assert brain.evolution.action_preferences["move_forward"] < 0.0
    assert brain.evolution.progress_bias["move_forward"] < 0.0
    later_decision = brain.step(_cog_input(front_clearance=1.2, timestamp=10.0))
    assert later_decision.selected_action.action_name != "move_forward"
