"""Unit tests for Qraezev Curiosity Engine (M4.4-M4.5)."""

import pytest

from roventra.cognition.curiosity import CuriosityEngine
from roventra.core.cognition import CognitiveInput
from roventra.core.memory import ActionRecord, EpisodeRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def _obs() -> LocalObservation:
    return LocalObservation(
        timestamp=1.0,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((1.0, 0.0),),
        min_obstacle_distance=1.0,
        front_clearance=1.0,
    )


def test_curiosity_high_for_new_place_and_unknown_space() -> None:
    """New place with high unknown ratio and no history should yield high curiosity."""
    engine = CuriosityEngine()
    inp = CognitiveInput(
        observation=_obs(),
        odometry=OdometryEstimate(position_uncertainty=0.1),
        current_place_id="place-0",
        is_new_place=True,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.9,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    sig = engine.evaluate(inp)
    assert sig.is_unfamiliar is True
    assert sig.curiosity_score > 0.7
    assert "new_place" in sig.reasons
    assert "high_unknown_space" in sig.reasons


def test_curiosity_lower_for_familiar_known_place() -> None:
    """Revisited place with prior episodes and low unknown ratio yields lower curiosity."""
    engine = CuriosityEngine()
    ep = EpisodeRecord(
        episode_id="ep-1",
        timestamp=0.5,
        observation=_obs(),
        odometry=OdometryEstimate(),
        action=ActionRecord("move_forward"),
        outcome=OutcomeRecord(),
    )
    inp = CognitiveInput(
        observation=_obs(),
        odometry=OdometryEstimate(position_uncertainty=0.02),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(ep,),
        spatial_unknown_ratio=0.2,
        observation_freshness=1.0,
        place_neighbors=("place-1",),
    )
    sig = engine.evaluate(inp)
    assert sig.is_unfamiliar is False
    assert sig.curiosity_score < 0.3


def test_curiosity_increases_with_odometry_uncertainty() -> None:
    """Higher position_uncertainty should raise curiosity_score."""
    engine = CuriosityEngine()
    low_unc = CognitiveInput(
        observation=_obs(),
        odometry=OdometryEstimate(position_uncertainty=0.05),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.4,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    high_unc = CognitiveInput(
        observation=_obs(),
        odometry=OdometryEstimate(position_uncertainty=0.5),
        current_place_id="place-0",
        is_new_place=False,
        active_objective="explore",
        similar_episodes=(),
        spatial_unknown_ratio=0.4,
        observation_freshness=1.0,
        place_neighbors=(),
    )
    assert engine.evaluate(high_unc).curiosity_score > engine.evaluate(low_unc).curiosity_score