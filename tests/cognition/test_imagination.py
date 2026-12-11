"""Unit tests for Qraezev Imagination Engine (M4.8-M4.11)."""

import pytest

from roventra.cognition.imagination import ImaginationConfig, ImaginationEngine
from roventra.core.cognition import CognitiveInput
from roventra.core.memory import ActionRecord, EpisodeRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def _obs(
    front_clearance: float,
    obstacles: tuple[tuple[float, float], ...] = (),
) -> LocalObservation:
    pts = obstacles if obstacles else ((front_clearance, 0.0),)
    return LocalObservation(
        timestamp=1.0,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=pts,
        min_obstacle_distance=min((p[0] ** 2 + p[1] ** 2) ** 0.5 for p in pts),
        front_clearance=front_clearance,
    )


def _input(
    obs: LocalObservation,
    episodes: tuple[EpisodeRecord, ...] = (),
) -> CognitiveInput:
    return CognitiveInput(
        observation=obs,
        odometry=OdometryEstimate(),
        current_place_id="place-0",
        is_new_place=len(episodes) == 0,
        active_objective="explore",
        similar_episodes=episodes,
        spatial_unknown_ratio=0.6,
        observation_freshness=1.0,
        place_neighbors=(),
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"step_duration_s": 0.0}, "step_duration_s"),
        ({"safety_margin_m": -0.1}, "safety_margin_m"),
    ],
)
def test_imagination_config_validation(kwargs: dict[str, float], match: str) -> None:
    """ImaginationConfig should reject invalid duration or negative safety margin."""
    with pytest.raises(ValueError, match=match):
        ImaginationConfig(**kwargs)


def test_generate_actions_returns_non_empty_candidate_set() -> None:
    """generate_actions should return forward, turning, and reverse candidates."""
    engine = ImaginationEngine()
    actions = engine.generate_actions()
    names = {a.action_name for a in actions}
    assert "move_forward" in names
    assert "turn_left" in names
    assert "turn_right" in names
    assert "move_backward" in names


def test_predict_outcome_warns_of_collision_when_obstacle_close_ahead() -> None:
    """move_forward should predict collision when front_clearance is below margin."""
    engine = ImaginationEngine()
    inp = _input(_obs(front_clearance=0.25))
    forward = ActionRecord("move_forward", linear_speed=1.0, duration=0.4)

    prediction = engine.predict_outcome(inp, forward)
    assert prediction.expected_collided is True
    assert prediction.expected_progress < 0.0


def test_predict_outcome_higher_confidence_with_past_experience() -> None:
    """Matching past episodes should increase prediction confidence."""
    engine = ImaginationEngine()
    obs = _obs(front_clearance=2.5)
    forward = ActionRecord("move_forward", linear_speed=1.0, duration=0.4)

    no_exp = engine.predict_outcome(_input(obs, episodes=()), forward)
    episodes = tuple(
        EpisodeRecord(
            episode_id=f"ep-{i}",
            timestamp=float(i),
            observation=obs,
            odometry=OdometryEstimate(),
            action=forward,
            outcome=OutcomeRecord(
                collided=False,
                distance_moved=0.4,
                front_clearance_after=2.1,
                progress_score=0.4,
            ),
            confidence=1.0,
        )
        for i in range(3)
    )
    with_exp = engine.predict_outcome(_input(obs, episodes=episodes), forward)

    assert with_exp.confidence > no_exp.confidence


def test_predict_outcome_adapts_from_past_collision_experience() -> None:
    """Repeated past collision episodes should shift prediction toward expected_collided=True."""
    engine = ImaginationEngine()
    obs = _obs(front_clearance=1.2)
    forward = ActionRecord("move_forward", linear_speed=1.0, duration=0.4)
    episodes = tuple(
        EpisodeRecord(
            episode_id=f"ep-{i}",
            timestamp=float(i),
            observation=obs,
            odometry=OdometryEstimate(),
            action=forward,
            outcome=OutcomeRecord(
                collided=True,
                distance_moved=0.0,
                front_clearance_after=0.2,
                progress_score=-0.6,
            ),
            confidence=1.0,
        )
        for i in range(3)
    )
    prediction = engine.predict_outcome(_input(obs, episodes=episodes), forward)
    assert prediction.expected_collided is True
    assert prediction.expected_progress < 0.0


def test_imagine_all_evaluates_every_candidate_action() -> None:
    """imagine_all should return one ImaginedOutcome per generated action."""
    engine = ImaginationEngine()
    inp = _input(_obs(front_clearance=2.0))
    actions = engine.generate_actions()
    predictions = engine.imagine_all(inp)

    assert len(predictions) == len(actions)
