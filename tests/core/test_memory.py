"""Unit tests for common hybrid memory data structures (M3.1)."""

import pytest

from roventra.core.memory import (
    ActionRecord,
    EpisodeRecord,
    OutcomeRecord,
    PlaceEdge,
    PlaceNode,
    validate_confidence,
)
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


def _sample_observation(timestamp: float = 1.0) -> LocalObservation:
    """Create a minimal valid LocalObservation for memory tests."""
    return LocalObservation(
        timestamp=timestamp,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((0.5, 0.0),),
        min_obstacle_distance=0.5,
        front_clearance=0.5,
    )


def test_validate_confidence_accepts_unit_interval() -> None:
    """validate_confidence should accept values in [0.0, 1.0]."""
    assert validate_confidence(0.0) == 0.0
    assert validate_confidence(0.65) == 0.65
    assert validate_confidence(1.0) == 1.0


@pytest.mark.parametrize("bad_value", [-0.01, 1.01])
def test_validate_confidence_rejects_out_of_range(bad_value: float) -> None:
    """validate_confidence should reject values outside [0.0, 1.0]."""
    with pytest.raises(ValueError, match="confidence"):
        validate_confidence(bad_value)


def test_action_and_outcome_records_valid() -> None:
    """ActionRecord and OutcomeRecord should store valid fields."""
    action = ActionRecord("move_forward", linear_speed=1.0, duration=0.5)
    outcome = OutcomeRecord(
        collided=False,
        distance_moved=0.5,
        front_clearance_after=1.5,
        progress_score=0.8,
        notes="clear path",
    )
    assert action.action_name == "move_forward"
    assert outcome.distance_moved == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"distance_moved": -0.1}, "distance_moved"),
        ({"front_clearance_after": -0.5}, "front_clearance_after"),
    ],
)
def test_outcome_record_rejects_negative_values(
    kwargs: dict[str, float], match: str
) -> None:
    """OutcomeRecord should reject negative distance or clearance."""
    with pytest.raises(ValueError, match=match):
        OutcomeRecord(**kwargs)


def test_episode_record_valid_and_validation() -> None:
    """EpisodeRecord should bind observation, odometry, action, and outcome."""
    obs = _sample_observation(timestamp=2.0)
    episode = EpisodeRecord(
        episode_id="ep-001",
        timestamp=2.0,
        observation=obs,
        odometry=OdometryEstimate(x=1.0, y=0.5, theta=0.0, timestamp=2.0),
        action=ActionRecord("turn_left", angular_speed=1.0, duration=0.3),
        outcome=OutcomeRecord(collided=False, distance_moved=0.0, front_clearance_after=1.2),
        place_id="place-1",
        confidence=0.9,
    )
    assert episode.episode_id == "ep-001"
    assert episode.place_id == "place-1"
    assert episode.confidence == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("episode_id", "timestamp", "match"),
    [
        ("   ", 1.0, "episode_id"),
        ("ep-002", -0.5, "timestamp"),
    ],
)
def test_episode_record_rejects_blank_id_or_negative_timestamp(
    episode_id: str, timestamp: float, match: str
) -> None:
    """EpisodeRecord should reject blank IDs and negative timestamps."""
    with pytest.raises(ValueError, match=match):
        EpisodeRecord(
            episode_id=episode_id,
            timestamp=timestamp,
            observation=_sample_observation(),
            odometry=OdometryEstimate(),
            action=ActionRecord("stop"),
            outcome=OutcomeRecord(),
        )


def test_place_node_valid_and_validation() -> None:
    """PlaceNode should validate timestamps, visit_count, and confidence."""
    node = PlaceNode(
        place_id="place-0",
        representative_observation=_sample_observation(),
        estimated_pose=OdometryEstimate(x=0.0, y=0.0, theta=0.0),
        created_at=0.0,
        last_visited_at=5.0,
        visit_count=2,
        confidence=0.85,
    )
    assert node.place_id == "place-0"
    assert node.visit_count == 2

    with pytest.raises(ValueError, match="timestamps"):
        PlaceNode(
            place_id="place-bad",
            representative_observation=_sample_observation(),
            estimated_pose=OdometryEstimate(),
            created_at=5.0,
            last_visited_at=2.0,
        )


def test_place_edge_valid_and_validation() -> None:
    """PlaceEdge should validate endpoints, distance, and traversal count."""
    edge = PlaceEdge(
        source_id="place-0",
        target_id="place-1",
        estimated_distance=1.8,
        last_traversed_at=4.0,
        traversal_count=3,
        confidence=0.95,
    )
    assert edge.source_id == "place-0"
    assert edge.target_id == "place-1"

    with pytest.raises(ValueError, match="traversal_count"):
        PlaceEdge(
            source_id="place-0",
            target_id="place-1",
            estimated_distance=1.0,
            last_traversed_at=1.0,
            traversal_count=0,
        )