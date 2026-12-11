"""Unit tests for episodic memory (M3.4-M3.6)."""

import pytest

from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import CellState, LocalObservation
from roventra.memory.episodic import EpisodicMemory, EpisodicMemoryConfig


def _make_obs(
    timestamp: float,
    front_clearance: float,
    min_dist: float | None,
    occupied_cells: int = 1,
) -> LocalObservation:
    """Create a 3x3 LocalObservation with controllable local features."""
    flat = [int(CellState.FREE)] * 9
    for idx in range(min(occupied_cells, 9)):
        flat[idx] = int(CellState.OCCUPIED)
    grid = (tuple(flat[0:3]), tuple(flat[3:6]), tuple(flat[6:9]))
    return LocalObservation(
        timestamp=timestamp,
        resolution_m=0.5,
        grid=grid,
        obstacle_points=((front_clearance, 0.0),) if min_dist is not None else (),
        min_obstacle_distance=min_dist,
        front_clearance=front_clearance,
    )


@pytest.mark.parametrize("max_episodes", [0, -5])
def test_episodic_memory_config_rejects_non_positive_capacity(
    max_episodes: int,
) -> None:
    """EpisodicMemoryConfig should reject zero or negative max_episodes."""
    with pytest.raises(ValueError, match="max_episodes"):
        EpisodicMemoryConfig(max_episodes=max_episodes)


def test_episodic_memory_record_assigns_ids_and_evicts_oldest() -> None:
    """EpisodicMemory should assign sequential IDs and evict oldest past capacity."""
    memory = EpisodicMemory(EpisodicMemoryConfig(max_episodes=3))
    for i in range(5):
        memory.record(
            observation=_make_obs(float(i), front_clearance=2.0, min_dist=2.0),
            odometry=OdometryEstimate(x=float(i), timestamp=float(i)),
            action=ActionRecord("move_forward", linear_speed=1.0, duration=0.5),
            outcome=OutcomeRecord(collided=False, distance_moved=0.5),
        )

    assert len(memory) == 3
    ids = [ep.episode_id for ep in memory.all_episodes]
    assert ids == ["ep-000003", "ep-000004", "ep-000005"]
    assert memory.get_recent(2)[0].episode_id == "ep-000005"


def test_episodic_memory_retrieve_by_action_and_place() -> None:
    """EpisodicMemory should filter episodes by action_name and place_id."""
    memory = EpisodicMemory()
    obs = _make_obs(1.0, front_clearance=1.5, min_dist=1.5)
    memory.record(obs, OdometryEstimate(), ActionRecord("move_forward"), OutcomeRecord(), place_id="p1")
    memory.record(obs, OdometryEstimate(), ActionRecord("turn_left"), OutcomeRecord(), place_id="p1")
    memory.record(obs, OdometryEstimate(), ActionRecord("move_forward"), OutcomeRecord(), place_id="p2")

    forwards = memory.retrieve_by_action("move_forward")
    assert len(forwards) == 2
    assert forwards[0].place_id == "p2"

    p1_eps = memory.retrieve_by_place("p1")
    assert len(p1_eps) == 2


def test_episodic_memory_retrieve_similar_ranks_matching_observations_first() -> None:
    """retrieve_similar should rank episodes with matching local geometry highest."""
    memory = EpisodicMemory()
    near_wall = _make_obs(1.0, front_clearance=0.4, min_dist=0.4, occupied_cells=4)
    open_space = _make_obs(2.0, front_clearance=3.8, min_dist=None, occupied_cells=0)

    ep_wall = memory.record(
        near_wall,
        OdometryEstimate(),
        ActionRecord("move_forward"),
        OutcomeRecord(collided=True),
    )
    memory.record(
        open_space,
        OdometryEstimate(),
        ActionRecord("move_forward"),
        OutcomeRecord(collided=False),
    )

    query = _make_obs(3.0, front_clearance=0.45, min_dist=0.45, occupied_cells=4)
    similar = memory.retrieve_similar(query, action_name="move_forward", top_k=1)

    assert len(similar) == 1
    assert similar[0].episode_id == ep_wall.episode_id
    assert similar[0].outcome.collided is True


def test_episodic_memory_update_confidence_and_clear() -> None:
    """update_confidence should modify stored confidence; clear should empty memory."""
    memory = EpisodicMemory()
    ep = memory.record(
        _make_obs(1.0, 2.0, 2.0),
        OdometryEstimate(),
        ActionRecord("move_forward"),
        OutcomeRecord(),
    )

    assert memory.update_confidence(ep.episode_id, 0.55) is True
    assert memory.all_episodes[0].confidence == pytest.approx(0.55)
    assert memory.update_confidence("ep-999999", 0.5) is False

    memory.clear()
    assert len(memory) == 0