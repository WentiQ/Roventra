"""Integration tests for hybrid memory consistency and place recognition (M3.13-M3.17)."""

import pytest

from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import CellState, LocalObservation
from roventra.memory.hybrid import (
    HybridMemory,
    HybridMemoryConfig,
    compute_freshness,
)


def _obs(
    timestamp: float,
    front_clearance: float,
    min_dist: float | None,
    occupied_cells: int = 1,
) -> LocalObservation:
    """Create a 3x3 LocalObservation for hybrid memory tests."""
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


def test_freshness_decays_with_observation_age() -> None:
    """compute_freshness should be 1.0 at age 0 and 0.5 after one half-life."""
    assert compute_freshness(10.0, 10.0, half_life_s=30.0) == pytest.approx(1.0)
    assert compute_freshness(10.0, 40.0, half_life_s=30.0) == pytest.approx(0.5)
    assert compute_freshness(10.0, 70.0, half_life_s=30.0) == pytest.approx(0.25)


def test_recognize_place_returns_none_when_empty_or_distant() -> None:
    """recognize_place should return None before places exist or when far/different."""
    memory = HybridMemory(HybridMemoryConfig(recognition_threshold=0.8))
    obs0 = _obs(0.0, front_clearance=3.0, min_dist=None, occupied_cells=0)
    odom0 = OdometryEstimate(x=0.0, y=0.0, theta=0.0, timestamp=0.0)

    assert memory.recognize_place(obs0, odom0) is None
    memory.observe(obs0, odom0)

    obs_far = _obs(5.0, front_clearance=0.4, min_dist=0.4, occupied_cells=5)
    odom_far = OdometryEstimate(x=6.0, y=4.0, theta=0.0, timestamp=5.0)
    assert memory.recognize_place(obs_far, odom_far) is None


def test_recognize_place_matches_revisited_place_with_confidence() -> None:
    """Returning near a visited place with similar surroundings should recognize it."""
    memory = HybridMemory(HybridMemoryConfig(recognition_threshold=0.72))
    obs0 = _obs(0.0, front_clearance=2.0, min_dist=2.0, occupied_cells=2)
    odom0 = OdometryEstimate(x=0.0, y=0.0, theta=0.0, timestamp=0.0)
    memory.observe(obs0, odom0)

    obs_return = _obs(10.0, front_clearance=2.05, min_dist=2.05, occupied_cells=2)
    odom_return = OdometryEstimate(x=0.1, y=0.05, theta=0.0, timestamp=10.0)
    match = memory.recognize_place(obs_return, odom_return)

    assert match is not None
    assert match.is_recognized is True
    assert match.place_id == "place-0"
    assert 0.72 <= match.confidence <= 1.0


def test_hybrid_memory_observe_updates_all_memories_and_connects_places() -> None:
    """Moving to a distinct place should update working, spatial, and topological graph."""
    memory = HybridMemory(HybridMemoryConfig(recognition_threshold=0.8))

    res0 = memory.observe(
        _obs(0.0, front_clearance=3.5, min_dist=None, occupied_cells=0),
        OdometryEstimate(x=0.0, y=0.0, theta=0.0, timestamp=0.0),
    )
    res1 = memory.observe(
        _obs(4.0, front_clearance=0.5, min_dist=0.5, occupied_cells=5),
        OdometryEstimate(x=4.0, y=0.0, theta=0.0, timestamp=4.0),
    )

    assert res0.place_id == "place-0"
    assert res1.place_id == "place-1"
    assert res1.is_recognized is False
    assert memory.working.current_place_id == "place-1"
    assert memory.working.observation_count == 2
    assert memory.topological.node_count == 2
    assert memory.topological.get_neighbors("place-0") == ("place-1",)
    assert memory.spatial.unknown_ratio() < 1.0


def test_hybrid_memory_revisit_increments_visit_without_duplicate_node() -> None:
    """Revisiting place-0 should increment visit_count instead of adding a duplicate node."""
    memory = HybridMemory(HybridMemoryConfig(recognition_threshold=0.72))

    obs_start = _obs(0.0, front_clearance=2.5, min_dist=2.5, occupied_cells=1)
    memory.observe(obs_start, OdometryEstimate(x=0.0, y=0.0, timestamp=0.0))
    memory.observe(
        _obs(2.0, front_clearance=0.4, min_dist=0.4, occupied_cells=6),
        OdometryEstimate(x=4.0, y=0.0, timestamp=2.0),
    )
    revisit = memory.observe(
        _obs(4.0, front_clearance=2.45, min_dist=2.45, occupied_cells=1),
        OdometryEstimate(x=0.1, y=0.0, timestamp=4.0),
    )

    assert revisit.is_recognized is True
    assert revisit.place_id == "place-0"
    assert memory.topological.node_count == 2
    place0 = memory.topological.get_place("place-0")
    assert place0 is not None and place0.visit_count == 2


def test_hybrid_memory_record_interaction_and_retrieve_context() -> None:
    """record_interaction and retrieve_context should stay consistent across memories."""
    memory = HybridMemory()
    obs0 = _obs(1.0, front_clearance=1.5, min_dist=1.5, occupied_cells=2)
    odom0 = OdometryEstimate(x=0.0, y=0.0, timestamp=1.0)
    memory.observe(obs0, odom0)

    action = ActionRecord("move_forward", linear_speed=1.0, duration=0.5)
    outcome = OutcomeRecord(collided=False, distance_moved=0.5, front_clearance_after=1.0)
    ep = memory.record_interaction(obs0, odom0, action, outcome)

    ctx = memory.retrieve_context(obs0, current_time=31.0)
    assert ep.place_id == "place-0"
    assert ctx.current_place_id == "place-0"
    assert len(ctx.similar_episodes) == 1
    assert ctx.observation_freshness == pytest.approx(0.5)


def test_hybrid_memory_clear_resets_all_subsystems() -> None:
    """clear() should reset working, episodic, spatial, and topological memories."""
    memory = HybridMemory()
    obs = _obs(1.0, front_clearance=1.5, min_dist=1.5, occupied_cells=1)
    odom = OdometryEstimate(x=0.0, y=0.0, timestamp=1.0)
    memory.observe(obs, odom)
    memory.record_interaction(obs, odom, ActionRecord("stop"), OutcomeRecord())

    memory.clear()
    assert memory.working.observation_count == 0
    assert len(memory.episodic) == 0
    assert memory.spatial.unknown_ratio() == pytest.approx(1.0)
    assert memory.topological.node_count == 0