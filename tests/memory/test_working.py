"""Unit tests for working memory (M3.2-M3.3)."""

import pytest

from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation
from roventra.memory.working import WorkingMemory, WorkingMemoryConfig


def _obs(timestamp: float, front_clearance: float = 2.0) -> LocalObservation:
    """Build a minimal LocalObservation for working memory tests."""
    return LocalObservation(
        timestamp=timestamp,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 0), (-1, -1, -1)),
        obstacle_points=(),
        min_obstacle_distance=None,
        front_clearance=front_clearance,
    )


@pytest.mark.parametrize("capacity", [0, -2])
def test_working_memory_config_rejects_non_positive_capacity(capacity: int) -> None:
    """WorkingMemoryConfig should reject zero or negative capacity."""
    with pytest.raises(ValueError, match="capacity"):
        WorkingMemoryConfig(capacity=capacity)


def test_working_memory_starts_empty() -> None:
    """New WorkingMemory should have no observations and default objective."""
    wm = WorkingMemory()
    assert wm.observation_count == 0
    assert wm.current_observation is None
    assert wm.previous_observation is None
    assert wm.active_objective == "explore"


def test_working_memory_stores_current_and_previous_observations() -> None:
    """update_observation should track newest and immediately preceding observations."""
    wm = WorkingMemory()
    obs1 = _obs(timestamp=1.0, front_clearance=3.0)
    obs2 = _obs(timestamp=2.0, front_clearance=1.5)
    odom2 = OdometryEstimate(x=1.5, y=0.0, theta=0.0, timestamp=2.0)

    wm.update_observation(obs1)
    assert wm.current_observation == obs1
    assert wm.previous_observation is None

    wm.update_observation(obs2, odometry=odom2, place_id="place-1")
    assert wm.current_observation == obs2
    assert wm.previous_observation == obs1
    assert wm.current_odometry == odom2
    assert wm.current_place_id == "place-1"


def test_working_memory_evicts_oldest_beyond_capacity() -> None:
    """WorkingMemory should retain only the newest `capacity` observations."""
    wm = WorkingMemory(WorkingMemoryConfig(capacity=3))
    observations = [_obs(timestamp=float(i)) for i in range(5)]
    for obs in observations:
        wm.update_observation(obs)

    assert wm.observation_count == 3
    assert [o.timestamp for o in wm.recent_observations] == [2.0, 3.0, 4.0]
    assert wm.current_observation == observations[4]
    assert wm.previous_observation == observations[3]


def test_working_memory_tracks_objective_and_last_interaction() -> None:
    """WorkingMemory should update active objective and last action/outcome."""
    wm = WorkingMemory()
    wm.set_objective("avoid_dead_end")
    action = ActionRecord("turn_left", angular_speed=1.0, duration=0.5)
    outcome = OutcomeRecord(collided=False, front_clearance_after=2.5)
    wm.set_last_interaction(action, outcome)

    assert wm.active_objective == "avoid_dead_end"
    assert wm.last_action == action
    assert wm.last_outcome == outcome

    with pytest.raises(ValueError, match="objective"):
        wm.set_objective("   ")


def test_working_memory_clear_resets_state() -> None:
    """clear() should reset observations, context, and objective."""
    wm = WorkingMemory()
    wm.update_observation(_obs(1.0), OdometryEstimate(x=1.0), place_id="p0")
    wm.set_objective("recover")
    wm.set_last_interaction(ActionRecord("stop"), OutcomeRecord())

    wm.clear()
    assert wm.observation_count == 0
    assert wm.current_observation is None
    assert wm.current_odometry is None
    assert wm.current_place_id is None
    assert wm.active_objective == "explore"
    assert wm.last_action is None
    assert wm.last_outcome is None