"""Integration tests connecting perception and memory to Qraezev (M4.2-M4.3)."""

import math

import pytest

from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.cognition.interface import CognitiveBridge
from roventra.robotics.odometry import LocalOdometry, OdometryConfig


def _scan(timestamp: float, front_dist: float, hit: bool = True) -> RangeScan:
    """Create a 4-beam RangeScan for bridge tests."""
    return RangeScan(
        beams=(
            RangeBeam(0.0, front_dist, hit),
            RangeBeam(math.pi / 2.0, 3.0, False),
            RangeBeam(-math.pi, 3.0, False),
            RangeBeam(-math.pi / 2.0, 3.0, False),
        ),
        max_range=4.0,
        timestamp=timestamp,
    )


def test_cognitive_bridge_connects_scan_to_memory_and_input() -> None:
    """process_sensor_scan should run perception, odometry, and hybrid memory."""
    bridge = CognitiveBridge(
        odometry=LocalOdometry(OdometryConfig(linear_noise_std=0.0, angular_noise_std=0.0))
    )
    cog_input = bridge.process_sensor_scan(_scan(timestamp=1.0, front_dist=2.5))

    assert cog_input.current_place_id == "place-0"
    assert cog_input.is_new_place is True
    assert cog_input.observation.front_clearance == pytest.approx(2.5)
    assert cog_input.observation_freshness == pytest.approx(1.0)
    assert 0.0 < cog_input.spatial_unknown_ratio < 1.0


def test_cognitive_bridge_updates_odometry_and_recognizes_revisit() -> None:
    """Moving and returning should update odometry and recognize revisited place."""
    bridge = CognitiveBridge(
        odometry=LocalOdometry(OdometryConfig(linear_noise_std=0.0, angular_noise_std=0.0))
    )
    first = bridge.process_sensor_scan(_scan(timestamp=0.0, front_dist=2.5))
    assert first.is_new_place is True

    # Move 0.1m forward with nearly identical observation -> still recognized as place-0
    second = bridge.process_sensor_scan(
        _scan(timestamp=1.0, front_dist=2.45),
        linear_speed=0.1,
        dt=1.0,
    )
    assert second.odometry.x == pytest.approx(0.1)
    assert second.is_new_place is False
    assert second.current_place_id == "place-0"


def test_cognitive_bridge_record_feedback_stores_episode() -> None:
    """record_feedback should persist an episode linked to the current place."""
    bridge = CognitiveBridge()
    cog_input = bridge.process_sensor_scan(_scan(timestamp=1.0, front_dist=2.0))
    action = ActionRecord("move_forward", linear_speed=1.0, duration=0.5)
    outcome = OutcomeRecord(collided=False, distance_moved=0.5, front_clearance_after=1.5)

    episode = bridge.record_feedback(cog_input, action, outcome)
    assert episode.place_id == "place-0"
    assert len(bridge.memory.episodic) == 1


def test_cognitive_bridge_reset_clears_odometry_and_memory() -> None:
    """reset() should clear odometry and all memory subsystems."""
    bridge = CognitiveBridge()
    bridge.process_sensor_scan(_scan(1.0, 2.0), linear_speed=1.0, dt=1.0)
    bridge.reset()

    assert bridge.odometry.estimate.x == 0.0
    assert bridge.memory.topological.node_count == 0
    assert bridge.memory.working.observation_count == 0