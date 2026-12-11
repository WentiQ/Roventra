"""Unit tests for local spatial memory (M3.7-M3.9)."""

import math

import pytest

from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import CellState
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.memory.spatial import LocalSpatialMemory, LocalSpatialMemoryConfig
from roventra.robotics.perception import EgocentricPerception, PerceptionConfig


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"radius_m": 0.0}, "radius_m"),
        ({"resolution_m": -0.2}, "resolution_m"),
        ({"motion_confidence_decay": 0.0}, "motion_confidence_decay"),
    ],
)
def test_spatial_memory_config_validation(
    kwargs: dict[str, float], match: str
) -> None:
    """LocalSpatialMemoryConfig should reject invalid radius, resolution, or decay."""
    with pytest.raises(ValueError, match=match):
        LocalSpatialMemoryConfig(**kwargs)


def test_local_spatial_memory_starts_all_unknown() -> None:
    """New LocalSpatialMemory should start 100% UNKNOWN with zero confidence."""
    spatial = LocalSpatialMemory(LocalSpatialMemoryConfig(radius_m=2.0, resolution_m=0.5))
    assert spatial.unknown_ratio() == pytest.approx(1.0)
    assert spatial.state_at_local(0.0, 0.0) == CellState.UNKNOWN
    assert spatial.confidence_at_local(0.0, 0.0) == 0.0


def test_update_from_observation_stores_free_and_occupied_cells() -> None:
    """update_from_observation should record nearby FREE and OCCUPIED cells."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=3.0, resolution_m=0.5)
    )
    scan = RangeScan(
        beams=(RangeBeam(angle_offset=0.0, distance=1.5, hit=True),),
        max_range=3.0,
        timestamp=1.0,
    )
    obs = perception.process_scan(scan)

    spatial = LocalSpatialMemory(LocalSpatialMemoryConfig(radius_m=3.0, resolution_m=0.5))
    spatial.update_from_observation(obs)

    assert spatial.state_at_local(0.5, 0.0) == CellState.FREE
    assert spatial.state_at_local(1.5, 0.0) == CellState.OCCUPIED
    assert spatial.confidence_at_local(1.5, 0.0) == pytest.approx(1.0)
    assert spatial.state_at_local(2.5, 0.0) == CellState.UNKNOWN


def test_apply_motion_shifts_obstacle_closer_after_forward_move() -> None:
    """Moving forward 0.5m should shift an obstacle at (2.0, 0.0) to (1.5, 0.0)."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=3.0, resolution_m=0.5)
    )
    obs = perception.process_scan(
        RangeScan(
            beams=(RangeBeam(angle_offset=0.0, distance=2.0, hit=True),),
            max_range=3.0,
        )
    )
    spatial = LocalSpatialMemory(LocalSpatialMemoryConfig(radius_m=3.0, resolution_m=0.5))
    spatial.update_from_observation(obs)

    prev_odom = OdometryEstimate(x=0.0, y=0.0, theta=0.0)
    curr_odom = OdometryEstimate(x=0.5, y=0.0, theta=0.0)
    spatial.apply_motion(prev_odom, curr_odom)

    assert spatial.state_at_local(1.5, 0.0) == CellState.OCCUPIED


def test_apply_motion_rotates_obstacle_to_right_after_left_turn() -> None:
    """Rotating 90 deg left should move a front obstacle (2.0, 0.0) to (0.0, -2.0)."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=3.0, resolution_m=0.5)
    )
    obs = perception.process_scan(
        RangeScan(
            beams=(RangeBeam(angle_offset=0.0, distance=2.0, hit=True),),
            max_range=3.0,
        )
    )
    spatial = LocalSpatialMemory(LocalSpatialMemoryConfig(radius_m=3.0, resolution_m=0.5))
    spatial.update_from_observation(obs)

    prev_odom = OdometryEstimate(x=0.0, y=0.0, theta=0.0)
    curr_odom = OdometryEstimate(x=0.0, y=0.0, theta=math.pi / 2.0)
    spatial.apply_motion(prev_odom, curr_odom)

    assert spatial.state_at_local(0.0, -2.0) == CellState.OCCUPIED


def test_apply_motion_decays_confidence_and_observation_refreshes_it() -> None:
    """Motion should decay confidence; a fresh observation restores confidence to 1.0."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=3.0, resolution_m=0.5)
    )
    obs1 = perception.process_scan(
        RangeScan(
            beams=(RangeBeam(angle_offset=0.0, distance=2.0, hit=True),),
            max_range=3.0,
            timestamp=1.0,
        )
    )
    spatial = LocalSpatialMemory(
        LocalSpatialMemoryConfig(
            radius_m=3.0, resolution_m=0.5, motion_confidence_decay=0.9
        )
    )
    spatial.update_from_observation(obs1)
    spatial.apply_motion(OdometryEstimate(0.0, 0.0, 0.0), OdometryEstimate(0.5, 0.0, 0.0))

    assert spatial.confidence_at_local(1.5, 0.0) == pytest.approx(0.9)

    obs2 = perception.process_scan(
        RangeScan(
            beams=(RangeBeam(angle_offset=0.0, distance=1.5, hit=True),),
            max_range=3.0,
            timestamp=2.0,
        )
    )
    spatial.update_from_observation(obs2)
    assert spatial.confidence_at_local(1.5, 0.0) == pytest.approx(1.0)


def test_local_spatial_memory_clear_resets_to_unknown() -> None:
    """clear() should reset all cells to UNKNOWN."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=2.0, resolution_m=0.5)
    )
    obs = perception.process_scan(
        RangeScan(
            beams=(RangeBeam(angle_offset=0.0, distance=1.0, hit=True),),
            max_range=2.0,
        )
    )
    spatial = LocalSpatialMemory(LocalSpatialMemoryConfig(radius_m=2.0, resolution_m=0.5))
    spatial.update_from_observation(obs)
    assert spatial.unknown_ratio() < 1.0

    spatial.clear()
    assert spatial.unknown_ratio() == pytest.approx(1.0)