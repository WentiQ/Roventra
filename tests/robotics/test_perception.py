"""Unit tests for egocentric local perception (M2.7-M2.10)."""

import math

import pytest

from roventra.core.perception import CellState, LocalObservation
from roventra.core.sensors import RangeBeam, RangeScan
from roventra.robotics.perception import (
    EgocentricPerception,
    PerceptionConfig,
    beam_to_local_point,
)


def test_local_observation_properties_and_cell_counts() -> None:
    """LocalObservation should expose grid size, center index, and state counts."""
    grid = (
        (-1, 0, -1),
        (0, 0, 1),
        (-1, -1, -1),
    )
    obs = LocalObservation(
        timestamp=1.0,
        resolution_m=0.5,
        grid=grid,
        obstacle_points=((0.5, 0.0),),
        min_obstacle_distance=0.5,
        front_clearance=0.5,
    )
    assert obs.grid_size == 3
    assert obs.center_index == 1
    assert obs.cell_at(1, 2) == CellState.OCCUPIED
    assert obs.count_cells(CellState.OCCUPIED) == 1
    assert obs.count_cells(CellState.FREE) == 3
    assert obs.count_cells(CellState.UNKNOWN) == 5


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid_radius_m": 0.0}, "grid_radius_m"),
        ({"resolution_m": -0.1}, "resolution_m"),
        ({"front_sector_rad": 0.0}, "front_sector_rad"),
    ],
)
def test_perception_config_validation(
    kwargs: dict[str, float], match: str
) -> None:
    """PerceptionConfig should reject non-positive grid or sector parameters."""
    with pytest.raises(ValueError, match=match):
        PerceptionConfig(**kwargs)


def test_beam_to_local_point_converts_polar_to_cartesian() -> None:
    """Front beam maps to (+d, 0); left beam (+pi/2) maps to (0, +d)."""
    front = beam_to_local_point(RangeBeam(angle_offset=0.0, distance=2.0, hit=True))
    left = beam_to_local_point(
        RangeBeam(angle_offset=math.pi / 2.0, distance=1.5, hit=True)
    )
    assert front == pytest.approx((2.0, 0.0))
    assert left == pytest.approx((0.0, 1.5))


def test_process_scan_identifies_obstacles_free_space_and_unknown() -> None:
    """Cells before hit are FREE, hit cell is OCCUPIED, cells behind remain UNKNOWN."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=3.0, resolution_m=0.5)
    )
    scan = RangeScan(
        beams=(RangeBeam(angle_offset=0.0, distance=1.5, hit=True),),
        max_range=3.0,
        timestamp=2.0,
    )
    obs = perception.process_scan(scan)

    # Robot center (0, 0) and path ahead (0.5, 0) & (1.0, 0) are FREE
    center_cell = obs.local_to_cell(0.0, 0.0)
    mid_cell = obs.local_to_cell(1.0, 0.0)
    hit_cell = obs.local_to_cell(1.5, 0.0)
    behind_wall_cell = obs.local_to_cell(2.5, 0.0)

    assert center_cell is not None and obs.cell_at(*center_cell) == CellState.FREE
    assert mid_cell is not None and obs.cell_at(*mid_cell) == CellState.FREE
    assert hit_cell is not None and obs.cell_at(*hit_cell) == CellState.OCCUPIED
    assert (
        behind_wall_cell is not None
        and obs.cell_at(*behind_wall_cell) == CellState.UNKNOWN
    )
    assert len(obs.obstacle_points) == 1
    assert obs.obstacle_points[0] == pytest.approx((1.5, 0.0))


def test_process_scan_no_hits_marks_free_space_along_beam_only() -> None:
    """A clear ray should mark FREE along its path and record no obstacles."""
    perception = EgocentricPerception(
        PerceptionConfig(grid_radius_m=2.0, resolution_m=0.5)
    )
    scan = RangeScan(
        beams=(RangeBeam(angle_offset=0.0, distance=2.0, hit=False),),
        max_range=2.0,
    )
    obs = perception.process_scan(scan)

    assert obs.min_obstacle_distance is None
    assert obs.obstacle_points == ()
    assert obs.count_cells(CellState.OCCUPIED) == 0
    assert obs.count_cells(CellState.FREE) > 1
    assert obs.count_cells(CellState.UNKNOWN) > 0


def test_process_scan_computes_front_clearance() -> None:
    """front_clearance should ignore obstacles outside the forward sector."""
    perception = EgocentricPerception()
    scan = RangeScan(
        beams=(
            RangeBeam(angle_offset=0.0, distance=2.0, hit=True),
            RangeBeam(angle_offset=math.pi / 2.0, distance=0.5, hit=True),
        ),
        max_range=4.0,
    )
    obs = perception.process_scan(scan)

    assert obs.min_obstacle_distance == pytest.approx(0.5)
    assert obs.front_clearance == pytest.approx(2.0)