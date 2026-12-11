"""Egocentric perception processor converting RangeScan -> LocalObservation (M2.7-M2.10)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from roventra.core.perception import CellState, LocalObservation, LocalPoint
from roventra.core.sensors import RangeBeam, RangeScan


@dataclass(frozen=True)
class PerceptionConfig:
    """Configuration for robot-centred local grid perception."""

    grid_radius_m: float = 4.0
    resolution_m: float = 0.25
    front_sector_rad: float = math.pi / 3.0  # +/- 30 degrees around straight ahead

    def __post_init__(self) -> None:
        """Validate local perception grid parameters."""
        if self.grid_radius_m <= 0.0:
            raise ValueError(
                f"grid_radius_m must be positive, got {self.grid_radius_m}."
            )
        if self.resolution_m <= 0.0:
            raise ValueError(
                f"resolution_m must be positive, got {self.resolution_m}."
            )
        if self.front_sector_rad <= 0.0:
            raise ValueError(
                f"front_sector_rad must be positive, got {self.front_sector_rad}."
            )


def beam_to_local_point(beam: RangeBeam) -> LocalPoint:
    """Convert an egocentric RangeBeam into local (x, y) coordinates in meters."""
    return (
        beam.distance * math.cos(beam.angle_offset),
        beam.distance * math.sin(beam.angle_offset),
    )


class EgocentricPerception:
    """Builds robot-centred LocalObservations from RangeScans (no global info)."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        self.config: PerceptionConfig = config or PerceptionConfig()
        self._half_cells: int = max(
            1, round(self.config.grid_radius_m / self.config.resolution_m)
        )
        self._grid_size: int = 2 * self._half_cells + 1

    @property
    def grid_size(self) -> int:
        """Return the number of cells along one side of the local grid."""
        return self._grid_size

    def _local_to_cell(self, local_x: float, local_y: float) -> tuple[int, int] | None:
        """Convert local meters (robot at 0, 0) into (row, col) grid indices."""
        col = self._half_cells + round(local_x / self.config.resolution_m)
        row = self._half_cells + round(local_y / self.config.resolution_m)
        if 0 <= row < self._grid_size and 0 <= col < self._grid_size:
            return (row, col)
        return None

    def process_scan(self, scan: RangeScan) -> LocalObservation:
        """Convert a RangeScan into a robot-centred LocalObservation."""
        grid = np.full(
            (self._grid_size, self._grid_size),
            int(CellState.UNKNOWN),
            dtype=np.int8,
        )
        # The robot's own center cell is always free.
        grid[self._half_cells, self._half_cells] = int(CellState.FREE)

        step_m = self.config.resolution_m * 0.5
        obstacle_points: list[LocalPoint] = []
        hit_distances: list[float] = []
        front_half_angle = self.config.front_sector_rad / 2.0
        front_clearance = scan.max_range

        # Pass 1: Mark free space along every ray up to just before its endpoint.
        for beam in scan.beams:
            cos_a = math.cos(beam.angle_offset)
            sin_a = math.sin(beam.angle_offset)

            max_free_dist = (
                max(0.0, beam.distance - step_m) if beam.hit else beam.distance
            )
            dist = step_m
            while dist <= max_free_dist + 1e-9:
                cell = self._local_to_cell(dist * cos_a, dist * sin_a)
                if cell is not None:
                    grid[cell[0], cell[1]] = int(CellState.FREE)
                dist += step_m

            if abs(beam.angle_offset) <= front_half_angle:
                front_clearance = min(front_clearance, beam.distance)

        # Pass 2: Mark detected obstacle hit cells so they are never overwritten by FREE.
        for beam in scan.beams:
            if not beam.hit:
                continue
            hit_distances.append(beam.distance)
            local_pt = beam_to_local_point(beam)
            obstacle_points.append(local_pt)
            cell = self._local_to_cell(local_pt[0], local_pt[1])
            if cell is not None:
                grid[cell[0], cell[1]] = int(CellState.OCCUPIED)

        immutable_grid = tuple(tuple(int(v) for v in row) for row in grid)
        min_obstacle = min(hit_distances) if hit_distances else None

        return LocalObservation(
            timestamp=scan.timestamp,
            resolution_m=self.config.resolution_m,
            grid=immutable_grid,
            obstacle_points=tuple(obstacle_points),
            min_obstacle_distance=min_obstacle,
            front_clearance=front_clearance,
        )