"""Robot-centred local spatial memory with motion updates (M3.7-M3.9)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import CellState, LocalObservation


@dataclass(frozen=True)
class LocalSpatialMemoryConfig:
    """Configuration for the robot-centred local spatial grid."""

    radius_m: float = 5.0
    resolution_m: float = 0.25
    motion_confidence_decay: float = 0.95

    def __post_init__(self) -> None:
        """Validate spatial grid geometry and decay factor."""
        if self.radius_m <= 0.0:
            raise ValueError(f"radius_m must be positive, got {self.radius_m}.")
        if self.resolution_m <= 0.0:
            raise ValueError(f"resolution_m must be positive, got {self.resolution_m}.")
        if not (0.0 < self.motion_confidence_decay <= 1.0):
            raise ValueError(
                "motion_confidence_decay must be in (0.0, 1.0], "
                f"got {self.motion_confidence_decay}."
            )


class LocalSpatialMemory:
    """Maintains nearby obstacle and free-space geometry around the robot."""

    def __init__(self, config: LocalSpatialMemoryConfig | None = None) -> None:
        self.config: LocalSpatialMemoryConfig = config or LocalSpatialMemoryConfig()
        self._half_cells: int = max(
            1, round(self.config.radius_m / self.config.resolution_m)
        )
        self._grid_size: int = 2 * self._half_cells + 1
        self._grid = np.full(
            (self._grid_size, self._grid_size), int(CellState.UNKNOWN), dtype=np.int8
        )
        self._confidence = np.zeros(
            (self._grid_size, self._grid_size), dtype=np.float64
        )
        self._last_updated = np.full(
            (self._grid_size, self._grid_size), -1.0, dtype=np.float64
        )

    @property
    def grid_size(self) -> int:
        """Return the width/height of the square spatial memory grid in cells."""
        return self._grid_size

    @property
    def center_index(self) -> int:
        """Return the center index corresponding to local (0, 0)."""
        return self._half_cells

    def _local_to_cell(self, local_x: float, local_y: float) -> tuple[int, int] | None:
        """Convert local meters to (row, col), or None if out of range."""
        col = self._half_cells + round(local_x / self.config.resolution_m)
        row = self._half_cells + round(local_y / self.config.resolution_m)
        if 0 <= row < self._grid_size and 0 <= col < self._grid_size:
            return (row, col)
        return None

    def _cell_to_local(self, row: int, col: int) -> tuple[float, float]:
        """Convert (row, col) indices to local (x, y) meters."""
        local_x = (col - self._half_cells) * self.config.resolution_m
        local_y = (row - self._half_cells) * self.config.resolution_m
        return (local_x, local_y)

    def state_at_local(self, local_x: float, local_y: float) -> CellState:
        """Return remembered CellState at local (x, y) meters."""
        cell = self._local_to_cell(local_x, local_y)
        if cell is None:
            return CellState.UNKNOWN
        return CellState(int(self._grid[cell[0], cell[1]]))

    def confidence_at_local(self, local_x: float, local_y: float) -> float:
        """Return confidence in [0.0, 1.0] at local (x, y) meters."""
        cell = self._local_to_cell(local_x, local_y)
        if cell is None:
            return 0.0
        return float(self._confidence[cell[0], cell[1]])

    def count_cells(self, state: CellState) -> int:
        """Count how many cells currently hold `state`."""
        return int(np.sum(self._grid == int(state)))

    def unknown_ratio(self) -> float:
        """Return the fraction of cells in local spatial memory that are UNKNOWN."""
        total = self._grid_size * self._grid_size
        return self.count_cells(CellState.UNKNOWN) / total

    def update_from_observation(self, observation: LocalObservation) -> None:
        """Integrate a new LocalObservation into local spatial memory."""
        obs_center = observation.center_index
        for r in range(observation.grid_size):
            for c in range(observation.grid_size):
                cell_state = observation.cell_at(r, c)
                if cell_state == CellState.UNKNOWN:
                    continue
                local_x = (c - obs_center) * observation.resolution_m
                local_y = (r - obs_center) * observation.resolution_m
                target = self._local_to_cell(local_x, local_y)
                if target is None:
                    continue
                tr, tc = target
                self._grid[tr, tc] = int(cell_state)
                self._confidence[tr, tc] = 1.0
                self._last_updated[tr, tc] = observation.timestamp

    def apply_motion(
        self,
        previous_odom: OdometryEstimate,
        current_odom: OdometryEstimate,
    ) -> None:
        """Shift and rotate remembered local cells after robot movement."""
        dx_odom = current_odom.x - previous_odom.x
        dy_odom = current_odom.y - previous_odom.y

        cos_prev = math.cos(previous_odom.theta)
        sin_prev = math.sin(previous_odom.theta)
        cos_curr = math.cos(current_odom.theta)
        sin_curr = math.sin(current_odom.theta)

        new_grid = np.full_like(self._grid, int(CellState.UNKNOWN))
        new_conf = np.zeros_like(self._confidence)
        new_time = np.full_like(self._last_updated, -1.0)

        for r in range(self._grid_size):
            for c in range(self._grid_size):
                state = int(self._grid[r, c])
                if state == int(CellState.UNKNOWN):
                    continue

                x_old, y_old = self._cell_to_local(r, c)
                x_rel = x_old * cos_prev - y_old * sin_prev - dx_odom
                y_rel = x_old * sin_prev + y_old * cos_prev - dy_odom

                x_new = x_rel * cos_curr + y_rel * sin_curr
                y_new = -x_rel * sin_curr + y_rel * cos_curr

                target = self._local_to_cell(x_new, y_new)
                if target is None:
                    continue
                tr, tc = target
                decayed_conf = float(self._confidence[r, c]) * self.config.motion_confidence_decay
                if decayed_conf >= new_conf[tr, tc]:
                    new_grid[tr, tc] = state
                    new_conf[tr, tc] = decayed_conf
                    new_time[tr, tc] = self._last_updated[r, c]

        self._grid = new_grid
        self._confidence = new_conf
        self._last_updated = new_time

    def clear(self) -> None:
        """Reset all cells back to UNKNOWN with zero confidence."""
        self._grid.fill(int(CellState.UNKNOWN))
        self._confidence.fill(0.0)
        self._last_updated.fill(-1.0)