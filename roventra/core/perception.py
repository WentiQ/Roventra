"""Shared egocentric local observation data structures (M2.8-M2.10)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

LocalPoint = tuple[float, float]


class CellState(IntEnum):
    """Occupancy state of a cell in the robot-centred local grid."""

    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 1


@dataclass(frozen=True)
class LocalObservation:
    """Robot-centred observation built solely from local sensor measurements."""

    timestamp: float
    resolution_m: float
    grid: tuple[tuple[int, ...], ...]
    obstacle_points: tuple[LocalPoint, ...]
    min_obstacle_distance: float | None
    front_clearance: float

    @property
    def grid_size(self) -> int:
        """Return the width/height of the square local grid in cells."""
        return len(self.grid)

    @property
    def center_index(self) -> int:
        """Return the (row, col) index where the robot sits at local (0, 0)."""
        return self.grid_size // 2

    def cell_at(self, row: int, col: int) -> CellState:
        """Return the CellState at (row, col)."""
        return CellState(self.grid[row][col])

    def local_to_cell(self, local_x: float, local_y: float) -> tuple[int, int] | None:
        """Map local (x, y) meters to (row, col), or None if outside the grid."""
        center = self.center_index
        col = center + round(local_x / self.resolution_m)
        row = center + round(local_y / self.resolution_m)
        if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
            return (row, col)
        return None

    def count_cells(self, state: CellState) -> int:
        """Count how many cells in the local grid match `state`."""
        target = int(state)
        return sum(cell == target for row in self.grid for cell in row)