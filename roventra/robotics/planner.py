"""Local exploration planner for short-horizon navigation and recovery (M6.1-M6.9)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

from roventra.core.cognition import CognitiveInput
from roventra.core.memory import ActionRecord
from roventra.core.odometry import OdometryEstimate, normalize_angle
from roventra.core.perception import LocalObservation
from roventra.core.sensors import RangeScan


@dataclass(frozen=True)
class ExplorationObjective:
    """Defines exploration mission goals and stopping criteria (M6.1)."""

    target_places: int = 5
    max_steps: int = 120
    dead_end_front_m: float = 0.85
    dead_end_side_m: float = 0.95

    def __post_init__(self) -> None:
        """Validate positive targets and thresholds."""
        if self.target_places <= 0 or self.max_steps <= 0:
            raise ValueError("target_places and max_steps must be positive.")
        if self.dead_end_front_m <= 0.0 or self.dead_end_side_m <= 0.0:
            raise ValueError("Dead-end clearance thresholds must be positive.")


def _sector_clearance(
    observation: LocalObservation,
    center_angle_rad: float,
    half_width_rad: float = math.pi / 4.0,
    default_open_m: float = 3.5,
) -> float:
    """Compute minimum obstacle distance in a local angular sector."""
    if abs(center_angle_rad) <= 1e-6 and half_width_rad >= math.pi / 6.0:
        return observation.front_clearance
    closest: float | None = None
    for ox, oy in observation.obstacle_points:
        angle = math.atan2(oy, ox)
        diff = (angle - center_angle_rad + math.pi) % (2.0 * math.pi) - math.pi
        if abs(diff) <= half_width_rad:
            dist = math.hypot(ox, oy)
            if closest is None or dist < closest:
                closest = dist
    return closest if closest is not None else default_open_m


class LocalExplorationPlanner:
    """Handles dead-end detection, revisit avoidance, and blocked-path recovery."""

    def __init__(self, objective: ExplorationObjective | None = None) -> None:
        self.objective: ExplorationObjective = objective or ExplorationObjective()
        self.dead_end_places: set[str] = set()
        self.place_visits: dict[str, int] = {}
        self._blocked_streak: int = 0
        self._steps_taken: int = 0
        self._escape_turn_dir: int | None = None
        self._escape_steps_remaining: int = 0
        self._recent_trail: deque[OdometryEstimate] = deque(maxlen=25)
        self._stationary_steps: int = 0
        self._ignored_rays: int = 0

    @property
    def ignored_rays(self) -> int:
        """Return number of peripheral hit rays currently relaxed due to being stuck."""
        return self._ignored_rays

    @property
    def steps_taken(self) -> int:
        """Return total exploration steps taken."""
        return self._steps_taken

    def is_mission_complete(self, discovered_places: int) -> bool:
        """Return True when target_places are discovered or max_steps reached."""
        return (
            discovered_places >= self.objective.target_places
            or self._steps_taken >= self.objective.max_steps
        )

    def detect_dead_end(self, observation: LocalObservation) -> bool:
        """Return True if front, left, and right directions are all tightly enclosed."""
        left_clear = _sector_clearance(observation, math.pi / 2.0)
        right_clear = _sector_clearance(observation, -math.pi / 2.0)
        ahead_clear = _sector_clearance(
            observation, 0.0, half_width_rad=math.pi / 12.0
        )
        return (
            ahead_clear < self.objective.dead_end_front_m
            and left_clear < self.objective.dead_end_side_m
            and right_clear < self.objective.dead_end_side_m
        )

    def filter_scan_for_stuck_recovery(self, scan: RangeScan) -> RangeScan:
        """Reduce beam count n by `ignored_rays` one-by-one (closest hits first) while stuck."""
        n = len(scan.beams)
        if self._ignored_rays <= 0 or n <= 1:
            return scan

        drop_count = min(self._ignored_rays, n - 1)
        # Drop closest hit beams first, then any remaining beams so beam count is literally n - drop_count.
        indices_by_priority = sorted(
            range(n),
            key=lambda i: (0 if scan.beams[i].hit else 1, scan.beams[i].distance),
        )
        to_drop = set(indices_by_priority[:drop_count])
        kept = tuple(b for i, b in enumerate(scan.beams) if i not in to_drop)
        return RangeScan(beams=kept, max_range=scan.max_range, timestamp=scan.timestamp)

    def record_step(
        self,
        cognitive_input: CognitiveInput,
        collided: bool,
        distance_moved: float = 0.0,
    ) -> bool:
        """Update visit counts, dead-end memory, blocked/stationary streaks."""
        self._steps_taken += 1
        self._blocked_streak = self._blocked_streak + 1 if collided else 0

        if distance_moved < 0.05:
            self._stationary_steps += 1
            if self._stationary_steps >= 2:
                self._ignored_rays += 1
        else:
            self._stationary_steps = 0
            self._ignored_rays = 0

        place_id = cognitive_input.current_place_id
        if place_id is not None:
            self.place_visits[place_id] = self.place_visits.get(place_id, 0) + 1

        odom = cognitive_input.odometry
        if not self._recent_trail or (
            math.hypot(
                odom.x - self._recent_trail[-1].x,
                odom.y - self._recent_trail[-1].y,
            )
            >= 0.25
        ):
            self._recent_trail.append(odom)

        is_dead_end = self.detect_dead_end(cognitive_input.observation)
        if is_dead_end and place_id is not None:
            self.dead_end_places.add(place_id)
        # Clear escape commitment ONLY when narrow ahead path opens up cleanly.
        ahead_clear = _sector_clearance(
            cognitive_input.observation, 0.0, half_width_rad=math.pi / 12.0
        )
        if ahead_clear >= 1.0 and not collided:
            self._escape_turn_dir = None
            self._escape_steps_remaining = 0

        return is_dead_end

    def select_recovery_action(self, observation: LocalObservation) -> ActionRecord:
        """Choose a safe recovery turn or reverse when blocked."""
        left_clear = _sector_clearance(observation, math.pi / 2.0)
        right_clear = _sector_clearance(observation, -math.pi / 2.0)
        if max(left_clear, right_clear) < 0.45 and observation.front_clearance < 0.45:
            return ActionRecord("move_backward", linear_speed=-0.6, angular_speed=0.0, duration=0.4)
        if left_clear >= right_clear:
            return ActionRecord("turn_left", linear_speed=0.0, angular_speed=1.8, duration=0.4)
        return ActionRecord("turn_right", linear_speed=0.0, angular_speed=-1.8, duration=0.4)

    def needs_recovery(self) -> bool:
        """Return True when consecutive collisions require active recovery."""
        return self._blocked_streak >= 2

    def ray_trail_intensity(
        self,
        odom: OdometryEstimate,
        angle_offset_rad: float,
        memory_range_m: float = 4.0,
        corridor_half_width_m: float = 0.55,
    ) -> float:
        """Sum path-faded intensities of 4m walked breadcrumbs overlapping a ray."""
        if len(self._recent_trail) < 3:
            return 0.0

        look_angle = normalize_angle(odom.theta + angle_offset_rad)
        rx = math.cos(look_angle)
        ry = math.sin(look_angle)
        total_intensity = 0.0

        # Accumulate arc-length backward along the walked path from the robot.
        path_dist = 0.0
        prev_x, prev_y = odom.x, odom.y
        trail = list(self._recent_trail)
        for idx in range(len(trail) - 1, -1, -1):
            crumb = trail[idx]
            path_dist += math.hypot(prev_x - crumb.x, prev_y - crumb.y)
            prev_x, prev_y = crumb.x, crumb.y
            if path_dist > memory_range_m:
                break
            if idx >= len(trail) - 2:
                continue

            dx = crumb.x - odom.x
            dy = crumb.y - odom.y
            proj = dx * rx + dy * ry
            if proj < 0.35 or proj > memory_range_m:
                continue
            perp = abs(dx * ry - dy * rx)
            if perp <= corridor_half_width_m:
                total_intensity += max(0.0, 1.0 - (path_dist / memory_range_m))

        return total_intensity

    def ray_overlaps_trail(
        self,
        odom: OdometryEstimate,
        angle_offset_rad: float,
        memory_range_m: float = 4.0,
        corridor_half_width_m: float = 0.55,
    ) -> float:
        """Alias returning summed overlapping trail intensity along the ray."""
        return self.ray_trail_intensity(
            odom,
            angle_offset_rad,
            memory_range_m=memory_range_m,
            corridor_half_width_m=corridor_half_width_m,
        )

    def trail_novelty_bias(
        self,
        odom: OdometryEstimate,
        angle_offset_rad: float,
        memory_range_m: float = 4.0,
    ) -> float:
        """Penalize rays overlapping the 4m trail; reward fresh non-overlapping rays."""
        if len(self._recent_trail) < 3:
            return 0.0

        intensity = self.ray_trail_intensity(
            odom, angle_offset_rad, memory_range_m=memory_range_m
        )
        if intensity > 0.0:
            return -0.50 * min(2.5, intensity)
        return 0.25

    def exploration_biases(self, cognitive_input: CognitiveInput) -> dict[str, float]:
        """Compute short-horizon exploration biases for candidate actions."""
        obs = cognitive_input.observation
        biases: dict[str, float] = {}

        ahead_clear = _sector_clearance(obs, 0.0, half_width_rad=math.pi / 12.0)
        left_clear = _sector_clearance(obs, math.pi / 2.0)
        right_clear = _sector_clearance(obs, -math.pi / 2.0)

        # If narrow straight-ahead corridor is open (>= 0.90m), release turn lock
        # and encourage steady corridor traversal (like a human walking down a hall).
        if ahead_clear >= 0.90 and obs.front_clearance >= 0.70:
            self._escape_turn_dir = None
            self._escape_steps_remaining = 0
            if ahead_clear >= 1.1:
                biases["move_forward"] = 0.45
        elif ahead_clear < 0.85 or obs.front_clearance < 0.70 or self._escape_turn_dir is not None:
            if self._escape_turn_dir is None:
                # Prefer open right branch first (systematic human maze heuristic),
                # unless left is significantly clearer.
                if right_clear >= 1.05 and left_clear < right_clear + 0.4:
                    self._escape_turn_dir = -1
                else:
                    self._escape_turn_dir = 1 if left_clear > right_clear else -1
                self._escape_steps_remaining = 1

            if self._escape_turn_dir > 0:
                biases["turn_left"] = 1.2
                biases["turn_left_arc"] = 0.5
                biases["turn_right"] = -1.2
                biases["turn_right_arc"] = -0.5
            else:
                biases["turn_right"] = 1.2
                biases["turn_right_arc"] = 0.5
                biases["turn_left"] = -1.2
                biases["turn_left_arc"] = -0.5

        # Discourage lingering in known dead ends or heavily revisited places:
        # if facing open space, boost forward motion to leave the spot;
        # if facing an obstacle, turn toward clearer space.
        place_id = cognitive_input.current_place_id
        visits = self.place_visits.get(place_id, 0) if place_id else 0
        if (place_id in self.dead_end_places) or visits >= 3:
            if ahead_clear >= 1.0 and obs.front_clearance >= 0.75:
                biases["move_forward"] = biases.get("move_forward", 0.0) + 0.55
            else:
                biases["move_forward"] = biases.get("move_forward", 0.0) - 0.25
                if left_clear >= right_clear:
                    biases["turn_left"] = biases.get("turn_left", 0.0) + 0.35
                else:
                    biases["turn_right"] = biases.get("turn_right", 0.0) + 0.35

        # Avoid rays overlapping the 4m trail when not in a dead end;
        # in a dead end, choose the open direction overlapping the LEAST total intensity.
        odom = cognitive_input.odometry
        if self._escape_turn_dir is None and not self.detect_dead_end(obs):
            biases["move_forward"] = biases.get("move_forward", 0.0) + self.trail_novelty_bias(
                odom, 0.0
            )
            biases["turn_left_arc"] = biases.get("turn_left_arc", 0.0) + self.trail_novelty_bias(
                odom, math.pi / 4.0
            )
            biases["turn_right_arc"] = biases.get("turn_right_arc", 0.0) + self.trail_novelty_bias(
                odom, -math.pi / 4.0
            )
        elif self.detect_dead_end(obs):
            left_intensity = self.ray_trail_intensity(odom, math.pi / 2.0)
            right_intensity = self.ray_trail_intensity(odom, -math.pi / 2.0)
            if left_intensity < right_intensity:
                biases["turn_left"] = biases.get("turn_left", 0.0) + 0.60
            elif right_intensity < left_intensity:
                biases["turn_right"] = biases.get("turn_right", 0.0) + 0.60

        return biases

    def reset(self) -> None:
        """Reset planner state for a new exploration mission."""
        self.dead_end_places.clear()
        self.place_visits.clear()
        self._blocked_streak = 0
        self._steps_taken = 0
        self._escape_turn_dir = None
        self._escape_steps_remaining = 0
        self._recent_trail.clear()
        self._stationary_steps = 0
        self._ignored_rays = 0
