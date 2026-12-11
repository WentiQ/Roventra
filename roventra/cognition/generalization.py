"""Relational situation abstraction and experience generalization for Qraezev."""

from __future__ import annotations

from dataclasses import dataclass
import math

from roventra.core.memory import OutcomeRecord
from roventra.core.odometry import normalize_angle
from roventra.core.perception import LocalObservation


@dataclass(frozen=True)
class SituationPattern:
    """Qualitative egocentric abstraction of a local situation for generalization."""

    front_state: str
    left_state: str
    right_state: str
    clearance_relation: str


@dataclass
class GeneralizedStats:
    """Accumulated experience statistics for (SituationPattern, action_name)."""

    success_weight: float = 0.0
    failure_weight: float = 0.0
    total_progress: float = 0.0
    count: int = 0

    @property
    def score(self) -> float:
        """Compute generalized preference score in [-1.0, 1.0]."""
        total_w = self.success_weight + self.failure_weight
        if total_w <= 0.0:
            return 0.0
        net = (self.success_weight - self.failure_weight) / total_w
        maturity = min(1.0, self.count / 3.0)
        return max(-1.0, min(1.0, net * maturity))


def _sector_min(
    observation: LocalObservation,
    center_angle_rad: float,
    half_width_rad: float = math.pi / 4.0,
    default_open_m: float = 3.5,
) -> float:
    """Return closest obstacle distance in a local angular sector."""
    if abs(center_angle_rad) <= 1e-6 and half_width_rad >= math.pi / 6.0:
        return observation.front_clearance
    closest: float | None = None
    for ox, oy in observation.obstacle_points:
        angle = math.atan2(oy, ox)
        if abs(normalize_angle(angle - center_angle_rad)) <= half_width_rad:
            dist = math.hypot(ox, oy)
            if closest is None or dist < closest:
                closest = dist
    return closest if closest is not None else default_open_m


def extract_situation_pattern(observation: LocalObservation) -> SituationPattern:
    """Convert raw sensor observation into a qualitative relational pattern."""
    ahead = _sector_min(observation, 0.0, half_width_rad=math.pi / 12.0)
    left = _sector_min(observation, math.pi / 2.0)
    right = _sector_min(observation, -math.pi / 2.0)

    if ahead < 0.75:
        front_state = "blocked"
    elif ahead < 1.35:
        front_state = "narrow"
    else:
        front_state = "open"

    left_state = "blocked" if left < 0.85 else "open"
    right_state = "blocked" if right < 0.85 else "open"

    if left > right + 0.25:
        relation = "left_clearer"
    elif right > left + 0.25:
        relation = "right_clearer"
    else:
        relation = "balanced"

    return SituationPattern(
        front_state=front_state,
        left_state=left_state,
        right_state=right_state,
        clearance_relation=relation,
    )


def pattern_similarity(a: SituationPattern, b: SituationPattern) -> float:
    """Compute relational similarity in [0.0, 1.0] between two SituationPatterns."""
    matches = (
        int(a.front_state == b.front_state) * 0.35
        + int(a.left_state == b.left_state) * 0.20
        + int(a.right_state == b.right_state) * 0.20
        + int(a.clearance_relation == b.clearance_relation) * 0.25
    )
    return matches


class ExperienceGeneralizer:
    """Learns and transfers generalized situation-action knowledge across problems."""

    def __init__(self, teacher_weight: float = 2.0) -> None:
        if teacher_weight <= 0.0:
            raise ValueError("teacher_weight must be positive.")
        self.teacher_weight: float = teacher_weight
        self._knowledge: dict[SituationPattern, dict[str, GeneralizedStats]] = {}

    @property
    def pattern_count(self) -> int:
        """Return number of distinct qualitative situation patterns learned."""
        return len(self._knowledge)

    def record_experience(
        self,
        observation: LocalObservation,
        action_name: str,
        outcome: OutcomeRecord,
        is_human_demo: bool = False,
    ) -> SituationPattern:
        """Record an autonomous or human-demonstrated experience under its situation pattern."""
        pattern = extract_situation_pattern(observation)
        actions_map = self._knowledge.setdefault(pattern, {})
        stats = actions_map.setdefault(action_name, GeneralizedStats())

        weight = self.teacher_weight if is_human_demo else 1.0
        succeeded = (not outcome.collided) and (outcome.progress_score > 0.0)
        if succeeded:
            stats.success_weight += weight
        else:
            stats.failure_weight += weight
        stats.total_progress += outcome.progress_score
        stats.count += 1
        return pattern

    def generalized_biases(
        self,
        observation: LocalObservation,
        min_similarity: float = 0.60,
        scale: float = 0.75,
    ) -> dict[str, float]:
        """Compute action preference biases by generalizing across related experiences."""
        if not self._knowledge:
            return {}

        query = extract_situation_pattern(observation)
        weighted_scores: dict[str, float] = {}
        weight_sums: dict[str, float] = {}

        for stored_pattern, actions_map in self._knowledge.items():
            sim = pattern_similarity(query, stored_pattern)
            if sim < min_similarity:
                continue
            for action_name, stats in actions_map.items():
                weighted_scores[action_name] = (
                    weighted_scores.get(action_name, 0.0) + sim * stats.score
                )
                weight_sums[action_name] = weight_sums.get(action_name, 0.0) + sim

        return {
            action_name: scale * (weighted_scores[action_name] / weight_sums[action_name])
            for action_name in weighted_scores
            if weight_sums[action_name] > 0.0
        }

    def clear(self) -> None:
        """Clear all generalized situation-action knowledge."""
        self._knowledge.clear()
