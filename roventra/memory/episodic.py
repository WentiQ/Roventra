"""Episodic memory for recording and retrieving past experiences (M3.4-M3.6)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from roventra.core.memory import (
    ActionRecord,
    EpisodeRecord,
    OutcomeRecord,
    validate_confidence,
)
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import CellState, LocalObservation


@dataclass(frozen=True)
class EpisodicMemoryConfig:
    """Configuration for bounded episodic memory storage."""

    max_episodes: int = 1000

    def __post_init__(self) -> None:
        """Validate positive episode capacity."""
        if self.max_episodes <= 0:
            raise ValueError(
                f"max_episodes must be positive, got {self.max_episodes}."
            )


def observation_similarity(
    obs_a: LocalObservation, obs_b: LocalObservation
) -> float:
    """Compute similarity in [0.0, 1.0] between two local observations."""
    total_a = max(1, obs_a.grid_size * obs_a.grid_size)
    total_b = max(1, obs_b.grid_size * obs_b.grid_size)

    occ_ratio_a = obs_a.count_cells(CellState.OCCUPIED) / total_a
    occ_ratio_b = obs_b.count_cells(CellState.OCCUPIED) / total_b
    free_ratio_a = obs_a.count_cells(CellState.FREE) / total_a
    free_ratio_b = obs_b.count_cells(CellState.FREE) / total_b

    clearance_diff = abs(obs_a.front_clearance - obs_b.front_clearance)
    clearance_sim = 1.0 / (1.0 + clearance_diff)

    min_a = obs_a.min_obstacle_distance
    min_b = obs_b.min_obstacle_distance
    if min_a is None and min_b is None:
        min_dist_sim = 1.0
    elif min_a is None or min_b is None:
        min_dist_sim = 0.25
    else:
        min_dist_sim = 1.0 / (1.0 + abs(min_a - min_b))

    occ_sim = 1.0 - abs(occ_ratio_a - occ_ratio_b)
    free_sim = 1.0 - abs(free_ratio_a - free_ratio_b)

    score = 0.40 * clearance_sim + 0.25 * min_dist_sim + 0.20 * occ_sim + 0.15 * free_sim
    return max(0.0, min(1.0, score))


class EpisodicMemory:
    """Stores and retrieves (observation, action, outcome) experience episodes."""

    def __init__(self, config: EpisodicMemoryConfig | None = None) -> None:
        self.config: EpisodicMemoryConfig = config or EpisodicMemoryConfig()
        self._episodes: deque[EpisodeRecord] = deque(maxlen=self.config.max_episodes)
        self._next_id: int = 1

    def __len__(self) -> int:
        return len(self._episodes)

    @property
    def all_episodes(self) -> tuple[EpisodeRecord, ...]:
        """Return all stored episodes from oldest to newest."""
        return tuple(self._episodes)

    def record(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate,
        action: ActionRecord,
        outcome: OutcomeRecord,
        timestamp: float | None = None,
        place_id: str | None = None,
        confidence: float = 1.0,
    ) -> EpisodeRecord:
        """Create and store a new EpisodeRecord."""
        episode = EpisodeRecord(
            episode_id=f"ep-{self._next_id:06d}",
            timestamp=observation.timestamp if timestamp is None else timestamp,
            observation=observation,
            odometry=odometry,
            action=action,
            outcome=outcome,
            place_id=place_id,
            confidence=confidence,
        )
        self._next_id += 1
        self._episodes.append(episode)
        return episode

    def get_recent(self, limit: int = 10) -> tuple[EpisodeRecord, ...]:
        """Return up to `limit` most recent episodes (newest first)."""
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}.")
        return tuple(reversed(self._episodes))[:limit]

    def retrieve_by_action(
        self, action_name: str, limit: int | None = None
    ) -> tuple[EpisodeRecord, ...]:
        """Return episodes matching `action_name` (newest first)."""
        matches = [
            ep for ep in reversed(self._episodes) if ep.action.action_name == action_name
        ]
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"limit must be positive, got {limit}.")
            matches = matches[:limit]
        return tuple(matches)

    def retrieve_by_place(self, place_id: str) -> tuple[EpisodeRecord, ...]:
        """Return episodes recorded at `place_id` (newest first)."""
        return tuple(
            ep for ep in reversed(self._episodes) if ep.place_id == place_id
        )

    def retrieve_similar(
        self,
        observation: LocalObservation,
        action_name: str | None = None,
        top_k: int = 5,
    ) -> tuple[EpisodeRecord, ...]:
        """Return top-k episodes most similar to `observation`."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        candidates = (
            ep
            for ep in self._episodes
            if action_name is None or ep.action.action_name == action_name
        )
        scored = [
            (
                observation_similarity(observation, ep.observation) * ep.confidence,
                ep.timestamp,
                ep,
            )
            for ep in candidates
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return tuple(item[2] for item in scored[:top_k])

    def update_confidence(self, episode_id: str, new_confidence: float) -> bool:
        """Update the confidence of an existing episode; return True if found."""
        validated = validate_confidence(new_confidence)
        for idx, ep in enumerate(self._episodes):
            if ep.episode_id == episode_id:
                self._episodes[idx] = replace(ep, confidence=validated)
                return True
        return False

    def clear(self) -> None:
        """Remove all stored episodes and reset ID counter."""
        self._episodes.clear()
        self._next_id = 1