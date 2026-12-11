"""Unified Hybrid Memory coordinator with place recognition and freshness (M3.13-M3.16)."""

from __future__ import annotations

from dataclasses import dataclass
import math

from roventra.core.memory import (
    ActionRecord,
    EpisodeRecord,
    OutcomeRecord,
    PlaceNode,
    validate_confidence,
)
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation
from roventra.memory.episodic import (
    EpisodicMemory,
    EpisodicMemoryConfig,
    observation_similarity,
)
from roventra.memory.spatial import LocalSpatialMemory, LocalSpatialMemoryConfig
from roventra.memory.topological import TopologicalMemory
from roventra.memory.working import WorkingMemory, WorkingMemoryConfig


def observation_age(recorded_timestamp: float, current_time: float) -> float:
    """Return non-negative age of an observation in seconds."""
    return max(0.0, current_time - recorded_timestamp)


def compute_freshness(
    recorded_timestamp: float,
    current_time: float,
    half_life_s: float = 30.0,
) -> float:
    """Compute memory freshness in (0.0, 1.0] using exponential half-life decay."""
    if half_life_s <= 0.0:
        raise ValueError(f"half_life_s must be positive, got {half_life_s}.")
    age = observation_age(recorded_timestamp, current_time)
    return float(0.5 ** (age / half_life_s))


@dataclass(frozen=True)
class HybridMemoryConfig:
    """Configuration for place recognition thresholds and memory freshness."""

    recognition_threshold: float = 0.72
    freshness_half_life_s: float = 30.0

    def __post_init__(self) -> None:
        """Validate threshold and half-life parameters."""
        validate_confidence(self.recognition_threshold, "recognition_threshold")
        if self.freshness_half_life_s <= 0.0:
            raise ValueError(
                f"freshness_half_life_s must be positive, got {self.freshness_half_life_s}."
            )


@dataclass(frozen=True)
class PlaceRecognitionResult:
    """Result of matching a current observation against topological places."""

    place_id: str
    confidence: float
    is_recognized: bool
    observation_similarity: float
    pose_similarity: float


@dataclass(frozen=True)
class MemoryContext:
    """Snapshot of relevant hybrid memory retrieved for cognitive reasoning."""

    current_place_id: str | None
    active_objective: str
    similar_episodes: tuple[EpisodeRecord, ...]
    spatial_unknown_ratio: float
    observation_freshness: float
    place_neighbors: tuple[str, ...]


class HybridMemory:
    """Coordinates Working, Episodic, Local Spatial, and Topological memories."""

    def __init__(
        self,
        config: HybridMemoryConfig | None = None,
        working_config: WorkingMemoryConfig | None = None,
        episodic_config: EpisodicMemoryConfig | None = None,
        spatial_config: LocalSpatialMemoryConfig | None = None,
    ) -> None:
        self.config: HybridMemoryConfig = config or HybridMemoryConfig()
        self.working: WorkingMemory = WorkingMemory(working_config)
        self.episodic: EpisodicMemory = EpisodicMemory(episodic_config)
        self.spatial: LocalSpatialMemory = LocalSpatialMemory(spatial_config)
        self.topological: TopologicalMemory = TopologicalMemory()

    def _score_place_match(
        self,
        node: PlaceNode,
        observation: LocalObservation,
        odometry: OdometryEstimate,
    ) -> tuple[float, float, float]:
        """Compute (combined_confidence, obs_similarity, pose_similarity)."""
        obs_sim = observation_similarity(observation, node.representative_observation)
        dx = odometry.x - node.estimated_pose.x
        dy = odometry.y - node.estimated_pose.y
        dist = math.hypot(dx, dy)
        scale = 1.0 + odometry.position_uncertainty + node.estimated_pose.position_uncertainty
        pose_sim = 1.0 / (1.0 + dist / scale)
        combined = validate_confidence(
            min(1.0, 0.60 * obs_sim + 0.40 * pose_sim) * node.confidence
        )
        return (combined, obs_sim, pose_sim)

    def recognize_place(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate,
    ) -> PlaceRecognitionResult | None:
        """Find the best matching existing PlaceNode above threshold, or None."""
        places = self.topological.all_places()
        if not places:
            return None

        best_node: PlaceNode | None = None
        best_scores = (-1.0, 0.0, 0.0)
        for node in places:
            scores = self._score_place_match(node, observation, odometry)
            if scores[0] > best_scores[0]:
                best_scores = scores
                best_node = node

        if best_node is None or best_scores[0] < self.config.recognition_threshold:
            return None

        return PlaceRecognitionResult(
            place_id=best_node.place_id,
            confidence=best_scores[0],
            is_recognized=True,
            observation_similarity=best_scores[1],
            pose_similarity=best_scores[2],
        )

    def observe(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate,
    ) -> PlaceRecognitionResult:
        """Update spatial, topological, and working memories from a new observation."""
        prev_odom = self.working.current_odometry
        prev_place_id = self.working.current_place_id

        if prev_odom is not None:
            self.spatial.apply_motion(prev_odom, odometry)
        self.spatial.update_from_observation(observation)

        match = self.recognize_place(observation, odometry)
        if match is not None:
            self.topological.update_place_visit(
                match.place_id,
                timestamp=observation.timestamp,
                confidence=match.confidence,
            )
            result = match
        else:
            new_node = self.topological.add_place(
                observation=observation,
                estimated_pose=odometry,
                timestamp=observation.timestamp,
                confidence=1.0,
            )
            result = PlaceRecognitionResult(
                place_id=new_node.place_id,
                confidence=1.0,
                is_recognized=False,
                observation_similarity=1.0,
                pose_similarity=1.0,
            )

        if prev_place_id is not None and prev_place_id != result.place_id:
            dist = (
                math.hypot(odometry.x - prev_odom.x, odometry.y - prev_odom.y)
                if prev_odom is not None
                else 0.0
            )
            self.topological.connect_places(
                source_id=prev_place_id,
                target_id=result.place_id,
                estimated_distance=dist,
                timestamp=observation.timestamp,
                confidence=result.confidence,
            )

        self.working.update_observation(
            observation=observation,
            odometry=odometry,
            place_id=result.place_id,
        )
        return result

    def record_interaction(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate,
        action: ActionRecord,
        outcome: OutcomeRecord,
        confidence: float = 1.0,
    ) -> EpisodeRecord:
        """Record an action-outcome experience in working and episodic memory."""
        self.working.set_last_interaction(action, outcome)
        return self.episodic.record(
            observation=observation,
            odometry=odometry,
            action=action,
            outcome=outcome,
            timestamp=observation.timestamp,
            place_id=self.working.current_place_id,
            confidence=confidence,
        )

    def retrieve_context(
        self,
        observation: LocalObservation,
        action_name: str | None = None,
        current_time: float | None = None,
        top_k: int = 5,
    ) -> MemoryContext:
        """Retrieve relevant episodes, place neighbors, and freshness metadata."""
        now = observation.timestamp if current_time is None else current_time
        similar = self.episodic.retrieve_similar(
            observation=observation,
            action_name=action_name,
            top_k=top_k,
        )
        place_id = self.working.current_place_id
        neighbors = (
            self.topological.get_neighbors(place_id)
            if place_id is not None and self.topological.get_place(place_id) is not None
            else ()
        )
        freshness = compute_freshness(
            observation.timestamp,
            now,
            half_life_s=self.config.freshness_half_life_s,
        )
        return MemoryContext(
            current_place_id=place_id,
            active_objective=self.working.active_objective,
            similar_episodes=similar,
            spatial_unknown_ratio=self.spatial.unknown_ratio(),
            observation_freshness=freshness,
            place_neighbors=neighbors,
        )

    def clear(self) -> None:
        """Reset all four memory subsystems."""
        self.working.clear()
        self.episodic.clear()
        self.spatial.clear()
        self.topological.clear()