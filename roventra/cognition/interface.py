"""Bridge connecting egocentric perception and hybrid memory to Qraezev (M4.2-M4.3)."""

from __future__ import annotations

from roventra.core.cognition import CognitiveInput
from roventra.core.memory import ActionRecord, EpisodeRecord, OutcomeRecord
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation
from roventra.core.sensors import RangeScan
from roventra.memory.hybrid import HybridMemory
from roventra.robotics.odometry import LocalOdometry
from roventra.robotics.perception import EgocentricPerception


class CognitiveBridge:
    """Connects Layer 2 perception/odometry and Layer 3 hybrid memory to Qraezev."""

    def __init__(
        self,
        perception: EgocentricPerception | None = None,
        odometry: LocalOdometry | None = None,
        memory: HybridMemory | None = None,
    ) -> None:
        self.perception: EgocentricPerception = perception or EgocentricPerception()
        self.odometry: LocalOdometry = odometry or LocalOdometry()
        self.memory: HybridMemory = memory or HybridMemory()

    def build_input(
        self,
        observation: LocalObservation,
        odometry: OdometryEstimate,
    ) -> CognitiveInput:
        """Update hybrid memory with observation/odometry and assemble CognitiveInput."""
        recognition = self.memory.observe(observation, odometry)
        context = self.memory.retrieve_context(observation)

        return CognitiveInput(
            observation=observation,
            odometry=odometry,
            current_place_id=context.current_place_id,
            is_new_place=not recognition.is_recognized,
            active_objective=context.active_objective,
            similar_episodes=context.similar_episodes,
            spatial_unknown_ratio=context.spatial_unknown_ratio,
            observation_freshness=context.observation_freshness,
            place_neighbors=context.place_neighbors,
        )

    def process_sensor_scan(
        self,
        scan: RangeScan,
        linear_speed: float = 0.0,
        angular_speed: float = 0.0,
        dt: float = 0.0,
        blocked: bool = False,
    ) -> CognitiveInput:
        """Convert a raw RangeScan and motion step into a CognitiveInput."""
        if dt > 0.0:
            odom_estimate = self.odometry.update(
                linear_speed=linear_speed,
                angular_speed=angular_speed,
                dt=dt,
                blocked=blocked,
                timestamp=scan.timestamp,
            )
        else:
            odom_estimate = self.odometry.estimate

        observation = self.perception.process_scan(scan)
        return self.build_input(observation, odom_estimate)

    def record_feedback(
        self,
        cognitive_input: CognitiveInput,
        action: ActionRecord,
        outcome: OutcomeRecord,
        confidence: float = 1.0,
    ) -> EpisodeRecord:
        """Store action-outcome feedback into working and episodic memory."""
        return self.memory.record_interaction(
            observation=cognitive_input.observation,
            odometry=cognitive_input.odometry,
            action=action,
            outcome=outcome,
            confidence=confidence,
        )

    def reset(self) -> None:
        """Reset odometry and all hybrid memory subsystems."""
        self.odometry.reset()
        self.memory.clear()