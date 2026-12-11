"""Reactive and Memory-Enabled baseline agents for Phase 7 evaluation (M7.3-M7.4)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

from roventra.cognition.interface import CognitiveBridge
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.sensors import RangeSensor
from roventra.robotics.controller import MotionController
from roventra.robotics.perception import EgocentricPerception
from roventra.robotics.planner import (
    ExplorationObjective,
    LocalExplorationPlanner,
    _sector_clearance,
)

ExecuteMotionFn = Callable[[float, float, float], tuple[bool, float]]


@dataclass(frozen=True)
class BaselineStepReport:
    """Step summary produced by baseline agents."""

    step_index: int
    action: ActionRecord
    collided: bool
    distance_moved: float
    place_id: str | None


class ReactiveAgent:
    """Purely reactive baseline: uses only current sensor readings, no memory (M7.3)."""

    def __init__(
        self,
        sensor: RangeSensor,
        perception: EgocentricPerception | None = None,
        controller: MotionController | None = None,
    ) -> None:
        self.sensor: RangeSensor = sensor
        self.perception: EgocentricPerception = perception or EgocentricPerception()
        self.controller: MotionController = controller or MotionController()
        self._steps: int = 0

    def step_cycle(
        self,
        dt: float,
        timestamp: float,
        execute_motion: ExecuteMotionFn,
    ) -> BaselineStepReport:
        """React immediately to current scan without persistent memory."""
        scan = self.sensor.sense(timestamp=timestamp)
        obs = self.perception.process_scan(scan)

        if obs.front_clearance < 0.75:
            left_c = _sector_clearance(obs, math.pi / 2.0)
            right_c = _sector_clearance(obs, -math.pi / 2.0)
            if left_c >= right_c:
                action = ActionRecord("turn_left", linear_speed=0.0, angular_speed=1.5, duration=dt)
            else:
                action = ActionRecord("turn_right", linear_speed=0.0, angular_speed=-1.5, duration=dt)
        else:
            action = ActionRecord("move_forward", linear_speed=1.0, angular_speed=0.0, duration=dt)

        v, w = self.controller.to_velocity(action)
        collided, moved = execute_motion(v, w, dt)
        self._steps += 1
        return BaselineStepReport(
            step_index=self._steps,
            action=action,
            collided=collided,
            distance_moved=moved,
            place_id=None,
        )

    def run_mission(
        self,
        dt: float,
        execute_motion: ExecuteMotionFn,
        objective: ExplorationObjective | None = None,
    ) -> list[BaselineStepReport]:
        """Run reactive baseline for max_steps."""
        max_steps = (objective or ExplorationObjective()).max_steps
        reports: list[BaselineStepReport] = []
        t = 0.0
        for _ in range(max_steps):
            reports.append(self.step_cycle(dt=dt, timestamp=t, execute_motion=execute_motion))
            t += dt
        return reports

    def reset(self) -> None:
        """Reset step counter."""
        self._steps = 0


class MemoryEnabledAgent:
    """Memory-enabled baseline: uses HybridMemory & planner without Qraezev evolution (M7.4)."""

    def __init__(
        self,
        sensor: RangeSensor,
        bridge: CognitiveBridge | None = None,
        planner: LocalExplorationPlanner | None = None,
        controller: MotionController | None = None,
    ) -> None:
        self.sensor: RangeSensor = sensor
        self.bridge: CognitiveBridge = bridge or CognitiveBridge()
        self.planner: LocalExplorationPlanner = planner or LocalExplorationPlanner()
        self.controller: MotionController = controller or MotionController()
        self._last_linear: float = 0.0
        self._last_angular: float = 0.0
        self._last_blocked: bool = False

    def step_cycle(
        self,
        dt: float,
        timestamp: float,
        execute_motion: ExecuteMotionFn,
    ) -> BaselineStepReport:
        """Select action using current observation, memory, and planner (no Qraezev)."""
        scan = self.sensor.sense(timestamp=timestamp)
        cog_input = self.bridge.process_sensor_scan(
            scan,
            linear_speed=self._last_linear,
            angular_speed=self._last_angular,
            dt=dt if self.planner.steps_taken > 0 else 0.0,
            blocked=self._last_blocked,
        )

        obs = cog_input.observation
        if self.planner.needs_recovery():
            action = self.planner.select_recovery_action(obs)
        elif obs.front_clearance < 0.85 or cog_input.current_place_id in self.planner.dead_end_places:
            left_c = _sector_clearance(obs, math.pi / 2.0)
            right_c = _sector_clearance(obs, -math.pi / 2.0)
            if left_c >= right_c:
                action = ActionRecord("turn_left", linear_speed=0.0, angular_speed=1.5, duration=dt)
            else:
                action = ActionRecord("turn_right", linear_speed=0.0, angular_speed=-1.5, duration=dt)
        else:
            action = ActionRecord("move_forward", linear_speed=1.0, angular_speed=0.0, duration=dt)

        v, w = self.controller.to_velocity(action)
        collided, moved = execute_motion(v, w, dt)
        self._last_linear = v
        self._last_angular = w
        self._last_blocked = collided

        next_obs = self.bridge.perception.process_scan(
            self.sensor.sense(timestamp=timestamp + dt)
        )
        outcome = OutcomeRecord(
            collided=collided,
            distance_moved=moved,
            front_clearance_after=next_obs.front_clearance,
            progress_score=-0.5 if collided else moved,
        )
        self.bridge.record_feedback(cog_input, action, outcome)
        self.planner.record_step(cog_input, collided=collided)

        return BaselineStepReport(
            step_index=self.planner.steps_taken,
            action=action,
            collided=collided,
            distance_moved=moved,
            place_id=cog_input.current_place_id,
        )

    def run_mission(
        self,
        dt: float,
        execute_motion: ExecuteMotionFn,
        objective: ExplorationObjective | None = None,
    ) -> list[BaselineStepReport]:
        """Run memory-enabled baseline until mission completion."""
        if objective is not None:
            self.planner.objective = objective
        reports: list[BaselineStepReport] = []
        t = 0.0
        while not self.planner.is_mission_complete(
            self.bridge.memory.topological.node_count
        ):
            reports.append(self.step_cycle(dt=dt, timestamp=t, execute_motion=execute_motion))
            t += dt
        return reports

    def reset(self) -> None:
        """Reset memory, planner, and motion history."""
        self.bridge.reset()
        self.planner.reset()
        self._last_linear = 0.0
        self._last_angular = 0.0
        self._last_blocked = False
