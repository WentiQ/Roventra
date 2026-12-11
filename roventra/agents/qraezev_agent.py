"""Autonomous Qraezev exploration agent with THINKING, ML Brain Recovery, and Fallback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

from roventra.cognition.failure_memory import (
    FailureSignature,
    classify_action_name,
    extract_failure_signature,
)
from roventra.cognition.interface import CognitiveBridge
from roventra.cognition.qraezev import QraezevBrain
from roventra.core.cognition import CognitiveDecision
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.sensors import RangeSensor
from roventra.robotics.controller import MotionController
from roventra.robotics.planner import ExplorationObjective, LocalExplorationPlanner

ExecuteMotionFn = Callable[[float, float, float], tuple[bool, float]]


@dataclass(frozen=True)
class AgentStepReport:
    """Summary of one observe-decide-act-learn cycle."""

    step_index: int
    action: ActionRecord
    collided: bool
    distance_moved: float
    place_id: str | None
    dead_end_detected: bool
    mission_complete: bool
    decision: CognitiveDecision
    agent_state: str = "EXPLORING"


class QraezevAgent:
    """Autonomous agent with genuine stuck detection, THINKING pause, ML DAG brain, and fallback."""

    def __init__(
        self,
        sensor: RangeSensor,
        bridge: CognitiveBridge | None = None,
        brain: QraezevBrain | None = None,
        planner: LocalExplorationPlanner | None = None,
        controller: MotionController | None = None,
        thinking_ticks: int = 1,
    ) -> None:
        self.sensor: RangeSensor = sensor
        self.bridge: CognitiveBridge = bridge or CognitiveBridge()
        self.brain: QraezevBrain = brain or QraezevBrain()
        self.planner: LocalExplorationPlanner = planner or LocalExplorationPlanner()
        self.controller: MotionController = controller or MotionController()
        self.thinking_ticks: int = max(1, thinking_ticks)

        self._last_linear: float = 0.0
        self._last_angular: float = 0.0
        self._last_blocked: bool = False
        self._last_action_name: str = "move_forward"

        # State machine: EXPLORING -> THINKING -> APPLYING_BRAIN -> FALLBACK_ESCAPE
        self.state: str = "EXPLORING"
        self._anchor_pos: tuple[float, float] | None = None
        self._same_pos_steps: int = 0
        self._collision_streak: int = 0

        self._active_failure: FailureSignature | None = None
        self._failure_anchor: tuple[float, float] | None = None
        self._thinking_remaining: int = 0
        self._brain_action: ActionRecord | None = None
        self._brain_helpers: tuple[str, ...] = ()
        self._brain_try_remaining: int = 0
        self._fallback_action: ActionRecord | None = None
        self._human_rescue_action: ActionRecord | None = None
        self._last_saved_pos: tuple[float, float] | None = None

    def _detect_genuine_stuck(
        self, odom_x: float, odom_y: float, collided: bool
    ) -> bool:
        """Distinguish genuine stuck failure from normal intentional stops."""
        if self._anchor_pos is None:
            self._anchor_pos = (odom_x, odom_y)
            return False

        dist_from_anchor = math.hypot(
            odom_x - self._anchor_pos[0], odom_y - self._anchor_pos[1]
        )
        if dist_from_anchor >= 0.25:
            self._anchor_pos = (odom_x, odom_y)
            self._same_pos_steps = 0
            self._collision_streak = 0
            return False

        self._same_pos_steps += 1
        self._collision_streak = self._collision_streak + 1 if collided else 0
        return self._same_pos_steps >= 5 or self._collision_streak >= 2

    def _clear_failure_state(self, odom_x: float, odom_y: float) -> None:
        """Return to EXPLORING state after a failure is solved."""
        self.state = "EXPLORING"
        self._active_failure = None
        self._failure_anchor = None
        self._brain_action = None
        self._brain_helpers = ()
        self._brain_try_remaining = 0
        self._fallback_action = None
        self._human_rescue_action = None
        self._last_saved_pos = (odom_x, odom_y)
        self._anchor_pos = (odom_x, odom_y)
        self._same_pos_steps = 0
        self._collision_streak = 0

    def step_cycle(
        self,
        dt: float,
        timestamp: float,
        execute_motion: ExecuteMotionFn,
    ) -> AgentStepReport:
        """Run one Observe -> (Think / Brain / Fallback / Explore) -> Act -> Learn step."""
        raw_scan = self.sensor.sense(timestamp=timestamp)
        scan = (
            self.planner.filter_scan_for_stuck_recovery(raw_scan)
            if self.state == "FALLBACK_ESCAPE"
            else raw_scan
        )
        cog_input = self.bridge.process_sensor_scan(
            scan,
            linear_speed=self._last_linear,
            angular_speed=self._last_angular,
            dt=dt if self.planner.steps_taken > 0 else 0.0,
            blocked=self._last_blocked,
        )
        odom = cog_input.odometry

        # 1. THINKING state: stand completely still (no rotating or moving!) while consulting brain.
        if self.state == "THINKING":
            stop_action = ActionRecord("thinking_pause", linear_speed=0.0, angular_speed=0.0, duration=dt)
            curiosity_sig = self.brain.curiosity.evaluate(cog_input)
            questions = self.brain.questioning.generate_questions(cog_input, curiosity_sig)
            pred = self.brain.imagination.predict_outcome(cog_input, stop_action)
            decision = CognitiveDecision(
                selected_action=stop_action,
                expected_outcome=pred,
                curiosity=curiosity_sig,
                questions=questions,
                candidates_evaluated=(pred,),
            )
            execute_motion(0.0, 0.0, dt)
            self._last_linear = 0.0
            self._last_angular = 0.0
            self._last_blocked = False
            self._thinking_remaining -= 1

            if self._thinking_remaining <= 0 and self._active_failure is not None:
                gen = self.brain.failure_memory.generalize_solution_ml(
                    self._active_failure, top_k=5, step_duration=dt
                )
                if gen is not None:
                    self._brain_action, self._brain_helpers = gen
                    self._brain_try_remaining = 5
                    self.state = "APPLYING_BRAIN"
                else:
                    self.state = "FALLBACK_ESCAPE"

            return AgentStepReport(
                step_index=self.planner.steps_taken,
                action=stop_action,
                collided=False,
                distance_moved=0.0,
                place_id=cog_input.current_place_id,
                dead_end_detected=False,
                mission_complete=False,
                decision=decision,
                agent_state="THINKING",
            )

        # 2. Choose action according to current state (APPLYING_BRAIN / FALLBACK_ESCAPE / EXPLORING)
        step_state = self.state
        if self.state == "APPLYING_BRAIN" and self._brain_action is not None:
            action = self._brain_action
            curiosity_sig = self.brain.curiosity.evaluate(cog_input)
            questions = self.brain.questioning.generate_questions(cog_input, curiosity_sig)
            pred = self.brain.imagination.predict_outcome(cog_input, action)
            decision = CognitiveDecision(
                selected_action=action,
                expected_outcome=pred,
                curiosity=curiosity_sig,
                questions=questions,
                candidates_evaluated=(pred,),
            )
        elif self.state == "FALLBACK_ESCAPE":
            if cog_input.observation.front_clearance >= 0.70:
                action = ActionRecord(
                    "move_forward", linear_speed=1.0, angular_speed=0.0, duration=dt
                )
            else:
                action = self.planner.select_recovery_action(cog_input.observation)
            if self._fallback_action is None:
                self._fallback_action = action
            curiosity_sig = self.brain.curiosity.evaluate(cog_input)
            questions = self.brain.questioning.generate_questions(cog_input, curiosity_sig)
            pred = self.brain.imagination.predict_outcome(cog_input, action)
            decision = CognitiveDecision(
                selected_action=action,
                expected_outcome=pred,
                curiosity=curiosity_sig,
                questions=questions,
                candidates_evaluated=(pred,),
            )
        else:
            planner_biases = self.planner.exploration_biases(cog_input)
            saved_prefs = dict(self.brain.evolution.action_preferences)
            for name, bias in planner_biases.items():
                self.brain.evolution.action_preferences[name] = (
                    saved_prefs.get(name, 0.0) + bias
                )
            decision = self.brain.step(cog_input)
            self.brain.evolution.action_preferences = saved_prefs
            action = decision.selected_action

        linear, angular = self.controller.to_velocity(action)
        collided, moved = execute_motion(linear, angular, dt)
        self._last_linear = linear
        self._last_angular = angular
        self._last_blocked = collided
        self._last_action_name = action.action_name

        next_scan = self.sensor.sense(timestamp=timestamp + dt)
        next_obs = self.bridge.perception.process_scan(next_scan)
        progress = -0.6 if collided else (moved if moved > 0.0 else 0.15)
        actual_outcome = OutcomeRecord(
            collided=collided,
            distance_moved=moved,
            front_clearance_after=next_obs.front_clearance,
            progress_score=progress,
        )

        self.bridge.record_feedback(cog_input, action, actual_outcome)
        is_dead_end = self.planner.record_step(
            cog_input, collided=collided, distance_moved=moved
        )

        # 3. Evaluate failure resolution or detect new genuine stuck failure.
        # Compute post-step egocentric position so a failure is ONLY marked solved
        # when the robot physically moves away (>= 0.35 m) from the stuck anchor.
        move_sign = -1.0 if linear < 0.0 else 1.0
        cur_x = odom.x + move_sign * moved * math.cos(odom.theta)
        cur_y = odom.y + move_sign * moved * math.sin(odom.theta)
        escaped_dist = (
            math.hypot(cur_x - self._failure_anchor[0], cur_y - self._failure_anchor[1])
            if self._failure_anchor is not None
            else 0.0
        )

        if self.state == "APPLYING_BRAIN":
            self._brain_try_remaining -= 1
            if (not collided) and escaped_dist >= 0.35:
                # Solved by Brain's ML generalized solution -> save ONCE & connect pairwise DAG edges!
                if self._active_failure is not None and self._brain_action is not None:
                    self.brain.failure_memory.record_solved_failure(
                        failure=self._active_failure,
                        solution_action=self._brain_action,
                        outcome=actual_outcome,
                        source="brain",
                        helper_node_ids=self._brain_helpers,
                        timestamp=timestamp,
                    )
                self._clear_failure_state(cur_x, cur_y)
            elif self._brain_try_remaining <= 0 or collided:
                # Brain generalized solution did not solve it -> switch to pre-programmed fallback
                # for the SAME failure (do NOT save a duplicate node).
                self.state = "FALLBACK_ESCAPE"

        elif self.state == "FALLBACK_ESCAPE":
            if (not collided) and escaped_dist >= 0.35:
                # Solved on its own via pre-programmed logic -> save ONCE (no brain helper edges).
                if self._active_failure is not None and self._fallback_action is not None:
                    self.brain.failure_memory.record_solved_failure(
                        failure=self._active_failure,
                        solution_action=self._fallback_action,
                        outcome=actual_outcome,
                        source="preprogrammed",
                        helper_node_ids=(),
                        timestamp=timestamp,
                    )
                self._clear_failure_state(cur_x, cur_y)

        else:
            # EXPLORING: only trigger failure if genuinely stuck at same position (not normal stop).
            if self._detect_genuine_stuck(cur_x, cur_y, collided):
                self._active_failure = extract_failure_signature(
                    cog_input.observation, self._last_action_name
                )
                self._failure_anchor = (cur_x, cur_y)
                self._thinking_remaining = self.thinking_ticks
                self.state = "THINKING"

        complete = self.planner.is_mission_complete(
            self.bridge.memory.topological.node_count
        )

        return AgentStepReport(
            step_index=self.planner.steps_taken,
            action=action,
            collided=collided,
            distance_moved=moved,
            place_id=cog_input.current_place_id,
            dead_end_detected=is_dead_end,
            mission_complete=complete,
            decision=decision,
            agent_state=step_state,
        )

    def teach_step(
        self,
        dt: float,
        timestamp: float,
        linear_speed: float,
        angular_speed: float,
        execute_motion: ExecuteMotionFn,
    ) -> AgentStepReport:
        """Execute human intervention; if solving a failure, save human solution (no helper edges)."""
        scan = self.sensor.sense(timestamp=timestamp)
        cog_input = self.bridge.process_sensor_scan(
            scan,
            linear_speed=self._last_linear,
            angular_speed=self._last_angular,
            dt=dt if self.planner.steps_taken > 0 else 0.0,
            blocked=self._last_blocked,
        )
        odom = cog_input.odometry

        name = classify_action_name(linear_speed, angular_speed)
        action = ActionRecord(
            action_name=name,
            linear_speed=linear_speed,
            angular_speed=angular_speed,
            duration=dt,
        )
        curiosity_signal = self.brain.curiosity.evaluate(cog_input)
        questions = self.brain.questioning.generate_questions(cog_input, curiosity_signal)
        predicted = self.brain.imagination.predict_outcome(cog_input, action)
        decision = CognitiveDecision(
            selected_action=action,
            expected_outcome=predicted,
            curiosity=curiosity_signal,
            questions=questions,
            candidates_evaluated=(predicted,),
        )

        v, w = self.controller.to_velocity(action)
        collided, moved = execute_motion(v, w, dt)
        self._last_linear = v
        self._last_angular = w
        self._last_blocked = collided
        self._last_action_name = name

        next_obs = self.bridge.perception.process_scan(
            self.sensor.sense(timestamp=timestamp + dt)
        )
        progress = -0.6 if collided else (moved if moved > 0.0 else 0.25)
        actual_outcome = OutcomeRecord(
            collided=collided,
            distance_moved=moved,
            front_clearance_after=next_obs.front_clearance,
            progress_score=progress,
        )

        self.bridge.record_feedback(cog_input, action, actual_outcome, confidence=1.0)
        is_dead_end = self.planner.record_step(
            cog_input, collided=collided, distance_moved=moved
        )

        # Save human solution ONCE per continuous stuck failure (never spam per held frame).
        move_sign = -1.0 if v < 0.0 else 1.0
        cur_x = odom.x + move_sign * moved * math.cos(odom.theta)
        cur_y = odom.y + move_sign * moved * math.sin(odom.theta)

        if not collided:
            if self._active_failure is not None and self._failure_anchor is not None:
                if self._human_rescue_action is None:
                    self._human_rescue_action = action
                escaped_dist = math.hypot(
                    cur_x - self._failure_anchor[0], cur_y - self._failure_anchor[1]
                )
                if escaped_dist >= 0.35:
                    rescue_action = self._human_rescue_action
                    rescue_decision = CognitiveDecision(
                        selected_action=rescue_action,
                        expected_outcome=predicted,
                        curiosity=curiosity_signal,
                        questions=questions,
                        candidates_evaluated=(predicted,),
                    )
                    self.brain._pending_failure = self._active_failure
                    self.brain.learn(
                        cog_input,
                        rescue_decision,
                        actual_outcome,
                        episodic_memory=self.bridge.memory.episodic,
                        is_human_demo=True,
                    )
                    self._clear_failure_state(cur_x, cur_y)
            elif self._last_saved_pos is None:
                # Standalone manual teaching demonstration when no failure is active.
                self.brain._pending_failure = extract_failure_signature(
                    cog_input.observation, name
                )
                self.brain.learn(
                    cog_input,
                    decision,
                    actual_outcome,
                    episodic_memory=self.bridge.memory.episodic,
                    is_human_demo=True,
                )
                self._clear_failure_state(cur_x, cur_y)

        complete = self.planner.is_mission_complete(
            self.bridge.memory.topological.node_count
        )

        return AgentStepReport(
            step_index=self.planner.steps_taken,
            action=action,
            collided=collided,
            distance_moved=moved,
            place_id=cog_input.current_place_id,
            dead_end_detected=is_dead_end,
            mission_complete=complete,
            decision=decision,
            agent_state="HUMAN_TEACHING",
        )

    def run_mission(
        self,
        dt: float,
        execute_motion: ExecuteMotionFn,
        objective: ExplorationObjective | None = None,
    ) -> list[AgentStepReport]:
        """Run an autonomous exploration mission until completion."""
        if objective is not None:
            self.planner.objective = objective
        reports: list[AgentStepReport] = []
        t = 0.0
        while not self.planner.is_mission_complete(
            self.bridge.memory.topological.node_count
        ):
            report = self.step_cycle(dt=dt, timestamp=t, execute_motion=execute_motion)
            reports.append(report)
            t += dt
        return reports

    def reset(self) -> None:
        """Reset agent memory, planner, and state machine."""
        self.bridge.reset()
        self.planner.reset()
        self._last_linear = 0.0
        self._last_angular = 0.0
        self._last_blocked = False
        self._clear_failure_state(0.0, 0.0)
        self._last_saved_pos = None
