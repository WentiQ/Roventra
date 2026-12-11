"""Qraezev Imagination Engine for action generation and outcome prediction (M4.8-M4.11)."""

from __future__ import annotations

from dataclasses import dataclass
import math

from roventra.core.cognition import (
    CognitiveInput,
    CognitiveQuestion,
    ImaginedOutcome,
)
from roventra.core.memory import ActionRecord, validate_confidence
from roventra.core.odometry import normalize_angle
from roventra.core.perception import LocalObservation


@dataclass(frozen=True)
class ImaginationConfig:
    """Parameters controlling candidate actions and outcome prediction."""

    step_duration_s: float = 0.4
    forward_speed: float = 1.0
    turn_speed: float = 1.5
    reverse_speed: float = 0.6
    safety_margin_m: float = 0.30
    default_open_clearance_m: float = 3.5

    def __post_init__(self) -> None:
        """Validate positive durations/speeds and non-negative safety margin."""
        if self.step_duration_s <= 0.0:
            raise ValueError("step_duration_s must be positive.")
        if (
            self.forward_speed <= 0.0
            or self.turn_speed <= 0.0
            or self.reverse_speed <= 0.0
        ):
            raise ValueError("Action speeds must be positive.")
        if self.safety_margin_m < 0.0:
            raise ValueError("safety_margin_m must be non-negative.")


def directional_clearance(
    observation: LocalObservation,
    target_angle_rad: float,
    cone_half_width_rad: float = math.pi / 4.0,
    default_open_m: float = 3.5,
) -> float:
    """Estimate clearance in meters along a local direction angle."""
    if abs(normalize_angle(target_angle_rad)) <= 1e-6:
        return observation.front_clearance

    closest: float | None = None
    for ox, oy in observation.obstacle_points:
        angle = math.atan2(oy, ox)
        if abs(normalize_angle(angle - target_angle_rad)) <= cone_half_width_rad:
            dist = math.hypot(ox, oy)
            if closest is None or dist < closest:
                closest = dist

    return (
        closest
        if closest is not None
        else max(default_open_m, observation.front_clearance)
    )


class ImaginationEngine:
    """Generates candidate actions and predicts their outcomes with confidence."""

    def __init__(self, config: ImaginationConfig | None = None) -> None:
        self.config: ImaginationConfig = config or ImaginationConfig()

    def generate_actions(
        self,
        _cognitive_input: CognitiveInput | None = None,
        _questions: tuple[CognitiveQuestion, ...] = (),
    ) -> tuple[ActionRecord, ...]:
        """Generate candidate motion actions for evaluation."""
        dt = self.config.step_duration_s
        v = self.config.forward_speed
        w = self.config.turn_speed
        rev = self.config.reverse_speed

        return (
            ActionRecord("move_forward", linear_speed=v, angular_speed=0.0, duration=dt),
            ActionRecord(
                "turn_left_arc", linear_speed=0.6 * v, angular_speed=w, duration=dt
            ),
            ActionRecord(
                "turn_right_arc", linear_speed=0.6 * v, angular_speed=-w, duration=dt
            ),
            ActionRecord("turn_left", linear_speed=0.0, angular_speed=w, duration=dt),
            ActionRecord("turn_right", linear_speed=0.0, angular_speed=-w, duration=dt),
            ActionRecord(
                "move_backward", linear_speed=-rev, angular_speed=0.0, duration=dt
            ),
        )

    def predict_outcome(
        self,
        cognitive_input: CognitiveInput,
        action: ActionRecord,
        progress_bias: float = 0.0,
        clearance_bias: float = 0.0,
    ) -> ImaginedOutcome:
        """Predict outcome and confidence for a single candidate action."""
        obs = cognitive_input.observation
        dt = action.duration if action.duration > 0.0 else self.config.step_duration_s
        travel = action.linear_speed * dt
        turn_angle = action.angular_speed * dt

        if action.linear_speed > 0.0:
            clearance = directional_clearance(
                obs,
                target_angle_rad=0.5 * turn_angle,
                default_open_m=self.config.default_open_clearance_m,
            )
            geom_collided = clearance <= abs(travel) + self.config.safety_margin_m
            geom_clearance_after = max(0.0, clearance - abs(travel))
            geom_progress = -0.5 if geom_collided else abs(travel)
        elif action.linear_speed < 0.0:
            rear_clearance = directional_clearance(
                obs,
                target_angle_rad=math.pi,
                default_open_m=self.config.default_open_clearance_m,
            )
            geom_collided = rear_clearance <= abs(travel) + self.config.safety_margin_m
            geom_clearance_after = max(0.0, rear_clearance - abs(travel))
            geom_progress = -0.5 if geom_collided else -0.10
        else:
            turned_clearance = directional_clearance(
                obs,
                target_angle_rad=turn_angle,
                default_open_m=self.config.default_open_clearance_m,
            )
            geom_collided = False
            geom_clearance_after = turned_clearance
            geom_progress = 0.25 if turned_clearance > obs.front_clearance else 0.1

        matching = [
            ep
            for ep in cognitive_input.similar_episodes
            if ep.action.action_name == action.action_name
        ]

        if not matching:
            unc_penalty = min(0.20, cognitive_input.odometry.position_uncertainty * 0.3)
            conf = validate_confidence(max(0.2, 0.50 - unc_penalty))
            return ImaginedOutcome(
                action=action,
                expected_collided=geom_collided,
                expected_progress=geom_progress + progress_bias,
                expected_clearance_after=max(0.0, geom_clearance_after + clearance_bias),
                confidence=conf,
                rationale="geometry-only (no matching episodes)",
            )

        total_w = sum(ep.confidence for ep in matching) or 1.0
        exp_collision_rate = (
            sum(ep.confidence for ep in matching if ep.outcome.collided) / total_w
        )
        exp_progress = (
            sum(ep.confidence * ep.outcome.progress_score for ep in matching) / total_w
        )
        exp_clearance = (
            sum(ep.confidence * ep.outcome.front_clearance_after for ep in matching)
            / total_w
        )

        exp_weight = min(0.70, 0.25 * len(matching))
        geom_weight = 1.0 - exp_weight

        blended_collision_prob = (
            geom_weight * (1.0 if geom_collided else 0.0)
            + exp_weight * exp_collision_rate
        )
        expected_collided = blended_collision_prob >= 0.5
        expected_progress = geom_weight * geom_progress + exp_weight * exp_progress
        expected_clearance = max(
            0.0, geom_weight * geom_clearance_after + exp_weight * exp_clearance
        )

        collision_agreement = 1.0 - abs(
            (1.0 if geom_collided else 0.0) - exp_collision_rate
        )
        raw_conf = 0.50 + min(0.35, 0.10 * len(matching)) + 0.10 * collision_agreement
        conf = validate_confidence(min(0.95, max(0.25, raw_conf)))

        return ImaginedOutcome(
            action=action,
            expected_collided=expected_collided,
            expected_progress=expected_progress + progress_bias,
            expected_clearance_after=max(0.0, expected_clearance + clearance_bias),
            confidence=conf,
            rationale=f"blended with {len(matching)} similar episode(s)",
        )

    def imagine_all(
        self,
        cognitive_input: CognitiveInput,
        questions: tuple[CognitiveQuestion, ...] = (),
        progress_biases: dict[str, float] | None = None,
        clearance_biases: dict[str, float] | None = None,
    ) -> tuple[ImaginedOutcome, ...]:
        """Generate candidate actions and predict outcomes for all of them."""
        actions = self.generate_actions(cognitive_input, questions)
        p_biases = progress_biases or {}
        c_biases = clearance_biases or {}
        return tuple(
            self.predict_outcome(
                cognitive_input,
                action,
                progress_bias=p_biases.get(action.action_name, 0.0),
                clearance_bias=c_biases.get(action.action_name, 0.0),
            )
            for action in actions
        )
