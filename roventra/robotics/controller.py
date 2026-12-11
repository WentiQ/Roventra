"""Robotics motion controller translating cognitive actions to velocity commands (M4.15)."""

from __future__ import annotations

from dataclasses import dataclass

from roventra.core.memory import ActionRecord


@dataclass(frozen=True)
class ControllerConfig:
    """Velocity limits enforced by the robotics motion controller."""

    max_linear_speed: float = 1.5
    max_angular_speed: float = 2.5

    def __post_init__(self) -> None:
        """Validate positive velocity limits."""
        if self.max_linear_speed <= 0.0 or self.max_angular_speed <= 0.0:
            raise ValueError("Controller speed limits must be positive.")


class MotionController:
    """Converts cognitive ActionRecords into safe, clamped velocity tuples."""

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config: ControllerConfig = config or ControllerConfig()

    def to_velocity(self, action: ActionRecord) -> tuple[float, float]:
        """Return clamped (linear_speed, angular_speed) for `action`."""
        linear = max(
            -self.config.max_linear_speed,
            min(action.linear_speed, self.config.max_linear_speed),
        )
        angular = max(
            -self.config.max_angular_speed,
            min(action.angular_speed, self.config.max_angular_speed),
        )
        return (linear, angular)
