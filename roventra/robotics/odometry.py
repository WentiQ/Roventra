"""Local odometry estimation and position uncertainty (M2.11-M2.13)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from roventra.core.odometry import MotionDelta, OdometryEstimate, normalize_angle


@dataclass(frozen=True)
class OdometryConfig:
    """Noise and uncertainty growth parameters for local odometry."""

    linear_noise_std: float = 0.02
    angular_noise_std: float = 0.015
    uncertainty_per_meter: float = 0.05
    uncertainty_per_radian: float = 0.02
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate non-negative noise and uncertainty parameters."""
        if self.linear_noise_std < 0.0:
            raise ValueError("linear_noise_std must be non-negative.")
        if self.angular_noise_std < 0.0:
            raise ValueError("angular_noise_std must be non-negative.")
        if self.uncertainty_per_meter < 0.0:
            raise ValueError("uncertainty_per_meter must be non-negative.")
        if self.uncertainty_per_radian < 0.0:
            raise ValueError("uncertainty_per_radian must be non-negative.")


class LocalOdometry:
    """Estimates robot movement from local commands without global coordinates."""

    def __init__(self, config: OdometryConfig | None = None) -> None:
        self.config: OdometryConfig = config or OdometryConfig()
        self._rng: random.Random = random.Random(self.config.seed)
        self._estimate: OdometryEstimate = OdometryEstimate()

    @property
    def estimate(self) -> OdometryEstimate:
        """Return the latest local odometry estimate."""
        return self._estimate

    def reset(self) -> None:
        """Reset odometry back to local origin (0, 0, 0) with zero uncertainty."""
        self._rng = random.Random(self.config.seed)
        self._estimate = OdometryEstimate()

    def update(
        self,
        linear_speed: float,
        angular_speed: float,
        dt: float,
        blocked: bool = False,
        timestamp: float = 0.0,
    ) -> OdometryEstimate:
        """Integrate commanded motion over dt seconds and update uncertainty."""
        if dt < 0.0:
            raise ValueError(f"dt must be non-negative, got {dt}.")

        raw_dist = 0.0 if blocked else linear_speed * dt
        raw_dtheta = angular_speed * dt

        dist_noise = (
            self._rng.gauss(0.0, self.config.linear_noise_std * abs(raw_dist))
            if raw_dist != 0.0 and self.config.linear_noise_std > 0.0
            else 0.0
        )
        angle_noise = (
            self._rng.gauss(0.0, self.config.angular_noise_std * abs(raw_dtheta))
            if raw_dtheta != 0.0 and self.config.angular_noise_std > 0.0
            else 0.0
        )

        noisy_dist = raw_dist + dist_noise
        noisy_dtheta = raw_dtheta + angle_noise

        new_x = self._estimate.x + noisy_dist * math.cos(self._estimate.theta)
        new_y = self._estimate.y + noisy_dist * math.sin(self._estimate.theta)
        new_theta = normalize_angle(self._estimate.theta + noisy_dtheta)

        new_pos_unc = (
            self._estimate.position_uncertainty
            + abs(raw_dist) * self.config.uncertainty_per_meter
        )
        new_head_unc = (
            self._estimate.heading_uncertainty
            + abs(raw_dtheta) * self.config.uncertainty_per_radian
        )

        self._estimate = OdometryEstimate(
            x=new_x,
            y=new_y,
            theta=new_theta,
            position_uncertainty=new_pos_unc,
            heading_uncertainty=new_head_unc,
            timestamp=timestamp,
        )
        return self._estimate

    def estimate_delta(
        self,
        previous: OdometryEstimate,
        current: OdometryEstimate | None = None,
    ) -> MotionDelta:
        """Estimate displacement and uncertainty change between two observations."""
        end = current or self._estimate
        dx = end.x - previous.x
        dy = end.y - previous.y
        dtheta = normalize_angle(end.theta - previous.theta)
        distance = math.hypot(dx, dy)
        uncertainty_growth = max(
            0.0, end.position_uncertainty - previous.position_uncertainty
        )
        return MotionDelta(
            dx=dx,
            dy=dy,
            dtheta=dtheta,
            distance=distance,
            uncertainty_growth=uncertainty_growth,
        )