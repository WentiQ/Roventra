"""Physical 2D robot model, pose, and kinematics (M1.8-M1.9, M1.11-M1.13)."""

from __future__ import annotations

from dataclasses import dataclass
import math

from roventra.simulation.coordinates import WorldPoint


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle in radians into the canonical range [-pi, pi)."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class Pose2D:
    """2D robot pose: position (x, y) in meters and heading theta in radians."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def __post_init__(self) -> None:
        """Normalize heading angle into [-pi, pi) on creation."""
        object.__setattr__(self, "theta", normalize_angle(self.theta))

    @property
    def position(self) -> WorldPoint:
        """Return (x, y) world coordinates in meters."""
        return (self.x, self.y)

    @property
    def heading_vector(self) -> tuple[float, float]:
        """Return the unit forward direction vector (cos(theta), sin(theta))."""
        return (math.cos(self.theta), math.sin(self.theta))

    @property
    def theta_degrees(self) -> float:
        """Return the heading angle in degrees."""
        return math.degrees(self.theta)


@dataclass(frozen=True)
class MotionCommand:
    """Commanded linear (m/s) and angular (rad/s) velocities."""

    linear_speed: float = 0.0
    angular_speed: float = 0.0


@dataclass(frozen=True)
class RobotConfig:
    """Physical dimensions and motion limits of the simulated 2D robot."""

    radius: float = 0.25
    max_linear_speed: float = 1.5
    max_angular_speed: float = 2.5

    def __post_init__(self) -> None:
        """Validate physical robot parameters."""
        if self.radius <= 0.0:
            raise ValueError(f"Robot radius must be positive, got {self.radius}.")
        if self.max_linear_speed <= 0.0:
            raise ValueError(
                f"max_linear_speed must be positive, got {self.max_linear_speed}."
            )
        if self.max_angular_speed <= 0.0:
            raise ValueError(
                f"max_angular_speed must be positive, got {self.max_angular_speed}."
            )


class SimulatedRobot:
    """Represents the physical robot body, pose, and motion inside Layer 1."""

    def __init__(
        self,
        config: RobotConfig | None = None,
        initial_pose: Pose2D | None = None,
        name: str = "ROVENTRA-1",
    ) -> None:
        if not name.strip():
            raise ValueError("Robot name must not be empty.")
        self.config: RobotConfig = config or RobotConfig()
        self.name: str = name
        self._initial_pose: Pose2D = initial_pose or Pose2D(x=1.0, y=1.0, theta=0.0)
        self._pose: Pose2D = self._initial_pose
        self._linear_speed: float = 0.0
        self._angular_speed: float = 0.0

    @property
    def radius(self) -> float:
        """Return the robot's physical collision radius in meters."""
        return self.config.radius

    @property
    def diameter(self) -> float:
        """Return the robot's physical diameter in meters."""
        return 2.0 * self.config.radius

    @property
    def pose(self) -> Pose2D:
        """Return the robot's current true pose in the simulation."""
        return self._pose

    @property
    def x(self) -> float:
        """Return the robot's current X position in meters."""
        return self._pose.x

    @property
    def y(self) -> float:
        """Return the robot's current Y position in meters."""
        return self._pose.y

    @property
    def theta(self) -> float:
        """Return the robot's current heading angle in radians."""
        return self._pose.theta

    @property
    def heading_vector(self) -> tuple[float, float]:
        """Return the robot's unit forward direction vector."""
        return self._pose.heading_vector

    @property
    def linear_speed(self) -> float:
        """Return the current clamped linear speed in m/s."""
        return self._linear_speed

    @property
    def angular_speed(self) -> float:
        """Return the current clamped angular speed in rad/s."""
        return self._angular_speed

    def set_pose(self, pose: Pose2D) -> None:
        """Update the robot's current pose."""
        self._pose = pose

    def reset(self, pose: Pose2D | None = None) -> None:
        """Reset the robot pose and zero its velocities."""
        self._pose = pose or self._initial_pose
        self._linear_speed = 0.0
        self._angular_speed = 0.0

    def move(self, distance: float) -> Pose2D:
        """Move forward (+distance) or backward (-distance) along current heading."""
        hx, hy = self._pose.heading_vector
        new_pose = Pose2D(
            x=self._pose.x + distance * hx,
            y=self._pose.y + distance * hy,
            theta=self._pose.theta,
        )
        self._pose = new_pose
        return new_pose

    def rotate(self, delta_theta_rad: float) -> Pose2D:
        """Rotate left (+angle) or right (-angle) in radians."""
        new_pose = Pose2D(
            x=self._pose.x,
            y=self._pose.y,
            theta=self._pose.theta + delta_theta_rad,
        )
        self._pose = new_pose
        return new_pose

    def set_velocity(
        self, linear_speed: float, angular_speed: float
    ) -> MotionCommand:
        """Set and clamp linear (m/s) and angular (rad/s) velocities to robot limits."""
        max_v = self.config.max_linear_speed
        max_w = self.config.max_angular_speed
        self._linear_speed = max(-max_v, min(linear_speed, max_v))
        self._angular_speed = max(-max_w, min(angular_speed, max_w))
        return MotionCommand(
            linear_speed=self._linear_speed,
            angular_speed=self._angular_speed,
        )

    def predict_pose_after_velocity(self, dt: float) -> Pose2D:
        """Compute the next pose after applying current velocities for dt seconds."""
        if dt < 0.0:
            raise ValueError(f"dt must be non-negative, got {dt}.")
        hx, hy = self._pose.heading_vector
        return Pose2D(
            x=self._pose.x + self._linear_speed * hx * dt,
            y=self._pose.y + self._linear_speed * hy * dt,
            theta=self._pose.theta + self._angular_speed * dt,
        )

    def update(self, dt: float) -> Pose2D:
        """Advance the robot's pose by dt seconds using its current velocities."""
        self._pose = self.predict_pose_after_velocity(dt)
        return self._pose

    def __repr__(self) -> str:
        return (
            f"SimulatedRobot(name={self.name!r}, radius={self.radius}, "
            f"pose={self._pose})"
        )