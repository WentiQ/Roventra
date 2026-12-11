"""Unit tests for local odometry and position uncertainty (M2.11-M2.13)."""

import math

import pytest

from roventra.robotics.odometry import LocalOdometry, OdometryConfig


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"linear_noise_std": -0.1}, "linear_noise_std"),
        ({"angular_noise_std": -0.1}, "angular_noise_std"),
        ({"uncertainty_per_meter": -0.1}, "uncertainty_per_meter"),
        ({"uncertainty_per_radian": -0.1}, "uncertainty_per_radian"),
    ],
)
def test_odometry_config_validation(
    kwargs: dict[str, float], match: str
) -> None:
    """OdometryConfig should reject negative noise or uncertainty rates."""
    with pytest.raises(ValueError, match=match):
        OdometryConfig(**kwargs)


def test_local_odometry_starts_at_local_origin() -> None:
    """Odometry should initialize at (0, 0, 0) with zero uncertainty."""
    odom = LocalOdometry()
    est = odom.estimate
    assert est.x == 0.0
    assert est.y == 0.0
    assert est.theta == 0.0
    assert est.position_uncertainty == 0.0
    assert est.heading_uncertainty == 0.0


def test_local_odometry_tracks_motion_and_uncertainty_without_noise() -> None:
    """Noiseless odometry should integrate motion and grow uncertainty deterministically."""
    odom = LocalOdometry(
        OdometryConfig(
            linear_noise_std=0.0,
            angular_noise_std=0.0,
            uncertainty_per_meter=0.05,
            uncertainty_per_radian=0.02,
        )
    )
    odom.update(linear_speed=1.0, angular_speed=0.0, dt=2.0, timestamp=2.0)
    est = odom.update(linear_speed=0.0, angular_speed=math.pi / 2.0, dt=1.0, timestamp=3.0)

    assert est.x == pytest.approx(2.0)
    assert est.y == pytest.approx(0.0)
    assert est.theta == pytest.approx(math.pi / 2.0)
    assert est.position_uncertainty == pytest.approx(0.10)
    assert est.heading_uncertainty == pytest.approx(0.02 * (math.pi / 2.0))


def test_local_odometry_blocked_stops_translation_but_allows_rotation() -> None:
    """When blocked by a collision, linear motion should be zero while rotation remains."""
    odom = LocalOdometry(OdometryConfig(linear_noise_std=0.0, angular_noise_std=0.0))
    est = odom.update(linear_speed=1.5, angular_speed=1.0, dt=0.5, blocked=True)

    assert est.x == pytest.approx(0.0)
    assert est.y == pytest.approx(0.0)
    assert est.theta == pytest.approx(0.5)
    assert est.position_uncertainty == 0.0


def test_local_odometry_with_seed_introduces_reproducible_uncertainty() -> None:
    """Noisy odometry with a fixed seed should be reproducible across runs."""
    cfg = OdometryConfig(linear_noise_std=0.05, angular_noise_std=0.05, seed=42)
    odom_a = LocalOdometry(cfg)
    odom_b = LocalOdometry(cfg)

    est_a = odom_a.update(1.0, 0.5, dt=1.0)
    est_b = odom_b.update(1.0, 0.5, dt=1.0)

    assert est_a == est_b
    assert est_a.position_uncertainty > 0.0


def test_estimate_delta_between_observations() -> None:
    """estimate_delta should return displacement and uncertainty growth between steps."""
    odom = LocalOdometry(OdometryConfig(linear_noise_std=0.0, angular_noise_std=0.0))
    first = odom.update(1.0, 0.0, dt=1.0, timestamp=1.0)
    second = odom.update(1.0, 0.5, dt=1.0, timestamp=2.0)

    delta = odom.estimate_delta(first, second)
    assert delta.dx == pytest.approx(1.0)
    assert delta.dy == pytest.approx(0.0)
    assert delta.dtheta == pytest.approx(0.5)
    assert delta.distance == pytest.approx(1.0)
    assert delta.uncertainty_growth == pytest.approx(0.05)


def test_local_odometry_reset_restores_origin() -> None:
    """reset() should clear accumulated position and uncertainty."""
    odom = LocalOdometry()
    odom.update(1.0, 0.5, dt=1.0)
    odom.reset()
    assert odom.estimate.x == 0.0
    assert odom.estimate.position_uncertainty == 0.0