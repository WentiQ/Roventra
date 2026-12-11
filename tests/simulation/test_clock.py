"""Unit tests for simulation time and frame updates (M1.3)."""

import pygame
import pytest

from roventra.simulation.clock import ClockConfig, SimulationClock


def test_clock_config_defaults() -> None:
    """Verify default ClockConfig values."""
    config = ClockConfig()
    assert config.target_fps == 60
    assert config.max_dt == 0.05
    assert config.fixed_dt is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"target_fps": 0}, "target_fps"),
        ({"target_fps": -60}, "target_fps"),
        ({"max_dt": 0.0}, "max_dt"),
        ({"max_dt": -0.1}, "max_dt"),
        ({"fixed_dt": 0.0}, "fixed_dt"),
        ({"fixed_dt": -0.01}, "fixed_dt"),
    ],
)
def test_clock_config_validation(kwargs: dict[str, float | int], match: str) -> None:
    """ClockConfig should reject non-positive timing values."""
    with pytest.raises(ValueError, match=match):
        ClockConfig(**kwargs)  # type: ignore[arg-type]


def test_simulation_clock_fixed_dt_and_reset() -> None:
    """Fixed-dt mode should accumulate exact elapsed_time and reset cleanly."""
    clock = SimulationClock(ClockConfig(fixed_dt=0.02))

    assert clock.elapsed_time == 0.0
    assert clock.step_count == 0
    assert clock.fps == 0.0

    dt1 = clock.tick()
    dt2 = clock.tick()
    dt3 = clock.tick()

    assert dt1 == pytest.approx(0.02)
    assert dt2 == pytest.approx(0.02)
    assert dt3 == pytest.approx(0.02)
    assert clock.last_dt == pytest.approx(0.02)
    assert clock.elapsed_time == pytest.approx(0.06)
    assert clock.step_count == 3
    assert clock.fps == pytest.approx(50.0)

    clock.reset()
    assert clock.elapsed_time == 0.0
    assert clock.last_dt == 0.0
    assert clock.step_count == 0


def test_simulation_clock_clamps_large_dt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real-time tick should clamp large frame spikes to max_dt."""

    class FakePygameClock:
        def tick(self, _fps: int) -> int:
            return 500  # 500 ms spike (0.5 s)

        def get_fps(self) -> float:
            return 2.0

    monkeypatch.setattr(pygame.time, "Clock", FakePygameClock)

    clock = SimulationClock(ClockConfig(target_fps=60, max_dt=0.05))
    dt = clock.tick()

    assert dt == pytest.approx(0.05)
    assert clock.elapsed_time == pytest.approx(0.05)
    assert clock.fps == pytest.approx(2.0)