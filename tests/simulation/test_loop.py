"""Unit tests for the simulation main loop (M1.2-M1.3)."""

import pygame
import pytest

from roventra.simulation.clock import ClockConfig, SimulationClock
from roventra.simulation.loop import SimulationLoop
from roventra.simulation.window import SimulationWindow, WindowConfig


def test_simulation_loop_rejects_non_positive_max_frames() -> None:
    """max_frames must be positive when provided."""
    loop = SimulationLoop()
    with pytest.raises(ValueError, match="max_frames"):
        loop.run(max_frames=0)
    with pytest.raises(ValueError, match="max_frames"):
        loop.run(max_frames=-5)


def test_simulation_loop_runs_exact_max_frames_headless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loop should run exact frames, pass dt to on_update, and clean up."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    call_order: list[str] = []
    dts: list[float] = []

    def on_update(dt: float) -> None:
        call_order.append("update")
        dts.append(dt)

    def on_render(surface: pygame.Surface) -> None:
        assert surface.get_size() == (320, 240)
        call_order.append("render")

    window = SimulationWindow(WindowConfig(width=320, height=240))
    clock = SimulationClock(ClockConfig(fixed_dt=0.025))
    loop = SimulationLoop(
        window=window, clock=clock, on_update=on_update, on_render=on_render
    )

    frames = loop.run(max_frames=3)

    assert frames == 3
    assert loop.frame_count == 3
    assert loop.is_running is False
    assert window.is_initialized is False
    assert call_order == ["update", "render", "update", "render", "update", "render"]
    assert dts == pytest.approx([0.025, 0.025, 0.025])
    assert loop.clock.elapsed_time == pytest.approx(0.075)


def test_simulation_loop_stops_on_quit_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loop should stop immediately when a Pygame QUIT event arrives."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    updates = 0

    def on_update(_dt: float) -> None:
        nonlocal updates
        updates += 1
        if updates == 2:
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    loop = SimulationLoop(
        window=SimulationWindow(WindowConfig(width=320, height=240)),
        clock=SimulationClock(ClockConfig(fixed_dt=0.016)),
        on_update=on_update,
    )
    frames = loop.run(max_frames=10)

    assert frames == 2
    assert updates == 2
    assert loop.is_running is False


def test_simulation_loop_stops_on_escape_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loop should stop cleanly when Escape is pressed."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def on_update(_dt: float) -> None:
        pygame.event.post(
            pygame.event.Event(pygame.KEYDOWN, {"key": pygame.K_ESCAPE})
        )

    loop = SimulationLoop(
        window=SimulationWindow(WindowConfig(width=320, height=240)),
        clock=SimulationClock(ClockConfig(fixed_dt=0.016)),
        on_update=on_update,
    )
    frames = loop.run(max_frames=10)

    assert frames == 1
    assert loop.is_running is False