"""Core simulation main loop with simulation time and frame updates (M1.2-M1.3)."""

from __future__ import annotations

from collections.abc import Callable
import logging

import pygame

from roventra.simulation.clock import ClockConfig, SimulationClock
from roventra.simulation.window import SimulationWindow, WindowConfig

logger = logging.getLogger(__name__)

UpdateCallback = Callable[[float], None]
RenderCallback = Callable[[pygame.Surface], None]
EventCallback = Callable[[pygame.event.Event], None]


class SimulationLoop:
    """Drives the continuous Events -> Update(dt) -> Render simulation cycle."""

    def __init__(
        self,
        window: SimulationWindow | None = None,
        clock: SimulationClock | None = None,
        on_update: UpdateCallback | None = None,
        on_render: RenderCallback | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.window: SimulationWindow = window or SimulationWindow()
        self.clock: SimulationClock = clock or SimulationClock(ClockConfig())
        self._on_update: UpdateCallback | None = on_update
        self._on_render: RenderCallback | None = on_render
        self._on_event: EventCallback | None = on_event
        self._running: bool = False
        self._frame_count: int = 0

    @property
    def is_running(self) -> bool:
        """Return True while the simulation loop is active."""
        return self._running

    @property
    def frame_count(self) -> int:
        """Return the number of completed loop frames."""
        return self._frame_count

    def stop(self) -> None:
        """Signal the simulation loop to stop after the current step."""
        self._running = False

    def handle_events(self) -> bool:
        """Process queued Pygame events; return False if a quit signal was received."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.stop()
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.stop()
                return False
            if self._on_event is not None:
                self._on_event(event)
        return True

    def update(self, dt: float) -> None:
        """Run one simulation update step with delta time dt (seconds)."""
        if self._on_update is not None:
            self._on_update(dt)

    def render(self) -> None:
        """Clear, draw the current frame, and present it to the display."""
        self.window.clear()
        if self._on_render is not None:
            self._on_render(self.window.surface)
        self.window.present()

    def step(self) -> bool:
        """Execute one loop cycle (events -> tick -> update(dt) -> render).

        Returns False if the loop was stopped during event handling.
        """
        if not self.handle_events():
            return False
        dt = self.clock.tick()
        self.update(dt)
        self.render()
        self._frame_count += 1
        return True

    def run(self, max_frames: int | None = None) -> int:
        """Run the simulation loop until stopped or max_frames is reached."""
        if max_frames is not None and max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames}.")

        self._running = True
        self._frame_count = 0
        self.clock.reset()
        logger.info(
            "Starting simulation loop (target_fps=%d).", self.clock.config.target_fps
        )

        with self.window:
            while self._running:
                if not self.step():
                    break
                if max_frames is not None and self._frame_count >= max_frames:
                    self.stop()

        logger.info(
            "Simulation loop stopped after %d frames (%.2fs simulated).",
            self._frame_count,
            self.clock.elapsed_time,
        )
        return self._frame_count


def _run_demo() -> None:
    """Run the timed simulation loop with a default window until closed."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    loop = SimulationLoop(window=SimulationWindow(WindowConfig()))
    loop.run()


if __name__ == "__main__":
    _run_demo()