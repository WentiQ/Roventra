"""Pygame application window initialization and lifecycle management (M1.1)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from types import TracebackType

import pygame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowConfig:
    """Configuration settings for the ROVENTRA simulation window."""

    width: int = 960
    height: int = 640
    title: str = "ROVENTRA — 2D Autonomous Robotics Simulation"
    background_color: tuple[int, int, int] = (24, 28, 36)

    def __post_init__(self) -> None:
        """Validate window dimensions and RGB color values."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Window dimensions must be positive, got ({self.width}, {self.height})."
            )
        if not self.title.strip():
            raise ValueError("Window title must not be empty.")
        if len(self.background_color) != 3 or any(
            not (0 <= channel <= 255) for channel in self.background_color
        ):
            raise ValueError(
                f"background_color must be an (R, G, B) tuple in 0..255, got {self.background_color}."
            )


class SimulationWindow:
    """Manages initialization, clearing, presenting, and closing of the Pygame window."""

    def __init__(self, config: WindowConfig | None = None) -> None:
        self.config: WindowConfig = config or WindowConfig()
        self._surface: pygame.Surface | None = None
        self._is_initialized: bool = False

    @property
    def is_initialized(self) -> bool:
        """Return True if the Pygame window is currently initialized."""
        return self._is_initialized

    @property
    def surface(self) -> pygame.Surface:
        """Return the active Pygame display surface, or raise if not initialized."""
        if not self._is_initialized or self._surface is None:
            raise RuntimeError("SimulationWindow is not initialized. Call initialize() first.")
        return self._surface

    def initialize(self) -> pygame.Surface:
        """Initialize Pygame and create the display window."""
        if self._is_initialized and self._surface is not None:
            return self._surface

        try:
            pygame.init()
            pygame.display.set_caption(self.config.title)
            self._surface = pygame.display.set_mode(
                (self.config.width, self.config.height)
            )
            self._is_initialized = True
            logger.info(
                "Initialized Pygame window (%dx%d): %s",
                self.config.width,
                self.config.height,
                self.config.title,
            )
            return self._surface
        except pygame.error as exc:
            pygame.quit()
            self._surface = None
            self._is_initialized = False
            logger.error("Failed to initialize Pygame window: %s", exc)
            raise RuntimeError(f"Failed to initialize Pygame window: {exc}") from exc

    def clear(self) -> None:
        """Fill the display surface with the configured background color."""
        self.surface.fill(self.config.background_color)

    def present(self) -> None:
        """Update the full display surface to show rendered changes."""
        _ = self.surface  # Ensures window is initialized before flipping.
        pygame.display.flip()

    def close(self) -> None:
        """Shut down Pygame and release window resources."""
        if self._is_initialized:
            pygame.quit()
            self._surface = None
            self._is_initialized = False
            logger.info("Closed Pygame window.")

    def __enter__(self) -> SimulationWindow:
        """Enter context manager by initializing the window."""
        self.initialize()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Ensure window resources are released when exiting a 'with' block."""
        self.close()


def _preview_window() -> None:
    """Temporary M1.1 visual check: open the window and wait until closed."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with SimulationWindow() as window:
        window.clear()
        window.present()

        waiting = True
        while waiting:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                waiting = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                waiting = False


if __name__ == "__main__":
    _preview_window()