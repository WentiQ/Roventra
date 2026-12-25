"""Real-time animated Matplotlib telemetry charts for ROVENTRA Control Centre."""

from __future__ import annotations

from collections import deque

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class TelemetryChartsWidget(QWidget):
    """3-panel live telemetry dashboard: ML Solve Rate, Latency, and Clearance/Velocity."""

    def __init__(self, max_points: int = 120, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._steps: deque[int] = deque(maxlen=max_points)
        self._ml_rate: deque[float] = deque(maxlen=max_points)
        self._latency_ms: deque[float] = deque(maxlen=max_points)
        self._clearance: deque[float] = deque(maxlen=max_points)
        self._lin_vel: deque[float] = deque(maxlen=max_points)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.figure = Figure(figsize=(6.4, 5.6), facecolor="#0b1120")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)

        self.ax_ml = self.figure.add_subplot(311)
        self.ax_lat = self.figure.add_subplot(312)
        self.ax_nav = self.figure.add_subplot(313)
        self.figure.subplots_adjust(left=0.12, right=0.96, top=0.93, bottom=0.09, hspace=0.48)
        self._redraw()

    def push_sample(
        self,
        step: int,
        ml_solve_pct: float,
        latency_ms: float,
        front_clearance: float,
        linear_speed: float,
    ) -> None:
        """Append one real-time telemetry point and refresh charts."""
        self._steps.append(step)
        self._ml_rate.append(ml_solve_pct)
        self._latency_ms.append(latency_ms)
        self._clearance.append(front_clearance)
        self._lin_vel.append(linear_speed)
        if len(self._steps) % 2 == 0 or len(self._steps) < 5:
            self._redraw()

    def reset_history(self) -> None:
        self._steps.clear()
        self._ml_rate.clear()
        self._latency_ms.clear()
        self._clearance.clear()
        self._lin_vel.clear()
        self._redraw()

    @staticmethod
    def _style_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor("#0f172a")
        ax.set_title(title, color="#f8fafc", fontsize=9.0, fontweight="bold", loc="left")
        ax.set_ylabel(ylabel, color="#94a3b8", fontsize=8.0)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")

    def _redraw(self) -> None:
        xs = list(self._steps)

        self.ax_ml.cla()
        self._style_ax(self.ax_ml, "Autonomous ML Brain-Solved Rate (%)", "ML %")
        if xs:
            self.ax_ml.plot(xs, list(self._ml_rate), color="#22c55e", linewidth=1.8)
            self.ax_ml.fill_between(xs, list(self._ml_rate), alpha=0.15, color="#22c55e")
        self.ax_ml.set_ylim(0, 105)

        self.ax_lat.cla()
        self._style_ax(self.ax_lat, "Real-Time Step Latency (ms)", "ms")
        if xs:
            self.ax_lat.plot(xs, list(self._latency_ms), color="#38bdf8", linewidth=1.6)
        self.ax_lat.axhline(66.7, color="#f59e0b", linestyle=":", linewidth=1.1, label="15 FPS Limit")
        self.ax_lat.legend(loc="upper right", fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

        self.ax_nav.cla()
        self._style_ax(self.ax_nav, "Front Clearance (m) & Linear Velocity (m/s)", "Value")
        if xs:
            self.ax_nav.plot(xs, list(self._clearance), color="#c084fc", linewidth=1.6, label="Front Clear (m)")
            self.ax_nav.plot(xs, list(self._lin_vel), color="#fb923c", linewidth=1.4, label="Linear v (m/s)")
            self.ax_nav.legend(loc="upper right", fontsize=7.0, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
        self.ax_nav.set_xlabel("Simulation Step", color="#94a3b8", fontsize=8.0)

        self.canvas.draw_idle()
