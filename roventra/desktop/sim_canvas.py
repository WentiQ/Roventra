"""High-FPS antialiased Qt 2D simulation viewport for ROVENTRA Control Centre."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from roventra.core.sensors import RangeScan
from roventra.simulation.obstacles import CircleObstacle, RectObstacle
from roventra.simulation.robot import SimulatedRobot
from roventra.simulation.world import World2D


class SimulationCanvas(QWidget):
    """Real-time animated 2D robotics viewport with LiDAR rays, 4m trail, and THINKING halo."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 360)
        self.setMouseTracking(True)

        self.world: World2D | None = None
        self.robot: SimulatedRobot | None = None
        self.scan: RangeScan | None = None
        self.trail: list[tuple[float, float]] = []
        self.goal_point: tuple[float, float] | None = None
        self.agent_state: str = "EXPLORING"
        self.is_colliding: bool = False
        self.follow_camera: bool = False
        self.show_rays: bool = True
        self.show_trail: bool = True

        self._zoom: float = 1.0
        self._pan_x: float = 0.0
        self._pan_y: float = 0.0
        self._drag_start: QPointF | None = None
        self._pulse_phase: float = 0.0

    def set_scene(
        self,
        world: World2D,
        robot: SimulatedRobot,
        scan: RangeScan | None,
        trail: list[tuple[float, float]],
        goal_point: tuple[float, float] | None = None,
        agent_state: str = "EXPLORING",
        is_colliding: bool = False,
        follow_camera: bool = False,
    ) -> None:
        """Update live simulation state and schedule a repaint."""
        self.world = world
        self.robot = robot
        self.scan = scan
        self.trail = trail
        self.goal_point = goal_point
        self.agent_state = agent_state
        self.is_colliding = is_colliding
        self.follow_camera = follow_camera
        self._pulse_phase = (self._pulse_phase + 0.25) % (2.0 * math.pi)
        self.update()

    def reset_view(self) -> None:
        """Reset manual pan and zoom."""
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 1.12 if delta > 0 else 0.89
        self._zoom = max(0.35, min(6.0, self._zoom * factor))
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            d = event.position() - self._drag_start
            self._pan_x += d.x()
            self._pan_y += d.y()
            self._drag_start = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = None

    def _compute_transform(self) -> tuple[float, float, float]:
        """Return (ppm, origin_x_px, origin_y_px) mapping world meters to Qt screen pixels."""
        w_px = max(1, self.width())
        h_px = max(1, self.height())
        if self.world is None:
            return 50.0, 20.0, h_px - 20.0

        pad = 24.0
        if self.follow_camera and self.robot is not None:
            view_span = 26.0 / self._zoom
            ppm = min((w_px - 2 * pad) / view_span, (h_px - 2 * pad) / view_span)
            ox = w_px * 0.5 - self.robot.x * ppm + self._pan_x
            oy = h_px * 0.5 + self.robot.y * ppm + self._pan_y
            return ppm, ox, oy

        bw = self.world.bounds.width
        bh = self.world.bounds.height
        base_ppm = min((w_px - 2 * pad) / bw, (h_px - 2 * pad) / bh)
        ppm = base_ppm * self._zoom
        ox = (w_px - bw * ppm) * 0.5 + self._pan_x
        oy = (h_px + bh * ppm) * 0.5 + self._pan_y
        return ppm, ox, oy

    def _w2s(self, wx: float, wy: float, ppm: float, ox: float, oy: float) -> QPointF:
        return QPointF(ox + wx * ppm, oy - wy * ppm)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0b1120"))

        if self.world is None or self.robot is None:
            p.setPen(QColor("#94a3b8"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select an environment and click Start")
            return

        ppm, ox, oy = self._compute_transform()
        bw = self.world.bounds.width
        bh = self.world.bounds.height

        # 1. World floor & 1m grid (when not in huge 100-acre world)
        tl = self._w2s(0.0, bh, ppm, ox, oy)
        br = self._w2s(bw, 0.0, ppm, ox, oy)
        floor_rect = QRectF(tl, br)
        p.fillRect(floor_rect, QColor("#0f172a"))

        if not self.follow_camera and bw <= 40.0 and bh <= 40.0:
            p.setPen(QPen(QColor("#1e293b"), 1.0))
            for gx in range(1, int(bw) + 1):
                p1 = self._w2s(float(gx), 0.0, ppm, ox, oy)
                p2 = self._w2s(float(gx), bh, ppm, ox, oy)
                p.drawLine(p1, p2)
            for gy in range(1, int(bh) + 1):
                p1 = self._w2s(0.0, float(gy), ppm, ox, oy)
                p2 = self._w2s(bw, float(gy), ppm, ox, oy)
                p.drawLine(p1, p2)

        # World border
        p.setPen(QPen(QColor("#38bdf8"), 2.0))
        p.drawRect(floor_rect)

        # 2. Obstacles
        obs_fill = QBrush(QColor("#334155"))
        obs_pen = QPen(QColor("#64748b"), 1.3)
        p.setBrush(obs_fill)
        p.setPen(obs_pen)
        for obs in self.world.obstacles:
            if isinstance(obs, RectObstacle):
                r_tl = self._w2s(obs.x, obs.y + obs.height, ppm, ox, oy)
                r_br = self._w2s(obs.x + obs.width, obs.y, ppm, ox, oy)
                p.drawRect(QRectF(r_tl, r_br))
            elif isinstance(obs, CircleObstacle):
                c_pt = self._w2s(obs.x, obs.y, ppm, ox, oy)
                rad_px = obs.radius * ppm
                p.drawEllipse(c_pt, rad_px, rad_px)

        # 3. 4.0m walked-path arc-length fading memory trail
        if self.show_trail and len(self.trail) >= 2:
            path_dist = 0.0
            mem_range = 4.0
            for idx in range(len(self.trail) - 1, 0, -1):
                x2, y2 = self.trail[idx]
                x1, y1 = self.trail[idx - 1]
                seg_len = math.hypot(x2 - x1, y2 - y1)
                if path_dist > mem_range:
                    break
                fade = max(0.0, 1.0 - (path_dist / mem_range))
                alpha = int(30 + 185 * fade)
                p.setPen(QPen(QColor(56, 189, 248, alpha), max(2.0, 4.5 * fade), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(self._w2s(x1, y1, ppm, ox, oy), self._w2s(x2, y2, ppm, ox, oy))
                path_dist += seg_len

        # 4. LiDAR rays
        r_pt = self._w2s(self.robot.x, self.robot.y, ppm, ox, oy)
        if self.show_rays and self.scan is not None:
            step = max(1, len(self.scan.beams) // 180)
            for beam in self.scan.beams[::step]:
                ang = self.robot.theta + beam.angle_offset
                ex = self.robot.x + beam.distance * math.cos(ang)
                ey = self.robot.y + beam.distance * math.sin(ang)
                e_pt = self._w2s(ex, ey, ppm, ox, oy)
                if beam.hit:
                    p.setPen(QPen(QColor(251, 146, 60, 140), 1.0))
                    p.drawLine(r_pt, e_pt)
                    p.setBrush(QBrush(QColor("#facc15")))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.drawEllipse(e_pt, 2.2, 2.2)
                else:
                    p.setPen(QPen(QColor(45, 212, 191, 80), 0.9))
                    p.drawLine(r_pt, e_pt)

        # 5. Goal marker (for generated solvable mazes)
        if self.goal_point is not None:
            g_pt = self._w2s(self.goal_point[0], self.goal_point[1], ppm, ox, oy)
            g_r = max(9.0, 0.42 * ppm)
            grad = QRadialGradient(g_pt, g_r * 1.6)
            grad.setColorAt(0.0, QColor(34, 197, 94, 210))
            grad.setColorAt(1.0, QColor(34, 197, 94, 0))
            p.setBrush(QBrush(grad))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(g_pt, g_r * 1.6, g_r * 1.6)
            p.setBrush(QBrush(QColor("#22c55e")))
            p.setPen(QPen(QColor("#dcfce7"), 2.0))
            p.drawEllipse(g_pt, g_r * 0.65, g_r * 0.65)

        # 6. Pulsing purple THINKING neural halo
        r_px = max(7.0, self.robot.radius * ppm)
        if self.agent_state == "THINKING":
            pulse = 1.0 + 0.22 * math.sin(self._pulse_phase)
            halo_r = r_px * 2.3 * pulse
            p.setBrush(QBrush(QColor(192, 132, 252, 48)))
            p.setPen(QPen(QColor("#c084fc"), 2.4))
            p.drawEllipse(r_pt, halo_r, halo_r)
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.setPen(QColor("#e9d5ff"))
            p.drawText(QPointF(r_pt.x() - 34, r_pt.y() - halo_r - 6), "THINKING...")

        # 7. Robot body & heading needle
        body_col = QColor("#ef4444") if self.is_colliding else QColor("#0ea5e9")
        p.setBrush(QBrush(body_col))
        p.setPen(QPen(QColor("#e0f2fe"), 2.0))
        p.drawEllipse(r_pt, r_px, r_px)

        hx = self.robot.x + self.robot.radius * 1.35 * math.cos(self.robot.theta)
        hy = self.robot.y + self.robot.radius * 1.35 * math.sin(self.robot.theta)
        p.setPen(QPen(QColor("#facc15"), 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(r_pt, self._w2s(hx, hy, ppm, ox, oy))
