"""First-Person Robot Vision (FPV) widget — human-eye perspective from live egocentric LiDAR."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from roventra.core.sensors import RangeScan


class FirstPersonCanvas(QWidget):
    """Real-time raycasted 3D first-person corridor view with cognitive AR HUD overlay."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 320)

        self.scan: RangeScan | None = None
        self.fov_deg: float = 120.0
        self.agent_state: str = "EXPLORING"
        self.action_name: str = "move_forward"
        self.linear_speed: float = 0.0
        self.angular_speed: float = 0.0
        self.front_clearance: float = 4.0
        self.left_clearance: float = 4.0
        self.right_clearance: float = 4.0
        self.is_colliding: bool = False
        self.show_ar_hud: bool = True
        self._pulse: float = 0.0

    def update_vision(
        self,
        scan: RangeScan | None,
        agent_state: str,
        action_name: str,
        linear_speed: float,
        angular_speed: float,
        front_clearance: float,
        left_clearance: float,
        right_clearance: float,
        is_colliding: bool = False,
    ) -> None:
        self.scan = scan
        self.agent_state = agent_state
        self.action_name = action_name
        self.linear_speed = linear_speed
        self.angular_speed = angular_speed
        self.front_clearance = front_clearance
        self.left_clearance = left_clearance
        self.right_clearance = right_clearance
        self.is_colliding = is_colliding
        self._pulse = (self._pulse + 0.25) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = max(1, self.width())
        h = max(1, self.height())
        mid_y = h * 0.50

        # 1. Ceiling gradient (dark aerospace vault fading to horizon fog)
        ceil_grad = QLinearGradient(0, 0, 0, mid_y)
        ceil_grad.setColorAt(0.0, QColor("#050811"))
        ceil_grad.setColorAt(1.0, QColor("#0f172a"))
        p.fillRect(QRectF(0, 0, w, mid_y), ceil_grad)

        # 2. Floor gradient (horizon mist -> illuminated floor near feet)
        floor_grad = QLinearGradient(0, mid_y, 0, h)
        floor_grad.setColorAt(0.0, QColor("#0f172a"))
        floor_grad.setColorAt(0.45, QColor("#111c33"))
        floor_grad.setColorAt(1.0, QColor("#1e293b"))
        p.fillRect(QRectF(0, mid_y, w, h - mid_y), floor_grad)

        # Subtle floor perspective grid lines
        p.setPen(QPen(QColor(56, 189, 248, 22), 1.0))
        for i in range(1, 7):
            y_line = mid_y + (h - mid_y) * ((i / 7.0) ** 1.8)
            p.drawLine(QPointF(0, y_line), QPointF(w, y_line))
        for deg in (-55, -35, -18, 0, 18, 35, 55):
            x_bot = w * 0.5 + math.tan(math.radians(deg)) * (h * 0.65)
            p.drawLine(QPointF(w * 0.5, mid_y), QPointF(x_bot, h))

        # 3. Project egocentric LiDAR beams into first-person 3D wall columns
        if self.scan is not None and self.scan.beams:
            half_fov = math.radians(self.fov_deg * 0.5)
            max_r = max(0.5, self.scan.max_range)

            # Filter beams inside human-like forward FOV and sort left (+angle) -> right (-angle)
            fov_beams = [
                b for b in self.scan.beams if -half_fov <= b.angle_offset <= half_fov
            ]
            fov_beams.sort(key=lambda b: -b.angle_offset)

            n_cols = len(fov_beams)
            if n_cols > 0:
                col_w = (w / n_cols) + 1.2
                prev_top: QPointF | None = None
                prev_bot: QPointF | None = None

                for idx, beam in enumerate(fov_beams):
                    if not beam.hit:
                        prev_top = None
                        prev_bot = None
                        continue

                    # Fisheye-corrected perpendicular depth
                    perp = max(0.14, beam.distance * math.cos(beam.angle_offset))
                    wall_h = min(h * 1.15, (h * 0.62) / perp)
                    top_y = mid_y - wall_h * 0.5
                    bot_y = mid_y + wall_h * 0.5
                    x_pos = (idx / n_cols) * w

                    # Distance fog & depth illumination
                    depth_norm = max(0.0, min(1.0, 1.0 - (beam.distance / max_r)))
                    shade = 0.16 + 0.84 * (depth_norm ** 1.15)

                    # Subtle side-angle shading so corners pop visually
                    side_factor = 0.85 + 0.15 * math.cos(beam.angle_offset * 2.0)
                    r = int(min(255, (38 + 85 * shade) * side_factor))
                    g = int(min(255, (58 + 135 * shade) * side_factor))
                    b_col = int(min(255, (92 + 150 * shade) * side_factor))

                    # Tint walls slightly purple while THINKING or crimson if colliding
                    if self.agent_state == "THINKING":
                        r = min(255, r + 35)
                        b_col = min(255, b_col + 40)
                    elif self.is_colliding and beam.distance < 0.55:
                        r = min(255, r + 95)

                    col_grad = QLinearGradient(0, top_y, 0, bot_y)
                    col_grad.setColorAt(0.0, QColor(int(r * 0.72), int(g * 0.78), int(b_col * 0.88)))
                    col_grad.setColorAt(0.5, QColor(r, g, b_col))
                    col_grad.setColorAt(1.0, QColor(int(r * 0.58), int(g * 0.64), int(b_col * 0.75)))
                    p.fillRect(QRectF(x_pos, top_y, col_w, wall_h), col_grad)

                    # Crisp glowing top/bottom wall edges
                    cur_top = QPointF(x_pos + col_w * 0.5, top_y)
                    cur_bot = QPointF(x_pos + col_w * 0.5, bot_y)
                    if prev_top is not None and abs(cur_top.y() - prev_top.y()) < h * 0.18:
                        edge_alpha = int(50 + 185 * shade)
                        p.setPen(QPen(QColor(56, 189, 248, edge_alpha), 1.5))
                        p.drawLine(prev_top, cur_top)
                        p.setPen(QPen(QColor(148, 163, 184, int(edge_alpha * 0.75)), 1.2))
                        p.drawLine(prev_bot, cur_bot)
                    prev_top = cur_top
                    prev_bot = cur_bot

        # 4. Cognitive AR HUD Overlay ("What the Robot's Brain Is Sensing")
        if self.show_ar_hud:
            self._draw_ar_hud(p, w, h, mid_y)

    def _draw_ar_hud(self, p: QPainter, w: float, h: float, mid_y: float) -> None:
        # Danger proximity vignette when very close to a wall
        if self.front_clearance < 0.50 or self.is_colliding:
            vig = QRadialGradient(w * 0.5, h * 0.5, max(w, h) * 0.65)
            vig.setColorAt(0.65, QColor(239, 68, 68, 0))
            vig.setColorAt(1.0, QColor(239, 68, 68, 95))
            p.fillRect(QRectF(0, 0, w, h), vig)

        # Projected AR steering trajectory curve on the floor ahead
        if self.agent_state != "THINKING" and (abs(self.linear_speed) > 0.05 or abs(self.angular_speed) > 0.05):
            path = QPainterPath(QPointF(w * 0.5, h - 18))
            curve_x = w * 0.5 - self.angular_speed * (w * 0.16)
            end_y = mid_y + (h - mid_y) * (0.28 if self.linear_speed >= 0 else 0.75)
            path.quadTo(QPointF(w * 0.5, h * 0.76), QPointF(curve_x, end_y))
            arc_color = QColor("#22c55e") if self.agent_state == "APPLYING_BRAIN" else QColor("#38bdf8")
            p.setPen(QPen(arc_color, 3.0, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

        # Central cognitive reticle
        state_col = {
            "EXPLORING": QColor("#38bdf8"),
            "THINKING": QColor("#c084fc"),
            "APPLYING_BRAIN": QColor("#22c55e"),
            "FALLBACK_ESCAPE": QColor("#f59e0b"),
            "HUMAN_TEACHING": QColor("#38bdf8"),
        }.get(self.agent_state, QColor("#94a3b8"))

        cx, cy = w * 0.5, mid_y
        ret_r = 22.0 + (6.0 * math.sin(self._pulse) if self.agent_state == "THINKING" else 0.0)
        p.setPen(QPen(state_col, 1.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), ret_r, ret_r)
        p.drawLine(QPointF(cx - ret_r - 8, cy), QPointF(cx - ret_r + 4, cy))
        p.drawLine(QPointF(cx + ret_r - 4, cy), QPointF(cx + ret_r + 8, cy))
        p.drawLine(QPointF(cx, cy - ret_r - 8), QPointF(cx, cy - ret_r + 4))
        p.drawLine(QPointF(cx, cy + ret_r - 4), QPointF(cx, cy + ret_r + 8))

        # Top-left & Top-right HUD readouts
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.setPen(state_col)
        p.drawText(14, 24, f"ROBOT EYE VIEW  |  STATE: {self.agent_state}")
        p.setPen(QColor("#e2e8f0"))
        p.drawText(14, 42, f"INTENT: {self.action_name}  (v={self.linear_speed:+.2f} m/s, w={self.angular_speed:+.2f} rad/s)")

        # Bottom peripheral clearance bars (Left / Front / Right)
        bar_y = h - 34
        p.setFont(QFont("Consolas", 8.5, QFont.Weight.Bold))
        for idx, (lbl, val) in enumerate(
            [
                ("LEFT", self.left_clearance),
                ("FRONT", self.front_clearance),
                ("RIGHT", self.right_clearance),
            ]
        ):
            bx = 18 + idx * ((w - 36) / 3.0)
            bw = (w - 60) / 3.0
            p.setPen(QColor("#94a3b8"))
            p.drawText(int(bx), int(bar_y - 5), f"{lbl}: {val:.2f} m")
            p.fillRect(QRectF(bx, bar_y, bw, 8), QColor("#1e293b"))
            fill_frac = max(0.0, min(1.0, val / 3.0))
            bar_col = QColor("#ef4444") if val < 0.55 else (QColor("#f59e0b") if val < 1.1 else QColor("#22c55e"))
            p.fillRect(QRectF(bx, bar_y, bw * fill_frac, 8), bar_col)

        if self.agent_state == "THINKING":
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            p.setPen(QColor("#e9d5ff"))
            p.drawText(
                QRectF(0, cy + ret_r + 12, w, 28),
                Qt.AlignmentFlag.AlignCenter,
                "CONSULTING QRAEZEV 3D DAG BRAIN...",
            )


class RobotVisionWidget(QWidget):
    """Tab widget combining FirstPersonCanvas with FOV slider, AR toggle, and Pop-Out window."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._popout_window: QWidget | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        bar = QHBoxLayout()
        self.lbl_fov = QLabel("Eye FOV: 120°")
        self.lbl_fov.setStyleSheet("color: #cbd5e1; font-weight: 600;")
        bar.addWidget(self.lbl_fov)

        self.fov_slider = QSlider(Qt.Orientation.Horizontal)
        self.fov_slider.setRange(70, 160)
        self.fov_slider.setValue(120)
        self.fov_slider.setFixedWidth(130)
        self.fov_slider.valueChanged.connect(self._on_fov_changed)
        bar.addWidget(self.fov_slider)

        self.chk_ar = QCheckBox("Cognitive AR HUD")
        self.chk_ar.setChecked(True)
        self.chk_ar.toggled.connect(self._on_ar_toggled)
        bar.addWidget(self.chk_ar)

        bar.addStretch(1)
        self.btn_popout = QPushButton("Pop Out Window")
        self.btn_popout.setFixedHeight(26)
        self.btn_popout.clicked.connect(self._toggle_popout)
        bar.addWidget(self.btn_popout)
        root.addLayout(bar)

        self.fpv_canvas = FirstPersonCanvas()
        root.addWidget(self.fpv_canvas, stretch=1)

    def _on_fov_changed(self, val: int) -> None:
        self.lbl_fov.setText(f"Eye FOV: {val}°")
        self.fpv_canvas.fov_deg = float(val)
        self.fpv_canvas.update()

    def _on_ar_toggled(self, checked: bool) -> None:
        self.fpv_canvas.show_ar_hud = checked
        self.fpv_canvas.update()

    def _toggle_popout(self) -> None:
        if self._popout_window is None:
            win = QWidget(None, Qt.WindowType.Window)
            win.setWindowTitle("ROVENTRA — Live First-Person Robot Vision")
            win.resize(760, 480)
            win.setStyleSheet("background-color: #0b1120;")
            lay = QVBoxLayout(win)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(self.fpv_canvas)
            win.closeEvent = self._on_popout_closed  # type: ignore[method-assign]
            self._popout_window = win
            self.btn_popout.setText("Dock Back")
            win.show()
        else:
            self._dock_back()

    def _on_popout_closed(self, event) -> None:
        self._dock_back()
        event.accept()

    def _dock_back(self) -> None:
        if self._popout_window is not None:
            win = self._popout_window
            self._popout_window = None
            self.layout().addWidget(self.fpv_canvas, stretch=1)
            self.btn_popout.setText("Pop Out Window")
            win.close()

    def update_vision(
        self,
        scan: RangeScan | None,
        agent_state: str,
        action_name: str,
        linear_speed: float,
        angular_speed: float,
        front_clearance: float,
        left_clearance: float,
        right_clearance: float,
        is_colliding: bool = False,
    ) -> None:
        self.fpv_canvas.update_vision(
            scan=scan,
            agent_state=agent_state,
            action_name=action_name,
            linear_speed=linear_speed,
            angular_speed=angular_speed,
            front_clearance=front_clearance,
            left_clearance=left_clearance,
            right_clearance=right_clearance,
            is_colliding=is_colliding,
        )
