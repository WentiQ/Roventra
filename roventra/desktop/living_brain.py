"""Full-Screen 60 FPS 'Living Brain' 3D neural visualizer with real-time biological effects."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from roventra.brain_plot import _node_parameter_vector, project_nd_to_3d
from roventra.cognition.failure_memory import ConsolidationEvent, FailureSolutionNode
from roventra.cognition.qraezev import QraezevBrain


@dataclass
class _VanishGhost:
    pos_3d: np.ndarray
    color: QColor
    age: float = 0.0
    duration: float = 1.5


@dataclass
class _BirthEffect:
    node_id: str
    age: float = 0.0
    duration: float = 1.6


@dataclass
class _RewireFlash:
    src_id: str
    dst_id: str
    age: float = 0.0
    duration: float = 1.8


@dataclass
class _SignalPulse:
    src_id: str
    dst_id: str
    t: float = 0.0
    speed: float = 1.4
    color: QColor = field(default_factory=lambda: QColor("#e879f9"))


def _neuron_color(node: FailureSolutionNode) -> QColor:
    """Color neurons by their behavioral/consolidation parameters."""
    if node.is_consolidated:
        return QColor("#facc15")  # Luminous gold for consolidated meta-neurons
    act = node.solution.action_name
    if "left" in act:
        return QColor("#38bdf8")  # Electric cyan
    if "right" in act:
        return QColor("#f43f5e")  # Neon coral-red
    if "forward" in act:
        return QColor("#22c55e")  # Bio-emerald
    if "backward" in act:
        return QColor("#f59e0b")  # Warm amber
    return QColor("#a855f7")


def _edge_color(strength: float, alpha: int) -> QColor:
    """Color edges smoothly by connection strength (indigo -> cyan -> violet)."""
    s = max(0.0, min(1.0, strength))
    if s < 0.5:
        u = s * 2.0
        r = int(59 + (56 - 59) * u)
        g = int(130 + (189 - 130) * u)
        b = int(246 + (248 - 246) * u)
    else:
        u = (s - 0.5) * 2.0
        r = int(56 + (192 - 56) * u)
        g = int(189 + (132 - 189) * u)
        b = int(248 + (252 - 248) * u)
    return QColor(r, g, b, alpha)


class LivingBrainCanvas(QWidget):
    """Edge-to-edge 60 FPS 3D organic brain canvas with floating neurons & 4 real-time effects."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.setMouseTracking(True)

        self._nodes: dict[str, FailureSolutionNode] = {}
        self._base_pos: dict[str, np.ndarray] = {}
        self._phases: dict[str, tuple[float, float, float]] = {}
        self._edges: list[tuple[str, str, float]] = []

        self._vanish_ghosts: list[_VanishGhost] = []
        self._birth_fx: dict[str, _BirthEffect] = {}
        self._rewire_fx: list[_RewireFlash] = []
        self._pulses: list[_SignalPulse] = []

        self._thinking_active: bool = False
        self._active_helpers: set[str] = set()
        self._status_banner: str = ""
        self._banner_timer: float = 0.0

        # 3D camera state
        self._yaw: float = 0.55
        self._pitch: float = 0.32
        self._zoom: float = 1.0
        self._auto_orbit: bool = True
        self._drag_start: QPointF | None = None
        self._time: float = 0.0
        self._rng = random.Random(42)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._anim_timer.start(33)  # ~30-60 FPS smooth animation

    def set_thinking(self, active: bool, helper_ids: tuple[str, ...] = ()) -> None:
        """Activate/deactivate THINKING electrical signal flow across helper edges."""
        self._thinking_active = active
        self._active_helpers = set(helper_ids)
        if active:
            self._spawn_thinking_pulses(count=14)

    def sync_brain(self, brain: QraezevBrain) -> None:
        """Synchronize live FailureBrainMemory nodes & edges, detecting newly born neurons."""
        new_nodes = {n.node_id: n for n in brain.failure_memory.nodes}
        prev_ids = set(self._nodes.keys())
        cur_ids = set(new_nodes.keys())
        added_ids = cur_ids - prev_ids

        # Compute smooth 3D coordinates for all live nodes
        if new_nodes:
            ordered = list(new_nodes.values())
            node_dicts = [
                {
                    "node_id": n.node_id,
                    "failure": asdict(n.failure),
                    "solution": asdict(n.solution),
                }
                for n in ordered
            ]
            vecs = [_node_parameter_vector(d) for d in node_dicts]
            pts = project_nd_to_3d(vecs, bound=0.92)
            for n, p in zip(ordered, pts):
                self._base_pos[n.node_id] = np.array(p, dtype=np.float64)
                if n.node_id not in self._phases:
                    self._phases[n.node_id] = (
                        self._rng.uniform(0.0, 2.0 * math.pi),
                        self._rng.uniform(0.0, 2.0 * math.pi),
                        self._rng.uniform(0.0, 2.0 * math.pi),
                    )

        # Trigger birth effect for newly created neurons (when not initial load)
        if prev_ids and added_ids:
            for nid in added_ids:
                self._birth_fx[nid] = _BirthEffect(node_id=nid)
            self._status_banner = f"NEW SYNAPSE FORMED (+{len(added_ids)} Neuron)"
            self._banner_timer = 2.0

        self._nodes = new_nodes
        self._edges = [
            (e.source_id, e.target_id, e.strength) for e in brain.failure_memory.all_edges()
        ]

    def trigger_consolidation_fx(self, event: ConsolidationEvent, brain: QraezevBrain) -> None:
        """Play vanishing-old-neuron + golden-rewiring + meta-neuron-birth effects."""
        # 1. Capture vanishing ghosts at old positions before syncing
        for old_id in event.vanished_node_ids[:90]:
            pos = self._base_pos.get(old_id)
            old_node = self._nodes.get(old_id)
            if pos is not None:
                col = _neuron_color(old_node) if old_node else QColor("#f43f5e")
                self._vanish_ghosts.append(_VanishGhost(pos_3d=pos.copy(), color=col))

        # 2. Sync new compressed brain
        self.sync_brain(brain)

        # 3. Birth effects on new Meta-Neurons + golden rewiring flashes
        for mid in event.new_meta_node_ids:
            self._birth_fx[mid] = _BirthEffect(node_id=mid, duration=2.2)

        sample_edges = list(event.rewired_edges)
        self._rng.shuffle(sample_edges)
        for u, v in sample_edges[:120]:
            self._rewire_fx.append(_RewireFlash(src_id=u, dst_id=v))

        self._status_banner = (
            f"BRAIN CONSOLIDATED: {event.nodes_before}→{event.nodes_after} Neurons  |  "
            f"{event.edges_before:,}→{event.edges_after:,} Edges (Rewired)"
        )
        self._banner_timer = 4.0

    def _spawn_thinking_pulses(self, count: int = 10) -> None:
        if not self._edges:
            return
        candidates = [
            (u, v)
            for u, v, _ in self._edges
            if not self._active_helpers or u in self._active_helpers or v in self._active_helpers
        ]
        if not candidates:
            candidates = [(u, v) for u, v, _ in self._edges]
        for _ in range(min(count, len(candidates))):
            u, v = self._rng.choice(candidates)
            col = QColor("#e879f9") if self._rng.random() < 0.6 else QColor("#38bdf8")
            self._pulses.append(
                _SignalPulse(src_id=u, dst_id=v, t=0.0, speed=self._rng.uniform(0.9, 1.9), color=col)
            )

    def _on_anim_tick(self) -> None:
        dt = 0.033
        self._time += dt
        if self._auto_orbit and self._drag_start is None:
            self._yaw += 0.16 * dt

        if self._banner_timer > 0.0:
            self._banner_timer = max(0.0, self._banner_timer - dt)

        # Ambient background neural sparks + intense THINKING bursts
        if self._thinking_active and len(self._pulses) < 42:
            self._spawn_thinking_pulses(count=5)
        elif self._edges and len(self._pulses) < 8 and self._rng.random() < 0.25:
            self._spawn_thinking_pulses(count=1)

        # Advance pulses
        alive_pulses = []
        for pulse in self._pulses:
            pulse.t += pulse.speed * dt
            if pulse.t < 1.0:
                alive_pulses.append(pulse)
        self._pulses = alive_pulses

        # Advance vanishing ghosts
        self._vanish_ghosts = [g for g in self._vanish_ghosts if (setattr(g, "age", g.age + dt) or True) and g.age < g.duration]

        # Advance birth effects
        expired_births = []
        for nid, fx in self._birth_fx.items():
            fx.age += dt
            if fx.age >= fx.duration:
                expired_births.append(nid)
        for nid in expired_births:
            self._birth_fx.pop(nid, None)

        # Advance rewiring flashes
        self._rewire_fx = [r for r in self._rewire_fx if (setattr(r, "age", r.age + dt) or True) and r.age < r.duration]

        self.update()

    def wheelEvent(self, event) -> None:
        factor = 1.10 if event.angleDelta().y() > 0 else 0.91
        self._zoom = max(0.45, min(3.5, self._zoom * factor))
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            d = event.position() - self._drag_start
            self._yaw += d.x() * 0.008
            self._pitch = max(-1.35, min(1.35, self._pitch + d.y() * 0.008))
            self._drag_start = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = None

    def _project_3d(self, p3: np.ndarray, w: float, h: float) -> tuple[float, float, float]:
        """Project 3D point to full-bleed screen coordinates (sx, sy, depth_scale)."""
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)

        # Rotate Y (yaw) then X (pitch)
        x1 = p3[0] * cy - p3[2] * sy
        z1 = p3[0] * sy + p3[2] * cy
        y2 = p3[1] * cp - z1 * sp
        z2 = p3[1] * sp + z1 * cp

        cam_dist = 3.0 / self._zoom
        persp = cam_dist / max(0.45, cam_dist + z2)
        # Stretch naturally across the full screen width & height
        sx = w * 0.5 + x1 * (w * 0.44) * persp
        sy = h * 0.5 - y2 * (h * 0.44) * persp
        return sx, sy, persp

    def _floating_pos(self, nid: str) -> np.ndarray:
        base = self._base_pos[nid]
        px, py, pz = self._phases.get(nid, (0.0, 0.0, 0.0))
        amp = 0.032
        return np.array(
            [
                base[0] + amp * math.sin(self._time * 1.15 + px),
                base[1] + amp * math.cos(self._time * 0.95 + py),
                base[2] + amp * math.sin(self._time * 1.05 + pz),
            ],
            dtype=np.float64,
        )

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))

        # Deep cosmic neural backdrop filling 100% edge-to-edge
        bg = QRadialGradient(w * 0.5, h * 0.5, max(w, h) * 0.72)
        bg.setColorAt(0.0, QColor("#0d152b") if not self._thinking_active else QColor("#1b1033"))
        bg.setColorAt(1.0, QColor("#03060f"))
        p.fillRect(QRectF(0, 0, w, h), bg)

        # Project all live floating neurons
        proj: dict[str, tuple[float, float, float]] = {}
        for nid in self._nodes:
            if nid in self._base_pos:
                proj[nid] = self._project_3d(self._floating_pos(nid), w, h)

        # 1. Draw translucent parameter-colored edges (capped sampling for 60 FPS smoothness)
        edge_step = max(1, len(self._edges) // 3200)
        for u, v, strength in self._edges[::edge_step]:
            if u not in proj or v not in proj:
                continue
            x1, y1, _ = proj[u]
            x2, y2, _ = proj[v]
            # Animate newly born neuron edges growing outward
            if v in self._birth_fx:
                frac = min(1.0, self._birth_fx[v].age / 0.55)
                x2 = x1 + (x2 - x1) * frac
                y2 = y1 + (y2 - y1) * frac
            alpha = int(18 + 52 * strength)
            p.setPen(QPen(_edge_color(strength, alpha), 0.55 + 0.55 * strength))
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 2. Effect: Golden synaptic rewiring flashes (after consolidation)
        for rf in self._rewire_fx:
            if rf.src_id in proj and rf.dst_id in proj:
                x1, y1, _ = proj[rf.src_id]
                x2, y2, _ = proj[rf.dst_id]
                fade = max(0.0, 1.0 - rf.age / rf.duration)
                p.setPen(QPen(QColor(250, 204, 21, int(230 * fade)), 1.4 + 1.4 * fade))
                p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 3. Effect: THINKING / ambient electrical signal pulses travelling along synapses
        for pulse in self._pulses:
            if pulse.src_id in proj and pulse.dst_id in proj:
                x1, y1, _ = proj[pulse.src_id]
                x2, y2, _ = proj[pulse.dst_id]
                px = x1 + (x2 - x1) * pulse.t
                py = y1 + (y2 - y1) * pulse.t
                tx = x1 + (x2 - x1) * max(0.0, pulse.t - 0.14)
                ty = y1 + (y2 - y1) * max(0.0, pulse.t - 0.14)

                p.setPen(QPen(pulse.color, 2.2))
                p.drawLine(QPointF(tx, ty), QPointF(px, py))
                glow = QRadialGradient(px, py, 9.0)
                glow.setColorAt(0.0, QColor(255, 255, 255, 240))
                glow.setColorAt(0.4, QColor(pulse.color.red(), pulse.color.green(), pulse.color.blue(), 180))
                glow.setColorAt(1.0, QColor(pulse.color.red(), pulse.color.green(), pulse.color.blue(), 0))
                p.setBrush(QBrush(glow))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(px, py), 9.0, 9.0)

        # 4. Effect: Vanishing old neurons dissolving into shrinking crimson/violet halos
        for ghost in self._vanish_ghosts:
            gx, gy, gscale = self._project_3d(ghost.pos_3d, w, h)
            fade = max(0.0, 1.0 - ghost.age / ghost.duration)
            ring_r = max(2.0, (16.0 * fade + 3.0) * gscale)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(244, 63, 94, int(210 * fade)), 1.6))
            p.drawEllipse(QPointF(gx, gy), ring_r, ring_r)
            p.setBrush(QBrush(QColor(ghost.color.red(), ghost.color.green(), ghost.color.blue(), int(140 * fade))))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(gx, gy), max(1.5, 4.5 * fade * gscale), max(1.5, 4.5 * fade * gscale))

        # 5. Draw live neurons depth-sorted (back -> front) with glowing auras & birth shockwaves
        sorted_ids = sorted(proj.keys(), key=lambda nid: proj[nid][2])
        for nid in sorted_ids:
            sx, sy, persp = proj[nid]
            node = self._nodes[nid]
            col = _neuron_color(node)
            base_r = (5.0 + min(6.5, 1.8 * math.log1p(node.merged_count))) * persp
            if node.is_consolidated:
                base_r *= 1.25

            # Glowing aura
            aura_r = base_r * (3.0 if node.is_consolidated else 2.2)
            aura = QRadialGradient(sx, sy, aura_r)
            aura.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), 155))
            aura.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
            p.setBrush(QBrush(aura))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(sx, sy), aura_r, aura_r)

            # Core neuron body
            p.setBrush(QBrush(col))
            p.setPen(QPen(QColor(255, 255, 255, 185), 0.9))
            p.drawEllipse(QPointF(sx, sy), base_r, base_r)

            # Effect: New neuron birth shockwave ring
            if nid in self._birth_fx:
                bf = self._birth_fx[nid]
                prog = bf.age / bf.duration
                ring_r = base_r + 36.0 * prog
                alpha = int(235 * (1.0 - prog))
                ring_col = QColor(250, 204, 21, alpha) if node.is_consolidated else QColor(56, 189, 248, alpha)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(ring_col, 2.2 * (1.0 - prog) + 0.6))
                p.drawEllipse(QPointF(sx, sy), ring_r, ring_r)

        # 6. Minimal floating cinematic HUD overlay
        p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        p.setPen(QColor(226, 232, 240, 210))
        meta_cnt = sum(1 for n in self._nodes.values() if n.is_consolidated)
        p.drawText(
            18,
            28,
            f"QRAEZEV LIVING BRAIN  |  {len(self._nodes)} NEURONS ({meta_cnt} META)  |  {len(self._edges):,} SYNAPSES",
        )
        if self._thinking_active:
            p.setPen(QColor("#e879f9"))
            p.drawText(18, 48, "● NEURAL SIGNAL FLOW ACTIVE (THINKING)")
        elif self._banner_timer > 0.0 and self._status_banner:
            p.setPen(QColor("#facc15"))
            p.drawText(18, 48, f"✦ {self._status_banner}")

        # Bottom-left compact color legend
        p.setFont(QFont("Segoe UI", 8.5, QFont.Weight.Bold))
        legend_items = [
            ("#facc15", "Meta-Neuron (Consolidated)"),
            ("#38bdf8", "Left Recovery"),
            ("#f43f5e", "Right Recovery"),
            ("#22c55e", "Forward"),
            ("#f59e0b", "Reverse"),
        ]
        lx = 18.0
        ly = h - 18.0
        for hex_c, lbl in legend_items:
            p.setBrush(QBrush(QColor(hex_c)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(lx + 4, ly - 4), 4.2, 4.2)
            p.setPen(QColor(203, 213, 225, 200))
            p.drawText(int(lx + 13), int(ly), lbl)
            lx += 155.0 if "Meta" in lbl else 108.0


class FullScreenLivingBrainWindow(QWidget):
    """Edge-to-edge full-screen Living Brain window (Esc / F11 to exit)."""

    def __init__(self, on_consolidate_cb=None) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("ROVENTRA — Full-Screen Living Brain (Esc / F11 to Exit)")
        self.setStyleSheet("background-color: #03060f;")
        self._on_consolidate_cb = on_consolidate_cb

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.canvas = LivingBrainCanvas(self)
        lay.addWidget(self.canvas, stretch=1)

        # Floating top-right transparent control buttons
        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(0, 12, 16, 0)
        ctrl.addStretch(1)

        btn_style = (
            "QPushButton { background-color: rgba(15, 23, 42, 185); color: #e2e8f0; "
            "border: 1px solid rgba(56, 189, 248, 130); border-radius: 6px; padding: 5px 11px; font-weight: 600; }"
            "QPushButton:hover { background-color: rgba(30, 41, 59, 230); border-color: #38bdf8; }"
        )

        self.btn_orbit = QPushButton("Orbit: ON", self.canvas)
        self.btn_orbit.setStyleSheet(btn_style)
        self.btn_orbit.clicked.connect(self._toggle_orbit)

        self.btn_consolidate = QPushButton("Consolidate Now", self.canvas)
        self.btn_consolidate.setStyleSheet(btn_style)
        self.btn_consolidate.clicked.connect(self._trigger_consolidate)

        self.btn_exit = QPushButton("Exit Full Screen (Esc)", self.canvas)
        self.btn_exit.setStyleSheet(btn_style)
        self.btn_exit.clicked.connect(self.close)

        self._overlay_bar = QWidget(self.canvas)
        self._overlay_bar.setStyleSheet("background: transparent;")
        obar_lay = QHBoxLayout(self._overlay_bar)
        obar_lay.setContentsMargins(0, 0, 0, 0)
        obar_lay.setSpacing(8)
        obar_lay.addWidget(self.btn_orbit)
        obar_lay.addWidget(self.btn_consolidate)
        obar_lay.addWidget(self.btn_exit)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._overlay_bar.adjustSize()
        self._overlay_bar.move(self.width() - self._overlay_bar.width() - 18, 12)

    def _toggle_orbit(self) -> None:
        self.canvas._auto_orbit = not self.canvas._auto_orbit
        self.btn_orbit.setText("Orbit: ON" if self.canvas._auto_orbit else "Orbit: OFF")

    def _trigger_consolidate(self) -> None:
        if self._on_consolidate_cb is not None:
            self._on_consolidate_cb()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_F11):
            self.close()
            return
        super().keyPressEvent(event)
