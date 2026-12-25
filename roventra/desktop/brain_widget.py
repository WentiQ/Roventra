"""Embedded interactive 3D Qraezev DAG Brain widget with SolidWorks views."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from roventra.brain_plot import (
    STANDARD_VIEWS,
    _node_parameter_vector,
    compute_even_random_cube_layout,
    project_nd_to_3d,
)
from roventra.cognition.qraezev import QraezevBrain


class Brain3DWidget(QWidget):
    """Live embedded 3D Matplotlib DAG Brain viewer inside Qt."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode: str = "PCA (9D->3D)"
        self._spread_state: dict = {}
        self._last_sig: tuple[int, int, str] | None = None
        self._current_view: tuple[float, float] = STANDARD_VIEWS["Iso"]

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        # Toolbar row: Mode selector + SolidWorks standard views + Export PNG
        bar = QHBoxLayout()
        bar.setSpacing(5)
        bar.addWidget(QLabel("Layout:"))

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["PCA (9D->3D)", "Evenly Spread Cube", "Dual Side-by-Side"])
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        bar.addWidget(self.mode_combo)

        bar.addSpacing(6)
        for vname in STANDARD_VIEWS:
            btn = QPushButton(vname)
            btn.setFixedHeight(26)
            btn.setProperty("compact", True)
            btn.clicked.connect(lambda _c=False, v=vname: self.set_standard_view(v))
            bar.addWidget(btn)

        bar.addStretch(1)
        save_btn = QPushButton("Save PNG")
        save_btn.setFixedHeight(26)
        save_btn.clicked.connect(self._export_png)
        bar.addWidget(save_btn)
        root.addLayout(bar)

        # Embedded dark Matplotlib 3D figure
        self.figure = Figure(figsize=(7.0, 5.2), facecolor="#0b1120")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        root.addWidget(self.canvas, stretch=1)

        self._axes: list = []
        self._rebuild_axes()

    def _rebuild_axes(self) -> None:
        self.figure.clear()
        self._axes = []
        if self._mode == "Dual Side-by-Side":
            self._axes.append(self.figure.add_subplot(121, projection="3d"))
            self._axes.append(self.figure.add_subplot(122, projection="3d"))
            self.figure.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04, wspace=0.04)
        else:
            self._axes.append(self.figure.add_subplot(111, projection="3d"))
            self.figure.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04)
        for ax in self._axes:
            self._style_axis(ax)
            ax.view_init(*self._current_view)

    @staticmethod
    def _style_axis(ax) -> None:
        ax.set_facecolor("#0b1120")
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor((0.06, 0.09, 0.16, 0.95))
            pane.set_edgecolor((0.20, 0.27, 0.38, 0.55))
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.zaxis.label.set_color("#cbd5e1")
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(-1.0, 1.0)

    def _on_mode_changed(self, text: str) -> None:
        self._mode = text
        self._last_sig = None
        self._rebuild_axes()
        self.canvas.draw_idle()

    def set_standard_view(self, name: str) -> None:
        elev, azim = STANDARD_VIEWS[name]
        self._current_view = (elev, azim)
        for ax in self._axes:
            ax.view_init(elev=elev, azim=azim)
        self.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        ax = event.inaxes
        if ax not in self._axes:
            return
        scale = 0.88 if event.button == "up" else 1.14
        for getter, setter in (
            (ax.get_xlim3d, ax.set_xlim3d),
            (ax.get_ylim3d, ax.set_ylim3d),
            (ax.get_zlim3d, ax.set_zlim3d),
        ):
            lo, hi = getter()
            mid = 0.5 * (lo + hi)
            half = max(0.35, min(6.0, 0.5 * (hi - lo) * scale))
            setter((mid - half, mid + half))
        self.canvas.draw_idle()

    def _export_png(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save 3D Brain Graph", "roventra_3d_brain.png", "PNG Image (*.png)"
        )
        if path_str:
            self.figure.savefig(Path(path_str), dpi=160, bbox_inches="tight", facecolor="#0b1120")

    def update_from_brain(self, brain: QraezevBrain, force: bool = False) -> None:
        """Refresh 3D brain plot whenever node/edge counts change."""
        nodes = brain.failure_memory.nodes
        edges = brain.failure_memory.all_edges()
        sig = (len(nodes), len(edges), self._mode)
        if not force and self._last_sig == sig:
            return

        node_dicts = [
            {
                "node_id": n.node_id,
                "failure": {
                    "front_clearance": n.failure.front_clearance,
                    "left_clearance": n.failure.left_clearance,
                    "right_clearance": n.failure.right_clearance,
                    "min_clearance": n.failure.min_clearance,
                    "obstacle_density": n.failure.obstacle_density,
                },
                "solution": {
                    "linear_speed": n.solution.linear_speed,
                    "angular_speed": n.solution.angular_speed,
                    "clearance_after": n.solution.clearance_after,
                    "progress_score": n.solution.progress_score,
                },
            }
            for n in nodes
        ]
        edge_dicts = [
            {"source_id": e.source_id, "target_id": e.target_id, "strength": e.strength}
            for e in edges
        ]

        proj_coords: dict[str, tuple[float, float, float]] = {}
        if node_dicts:
            vecs = [_node_parameter_vector(d) for d in node_dicts]
            pts = project_nd_to_3d(vecs, bound=0.95)
            proj_coords = {d["node_id"]: p for d, p in zip(node_dicts, pts)}

        spread_coords = compute_even_random_cube_layout(
            node_dicts, layout_state=self._spread_state, bound=0.95
        )

        # Preserve camera orientation
        views = [(getattr(ax, "elev", 25.0), getattr(ax, "azim", -45.0)) for ax in self._axes]

        def draw_panel(ax, coords, title, labels, view):
            ax.cla()
            self._style_axis(ax)
            if node_dicts:
                xs = [coords[d["node_id"]][0] for d in node_dicts]
                ys = [coords[d["node_id"]][1] for d in node_dicts]
                zs = [coords[d["node_id"]][2] for d in node_dicts]
                ax.scatter(xs, ys, zs, c="#ef4444", s=26, alpha=0.92, edgecolors="#7f1d1d", linewidths=0.5)

            step = max(1, len(edge_dicts) // 4000)
            for e in edge_dicts[::step]:
                u, v = e["source_id"], e["target_id"]
                if u in coords and v in coords:
                    c1, c2 = coords[u], coords[v]
                    w = max(0.05, min(1.0, float(e["strength"])))
                    ax.plot(
                        [c1[0], c2[0]],
                        [c1[1], c2[1]],
                        [c1[2], c2[2]],
                        color="#3b82f6",
                        alpha=0.12 + 0.20 * w,
                        linewidth=0.25 + 0.30 * w,
                    )
            ax.set_xlabel(labels[0], fontsize=8)
            ax.set_ylabel(labels[1], fontsize=8)
            ax.set_zlabel(labels[2], fontsize=8)
            ax.set_title(title, color="#f8fafc", fontsize=9.5, fontweight="bold")
            ax.view_init(elev=view[0], azim=view[1])

        if self._mode == "Dual Side-by-Side" and len(self._axes) == 2:
            draw_panel(
                self._axes[0],
                proj_coords,
                f"PCA 9D->3D ({len(nodes)} Nodes, {len(edges):,} Edges)",
                ("PC1", "PC2", "PC3"),
                views[0],
            )
            draw_panel(
                self._axes[1],
                spread_coords,
                f"Evenly Spread 3D Cube ({len(nodes)} Nodes)",
                ("Cube X", "Cube Y", "Cube Z"),
                views[1],
            )
        elif self._mode == "Evenly Spread Cube":
            draw_panel(
                self._axes[0],
                spread_coords,
                f"Evenly Spread 3D Brain ({len(nodes)} Nodes, {len(edges):,} Edges)",
                ("Cube X", "Cube Y", "Cube Z"),
                views[0],
            )
        else:
            draw_panel(
                self._axes[0],
                proj_coords,
                f"Qraezev 3D DAG Brain ({len(nodes)} Nodes, {len(edges):,} Edges)",
                ("PC1 (9D->3D)", "PC2 (9D->3D)", "PC3 (9D->3D)"),
                views[0],
            )

        self._last_sig = sig
        self.canvas.draw_idle()
