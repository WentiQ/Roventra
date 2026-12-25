"""ROVENTRA Mission Control Centre — Standalone Windows Desktop Application."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import sys
import time
import webbrowser

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QIcon, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from roventra import __version__
from roventra.agents.qraezev_agent import AgentStepReport, QraezevAgent
from roventra.cognition.persistence import (
    archive_brain_snapshot,
    load_brain_state,
    save_brain_state,
)
from roventra.cognition.qraezev import QraezevBrain
from roventra.desktop.assets import get_brain_path, get_icon_path
from roventra.desktop.brain_widget import Brain3DWidget
from roventra.desktop.fpv_widget import RobotVisionWidget
from roventra.desktop.living_brain import FullScreenLivingBrainWindow, LivingBrainCanvas
from roventra.desktop.sim_canvas import SimulationCanvas
from roventra.desktop.telemetry_widget import TelemetryChartsWidget
from roventra.desktop.updater import (
    UpdateInfo,
    apply_update_and_restart,
    check_for_updates,
    create_desktop_shortcut,
    download_update,
)
from roventra.simulation.environments import (
    DynamicObstacle,
    DynamicWorld2D,
    create_corridor_maze,
    create_pillar_field,
    create_random_acre_world,
    create_random_solvable_maze,
)
from roventra.simulation.physics import step_robot_with_collision
from roventra.simulation.robot import Pose2D, SimulatedRobot
from roventra.simulation.sensors import RangeSensorConfig, SimulatedRangeSensor
from roventra.simulation.world import create_demo_world

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QFrame#Panel, QFrame#KpiCard {
    background-color: #111827;
    border: 1px solid #1e293b;
    border-radius: 8px;
}
QFrame#UpdateBanner {
    background-color: #172554;
    border: 1px solid #38bdf8;
    border-radius: 6px;
}
QPushButton {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0284c7;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: white;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#DangerBtn {
    background-color: #7f1d1d;
    border-color: #ef4444;
    color: #fee2e2;
}
QPushButton#DangerBtn:hover {
    background-color: #991b1b;
}
QPushButton#UpdateBtn {
    background-color: #16a34a;
    border-color: #4ade80;
    color: white;
}
QPushButton#UpdateBtn:hover {
    background-color: #15803d;
}
QPushButton[compact="true"] {
    padding: 3px 7px;
    font-size: 11px;
}
QComboBox {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 6px;
    background-color: #0b1120;
}
QTabBar::tab {
    background-color: #111827;
    color: #94a3b8;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}
QTextEdit {
    background-color: #070b14;
    color: #cbd5e1;
    border: 1px solid #1e293b;
    border-radius: 6px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 11px;
}
QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    color: white;
}
QProgressBar::chunk {
    background-color: #22c55e;
    border-radius: 3px;
}
"""

ENVIRONMENTS = [
    ("Demo Arena", "demo"),
    ("Corridor Maze", "corridor"),
    ("Pillar Field", "pillars"),
    ("Dynamic Arena", "dynamic"),
    ("100-Acre Random Map", "100acre"),
    ("Random Solvable Maze", "maze"),
]

STATE_COLORS = {
    "EXPLORING": ("#0ea5e9", "#082f49"),
    "THINKING": ("#c084fc", "#3b0764"),
    "APPLYING_BRAIN": ("#22c55e", "#052e16"),
    "FALLBACK_ESCAPE": ("#f59e0b", "#451a03"),
    "HUMAN_TEACHING": ("#38bdf8", "#0c4a6e"),
    "SOLVED": ("#4ade80", "#052e16"),
    "PAUSED": ("#94a3b8", "#1e293b"),
}


class UpdateCheckWorker(QThread):
    """Background thread checking GitHub Releases without blocking UI."""

    finished_check = Signal(object)

    def run(self) -> None:
        info = check_for_updates(current_version=__version__)
        self.finished_check.emit(info)


class UpdateDownloadWorker(QThread):
    """Background thread downloading a release .exe with progress updates."""

    progress = Signal(int)
    finished_download = Signal(object, str)

    def __init__(self, update_info: UpdateInfo) -> None:
        super().__init__()
        self._info = update_info

    def run(self) -> None:
        try:
            exe_path = download_update(self._info, progress_cb=self.progress.emit)
            self.finished_download.emit(exe_path, "")
        except Exception as exc:
            self.finished_download.emit(None, str(exc))


class KpiCard(QFrame):
    """Compact glowing metric card in the top telemetry strip."""

    def __init__(self, title: str, accent: str = "#38bdf8") -> None:
        super().__init__()
        self.setObjectName("KpiCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("color: #94a3b8; font-size: 10px; font-weight: 600; text-transform: uppercase;")
        self.lbl_value = QLabel("0")
        self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 18px; font-weight: 700;")

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_value)

    def set_value(self, text: str) -> None:
        self.lbl_value.setText(text)


class RoventraControlCentre(QMainWindow):
    """Full desktop Mission Control Centre for ROVENTRA + Qraezev."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"ROVENTRA Mission Control Centre — v{__version__}")
        self.resize(1460, 880)

        icon_path = get_icon_path()
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        # Persistent brain state
        self.brain_path = get_brain_path()
        self.archive_path = self.brain_path.parent / "qraezev_brain_archive.jsonl"
        self.brain = QraezevBrain()
        loaded = load_brain_state(self.brain, self.brain_path)
        self._fullscreen_brain: FullScreenLivingBrainWindow | None = None

        # Simulation state
        self.running = False
        self.solved = False
        self.sim_time = 0.0
        self.total_distance = 0.0
        self.total_collisions = 0
        self.last_report: AgentStepReport | None = None
        self.last_state_logged: str = ""
        self.held_keys: set[int] = set()
        self.pad_linear = 0.0
        self.pad_angular = 0.0
        self.trail: list[tuple[float, float]] = []
        self.dynamic_arena = None
        self.goal_point: tuple[float, float] | None = None
        self.follow_camera = False

        # Auto-update state
        self._pending_update: UpdateInfo | None = None
        self._downloaded_update_exe: Path | None = None
        self._update_check_worker: UpdateCheckWorker | None = None
        self._update_dl_worker: UpdateDownloadWorker | None = None

        self._build_ui()
        self._load_environment("maze")
        self._log(
            f"Loaded persistent brain ({len(self.brain.failure_memory.nodes)} nodes, "
            f"{len(self.brain.failure_memory.all_edges())} DAG edges) from {self.brain_path}"
            if loaded
            else "Initialized fresh Qraezev 3D DAG brain."
        )

        # Main simulation timer
        self.sim_timer = QTimer(self)
        self.sim_timer.timeout.connect(self._on_sim_tick)
        self._update_timer_interval()

        # Check for GitHub updates asynchronously 1.5s after startup
        QTimer.singleShot(1500, lambda: self.trigger_update_check(silent_if_latest=True))

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(10, 8, 10, 8)
        main_lay.setSpacing(8)

        # 1. Top Header Bar
        header = QHBoxLayout()
        title_lbl = QLabel("ROVENTRA  //  MISSION CONTROL CENTRE")
        title_lbl.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title_lbl.setStyleSheet("color: #f8fafc; letter-spacing: 0.8px;")
        header.addWidget(title_lbl)

        ver_badge = QLabel(f"v{__version__}")
        ver_badge.setStyleSheet(
            "background-color: #1e293b; color: #38bdf8; border: 1px solid #334155; "
            "border-radius: 10px; padding: 2px 9px; font-weight: 700; font-size: 11px;"
        )
        header.addWidget(ver_badge)
        header.addStretch(1)

        self.state_pill = QLabel("PAUSED")
        self.state_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_pill.setMinimumWidth(145)
        self._set_state_pill("PAUSED")
        header.addWidget(self.state_pill)

        self.btn_fullscreen_brain = QPushButton("Full-Screen Living Brain (F11)")
        self.btn_fullscreen_brain.setObjectName("PrimaryBtn")
        self.btn_fullscreen_brain.clicked.connect(self.open_fullscreen_living_brain)
        header.addWidget(self.btn_fullscreen_brain)

        self.btn_check_update = QPushButton("Check Updates")
        self.btn_check_update.clicked.connect(lambda: self.trigger_update_check(silent_if_latest=False))
        header.addWidget(self.btn_check_update)
        main_lay.addLayout(header)

        # 2. Antigravity-style Update Banner (hidden until an update is found)
        self.update_banner = QFrame()
        self.update_banner.setObjectName("UpdateBanner")
        ub_lay = QHBoxLayout(self.update_banner)
        ub_lay.setContentsMargins(12, 6, 12, 6)
        self.lbl_update_msg = QLabel("Update available!")
        self.lbl_update_msg.setStyleSheet("color: #e0f2fe; font-weight: 600;")
        ub_lay.addWidget(self.lbl_update_msg, stretch=1)

        self.update_progress = QProgressBar()
        self.update_progress.setFixedWidth(180)
        self.update_progress.setVisible(False)
        ub_lay.addWidget(self.update_progress)

        self.btn_apply_update = QPushButton("Download & Restart to Update")
        self.btn_apply_update.setObjectName("UpdateBtn")
        self.btn_apply_update.clicked.connect(self._on_update_action_clicked)
        ub_lay.addWidget(self.btn_apply_update)

        btn_dismiss = QPushButton("Later")
        btn_dismiss.setProperty("compact", True)
        btn_dismiss.clicked.connect(lambda: self.update_banner.setVisible(False))
        ub_lay.addWidget(btn_dismiss)
        self.update_banner.setVisible(False)
        main_lay.addWidget(self.update_banner)

        # 3. Top KPI Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_nodes = KpiCard("Failure Nodes", "#ef4444")
        self.kpi_edges = KpiCard("DAG Edges", "#3b82f6")
        self.kpi_ml = KpiCard("ML Solve Rate", "#22c55e")
        self.kpi_dist = KpiCard("Distance (m)", "#38bdf8")
        self.kpi_lat = KpiCard("Step Latency", "#c084fc")
        self.kpi_places = KpiCard("Places / Col", "#f59e0b")
        for card in (
            self.kpi_nodes,
            self.kpi_edges,
            self.kpi_ml,
            self.kpi_dist,
            self.kpi_lat,
            self.kpi_places,
        ):
            kpi_row.addWidget(card)
        main_lay.addLayout(kpi_row)

        # 4. Main Workspace: Left Controls + Center 2D/3D/Telemetry Splitter
        body_split = QSplitter(Qt.Orientation.Horizontal)

        # Left Control Panel
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("Panel")
        ctrl_frame.setFixedWidth(255)
        ctrl_lay = QVBoxLayout(ctrl_frame)
        ctrl_lay.setContentsMargins(10, 10, 10, 10)
        ctrl_lay.setSpacing(8)

        ctrl_lay.addWidget(self._section_label("MISSION CONTROL"))
        self.env_combo = QComboBox()
        for label, key in ENVIRONMENTS:
            self.env_combo.addItem(label, key)
        self.env_combo.setCurrentIndex(5)  # Default: Random Solvable Maze
        self.env_combo.currentIndexChanged.connect(
            lambda _idx: self._load_environment(self.env_combo.currentData())
        )
        ctrl_lay.addWidget(self.env_combo)

        btn_row1 = QHBoxLayout()
        self.btn_start = QPushButton("Start")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.clicked.connect(self._toggle_running)
        btn_row1.addWidget(self.btn_start)

        btn_step = QPushButton("Step")
        btn_step.clicked.connect(self._step_once)
        btn_row1.addWidget(btn_step)

        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(lambda: self._load_environment(self.env_combo.currentData()))
        btn_row1.addWidget(btn_reset)
        ctrl_lay.addLayout(btn_row1)

        # Speed slider
        self.lbl_fps = QLabel("Simulation Speed: 15 FPS")
        self.lbl_fps.setStyleSheet("color: #94a3b8; font-size: 11px;")
        ctrl_lay.addWidget(self.lbl_fps)
        self.fps_slider = QSlider(Qt.Orientation.Horizontal)
        self.fps_slider.setRange(5, 30)
        self.fps_slider.setValue(15)
        self.fps_slider.valueChanged.connect(self._update_timer_interval)
        ctrl_lay.addWidget(self.fps_slider)

        # Display toggles
        self.chk_rays = QCheckBox("Show LiDAR Rays")
        self.chk_rays.setChecked(True)
        self.chk_rays.toggled.connect(self._sync_canvas_toggles)
        ctrl_lay.addWidget(self.chk_rays)

        self.chk_trail = QCheckBox("Show 4m Walked Trail")
        self.chk_trail.setChecked(True)
        self.chk_trail.toggled.connect(self._sync_canvas_toggles)
        ctrl_lay.addWidget(self.chk_trail)

        self.chk_follow = QCheckBox("Follow Robot Camera")
        self.chk_follow.toggled.connect(self._sync_canvas_toggles)
        ctrl_lay.addWidget(self.chk_follow)

        btn_reset_cam = QPushButton("Reset 2D View")
        btn_reset_cam.clicked.connect(lambda: self.sim_canvas.reset_view())
        ctrl_lay.addWidget(btn_reset_cam)

        # Manual Human-Teaching Pad
        ctrl_lay.addSpacing(4)
        ctrl_lay.addWidget(self._section_label("HUMAN RESCUE (WASD / PAD)"))
        pad_grid = QGridLayout()
        pad_grid.setSpacing(4)
        self._add_pad_button(pad_grid, "▲ W", 0, 1, 1.0, 0.0)
        self._add_pad_button(pad_grid, "◄ A", 1, 0, 0.0, 1.5)
        self._add_pad_button(pad_grid, "▼ S", 1, 1, -0.6, 0.0)
        self._add_pad_button(pad_grid, "► D", 1, 2, 0.0, -1.5)
        ctrl_lay.addLayout(pad_grid)

        # Brain & Desktop Controls
        ctrl_lay.addSpacing(4)
        ctrl_lay.addWidget(self._section_label("BRAIN CONSOLIDATION & APP"))

        lim_row = QHBoxLayout()
        lim_lbl = QLabel("Edge Limit:")
        lim_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        lim_row.addWidget(lim_lbl)
        self.edge_limit_spin = QSpinBox()
        self.edge_limit_spin.setRange(100, 100000)
        self.edge_limit_spin.setSingleStep(500)
        self.edge_limit_spin.setValue(10000)
        self.edge_limit_spin.setStyleSheet(
            "background-color: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 4px; padding: 3px;"
        )
        lim_row.addWidget(self.edge_limit_spin)
        ctrl_lay.addLayout(lim_row)

        btn_consolidate = QPushButton("Consolidate Brain Now")
        btn_consolidate.clicked.connect(lambda: self._run_consolidation(manual=True))
        ctrl_lay.addWidget(btn_consolidate)

        btn_save_brain = QPushButton("Save Brain Now")
        btn_save_brain.clicked.connect(self._save_brain_manual)
        ctrl_lay.addWidget(btn_save_brain)

        btn_load_brain = QPushButton("Import Brain JSON...")
        btn_load_brain.clicked.connect(self._import_brain_json)
        ctrl_lay.addWidget(btn_load_brain)

        btn_shortcut = QPushButton("Create Desktop Icon")
        btn_shortcut.clicked.connect(self._install_desktop_shortcut)
        ctrl_lay.addWidget(btn_shortcut)

        btn_clear_brain = QPushButton("Clear All Brain Data")
        btn_clear_brain.setObjectName("DangerBtn")
        btn_clear_brain.clicked.connect(self._clear_brain_confirm)
        ctrl_lay.addWidget(btn_clear_brain)

        ctrl_lay.addStretch(1)
        body_split.addWidget(ctrl_frame)

        # Center 2D Viewport + Right 3D Brain / Telemetry Tabs
        center_split = QSplitter(Qt.Orientation.Horizontal)
        self.sim_canvas = SimulationCanvas()
        center_split.addWidget(self.sim_canvas)

        self.right_tabs = QTabWidget()
        self.living_brain_tab = LivingBrainCanvas()
        self.fpv_widget = RobotVisionWidget()
        self.brain_widget = Brain3DWidget()
        self.telemetry_widget = TelemetryChartsWidget()
        self.right_tabs.addTab(self.living_brain_tab, "Living Brain (60 FPS)")
        self.right_tabs.addTab(self.fpv_widget, "Robot Vision (FPV)")
        self.right_tabs.addTab(self.brain_widget, "3D Plot (PCA/Cube)")
        self.right_tabs.addTab(self.telemetry_widget, "Live Telemetry")
        center_split.addWidget(self.right_tabs)
        center_split.setSizes([640, 560])

        body_split.addWidget(center_split)
        body_split.setSizes([255, 1180])
        main_lay.addWidget(body_split, stretch=1)

        # 5. Bottom Live Event Console
        self.log_console = QTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setFixedHeight(108)
        main_lay.addWidget(self.log_console)

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #38bdf8; font-size: 10px; font-weight: 700; letter-spacing: 0.9px;")
        return lbl

    def _add_pad_button(
        self, grid: QGridLayout, label: str, row: int, col: int, lin: float, ang: float
    ) -> None:
        btn = QPushButton(label)
        btn.setFixedHeight(30)
        btn.pressed.connect(lambda: self._set_pad_vel(lin, ang))
        btn.released.connect(lambda: self._set_pad_vel(0.0, 0.0))
        grid.addWidget(btn, row, col)

    def _set_pad_vel(self, lin: float, ang: float) -> None:
        self.pad_linear = lin
        self.pad_angular = ang
        if (lin != 0.0 or ang != 0.0) and not self.running:
            self._step_once()

    def _set_state_pill(self, state: str) -> None:
        fg, bg = STATE_COLORS.get(state, ("#e2e8f0", "#1e293b"))
        self.state_pill.setText(state.replace("_", " "))
        self.state_pill.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
            "border-radius: 12px; padding: 4px 12px; font-weight: 700; font-size: 11px;"
        )

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_console.append(f"[{ts}] {msg}")

    def _update_timer_interval(self) -> None:
        fps = self.fps_slider.value()
        self.lbl_fps.setText(f"Simulation Speed: {fps} FPS")
        self.sim_timer.setInterval(max(20, int(1000 / fps)))

    def _sync_canvas_toggles(self) -> None:
        self.sim_canvas.show_rays = self.chk_rays.isChecked()
        self.sim_canvas.show_trail = self.chk_trail.isChecked()
        self.follow_camera = self.chk_follow.isChecked()
        self.sim_canvas.follow_camera = self.follow_camera
        self.sim_canvas.update()

    def _load_environment(self, env_key: str) -> None:
        self.dynamic_arena = None
        self.goal_point = None
        sensor_range = 4.0

        if env_key == "demo":
            self.world = create_demo_world()
            start = Pose2D(1.2, 1.2, 0.0)
            self.follow_camera = False
        elif env_key == "corridor":
            self.world = create_corridor_maze()
            start = Pose2D(1.0, 1.0, 0.0)
            self.follow_camera = False
        elif env_key == "pillars":
            self.world = create_pillar_field()
            start = Pose2D(1.0, 1.0, 0.0)
            self.follow_camera = False
        elif env_key == "dynamic":
            self.dynamic_arena = DynamicWorld2D(
                base_world=create_pillar_field(),
                dynamic_obstacles=(
                    DynamicObstacle(2.0, 4.0, 10.0, 4.0, radius=0.45, speed=1.1, label="patrol_1"),
                    DynamicObstacle(6.0, 1.2, 6.0, 6.8, radius=0.45, speed=0.9, label="patrol_2"),
                ),
            )
            self.world = self.dynamic_arena.to_world2d()
            start = Pose2D(1.0, 1.0, 0.0)
            self.follow_camera = False
        elif env_key == "100acre":
            self.world, start = create_random_acre_world(acres=100.0, num_obstacles=280)
            sensor_range = 10.0
            self.follow_camera = True
        else:
            self.world, start, self.goal_point = create_random_solvable_maze(
                cols=8, rows=5, cell_size_m=1.4, wall_thickness_m=0.14
            )
            sensor_range = 1.6
            self.follow_camera = False

        self.chk_follow.setChecked(self.follow_camera)
        self.robot = SimulatedRobot(initial_pose=start)
        self.sensor = SimulatedRangeSensor(
            self.world, self.robot, RangeSensorConfig(max_range=sensor_range, num_beams=360)
        )
        self.agent = QraezevAgent(sensor=self.sensor, brain=self.brain, thinking_ticks=6)
        self.sim_time = 0.0
        self.total_distance = 0.0
        self.total_collisions = 0
        self.solved = False
        self.last_report = None
        self.last_state_logged = ""
        self.trail = [(self.robot.x, self.robot.y)]
        self.telemetry_widget.reset_history()

        scan = self.sensor.sense(0.0)
        init_obs = self.agent.bridge.perception.process_scan(scan)
        self.sim_canvas.reset_view()
        self.sim_canvas.set_scene(
            self.world,
            self.robot,
            scan,
            self.trail,
            goal_point=self.goal_point,
            agent_state="PAUSED" if not self.running else "EXPLORING",
            follow_camera=self.follow_camera,
        )
        self.fpv_widget.update_vision(
            scan=scan,
            agent_state="PAUSED" if not self.running else "EXPLORING",
            action_name="idle",
            linear_speed=0.0,
            angular_speed=0.0,
            front_clearance=init_obs.front_clearance,
            left_clearance=self._sector_clearance_from_scan(scan, math.pi / 2.0),
            right_clearance=self._sector_clearance_from_scan(scan, -math.pi / 2.0),
            is_colliding=False,
        )
        self._refresh_kpis(0.0)
        self.brain_widget.update_from_brain(self.brain, force=True)
        self.living_brain_tab.sync_brain(self.brain)
        if self._fullscreen_brain is not None and self._fullscreen_brain.isVisible():
            self._fullscreen_brain.canvas.sync_brain(self.brain)
        self._log(f"Environment loaded: {self.env_combo.currentText()}")

    def _toggle_running(self) -> None:
        self.running = not self.running
        if self.running:
            if self.solved:
                self._load_environment(self.env_combo.currentData())
            self.btn_start.setText("Pause")
            self.sim_timer.start()
            self._set_state_pill("EXPLORING")
            self._log("Simulation started.")
        else:
            self.btn_start.setText("Start")
            self.sim_timer.stop()
            self._set_state_pill("PAUSED")
            save_brain_state(self.brain, self.brain_path)
            self._log("Simulation paused; brain checkpoint saved.")

    def _step_once(self) -> None:
        self._on_sim_tick()

    def _human_velocity(self) -> tuple[float, float]:
        lin = self.pad_linear
        ang = self.pad_angular
        if Qt.Key.Key_W in self.held_keys or Qt.Key.Key_Up in self.held_keys:
            lin += 1.0
        if Qt.Key.Key_S in self.held_keys or Qt.Key.Key_Down in self.held_keys:
            lin -= 0.6
        if Qt.Key.Key_A in self.held_keys or Qt.Key.Key_Left in self.held_keys:
            ang += 1.5
        if Qt.Key.Key_D in self.held_keys or Qt.Key.Key_Right in self.held_keys:
            ang -= 1.5
        return lin, ang

    def _on_sim_tick(self) -> None:
        if self.solved:
            return
        step_dt = 0.20
        if self.dynamic_arena is not None:
            self.world = self.dynamic_arena.step(step_dt)
            self.sensor.world = self.world

        def exec_motion(v: float, w: float, m_dt: float) -> tuple[bool, float]:
            px, py = self.robot.x, self.robot.y
            self.robot.set_velocity(v, w)
            col = step_robot_with_collision(self.robot, self.world, m_dt)
            return (col.collided, math.hypot(self.robot.x - px, self.robot.y - py))

        h_lin, h_ang = self._human_velocity()
        t0 = time.perf_counter()
        if h_lin != 0.0 or h_ang != 0.0:
            rep = self.agent.teach_step(step_dt, self.sim_time, h_lin, h_ang, exec_motion)
        else:
            rep = self.agent.step_cycle(step_dt, self.sim_time, exec_motion)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.last_report = rep
        self.sim_time += step_dt
        self.total_distance += rep.distance_moved
        if rep.collided:
            self.total_collisions += 1

        if math.hypot(self.robot.x - self.trail[-1][0], self.robot.y - self.trail[-1][1]) >= 0.20:
            self.trail.append((self.robot.x, self.robot.y))

        scan = self.sensor.sense(self.sim_time)
        state = rep.agent_state

        if state != self.last_state_logged:
            if state == "THINKING":
                self._log("Genuine stuck detected -> THINKING (motionless DAG brain consultation)...")
            elif state == "APPLYING_BRAIN":
                self._log(f"Applying ML-generalized recovery action: {rep.action.action_name}")
            elif state == "FALLBACK_ESCAPE":
                self._log("Switching to minimal fallback recovery...")
            elif state == "HUMAN_TEACHING":
                self._log("Human rescue override active.")
            self.last_state_logged = state

        if self.goal_point is not None:
            if math.hypot(self.robot.x - self.goal_point[0], self.robot.y - self.goal_point[1]) <= 0.60:
                self.solved = True
                self.running = False
                self.sim_timer.stop()
                self.btn_start.setText("Start")
                state = "SOLVED"
                save_brain_state(self.brain, self.brain_path)
                self._log(f"MAZE SOLVED in {rep.step_index} steps ({self.total_distance:.1f} m)!")

        self._set_state_pill(state)
        self.sim_canvas.set_scene(
            self.world,
            self.robot,
            scan,
            self.trail,
            goal_point=self.goal_point,
            agent_state=state,
            is_colliding=rep.collided,
            follow_camera=self.follow_camera,
        )
        self._refresh_kpis(latency_ms)

        # Update telemetry chart, FPV robot vision & 3D brain cleanly
        nodes = self.brain.failure_memory.nodes
        ml_solved = sum(1 for n in nodes if n.solution.source == "brain")
        ml_pct = (100.0 * ml_solved / len(nodes)) if nodes else 0.0
        obs = self.agent.bridge.perception.process_scan(scan)
        self.fpv_widget.update_vision(
            scan=scan,
            agent_state=state,
            action_name=rep.action.action_name,
            linear_speed=rep.action.linear_speed,
            angular_speed=rep.action.angular_speed,
            front_clearance=obs.front_clearance,
            left_clearance=self._sector_clearance_from_scan(scan, math.pi / 2.0),
            right_clearance=self._sector_clearance_from_scan(scan, -math.pi / 2.0),
            is_colliding=rep.collided,
        )
        self.telemetry_widget.push_sample(
            rep.step_index, ml_pct, latency_ms, obs.front_clearance, rep.action.linear_speed
        )
        self.brain_widget.update_from_brain(self.brain)

        # Feed real-time THINKING signal flow & neuron sync to Living Brain canvases
        is_thinking = state == "THINKING"
        helpers = getattr(self.agent, "_brain_helpers", ())
        self.living_brain_tab.set_thinking(is_thinking, helpers)
        self.living_brain_tab.sync_brain(self.brain)
        if self._fullscreen_brain is not None and self._fullscreen_brain.isVisible():
            self._fullscreen_brain.canvas.set_thinking(is_thinking, helpers)
            self._fullscreen_brain.canvas.sync_brain(self.brain)

        # Auto-consolidate whenever DAG edges reach the user-configured edge limit
        if len(self.brain.failure_memory.edges) >= self.edge_limit_spin.value():
            self._run_consolidation(manual=False)

        if rep.step_index % 5 == 0:
            save_brain_state(self.brain, self.brain_path)

    @staticmethod
    def _sector_clearance_from_scan(scan, center_rad: float, half_w: float = math.pi / 4.0) -> float:
        vals = [
            b.distance
            for b in scan.beams
            if abs(((b.angle_offset - center_rad + math.pi) % (2.0 * math.pi)) - math.pi) <= half_w
        ]
        return min(vals) if vals else scan.max_range

    def _refresh_kpis(self, latency_ms: float) -> None:
        nodes = self.brain.failure_memory.nodes
        edges = self.brain.failure_memory.all_edges()
        ml_solved = sum(1 for n in nodes if n.solution.source == "brain")
        ml_pct = (100.0 * ml_solved / len(nodes)) if nodes else 0.0
        places = self.agent.bridge.memory.topological.node_count

        self.kpi_nodes.set_value(f"{len(nodes)}")
        self.kpi_edges.set_value(f"{len(edges):,}")
        self.kpi_ml.set_value(f"{ml_pct:.1f}%")
        self.kpi_dist.set_value(f"{self.total_distance:.1f} m")
        self.kpi_lat.set_value(f"{latency_ms:.1f} ms")
        self.kpi_places.set_value(f"{places} / {self.total_collisions}")

    def open_fullscreen_living_brain(self) -> None:
        """Open the 60 FPS Living Brain stretched edge-to-edge in full-screen mode."""
        if self._fullscreen_brain is None:
            self._fullscreen_brain = FullScreenLivingBrainWindow(
                on_consolidate_cb=lambda: self._run_consolidation(manual=True)
            )
        self._fullscreen_brain.canvas.sync_brain(self.brain)
        self._fullscreen_brain.showFullScreen()
        self._fullscreen_brain.raise_()

    def _run_consolidation(self, manual: bool = False) -> None:
        """Archive old raw brain, generalize clusters into meta-neurons, rewire edges, and play FX."""
        limit = self.edge_limit_spin.value()
        if len(self.brain.failure_memory.nodes) < 4:
            if manual:
                self._log("Consolidation skipped: need at least 4 failure nodes.")
            return
        archive_brain_snapshot(self.brain, self.archive_path)
        event = self.brain.failure_memory.consolidate(edge_limit=limit)
        if event is None:
            if manual:
                self._log("Consolidation skipped: no mergeable connected clusters found.")
            return
        save_brain_state(self.brain, self.brain_path)
        self.brain_widget.update_from_brain(self.brain, force=True)
        self.living_brain_tab.trigger_consolidation_fx(event, self.brain)
        if self._fullscreen_brain is not None and self._fullscreen_brain.isVisible():
            self._fullscreen_brain.canvas.trigger_consolidation_fx(event, self.brain)
        self._refresh_kpis(0.0)
        trigger_lbl = "Manual" if manual else f"Auto (limit {limit:,})"
        self._log(
            f"{trigger_lbl} Consolidation: {event.nodes_before}→{event.nodes_after} neurons, "
            f"{event.edges_before:,}→{event.edges_after:,} edges (archived to {self.archive_path.name})."
        )

    def _save_brain_manual(self) -> None:
        save_brain_state(self.brain, self.brain_path)
        self._log(f"Saved brain checkpoint ({len(self.brain.failure_memory.nodes)} nodes) to {self.brain_path}")

    def _import_brain_json(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self, "Import Qraezev Brain JSON", str(self.brain_path.parent), "JSON Files (*.json)"
        )
        if not path_str:
            return
        new_brain = QraezevBrain()
        if load_brain_state(new_brain, Path(path_str)):
            self.brain = new_brain
            self.agent.brain = self.brain
            save_brain_state(self.brain, self.brain_path)
            self.brain_widget.update_from_brain(self.brain, force=True)
            self._refresh_kpis(0.0)
            self._log(f"Imported brain ({len(self.brain.failure_memory.nodes)} nodes) from {path_str}")

    def _clear_brain_confirm(self) -> None:
        ans = QMessageBox.question(
            self,
            "Clear Qraezev Brain",
            "Reset all saved failure nodes and DAG connections? This cannot be undone.",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.brain = QraezevBrain()
            self.agent.brain = self.brain
            save_brain_state(self.brain, self.brain_path)
            self.brain_widget.update_from_brain(self.brain, force=True)
            self._refresh_kpis(0.0)
            self._log("Cleared all brain nodes and edges.")

    def _install_desktop_shortcut(self) -> None:
        try:
            target = Path(sys.executable).resolve()
            icon = get_icon_path().resolve()
            links = create_desktop_shortcut(target, icon)
            self._log(f"Desktop shortcut created: {links[0]}")
            QMessageBox.information(self, "Desktop Icon Created", f"Created shortcut:\n{links[0]}")
        except Exception as exc:
            self._log(f"Shortcut creation failed: {exc}")

    # ---------------- Antigravity-Style Auto-Update Flow ----------------

    def trigger_update_check(self, silent_if_latest: bool = False) -> None:
        if self._update_check_worker is not None and self._update_check_worker.isRunning():
            return
        self.btn_check_update.setEnabled(False)
        self.btn_check_update.setText("Checking...")
        self._silent_update_check = silent_if_latest
        self._update_check_worker = UpdateCheckWorker()
        self._update_check_worker.finished_check.connect(self._on_update_check_done)
        self._update_check_worker.start()

    def _on_update_check_done(self, info: UpdateInfo) -> None:
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText("Check Updates")
        if info.is_update_available:
            self._pending_update = info
            self._downloaded_update_exe = None
            self.lbl_update_msg.setText(
                f"Update Available: v{info.latest_version} (current v{info.current_version})"
            )
            self.btn_apply_update.setText(
                "Download & Restart to Update" if info.download_url else "Open Release Page"
            )
            self.update_progress.setVisible(False)
            self.update_banner.setVisible(True)
            self._log(f"New ROVENTRA release v{info.latest_version} detected on GitHub.")
        elif not self._silent_update_check:
            msg = info.error or f"You are up to date (v{info.current_version})."
            self._log(f"Update check: {msg}")
            QMessageBox.information(self, "ROVENTRA Updates", msg)

    def _on_update_action_clicked(self) -> None:
        if self._pending_update is None:
            return
        if self._downloaded_update_exe is not None:
            # Already downloaded -> Restart to Update!
            save_brain_state(self.brain, self.brain_path)
            apply_update_and_restart(self._downloaded_update_exe)
            QApplication.quit()
            return
        if not self._pending_update.download_url:
            webbrowser.open(self._pending_update.html_url)
            return

        self.btn_apply_update.setEnabled(False)
        self.btn_apply_update.setText("Downloading...")
        self.update_progress.setValue(0)
        self.update_progress.setVisible(True)
        self._update_dl_worker = UpdateDownloadWorker(self._pending_update)
        self._update_dl_worker.progress.connect(self.update_progress.setValue)
        self._update_dl_worker.finished_download.connect(self._on_update_downloaded)
        self._update_dl_worker.start()

    def _on_update_downloaded(self, exe_path: Path | None, err: str) -> None:
        self.btn_apply_update.setEnabled(True)
        if exe_path is None:
            self.btn_apply_update.setText("Retry Download")
            self._log(f"Update download failed: {err}")
            return
        self._downloaded_update_exe = exe_path
        self.update_progress.setValue(100)
        self.lbl_update_msg.setText(
            f"v{self._pending_update.latest_version} ready! Click to restart and apply update."
        )
        self.btn_apply_update.setText("Restart to Update")
        self._log(f"Update downloaded to {exe_path}. Ready to restart and apply.")

    # ---------------- Keyboard & Window Lifecycle ----------------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F11:
            self.open_fullscreen_living_brain()
            return
        if event.key() == Qt.Key.Key_Space:
            self._toggle_running()
            return
        self.held_keys.add(event.key())
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        self.held_keys.discard(event.key())
        super().keyReleaseEvent(event)

    def closeEvent(self, event) -> None:
        self.sim_timer.stop()
        self.fpv_widget._dock_back()
        if self._fullscreen_brain is not None:
            self._fullscreen_brain.close()
        save_brain_state(self.brain, self.brain_path)
        super().closeEvent(event)


def launch_control_centre() -> int:
    """Launch the ROVENTRA Mission Control Centre desktop app."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    window = RoventraControlCentre()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(launch_control_centre())
