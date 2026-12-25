"""Automated tests for ROVENTRA Desktop Control Centre, icon generator, and auto-updater."""

from __future__ import annotations

from pathlib import Path
import pytest

from roventra.desktop.assets import generate_app_icon
from roventra.desktop.updater import (
    UpdateInfo,
    _pick_exe_asset,
    create_windows_restart_updater_script,
    parse_version_safe,
)


def test_generate_app_icon_creates_valid_ico(tmp_path: Path) -> None:
    ico = tmp_path / "roventra_icon.ico"
    png = tmp_path / "roventra_icon.png"
    out = generate_app_icon(ico, png_path=png)
    assert out.exists() and out.stat().st_size > 1000
    assert png.exists() and png.stat().st_size > 1000


def test_updater_version_comparison_and_asset_selection() -> None:
    assert parse_version_safe("v1.2.0") > parse_version_safe("1.0.0")
    assert parse_version_safe("1.0.0") == parse_version_safe("v1.0.0")
    assert parse_version_safe("invalid-tag") == parse_version_safe("0.0.0")

    assets = [
        {"name": "notes.txt", "browser_download_url": "https://example.com/notes.txt"},
        {
            "name": "ROVENTRA_Control_Centre.exe",
            "browser_download_url": "https://example.com/ROVENTRA_Control_Centre.exe",
        },
    ]
    name, url = _pick_exe_asset(assets)
    assert name == "ROVENTRA_Control_Centre.exe"
    assert url == "https://example.com/ROVENTRA_Control_Centre.exe"


def test_windows_restart_updater_script_contains_swap_and_relaunch(tmp_path: Path) -> None:
    cur_exe = tmp_path / "ROVENTRA_Control_Centre.exe"
    new_exe = tmp_path / "ROVENTRA_Control_Centre_new.exe"
    bat = create_windows_restart_updater_script(
        current_exe=cur_exe,
        new_exe=new_exe,
        pid=12345,
        script_path=tmp_path / "update.bat",
    )
    content = bat.read_text(encoding="utf-8")
    assert "set PID=12345" in content
    assert str(new_exe) in content
    assert str(cur_exe) in content
    assert "move /y" in content
    assert "start \"\"" in content


def test_control_centre_window_headless_step_and_update_banner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify ROVENTRA Control Centre instantiates, steps simulation, and displays update banner."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import roventra.desktop.app as app_mod

    monkeypatch.setattr(app_mod, "get_brain_path", lambda: tmp_path / "brain.json")

    # Pre-populate a saved brain with real FailureSignature nodes so Brain3DWidget renders non-empty DAG
    from roventra.cognition.failure_memory import FailureSignature
    from roventra.cognition.persistence import save_brain_state
    from roventra.cognition.qraezev import QraezevBrain
    from roventra.core.memory import ActionRecord, OutcomeRecord

    seed_brain = QraezevBrain()
    sig = FailureSignature(0.4, 1.5, 0.6, 0.5, "move_forward")
    act = ActionRecord("turn_left", 0.0, 1.5, 0.4)
    out = OutcomeRecord(False, 0.5, 1.8, 0.6)
    n1 = seed_brain.failure_memory.record_solved_failure(sig, act, out, source="human", timestamp=1.0)
    seed_brain.failure_memory.record_solved_failure(
        sig, act, out, source="brain", helper_node_ids=(n1.node_id,), timestamp=2.0
    )
    save_brain_state(seed_brain, tmp_path / "brain.json")

    qt_app = QApplication.instance() or QApplication([])
    win = app_mod.RoventraControlCentre()
    try:
        win._step_once()
        assert win.last_report is not None
        assert win.last_report.step_index == 1

        # Simulate Antigravity-style "Update Available" banner
        info = UpdateInfo(
            current_version="1.0.0",
            latest_version="1.1.0",
            is_update_available=True,
            download_url="https://example.com/ROVENTRA_Control_Centre.exe",
            asset_name="ROVENTRA_Control_Centre.exe",
        )
        win._on_update_check_done(info)
        assert win.update_banner.isHidden() is False
        assert "1.1.0" in win.lbl_update_msg.text()

        # Verify Living Brain (60 FPS) and First-Person Robot Vision (FPV) tabs render cleanly
        assert win.right_tabs.tabText(0) == "Living Brain (60 FPS)"
        assert win.right_tabs.tabText(1) == "Robot Vision (FPV)"
        assert win.fpv_widget.fpv_canvas.scan is not None
        pix_fpv = win.fpv_widget.fpv_canvas.grab()
        assert pix_fpv.width() > 0 and pix_fpv.height() > 0

        win.living_brain_tab.set_thinking(True)
        pix_brain = win.living_brain_tab.grab()
        assert pix_brain.width() > 0 and pix_brain.height() > 0
    finally:
        win.close()
        qt_app.processEvents()
